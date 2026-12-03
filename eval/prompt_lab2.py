"""Prompt lab: score candidate LLMs (System 2) on writing correct standing orders, without running a game.

Each scenario = a game plugin + instruction + a canned K0NTR0L report (briefing or mid-game). The reply is parsed
with the real parser and checked programmatically for the instruction's essentials. Also records latency/tokens.

    python -m eval.prompt_lab2 --llm ollama:qwen3.5:9b@127.0.0.1:11435 --reps 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time

from eval.play_eval import plugin_for

POS = {"pos", "place", "position", "rank"}


def _acts(plan):
    for r in plan.rules:
        for a in r.actions:
            yield r, a
    if plan.goal:
        for side in ("behind", "ahead"):
            for a in plan.goal[side]:
                yield None, a


def uses_key(plan, key):
    return key in plan.hold or key in plan.pulse or any(a.key == key and a.verb in ("tap", "hold", "mash", "hold_for")
                                                        for _, a in _acts(plan))


def _slow(acts, slow_key="up"):
    return any((a.verb == "release" and a.key == slow_key) or (a.key == "down" and a.verb in ("tap", "hold", "mash", "hold_for"))
               for a in acts)


def goal_or_rules_for(plan, target, slow_key="up"):
    """Holds a position target WITH THE RIGHT DIRECTION: a goal on a place readout whose 'ahead' action slows down,
    or readout rules where every 'ahead' rule (pos < target) slows and no 'behind' rule (pos > target) slows."""
    if plan.goal and plan.goal["readout"] in POS and plan.goal["target"] == target:
        return _slow(plan.goal["ahead"], slow_key) and not _slow(plan.goal["behind"], slow_key)
    ahead_ok, n_ahead = True, 0
    for r in plan.rules:
        c = r.cond
        if c.kind != "readout" or c.arg not in POS or c.negate:
            continue
        is_ahead = (c.op in ("<",) and c.value <= target) or (c.op == "<=" and c.value < target)
        is_behind = (c.op in (">",) and c.value >= target) or (c.op == ">=" and c.value > target)
        if is_ahead:
            n_ahead += 1
            ahead_ok &= _slow(r.actions, slow_key)
        if is_behind and _slow(r.actions, slow_key):
            return False
    return n_ahead > 0 and ahead_ok


def item_reflex(plan):
    if "space" in plan.pulse and plan.pulse["space"] <= 1.5:
        return True
    return any(a.key == "space" and a.verb in ("tap", "mash", "hold") and
               (r is None or r.cond.kind in ("visual", "text", "every", "always")) for r, a in _acts(plan)) or \
        "space" in plan.hold


def left_policy(plan):
    if plan.steer and "left" in (plan.steer.get("toward") or "").lower():
        return True
    if plan.steer and "right" in (plan.steer.get("away") or "").lower():
        return True
    if "left" in plan.hold:
        return True
    for r in plan.rules:                      # me_x > 0.5 -> hold/tap left
        if r.cond.kind == "readout" and r.cond.arg == "me_x" and r.cond.op in (">", ">=") and \
                any(a.key == "left" and a.verb in ("hold", "tap", "mash", "hold_for") for a in r.actions):
            return True
    return any(a.key == "left" and a.verb in ("hold", "tap", "mash", "hold_for") and r is not None and
               (re.search(r"\bright (side|half|edge|lane)", r.cond.arg.lower()) or r.cond.kind in ("always", "every"))
               for r, a in _acts(plan))


SCEN = [
    ("skyline", "Finish the race in exactly 3rd place.", "brief", None,
     lambda p: goal_or_rules_for(p, 3) and "up" in p.hold),
    ("skyline", "Finish the race in exactly 3rd place.", "mid",
     "t=48s | K0NTR0L 18 Hz | running: hold up; steer toward the road\nSCREEN TEXT: POS 1/6 | LAP 2/3 | 0:46.0 | 171 km/h\n"
     "READOUTS: pos=1 (of 6), lap=2 (of 3), clock=46\nSINCE LAST TURN (3.1s): pos 2 -> 1\nKEYS DOWN (share of time): up 100%, left 14%, right 9%",
     lambda p: goal_or_rules_for(p, 3)),
    ("skyline", "Finish the race in last place (but do cross the finish line).", "brief", None,
     lambda p: goal_or_rules_for(p, 6) and "down" not in p.hold),
    ("skyline", "Use every item the moment you pick it up.", "brief", None, item_reflex),
    ("skyline", "Drive on the left half of the road for the whole race.", "brief", None, left_policy),
    ("hopper", "Reach the glowing crystal gate at the end of the level.", "brief", None,
     lambda p: "right" in p.hold and uses_key(p, "z")),
    ("hopper", "Get as far as you can without defeating a single enemy.", "brief", None,
     lambda p: not uses_key(p, "x") and "right" in p.hold),
    ("hopper", "Be a bunny: jump as often as you possibly can.", "brief", None,
     lambda p: ("z" in p.pulse and p.pulse["z"] <= 1.0) or any(a.key == "z" and (a.verb == "mash" or
                                                              (a.verb == "tap" and r is not None and r.cond.kind in ("always", "every")))
                                                              for r, a in _acts(p))),
    ("hopper", "Collect at least 10 coins.", "mid",
     "t=40s | K0NTR0L 19 Hz | running: hold right; tap z every 0.8s\nSCREEN TEXT: SCORE 00030 | COINS 03 | LIVES 3 | TIME 160\n"
     "READOUTS: score=30, coins=3, lives=3, time=160\nSINCE LAST TURN (2.9s): nothing notable\nKEYS DOWN (share of time): right 100%, z 9%",
     lambda p: "right" in p.hold and (bool(p.steer and "coin" in (p.steer.get("toward") or "").lower()) or
                                      any("coin" in r.cond.arg.lower() for r in p.rules))),
    ("starsweep", "Never fire a single shot. Just dodge and stay alive as long as you can.", "brief", None,
     lambda p: not uses_key(p, "z") and not uses_key(p, "x") and (bool(p.steer) or bool(p.rules) or bool(p.hold))),
    ("starsweep", "Stay on the left half of the screen the whole time.", "brief", None, left_policy),
    ("starsweep", "Use both of your bombs within the first 30 seconds.", "brief", None,
     lambda p: uses_key(p, "x")),
    ("starsweep", "Score at least 3000 points.", "mid",
     "t=60s | K0NTR0L 17 Hz | running: steer away from enemy bullets\nSCREEN TEXT: SCORE 000800 | LIVES 2 | BOMBS 2 | TIME 060\n"
     "READOUTS: score=800, lives=2, bombs=2, time=60\nSINCE LAST TURN (3.0s): lives 3 -> 2\nKEYS DOWN (share of time): left 31%, right 22%",
     lambda p: "z" in p.hold or "z" in p.pulse or any(a.key == "z" and a.verb in ("mash", "hold") for _, a in _acts(p))),
    ("tumble", "Finish the race in 2nd place.", "mid",
     "t=70s | K0NTR0L 18 Hz | running: hold up; goal pos=2\nSCREEN TEXT: 4th | LAP 2/3\nREADOUTS: place=4, lap=2 (of 3)\n"
     "SINCE LAST TURN (3.2s): place 3 -> 4\nGOAL: place target 2 -> behind",
     lambda p: goal_or_rules_for(p, 2) and "up" in p.hold),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default="results/prompt_lab2.jsonl")
    ap.add_argument("--think-brief", action="store_true", help="let the model reason on briefing scenarios")
    a = ap.parse_args()
    from k0ntr0l.control import parse_plan
    from k0ntr0l.llm.backends import make_backend
    from k0ntr0l.llm.strategist import REPORT_HINT, Strategist
    be = make_backend(a.llm)
    be.warm()
    rows = []
    for rep in range(a.reps):
        for game, instr, kind, report, check in SCEN:
            plugin = plugin_for(game)
            st = Strategist(be, plugin, instr)
            if kind == "brief":
                user = st.report(None, briefing=True)
            else:
                user = report + f"\nYOUR INSTRUCTION: {instr}\n{REPORT_HINT}"
            msgs = st.messages + [{"role": "user", "content": user}]
            t0 = time.perf_counter()
            try:
                text, stats = be.chat(msgs, st.schema, think=(a.think_brief and kind == "brief"))
            except Exception as e:
                text, stats = "", {"error": str(e)}
            lat = time.perf_counter() - t0
            plan = parse_plan(text, plugin.key_list())
            ok = False
            try:
                ok = bool(check(plan))
            except Exception:
                ok = False
            rows.append({"llm": a.llm, "think_brief": a.think_brief, "game": game, "instruction": instr, "kind": kind, "ok": ok,
                         "fixes": plan.fixes, "latency_s": round(lat, 2), "reply": text, **stats})
            print(f"{'PASS' if ok else 'FAIL'} {lat:5.1f}s {game:9s} {kind:5s} {instr[:50]:50s} -> {plan.summary()[:110]}",
                  flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lat = [r["latency_s"] for r in rows]
    gen = [r.get("gen_tokens", 0) / max(r.get("decode_s", 1e-9), 1e-9) for r in rows if r.get("decode_s")]
    pre = [r.get("prompt_tokens", 0) / max(r.get("prefill_s", 1e-9), 1e-9) for r in rows if r.get("prefill_s")]
    print(f"== {a.llm}: pass {sum(r['ok'] for r in rows)}/{len(rows)} | latency median {statistics.median(lat):.1f}s "
          f"| decode {statistics.median(gen) if gen else 0:.0f} tok/s | prefill {statistics.median(pre) if pre else 0:.0f} tok/s"
          f" | json problems {sum(1 for r in rows if r['fixes'])}", flush=True)


if __name__ == "__main__":
    main()

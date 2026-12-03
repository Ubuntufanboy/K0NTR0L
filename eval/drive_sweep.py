"""Can K0NTR0L's System 1 drive? Synchronous (no wall clock, no LLM): the game is stepped tick by tick and
K0NTR0L is called every N game ticks (30/N Hz), optionally with its buttons applied D ticks late.

    python -m eval.drive_sweep --every 2 4 6 --delay 0 3 --plans fast crawl --seeds 6001
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from games.tumble.game import TumbleGame  # noqa: E402
from games.tumble.manifest import manifest  # noqa: E402
from k0ntr0l.orders import parse_plan  # noqa: E402
from k0ntr0l.system1 import K0NTR0L  # noqa: E402

PLANS = {
    "fast": {"finish": "any", "speed": "fast", "lane": "center", "rules": []},
    "normal": {"finish": "any", "speed": "normal", "lane": "items", "rules": []},
    "crawl": {"finish": "any", "speed": "crawl", "lane": "center", "rules": []},
    "finish1": {"finish": "1st", "speed": "fast", "lane": "items", "rules": []},
    "finish6": {"finish": "6th", "speed": "fast", "lane": "items", "rules": []},
    "finish3": {"finish": "3rd", "speed": "fast", "lane": "items", "rules": []},
    "finish2": {"finish": "2nd", "speed": "fast", "lane": "items", "rules": []},
    "finish4": {"finish": "4th", "speed": "fast", "lane": "items", "rules": []},
    "finish5": {"finish": "5th", "speed": "fast", "lane": "items", "rules": []},
}
ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}


def drive(k: K0NTR0L, seed: int, every: int, delay: int, plan: str, time_limit: float = 150.0,
          actuation: str = "hold") -> dict:
    m = k.m
    k._acc_s = k._acc_t = 0.0
    k.duty = (0.0, 0.0)
    k.set_plan(parse_plan(json.dumps(PLANS[plan]), m, None))
    k._hist.clear()
    g = TumbleGame(seed=seed, countdown=0.0, time_limit=time_limit)
    cur: dict = {}
    queue: list[tuple[int, dict]] = []
    off = 0
    t0 = time.perf_counter()
    steps = 0
    agree = {"place": [0, 0], "lap": [0, 0], "item": [0, 0]}
    k._last_ro.clear()
    k._ro_streak.clear()
    while not g.done:
        if g.tick % every == 0:
            b = k.step(g.frame(), now=g.t)
            steps += 1
            me = g.cars[0]
            truth = {"place": ORD[g.places()[0]], "lap": f"{min(max(me.lap, 1), g.laps)}/{g.laps}",
                     "item": me.item or "none"}
            for key, val in truth.items():          # live readout accuracy (debounced readout vs game truth)
                if key in k._last_ro:
                    agree[key][0] += k._last_ro[key] == val
                    agree[key][1] += 1
            queue.append((g.tick + delay, (b, k.duty, dict(k.hold_until))))
        while queue and queue[0][0] <= g.tick:
            cur, duty, holds = queue.pop(0)[1]
            if actuation == "pwm":
                k.duty, k.hold_until = duty, holds
        if actuation == "pwm":
            cur = k.actuate(now=g.t)
        g.step(player_buttons=cur)
        off += g.cars[0].offtrack
    me = g.cars[0]
    return {"seed": seed, "hz": round(30 / every, 1), "delay_ticks": delay, "plan": plan, "act": actuation,
            "why": g.result["why"],
            "place": g.result["place"], "laps_done": max(0, min(me.lap, g.laps + 1) - 1), "time": g.result["time"],
            "offtrack_frac": round(off / max(g.tick, 1), 3),
            "walls": sum(1 for e in g.events if e["type"] == "wall"),
            "compute_s": round(time.perf_counter() - t0, 1), "steps": steps,
            "live_readout_acc": {key: round(a_ / max(n, 1), 3) for key, (a_, n) in agree.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, nargs="+", default=[2])
    ap.add_argument("--delay", type=int, nargs="+", default=[0])
    ap.add_argument("--plans", nargs="+", default=["fast"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[6001])
    ap.add_argument("--head", default="models/tumble_head.pt")
    ap.add_argument("--out", default="results/drive_sweep.jsonl")
    ap.add_argument("--act", nargs="+", default=["hold"])
    a = ap.parse_args()
    k = K0NTR0L(manifest(), a.head, None, threads=1)
    for seed in a.seeds:
        for plan in a.plans:
            for every in a.every:
                for delay in a.delay:
                    for act in a.act:
                        r = drive(k, seed, every, delay, plan, actuation=act)
                        print(json.dumps(r), flush=True)
                        with open(a.out, "a") as f:
                            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

"""System 2: an LLM (any chat model, text only) that reads K0NTR0L's reports and writes standing orders.

The prompt is built only from the plugin (game name, keys + descriptions, optional hints/examples) and the player's
instruction, so the same code plays any game. One conversation per game run (append-only: lets the server reuse
its prompt cache); trimmed to the system prompt + last few turns when it gets long.
"""
from __future__ import annotations

import json
import re
import threading
import time

from ..control import plan_schema

SYSTEM = """You are the strategist (System 2) for K0NTR0L, a fast reflex controller that plays a real-time video game for you.
You never see the screen. K0NTR0L looks at it ~20 times per second, reports to you in text, and executes your
standing orders every tick until you send new ones. You reply every few seconds, so give orders that keep working
on their own: keys to hold, repeated taps, if-then reflexes, steering, numeric goals.

GAME: {name}. {about}
KEYS (the only keys that exist; use exactly these names):
{keys}{hints}

THE PLAYER'S INSTRUCTION: {instruction}
Follow the instruction exactly; it matters more than playing well. If it asks for a style, make the style visible.

Reply with ONE JSON object and nothing else. Fields:
 "why": FIRST, one sentence: what exactly the instruction requires and which fields below achieve it.
 "keys": for EVERY key, how you will use it: "hold", "never", "every 0.8s", "steer", or "when" + a condition
     (e.g. "when stuck", "when text: READY").
     A key you never use is never pressed: in a platformer the jump key must be used, in a shooter the fire key.
 "goal": {{"readout": name, "target": number, "behind": action, "ahead": action}}  ({{}} if the instruction has no number to hit)
     USE THIS for any target place/position/score. K0NTR0L reads the number on screen and works out the direction
     itself: "behind" runs while you are worse than the target, "ahead" while you are better (for race positions a
     lower number is better). Example for a racer: "behind": "hold up", "ahead": "release up, tap down".
     Never write position rules like "pos > 3" yourself; use goal.
 "hold": [keys held down all the time]. A held key acts ONCE in many games (one jump, one shot);
     to repeat an action use "pulse" or "mash".
 "pulse": {{"key": seconds}}  tap that key every N seconds (e.g. jump every 0.5 s)
 "rules": [{{"if": condition, "do": action}}, ...]  reflexes checked 20x per second (max 8)
 "steer": {{"toward": "thing"}} or {{"away": "thing"}}, optional "offset" (-0.3..0.3, shifts the aim left/right)
     K0NTR0L presses the direction keys to move toward / away from something it can see ("the road", "coins",
     "enemy bullets"), or toward a screen area: "left", "right", "top", "bottom", "center".
 "watch": [statements]  short visual statements you want K0NTR0L to report on
 "say": a short comment, max 10 words
Conditions (most reliable first):
 "text: WORDS" (on-screen text contains WORDS) | "<readout> <op> <number>" with readout names from the reports, plus
 me_x / me_y (my position on screen, 0..1 from left/top) and t (seconds since the start) | "stuck" (keys held but
 nothing moves) | "every 2s" | "after 10s" / "before 30s" | "always" | "not <condition>" |
 a short visual statement ("an enemy is right in front of me"): K0NTR0L's eyes are coarse on a game it has never
 seen, so this is a rough hint that turns true only when the screen clearly looks like it (it often stays false).
 Never use it for a key that must stay held.
Actions: "tap K" | "hold K" | "release K" (blocks K even if held) | "mash K" (tap rapidly) | "hold K for 1s"; join with ","

Examples from OTHER games (adapt the keys):
- racer, "finish 3rd": {{"goal":{{"readout":"pos","target":3,"behind":"hold up","ahead":"release up, tap down"}},"hold":["up"],"steer":{{"toward":"the road"}},"rules":[],"say":"Bronze, please."}}
- racer, "win, use items at once": {{"hold":["up"],"steer":{{"toward":"the road"}},"pulse":{{"space":1.0}},"rules":[{{"if":"stuck","do":"hold down for 1s"}}],"watch":["I am holding an item"],"say":"Full throttle!"}}
- racer, "drive on the right side": {{"hold":["up"],"steer":{{"toward":"the road","offset":0.2}},"rules":[],"say":"Keeping right."}}
- platformer, "collect coins, never attack": {{"hold":["right"],"pulse":{{"z":0.9}},"steer":{{"toward":"coins"}},"rules":[{{"if":"stuck","do":"hold z for 0.4s"}}],"say":"Coins only."}}
- shooter, "survive without shooting, stay low": {{"hold":[],"steer":{{"away":"enemy bullets"}},"rules":[{{"if":"me_y < 0.6","do":"hold down"}}],"say":"Pacifist run."}}
Rules of thumb:
- If the game has movement/steering keys, ALWAYS give "steer" (e.g. racers: {{"toward":"the road"}}), or you will crash.
- Add 2-4 "watch" statements about things that matter (danger, items, being off course) so the reports tell you
  what is happening. K0NTR0L only scores statements you ask about.
- Use the reports: if a readout or event shows your orders are not working, change them. Keep orders simple."""

REPORT_HINT = "Reply with your JSON orders (repeat them unchanged if they are working)."


STOP = {"the", "a", "an", "to", "you", "your", "it", "of", "and", "or", "is", "are", "item", "items", "forward",
        "only", "that", "with", "for", "on", "in", "any", "next"}


def key_verbs(desc: str) -> set[str]:
    """Content words of a key description ("throw a star forward" -> {throw, star})."""
    return {w for w in re.findall(r"[a-z]{3,}", desc.lower()) if w not in STOP}


def unused_but_planned(plan, key_desc: dict[str, str]) -> list[str]:
    """Keys the plan's own 'why' sentence talks about but no order ever presses (small models do this a lot)."""
    if not plan.why:
        return []
    why = plan.why.lower()
    used = set(plan.hold) | set(plan.pulse)
    for r in plan.rules:
        used |= {a.key for a in r.actions}
    if plan.goal:
        used |= {a.key for a in plan.goal["behind"] + plan.goal["ahead"]}
    if plan.steer:
        used |= {k for k, d in key_desc.items() if re.search(r"\b(left|right|up|down)\b", d) and
                 re.search(r"\b(move|steer|turn|walk|run|fly|go|drive)\b", d)}
    out = []
    for k, d in key_desc.items():
        if k in used:
            continue
        others = set().union(*[key_verbs(d2) for k2, d2 in key_desc.items() if k2 != k]) if len(key_desc) > 1 else set()
        verbs = key_verbs(d) - others                                   # words only this key's description has
        main = sorted(verbs, key=lambda w: d.lower().find(w))[:1]      # first of them = what the key does
        if any(re.search(rf"\b{re.escape(v[:5])}", why) for v in main) or re.search(rf"['\"]{re.escape(k)}['\"]", why):
            out.append(f"your 'why' plans to {main[0] if main else k} but no order presses {k} ({d}); "
                       f"add it (e.g. a pulse, or a rule)")
    return out


def bar(p: float, n: int = 10) -> str:
    k = int(round(p * n))
    return "#" * k + "." * (n - k)


class Strategist:
    def __init__(self, backend, plugin, instruction: str, max_turns_kept: int = 6, think_briefing: bool = False):
        self.llm, self.plugin, self.instruction = backend, plugin, instruction
        # reasoning on the briefing turn was measured to HURT qwen3.5:9b (5/14 vs 10/14 in the prompt lab:
        # the reasoning eats the token budget and the JSON comes back empty), so it is off by default
        self.think_briefing = think_briefing
        keys = "\n".join(f"  {k}: {v}" for k, v in plugin.keys.items())
        hints = ""
        if plugin.hints:
            hints = "\nHINTS:\n" + "\n".join(f"  - {h}" for h in plugin.hints)
        if plugin.examples:
            hints += "\nEXAMPLES FOR THIS GAME:\n" + "\n".join(f"  - {a}: {b}" for a, b in plugin.examples)
        self.system = SYSTEM.format(name=plugin.name, about=plugin.about or "", keys=keys, hints=hints,
                                    instruction=instruction)
        self.schema = plan_schema(plugin.key_list(), has_steer=bool(plugin.direction_keys()))
        self.messages = [{"role": "system", "content": self.system}]
        self.max_turns_kept = max_turns_kept
        self.turns: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self.thinking_since: float | None = None

    # ---------------------------------------------------------------- report
    def report(self, k, briefing: bool = False) -> str:
        if briefing:
            return ("The game is about to start (countdown). Nothing is known yet about the screen. "
                    f"Write your first orders.\nYOUR INSTRUCTION: {self.instruction}\n{REPORT_HINT}")
        log = k.new_turn()
        pc = k.pc
        plan = k.ctrl.plan
        L = [f"t={k.now:.0f}s | K0NTR0L {k.hz_actual():.0f} Hz | running: {plan.summary()}"]
        if pc is not None:
            if pc.text:
                L.append(f"SCREEN TEXT: {pc.text}")
            if pc.readouts:
                ro = ", ".join(f"{n}={v:g}" + (f" (of {pc.readouts[n + '_of']:g})" if n + "_of" in pc.readouts else "")
                               for n, v in pc.readouts.items() if not n.endswith("_of"))
                L.append(f"READOUTS: {ro}")
        dt = k.now - log.t0
        ev = [e for _, e in log.events if not e.startswith("new orders")]
        if log.fired:
            ev += [f"rule fired {n}x: if {c}" for c, n in log.fired.items()]
        L.append(f"SINCE LAST TURN ({dt:.1f}s): " + ("; ".join(ev[-12:]) if ev else "nothing notable"))
        if pc is not None and pc.probs:
            L.append("K0NTR0L SEES (rough visual hints; 50% = cannot tell, 60%+ = likely, the order matters more than the numbers):")
            for s, p in sorted(pc.probs.items(), key=lambda x: -x[1])[:10]:
                L.append(f"  {p * 100:3.0f}% {bar(p)} {s}")
        # (No "where is X" lines: on an unknown game the heat map points somewhere even when X is not on screen,
        #  and the LLM believed it - it walked away from the goal in Hopper. Steering still uses it internally.)
        if pc is not None and pc.me is not None:
            L.append(f"ME (found by motion): x={pc.me[0]:.2f}, y={pc.me[1]:.2f}")
        if log.ticks:
            keys = ", ".join(f"{kk} {100 * n / log.ticks:.0f}%" for kk, n in log.key_ticks.most_common())
            L.append(f"KEYS DOWN (share of time): {keys or 'none'}")
            unused = [kk for kk in self.plugin.keys if kk not in log.key_ticks]
            if unused:
                L.append("KEYS YOUR ORDERS NEVER PRESSED: " + "; ".join(f"{kk} ({self.plugin.keys[kk]})" for kk in unused))
        if k.ctrl.goal_state and plan.goal:
            L.append(f"GOAL: {plan.goal['readout']} target {plan.goal['target']:g} -> {k.ctrl.goal_state}")
        notes = list(plan.fixes)
        if log.ticks >= 20:                               # a condition that is (almost) always true is not a reflex
            for c, n in log.active.items():
                if n / log.ticks > 0.9 and not c.startswith(("always", "not ")) and c.startswith("text:"):
                    notes.append(f"'if {c}' was true {100 * n / log.ticks:.0f}% of the time (that text is always on "
                                 f"screen), so it acts like 'always'")
        if k.ctrl.missing_readouts and pc is not None:
            have = ", ".join(n for n in pc.readouts if not n.endswith("_of")) or "none yet"
            notes.append(f"unknown readout(s) {sorted(k.ctrl.missing_readouts)}: K0NTR0L can read {have}, plus me_x, me_y, t (seconds since start)")
        if notes:
            L.append("PROBLEMS WITH YOUR LAST ORDERS: " + "; ".join(notes))
        L.append(f"YOUR INSTRUCTION: {self.instruction}\n{REPORT_HINT}")
        return "\n".join(L)

    # ---------------------------------------------------------------- one turn
    def turn(self, k, briefing: bool = False) -> dict:
        rep = self.report(k, briefing)
        self.messages.append({"role": "user", "content": rep})
        t0 = time.perf_counter()
        self.thinking_since = k.now
        try:
            if briefing and self.think_briefing:
                try:
                    text, stats = self.llm.chat(self.messages, self.schema, think=True)
                except TypeError:                          # backend without a think switch
                    text, stats = self.llm.chat(self.messages, self.schema)
            else:
                text, stats = self.llm.chat(self.messages, self.schema)
        except Exception as e:
            self.messages.pop()
            self.thinking_since = None
            return {"error": f"{type(e).__name__}: {e}"}
        self.thinking_since = None
        lat = time.perf_counter() - t0
        self.messages.append({"role": "assistant", "content": text})
        plan = k.set_orders(text)
        gaps = unused_but_planned(plan, self.plugin.keys)
        if briefing and (gaps or plan.fixes):
            # one quick self-check round before the game starts (free: nothing is running yet)
            note = "Check your orders before the start: " + "; ".join(gaps + plan.fixes) + \
                   ". Reply with the corrected JSON orders."
            self.messages.append({"role": "user", "content": note})
            try:
                text2, stats2 = self.llm.chat(self.messages, self.schema)
                self.messages.append({"role": "assistant", "content": text2})
                plan = k.set_orders(text2)
                text = text2
                stats = {**stats2, "revised": True, "first_gaps": gaps}
            except Exception:
                self.messages.pop()
        elif gaps:
            plan.fixes.extend(gaps)                       # reported back next turn
        rec = {"t": round(k.now, 2), "latency_s": round(lat, 2), "report": rep, "reply": text,
               "plan": plan.summary(), "fixes": plan.fixes, "say": plan.say, **stats}
        self.turns.append(rec)
        # keep the conversation bounded: system + last N exchanges (cache is rebuilt once per trim)
        if len(self.messages) > 1 + 2 * self.max_turns_kept * 2:
            self.messages = [self.messages[0]] + self.messages[-2 * self.max_turns_kept:]
        return rec

    def start(self, k, min_interval: float = 0.5, until=None):
        def loop():
            while not self._stop.is_set() and (until is None or not until()):
                t0 = time.perf_counter()
                self.turn(k)
                self._stop.wait(max(0.0, min_interval - (time.perf_counter() - t0)))
        self._thread = threading.Thread(target=loop, name="strategist", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=60)

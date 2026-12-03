"""System 2: the LLM orchestrator loop. One append-only conversation per game (prompt-cache friendly).

Each turn: K0NTR0L writes a short report of what it saw since the LLM's last turn -> the LLM answers with a
JSON plan (base skills + if-then rules) -> K0NTR0L runs that plan at frame rate until the next answer.
"""
from __future__ import annotations

import json
import threading
import time

from ..orders import MAX_RULES, Plan, parse_plan, plan_schema
from ..system1 import K0NTR0L


def bar(p: float) -> str:
    n = int(round(p * 5))
    return "#" * n + "." * (5 - n)


def system_prompt(m, task: str) -> str:
    """Built only from the manifest, so any game gets a prompt of the same shape."""
    fields = []
    for g in m.regulators:
        fields.append(f'"{g.name}": {"|".join(list(m.readouts[g.readout]) + ["any"])} - {g.doc}')
    for s in m.skills:
        extra = (f" (only used when {m.regulators[0].name} is any)"
                 if any(g.skill == s.name for g in m.regulators) else "")
        fields.append(f'"{s.name}": {"|".join(s.values)} - {s.doc}{extra}')
    fields.append(f'"rules": up to {MAX_RULES} {{"if": sentence about the screen, "do": action}}, checked every frame; '
                  f'one-shot actions ({", ".join(m.one_shots)}) fire once, others apply while "if" is true. '
                  f'Only add rules your instructions need.')
    fields.append('"ask": up to 3 sentences K0NTR0L should rate for you next turn (optional)')
    fields.append('"say": a funny comment, at most 8 words')
    ifs = "; ".join(f'"{m.canonical(f)}"' for f in m.menu[:8])
    ex = "\n".join(f'"{i}" -> {o}' for i, o in m.examples)
    return (
        f"You are the brain of a player in {m.name}. {m.blurb}\n"
        f"K0NTR0L is your autopilot: it plays, watches the screen and follows your orders every frame. You only "
        f"speak every few seconds, so your orders must cover what may happen before your next turn.\n"
        f"YOUR INSTRUCTIONS: {task}\n"
        f"Follow them exactly. Within them, play in a funny or interesting way.\n"
        f"Every turn you get a report. Answer with ONE line of JSON orders, nothing else. Fields:\n" + "\n".join(fields) + "\n"
        f"Actions: {', '.join(m.actions())}.\n"
        f"Example \"if\" sentences: {ifs}.\n"
        f"Example orders for OTHER instructions:\n{ex}"
    )


class Agent:
    def __init__(self, k: K0NTR0L, backend, task: str, log_path: str | None = None):
        self.k, self.backend, self.task = k, backend, task
        self.schema = plan_schema(k.m)
        self.messages = [{"role": "system", "content": system_prompt(k.m, task)}]
        self.turns: list[dict] = []
        self.plan: Plan | None = None
        self.log_path = log_path
        self._stop = False
        self.t0 = time.perf_counter()

    # -------------------------------------------------------------- report
    def report(self) -> str:
        k = self.k
        log = k.new_turn()
        tick = k.ticks[-1] if k.ticks else None
        if tick is None:
            return f"The race is about to start. Make your plan.\nYOUR INSTRUCTIONS: {self.task}"
        ro = tick.readouts
        head = f"t={tick.t:.0f}s | " + " | ".join(f"{n} {v[0]}" for n, v in ro.items())
        lines = [head]
        ev = log.events[-6:]
        lines.append("since last turn: " + ("; ".join(e.split(" ", 1)[1] for e in ev) if ev else "nothing special"))
        if self.plan is not None:
            stm = list(dict.fromkeys([r.cond for r in self.plan.rules] + self.plan.watch))
            if stm:
                ranked = sorted(k.ask(stm), key=lambda x: -x[1])
                lines.append("K0NTR0L ranks now: " + " | ".join(f'"{s}" {bar(p)} {p:.2f}' for s, p in ranked))
            fired = [f'"{r.cond}"->{r.action} x{log.fired[r.cond]}' for r in self.plan.rules if log.fired.get(r.cond)]
            lines.append("rules fired: " + (", ".join(fired) if fired else "none"))
            if self.plan.fixes:
                lines.append("note: " + "; ".join(self.plan.fixes))
            fam = [(r.cond, *k.familiarity(r.cond)) for r in self.plan.rules]
            odd = [(c, near) for c, f, near in fam if f < 0.75]
            if odd:
                lines.append("K0NTR0L is unsure what these mean: " +
                             "; ".join(f'"{c}" (did you mean "{near}"?)' for c, near in odd))
        aims = ", ".join(f"{a}={b}" for a, b in self.plan.aims.items()) + ", " if self.plan else ""
        lines.append(f"driving: {aims}" + ", ".join(f"{a}={b}" for a, b in tick.eff.items()))
        lines.append(f"YOUR INSTRUCTIONS: {self.task}")
        return "\n".join(lines)

    # -------------------------------------------------------------- one LLM turn
    def turn(self) -> dict:
        rep = self.report()
        self.messages.append({"role": "user", "content": rep})
        t0 = time.perf_counter()
        try:
            text, stats = self.backend.chat(self.messages, self.schema)
        except Exception as e:                              # never crash the race because of the LLM
            text, stats = "", {"error": str(e)[:200]}
        plan = parse_plan(text, self.k.m, self.plan)
        self.k.set_plan(plan)
        self.plan = plan
        self.messages.append({"role": "assistant", "content": text})
        rec = {"t": round(time.perf_counter() - self.t0, 2), "report": rep, "reply": text, "latency_s": round(time.perf_counter() - t0, 2),
               "stats": stats, "plan": {"base": plan.base, "rules": [(r.cond, r.action) for r in plan.rules],
                                        "say": plan.say, "fixes": plan.fixes}}
        self.turns.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def run(self, running):
        while not self._stop and running():
            self.turn()

    def start_thread(self, running) -> threading.Thread:
        th = threading.Thread(target=self.run, args=(running,), daemon=True)
        th.start()
        return th

    def stop(self):
        self._stop = True

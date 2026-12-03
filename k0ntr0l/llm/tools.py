"""K0NTR0L as function-calling tools, for LLMs with native tool use (OpenAI / Ollama tool format).

Tiny models do better with the one-JSON-per-turn protocol in agent.py; larger models can call these tools
freely. Both drive the same K0NTR0L instance.
"""
from __future__ import annotations

import json

from ..orders import MAX_RULES, parse_plan
from ..system1 import K0NTR0L


def bar(p: float) -> str:
    n = int(round(p * 10))
    return "#" * n + "." * (10 - n)


def tool_specs(k: K0NTR0L) -> list[dict]:
    m = k.m
    order_props: dict = {}
    for g in m.regulators:
        order_props[g.name] = {"type": "string", "enum": list(m.readouts[g.readout]) + ["any"], "description": g.doc}
    for s in m.skills:
        order_props[s.name] = {"type": "string", "enum": list(s.values), "description": s.doc}
    order_props["rules"] = {"type": "array", "maxItems": MAX_RULES, "description":
                            "if-then reflexes checked every frame by K0NTR0L",
                            "items": {"type": "object", "properties": {
                                "if": {"type": "string", "description": "a short sentence about the screen"},
                                "do": {"type": "string", "enum": m.actions()}}, "required": ["if", "do"]}}
    order_props["say"] = {"type": "string"}
    return [
        {"type": "function", "function": {
            "name": "rank", "description": "Ask K0NTR0L how true each statement is about the current screen. "
            "Returns the statements ranked by a rough probability (0-1, 0.5 = cannot tell) with a bar.",
            "parameters": {"type": "object", "properties": {"statements": {"type": "array", "items": {"type": "string"},
                                                                           "maxItems": 8}},
                           "required": ["statements"]}}},
        {"type": "function", "function": {
            "name": "status", "description": "Current readouts and what K0NTR0L saw since you last asked.",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {
            "name": "set_orders", "description": "Replace K0NTR0L's standing orders (it follows them every frame).",
            "parameters": {"type": "object", "properties": order_props,
                           "required": [g.name for g in m.regulators] + [s.name for s in m.skills]}}},
    ]


def call_tool(k: K0NTR0L, name: str, args: dict) -> str:
    if name == "rank":
        stm = [str(s) for s in (args.get("statements") or [])][:8]
        ranked = sorted(k.ask(stm), key=lambda x: -x[1])
        lines = []
        for s, p in ranked:
            fam, near = k.familiarity(s)
            hint = f'  (unsure of wording; nearest known: "{near}")' if fam < 0.75 else ""
            lines.append(f"{p:.2f} {bar(p)} {s}{hint}")
        return "\n".join(lines) or "no statements"
    if name == "status":
        tick = k.ticks[-1] if k.ticks else None
        log = k.new_turn()
        if tick is None:
            return "no frames yet"
        ro = ", ".join(f"{n}={v[0]} ({v[1]:.0%})" for n, v in tick.readouts.items())
        ev = "; ".join(e.split(" ", 1)[1] for e in log.events[-8:]) or "nothing special"
        return f"t={tick.t:.0f}s {ro}\nsince last status: {ev}\ndriving: {tick.eff}"
    if name == "set_orders":
        plan = parse_plan(json.dumps(args), k.m, k.orders.plan)
        k.set_plan(plan)
        return "ok" + (f" (fixed: {'; '.join(plan.fixes)})" if plan.fixes else "")
    return f"unknown tool {name}"

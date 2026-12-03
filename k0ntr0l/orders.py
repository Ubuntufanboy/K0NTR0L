"""Standing orders: what the slow LLM tells the fast System 1 to do until its next turn.

A plan is: a base setting for every skill (e.g. speed=fast, lane=items) plus up to MAX_RULES if-then reflexes:
    {"if": "<any statement about the screen>", "do": "<action>"}
System 1 scores every rule's statement on every frame. While a statement is true (P >= ON, with hysteresis),
skill actions (e.g. "slow", "left") override the base setting; one-shot actions (e.g. "use_item") fire once on
the rising edge. Earlier rules win when two rules drive the same skill.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field

from .manifest import GameManifest

MAX_RULES = 4
MAX_WATCH = 3
ON, OFF = 0.6, 0.4


@dataclass
class Rule:
    cond: str
    action: str
    active: bool = False
    fired: int = 0          # rising edges since the LLM last looked
    p: float = 0.0


@dataclass
class Plan:
    base: dict[str, str]                 # skill name -> option
    aims: dict[str, str] = field(default_factory=dict)   # regulator name -> target option or "any"
    rules: list[Rule] = field(default_factory=list)
    watch: list[str] = field(default_factory=list)
    say: str = ""
    raw: str = ""
    fixes: list[str] = field(default_factory=list)   # what the validator had to repair (fed back to the LLM)


def plan_schema(m: GameManifest) -> dict:
    """JSON schema for constrained decoding (works with Ollama `format` and OpenAI `response_format`)."""
    props: dict = {}
    for g in m.regulators:
        props[g.name] = {"type": "string", "enum": list(m.readouts[g.readout]) + ["any"]}
    for s in m.skills:
        props[s.name] = {"type": "string", "enum": list(s.values)}
    props["rules"] = {"type": "array", "maxItems": MAX_RULES, "items": {
        "type": "object", "properties": {"if": {"type": "string", "maxLength": 60},
                                         "do": {"type": "string", "enum": m.actions()}},
        "required": ["if", "do"]}}
    props["ask"] = {"type": "array", "maxItems": MAX_WATCH, "items": {"type": "string", "maxLength": 60}}
    props["say"] = {"type": "string", "maxLength": 48}
    req = [g.name for g in m.regulators] + [s.name for s in m.skills] + ["rules", "say"]
    return {"type": "object", "properties": props, "required": req}


def default_plan(m: GameManifest) -> Plan:
    return Plan(base={s.name: s.default for s in m.skills}, aims={g.name: "any" for g in m.regulators})


def _closest(word: str, options: list[str]) -> str | None:
    w = str(word).strip().lower().replace(" ", "_")
    if w in options:
        return w
    hit = difflib.get_close_matches(w, options, n=1, cutoff=0.6)
    return hit[0] if hit else None


def _salvage(text: str) -> dict | None:
    """Recover fields from truncated / malformed JSON (e.g. the model hit the token cap)."""
    d: dict = {}
    for k, v in re.findall(r'"(\w+)"\s*:\s*"([^"]*)"', text):
        if k not in ("if", "do"):
            d.setdefault(k, v)
    rules = [{"if": c, "do": a} for c, a in re.findall(r'"if"\s*:\s*"([^"]+)"\s*,\s*"do"\s*:\s*"([^"]+)"', text)]
    if rules:
        d["rules"] = rules
    return d or None


def parse_plan(text: str, m: GameManifest, prev: Plan | None) -> Plan:
    """Lenient parser: accepts schema JSON, JSON inside prose/code fences, or a broken plan; repairs what it can."""
    prev = prev or default_plan(m)
    fixes: list[str] = []
    d = None
    mt = re.search(r"\{.*\}", text, re.S)
    if mt:
        try:
            d = json.loads(mt.group(0))
        except json.JSONDecodeError:
            try:
                d = json.loads(re.sub(r",\s*([}\]])", r"\1", mt.group(0)))
            except json.JSONDecodeError:
                d = None
    if not isinstance(d, dict):
        d = _salvage(text)
    if not isinstance(d, dict):
        p = Plan(base=dict(prev.base), aims=dict(prev.aims), rules=[Rule(r.cond, r.action) for r in prev.rules],
                 watch=list(prev.watch), raw=text, fixes=["could not read your JSON; kept the previous plan"])
        return p
    aims = {}
    for g in m.regulators:
        opts = list(m.readouts[g.readout]) + ["any"]
        v = d.get(g.name)
        opt = None
        if v is not None:
            vs = str(v).strip().lower()
            opt = vs if vs in opts else next((o for o in opts if o != "any" and re.match(rf"^{o[0]}\b|^{o}\b", vs)), None)
            opt = opt or _closest(v, opts)
        if opt is None:
            opt = prev.aims.get(g.name, "any")
            if v is not None:
                fixes.append(f"{g.name}='{v}' unknown, kept {opt}")
        aims[g.name] = opt
    base = {}
    for s in m.skills:
        v = d.get(s.name)
        opt = _closest(v, list(s.values)) if v is not None else None
        if opt is None:
            opt = prev.base.get(s.name, s.default)
            if v is not None:
                fixes.append(f"{s.name}='{v}' unknown, kept {opt}")
        base[s.name] = opt
    rules = []
    for r in (d.get("rules") or [])[: MAX_RULES + 2]:
        if not isinstance(r, dict):
            continue
        cond = str(r.get("if", "")).strip()
        act = _closest(r.get("do", ""), m.actions())
        if not cond or act is None:
            fixes.append(f"dropped rule {json.dumps(r)[:60]}")
            continue
        if len(rules) < MAX_RULES:
            rules.append(Rule(cond[:80], act))
    asked = d.get("ask") or d.get("watch") or []
    if isinstance(asked, str):
        asked = [asked]
    watch = [str(w)[:80] for w in asked if str(w).strip()][:MAX_WATCH]
    return Plan(base=base, aims=aims, rules=rules, watch=watch, say=str(d.get("say", ""))[:120], raw=text, fixes=fixes)


class OrderEngine:
    """Evaluates rules each tick given statement probabilities -> effective skill settings + one-shot actions."""

    def __init__(self, m: GameManifest):
        self.m = m
        self.plan = default_plan(m)
        self.skill_of = {opt: s.name for s in m.skills for opt in s.values}

    def set_plan(self, plan: Plan):
        # keep activation state for rules that survived unchanged (avoids re-firing one-shots)
        old = {(r.cond, r.action): r for r in self.plan.rules}
        for r in plan.rules:
            o = old.get((r.cond, r.action))
            if o is not None:
                r.active, r.p = o.active, o.p
        self.plan = plan

    def statements(self) -> list[str]:
        return [r.cond for r in self.plan.rules] + list(self.plan.watch)

    def tick(self, probs: dict[str, float], readouts: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
        eff = dict(self.plan.base)
        # a skill driven by an active regulator belongs to the regulator; rules cannot override it
        claimed: set[str] = {g.skill for g in self.m.regulators if self.plan.aims.get(g.name, "any") != "any"}
        shots = []
        for r in self.plan.rules:
            p = probs.get(r.cond, 0.0)
            r.p = p
            was = r.active
            r.active = p >= ON if not was else p > OFF
            if r.active and not was:
                r.fired += 1
                if r.action in self.m.one_shots:
                    shots.append(r.action)
            if r.active and r.action in self.skill_of:
                sk = self.skill_of[r.action]
                if sk not in claimed:
                    eff[sk] = r.action
                    claimed.add(sk)
        # regulators fill skills no active rule claimed
        for g in self.m.regulators:
            target = self.plan.aims.get(g.name, "any")
            cur = (readouts or {}).get(g.readout)
            if target == "any" or cur is None:
                continue
            order = list(self.m.readouts[g.readout])
            diff = order.index(cur) - order.index(target)      # >0: worse than target
            if diff == 0 and target == order[0]:
                eff[g.skill] = g.behind          # holding the best value: nothing ahead to avoid, keep pushing
            elif diff == 0 and target == order[-1]:
                eff[g.skill] = g.ahead           # holding the worst value: stay behind everyone
            else:
                eff[g.skill] = g.behind if diff > 0 else g.at if diff == 0 else g.ahead if diff == -1 else g.far_ahead
        return eff, shots

    def cond_vector(self, eff: dict[str, str]) -> list[float]:
        v: list[float] = []
        for s in self.m.skills:
            v += s.values[eff[s.name]]
        return v

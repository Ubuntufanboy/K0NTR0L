"""Standing orders: what the LLM writes and K0NTR0L executes every tick until new orders arrive.

Orders are one JSON object (all fields optional):

    {"hold":  ["up"],                                   # keys held down all the time
     "pulse": {"z": 0.6},                               # tap a key every N seconds
     "rules": [{"if": "an enemy is right in front of me", "do": "tap z"},
               {"if": "pos > 3", "do": "hold up"},       # numbers read from the screen (OCR)
               {"if": "text: GAME OVER", "do": "tap enter"},
               {"if": "stuck", "do": "hold left for 1s"}],
     "steer": {"toward": "the road"},                   # or {"away": "orange bullets"}; uses the direction keys
     "goal":  {"readout": "pos", "target": 3, "behind": "hold up", "ahead": "release up"},
     "watch": ["a car is right behind me"],             # extra things K0NTR0L should report on
     "say":   "short comment"}

Conditions:  a visual statement (scored by K0NTR0L's eyes) | "text: WORDS" (on-screen text contains) |
             "<readout> <op> <number>" | "stuck" | "every N s" | "always" | "not <condition>"
Actions:     "tap K" | "hold K" | "release K" | "mash K" | "hold K for N s" ; several joined with ","
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field

from .input.keys import canon

ON, OFF = 0.6, 0.4
TAP_S, TAP_GAP_S, MASH_S = 0.07, 0.05, 0.18
PWM_HZ = 15.0
GOAL_TAP_S = 0.5
DEFAULT_ME = (0.5, 0.75)   # where "I" am assumed to be until motion finds me (racers/shooters: bottom-centre)
ME_MIN_CONF = 6.0          # motion self-localisation confidence (peak/mean evidence) needed to trust it
STEER_GAIN = 4.0       # PWM duty per unit of screen-position error
STEER_MIN_CONF = 0.08  # steer only toward/away from things whose heatmap has a clear peak       # a "tap" in a goal action repeats this often while behind/ahead          # duty-cycle steps: each 'on' lasts >= 1/15 s so 30 fps games never miss it
AREAS = {"left": (0.2, None), "right": (0.8, None), "top": (None, 0.2), "bottom": (None, 0.8), "center": (0.5, 0.5),
         "left side": (0.2, None), "right side": (0.8, None), "middle": (0.5, 0.5)}
OPS = {">": lambda a, b: a > b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
       "=": lambda a, b: a == b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
LOWER_IS_BETTER = {"pos", "place", "position", "rank", "ranking", "standing"}
COND_READOUT = re.compile(r"^\s*([a-z_][a-z0-9_ ]*?)\s*(>=|<=|==|!=|>|<|=)\s*(-?\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds|%)?\s*$", re.I)
CLOCK_ALIASES = {"now", "t", "elapsed", "elapsed_time", "seconds", "clock_k0", "race_time_elapsed"}
COND_AFTER = re.compile(r"^\s*(after|before|in the first|during the first|within the first)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?\s*$", re.I)
COND_EVERY = re.compile(r"^\s*every\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?\s*$", re.I)
COND_TEXT = re.compile(r"^\s*(?:text\s*[:=]|text has|screen says|the screen says)\s*[\"']?(.+?)[\"']?\s*$", re.I)
ACT = re.compile(r"^\s*(tap|press|hold|release|let go of|stop|mash|spam)\s+([a-z0-9 _]+?)(?:\s+for\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?))?\s*$", re.I)


@dataclass
class Action:
    verb: str          # tap | hold | release | mash | hold_for
    key: str
    secs: float = 0.0

    def __str__(self):
        return (f"hold {self.key} for {self.secs:g}s" if self.verb == "hold_for" else f"{self.verb} {self.key}")


@dataclass
class Cond:
    kind: str          # visual | text | readout | stuck | every | always
    arg: str = ""
    op: str = ""
    value: float = 0.0
    negate: bool = False

    def __str__(self):
        base = {"visual": self.arg, "text": f"text: {self.arg}", "readout": f"{self.arg} {self.op} {self.value:g}",
                "stuck": "stuck", "every": f"every {self.value:g}s", "always": "always"}[self.kind]
        return ("not " + base) if self.negate else base


@dataclass
class Rule:
    cond: Cond
    actions: list[Action]
    active: bool = False
    fired: int = 0
    last_t: float = -1e9
    p: float = 0.0


@dataclass
class Plan:
    hold: list[str] = field(default_factory=list)
    pulse: dict[str, float] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)
    steer: dict | None = None          # {"toward"|"away": thing}
    goal: dict | None = None           # {"readout", "target", "behind": [Action], "ahead": [Action]}
    watch: list[str] = field(default_factory=list)
    say: str = ""
    why: str = ""
    once: list[str] = field(default_factory=list)   # keys tapped once when these orders arrive
    raw: str = ""
    fixes: list[str] = field(default_factory=list)

    def statements(self) -> list[str]:
        """Visual statements K0NTR0L must score each tick (rule conditions + watch list + steer targets)."""
        out = [r.cond.arg for r in self.rules if r.cond.kind == "visual"] + list(self.watch)
        return list(dict.fromkeys(s for s in out if s))

    def things(self) -> list[str]:
        if not self.steer:
            return []
        th = self.steer.get("toward") or self.steer.get("away")
        return [] if th.lower() in AREAS else [th]

    def summary(self) -> str:
        parts = []
        if self.hold:
            parts.append("hold " + "+".join(self.hold))
        for k, v in self.pulse.items():
            parts.append(f"tap {k} every {v:g}s")
        if self.steer:
            parts.append(("steer toward " if "toward" in self.steer else "steer away from ") +
                         str(self.steer.get("toward") or self.steer.get("away")))
        if self.goal:
            parts.append(f"goal {self.goal['readout']}={self.goal['target']:g}")
        for r in self.rules:
            parts.append(f"if {r.cond} -> {', '.join(map(str, r.actions))}")
        return "; ".join(parts) or "(nothing: all keys released)"


# --------------------------------------------------------------------------- parsing
def declarative(s: str) -> str:
    """LLMs often write watch items as questions ("Am I near a pit?"); image-text models score statements."""
    s = str(s).strip()
    if not s.endswith("?"):
        return s
    s = s.rstrip("?").strip()
    for pat, rep in ((r"^am i\b", "I am"), (r"^is there\b", "there is"), (r"^are there\b", "there are"),
                     (r"^do i have\b", "I have"), (r"^is my\b", "my"), (r"^is the\b", "the"), (r"^is an?\b", "a")):
        if re.match(pat, s, re.I):
            out = re.sub(pat, rep, s, flags=re.I)
            if rep in ("my", "the", "a"):                 # "is the star active" -> "the star is active"
                parts = out.split(" ", 2)
                if len(parts) == 3:
                    out = " ".join([parts[0], parts[1], "is", parts[2]])
            return out
    return s


def parse_cond(s: str) -> Cond:
    s = declarative(str(s).strip().rstrip("."))
    s = re.sub(r"^(readout|visual|statement|condition)\s*:\s*", "", s, flags=re.I)
    neg = False
    m = re.match(r"^(not|no longer)\s+(.+)$", s, re.I)
    if m and not s.lower().startswith("not on") and len(m.group(2)) > 2:
        neg, s = True, m.group(2)
    low = s.lower()
    if low in ("always", "true", "all the time", "constantly"):
        return Cond("always", negate=neg)
    if low in ("stuck", "i am stuck", "i'm stuck", "not moving", "i am not moving"):
        return Cond("stuck", negate=neg)
    m = COND_EVERY.match(s)
    if m:
        return Cond("every", value=float(m.group(1)), negate=neg)
    m = COND_TEXT.match(s)
    if m:
        return Cond("text", arg=m.group(1).strip(), negate=neg)
    m = COND_AFTER.match(s)
    if m:
        op = ">" if m.group(1).lower() == "after" else "<"
        return Cond("readout", arg="t", op=op, value=float(m.group(2)), negate=neg)
    m = COND_READOUT.match(s)
    if m:
        name = m.group(1).strip().lower().replace(" ", "_")
        return Cond("readout", arg="t" if name in CLOCK_ALIASES else name, op=m.group(2), value=float(m.group(3)),
                    negate=neg)
    return Cond("visual", arg=s, negate=neg)


def parse_actions(s: str, keys: list[str]) -> tuple[list[Action], list[str]]:
    acts, bad = [], []
    for part in re.split(r"\s*(?:,|;|\band then\b|\bthen\b|\band\b)\s*", str(s)):
        if not part:
            continue
        m = ACT.match(part)
        if not m:
            # bare key name -> tap it
            try:
                k = canon(part)
                if k in keys:
                    acts.append(Action("tap", k))
                    continue
            except ValueError:
                pass
            bad.append(part)
            continue
        verb = m.group(1).lower()
        try:
            k = canon(m.group(2))
        except ValueError:
            bad.append(part)
            continue
        if k not in keys:
            bad.append(part)
            continue
        verb = {"press": "tap", "let go of": "release", "stop": "release", "spam": "mash"}.get(verb, verb)
        if verb == "hold" and m.group(3):
            acts.append(Action("hold_for", k, float(m.group(3))))
        else:
            acts.append(Action(verb, k))
    return acts, bad


def _keys_list(v, keys, fixes, field_name):
    out = []
    for k in (v if isinstance(v, list) else [v] if v else []):
        try:
            c = canon(k)
        except ValueError:
            fixes.append(f"{field_name}: unknown key {k!r}")
            continue
        if c in keys:
            out.append(c)
        else:
            fixes.append(f"{field_name}: {k!r} is not one of the game's keys")
    return out


def speed_keys(key_desc: dict[str, str]) -> tuple[str | None, str | None]:
    """(accelerate key, brake key) guessed from the plugin's key descriptions."""
    acc = next((k for k, d in key_desc.items() if re.search(r"accelerat|\bgas\b|throttle|speed up|go faster|drive forward", d, re.I)), None)
    brk = next((k for k, d in key_desc.items() if re.search(r"\bbrake|slow down|reverse", d, re.I)), None)
    return acc, brk


ONE_SHOT = re.compile(r"\b(jump|fire|shoot|bomb|throw|attack|drop|use|cast|punch|kick|dash|swing)\b", re.I)
HOLDABLE = re.compile(r"hold (to|it|down)\b(?! longer)|keep (firing|shooting|going)|while held|continuous|accelerat|brake|steer|move|\brun\b|walk", re.I)


def one_shot_keys(key_desc: dict[str, str]) -> set[str]:
    """Keys whose description is a single action (jump, fire, bomb, use item...). Holding such a key does the action
    once in most games, so a held one is tapped repeatedly instead."""
    return {k for k, d in key_desc.items() if ONE_SHOT.search(d) and not HOLDABLE.search(d)}


MENU_KEY = re.compile(r"\b(start|pause|menu|select|quit|exit|escape|options|back|confirm)\b", re.I)
NEVER = re.compile(r"^\s*(never|no|none|not used|unused|don'?t|do not|avoid|skip|-|n/?a)\b", re.I)
EVERY = re.compile(r"(?:every|pulse|each)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?", re.I)
WHEN = re.compile(r"^\s*(?:tap\s+)?(?:when|if|whenever)\s+(.+)$", re.I)


def _used_keys(p: "Plan") -> set[str]:
    used = set(p.hold) | set(p.pulse)
    for r in p.rules:
        used |= {a.key for a in r.actions}
    if p.goal:
        used |= {a.key for a in p.goal["behind"] + p.goal["ahead"]}
    return used


def _apply_key_decisions(p: "Plan", dec, keys: list[str], key_desc: dict[str, str], fixes: list[str]):
    """Execute the per-key decisions ("keys": {"f": "every 0.8s", "d": "never", ...}) for keys the other fields do
    not already use. This makes the LLM's stated intent for every key executable."""
    if not isinstance(dec, dict):
        return
    used = _used_keys(p)
    for k_raw, v in dec.items():
        try:
            k = canon(k_raw)
        except ValueError:
            continue
        v = str(v or "").strip()
        if k not in keys or not v or k in used or NEVER.match(v) or re.search(r"<[^>]*>", v):
            continue
        if p.steer and re.search(r"\b(move|steer|turn|walk|run|fly|go|drive)\b[^.,;]*\b(left|right|up|down)\b",
                                 key_desc.get(k, ""), re.I):
            continue                                  # direction keys are driven by the steering servo
        m = EVERY.search(v)
        if MENU_KEY.search(key_desc.get(k, "")) and not m and not WHEN.match(v):
            p.once.append(k)                          # start/pause/menu keys: "tap" means ONE press, never a pulse
            continue
        if v.lower().startswith("hold"):
            if k in one_shot_keys(key_desc):
                p.pulse[k] = 0.5
            else:
                p.hold.append(k)
        elif m:
            p.pulse[k] = max(0.1, float(m.group(1)))
        elif WHEN.match(v):
            p.rules.append(Rule(parse_cond(WHEN.match(v).group(1)), [Action("tap", k)]))
        elif k in one_shot_keys(key_desc) or re.search(r"\b(tap|press|use|jump|fire|shoot)\b", v, re.I):
            p.pulse[k] = 1.0                        # stated it will be used, said nothing about when: tap every 1 s
            fixes.append(f"keys.{k} = {v!r}: no other order presses {k}, so I tap it every 1 s")


def parse_plan(text: str | dict, keys: list[str], max_rules: int = 8, key_desc: dict[str, str] | None = None) -> Plan:
    """Tolerant parser: accepts the JSON object (or text containing it); every problem becomes a note in .fixes
    that is shown to the LLM next turn."""
    raw = text if isinstance(text, str) else json.dumps(text)
    fixes: list[str] = []
    d = text if isinstance(text, dict) else _loads(raw, fixes)
    p = Plan(raw=raw, fixes=fixes)
    p.hold = _keys_list(d.get("hold"), keys, fixes, "hold")
    if key_desc:
        for k in [k for k in p.hold if k in one_shot_keys(key_desc)]:
            p.hold.remove(k)                          # "hold jump" = one jump; what the LLM wants is jumping
            p.pulse.setdefault(k, 0.5)
            fixes.append(f"holding {k} ({key_desc[k]}) would act only once, so I tap it every 0.5 s instead")
    pulse = d.get("pulse") or {}
    if isinstance(pulse, list):
        pulse = {x.get("key"): x.get("every", 0.5) for x in pulse if isinstance(x, dict)}
    for k, v in (pulse.items() if isinstance(pulse, dict) else []):
        kk = _keys_list([k], keys, fixes, "pulse")
        try:
            if kk:
                p.pulse[kk[0]] = max(0.1, float(v))
        except (TypeError, ValueError):
            fixes.append(f"pulse: bad period {v!r}")
    for r in (d.get("rules") or [])[:max_rules]:
        if not isinstance(r, dict):
            continue
        c = r.get("if") or r.get("when") or r.get("condition")
        a = r.get("do") or r.get("then") or r.get("action")
        if not c or not a:
            fixes.append(f"rule {r} needs 'if' and 'do'")
            continue
        if re.search(r"<[^>]*>", str(c)):            # copied a placeholder such as "<condition>" from the prompt
            fixes.append(f"rule condition {c!r} is a placeholder, not a condition; rule ignored")
            continue
        acts, bad = parse_actions(a, keys)
        if bad:
            fixes.append(f"rule actions not understood: {bad} (use tap/hold/release/mash <key>)")
        if acts:
            p.rules.append(Rule(parse_cond(c), acts))
    st = d.get("steer")
    if isinstance(st, dict) and (st.get("toward") or st.get("away")):
        p.steer = {k: str(v) for k, v in st.items() if k in ("toward", "away") and v}
        try:
            p.steer["offset"] = max(-0.4, min(0.4, float(st.get("offset") or 0.0)))
        except (TypeError, ValueError):
            fixes.append("steer offset must be a number")
    elif isinstance(st, str) and st.strip():
        p.steer = {"toward": st.strip()}
    g = d.get("goal")
    if isinstance(g, dict) and g.get("readout") and g.get("target") is not None:
        try:
            beh, b1 = parse_actions(g.get("behind", ""), keys)
            ahe, b2 = parse_actions(g.get("ahead", ""), keys)
            ro = str(g["readout"]).lower().strip()
            p.goal = {"readout": ro, "target": float(g["target"]), "behind": beh, "ahead": ahe}
            if ro in LOWER_IS_BETTER and key_desc and (not beh or not ahe):
                acc, brk = speed_keys(key_desc)        # e.g. racer: behind -> hold accelerate; ahead -> ease off
                if acc and not beh:
                    p.goal["behind"] = [Action("hold", acc)]
                if acc and not ahe:
                    p.goal["ahead"] = [Action("release", acc)] + ([Action("tap", brk)] if brk else [])
                if acc:
                    fixes.append(f"goal: filled in default actions (behind: hold {acc}; ahead: release {acc}"
                                 + (f", tap {brk})" if brk else ")"))
            if b1 or b2:
                fixes.append(f"goal actions not understood: {b1 + b2}")
        except (TypeError, ValueError):
            fixes.append("goal needs a numeric target")
    _apply_key_decisions(p, d.get("keys"), keys, key_desc or {}, fixes)
    w = d.get("watch") or []
    p.watch = [declarative(str(x))[:80] for x in (w if isinstance(w, list) else [w])][:6]
    p.say = str(d.get("say") or "")[:80]
    p.why = str(d.get("why") or "")[:200]
    return p


def _loads(raw: str, fixes: list[str]) -> dict:
    s = raw.strip()
    if "```" in s:
        s = re.sub(r"```(?:json)?", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0:
        fixes.append("no JSON object found")
        return {}
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        # salvage a truncated object: close brackets until it parses
        frag = s[i:]
        for cut in range(len(frag), max(len(frag) - 400, 1), -1):
            t = frag[:cut]
            opens = t.count("{") - t.count("}")
            arr = t.count("[") - t.count("]")
            cand = t.rstrip(", \n") + ("]" * max(arr, 0)) + ("}" * max(opens, 0))
            try:
                fixes.append("your JSON was cut off; I used the part that parsed")
                return json.loads(cand)
            except json.JSONDecodeError:
                continue
        fixes.append("could not parse your JSON")
        return {}


def plan_schema(keys: list[str], has_steer: bool = True, per_key: bool = True) -> dict:
    """JSON schema for constrained decoding (Ollama `format`, OpenAI `response_format`). Field order = generation
    order: the model first states its plan ("why"), then decides steering, goal, keys, rules. Small models skip
    optional fields under constrained decoding, so the important ones are required (steer may be {})."""
    s = lambda n: {"type": "string", "maxLength": n}
    props = {"why": s(160)}
    if per_key:                                   # one decision per key: small models forget keys otherwise
        props["keys"] = {"type": "object", "properties": {k: s(40) for k in keys}, "required": list(keys)}
    if has_steer:
        props["steer"] = {"type": "object", "properties": {"toward": s(40), "away": s(40), "offset": {"type": "number"}}}
    props.update({
        "goal": {"type": "object", "properties": {"readout": s(16), "target": {"type": "number"},
                                                  "behind": s(40), "ahead": s(40)}},
        "hold": {"type": "array", "items": {"type": "string", "enum": keys}, "maxItems": len(keys)},
        "rules": {"type": "array", "maxItems": 8, "items": {"type": "object", "properties": {
            "if": s(70), "do": s(40)}, "required": ["if", "do"]}},
        "pulse": {"type": "object", "additionalProperties": {"type": "number"}},
        "watch": {"type": "array", "items": s(70), "maxItems": 6},
        "say": s(60),
    })
    req = ["why"] + (["keys"] if per_key else []) + (["steer"] if has_steer else []) + ["goal", "hold", "rules",
                                                                                      "watch", "say"]
    return {"type": "object", "properties": props, "required": req}


# --------------------------------------------------------------------------- execution
@dataclass
class Percept:
    """What K0NTR0L's eyes produced this tick (all optional)."""
    t: float
    probs: dict[str, float] = field(default_factory=dict)          # visual statement -> P(true)
    readouts: dict[str, float] = field(default_factory=dict)       # OCR numbers
    text: str = ""                                                 # OCR joined text
    where: dict[str, tuple[float, float, float]] = field(default_factory=dict)   # thing -> (x, y, conf)
    me: tuple[float, float] | None = None
    me_conf: float = 0.0
    stuck_s: float = 0.0


class Controller:
    """Turns the current Plan + Percept into key presses. tick() at the perception rate; the actuator thread
    runs at ~60 Hz so taps and PWM are timed precisely."""

    def __init__(self, keyboard, keys: list[str], dir_keys: dict[str, str], hz: float = 60.0,
                 lower_is_better: set[str] | None = None, key_desc: dict[str, str] | None = None):
        self.kb, self.keys, self.dir_keys = keyboard, keys, dir_keys
        self.key_desc = key_desc or {}
        self.jump_keys = [k for k, d in self.key_desc.items() if re.search(r"\bjump|climb|hop\b", d, re.I)]
        self.reverse_key = speed_keys(self.key_desc)[1]
        self.last_unstuck, self.unstuck_n = -1e9, 0
        self.lower_is_better = LOWER_IS_BETTER | set(lower_is_better or ())
        self.plan = Plan()
        self.lock = threading.Lock()
        self.holds: set[str] = set()
        self.blocked: set[str] = set()
        self.duty: dict[str, float] = {}
        self.tap_until: dict[str, float] = {}
        self.next_tap_ok: dict[str, float] = {}
        self.hold_until: dict[str, float] = {}
        self.mash: set[str] = set()
        self.last_pulse: dict[str, float] = {}
        self.last_mash: dict[str, float] = {}
        self.last_goal_tap: dict[str, float] = {}
        self.missing_readouts: set[str] = set()
        self.acc: dict[str, float] = {}
        self.pwm_on: set[str] = set()
        self.next_pwm = 0.0
        self.events: list[tuple[float, str]] = []
        self.hz = hz
        self._stop = threading.Event()
        self._thread = None
        self.enabled = True
        self.goal_state = ""

    def set_plan(self, plan: Plan):
        with self.lock:
            self.plan = plan
            self.missing_readouts = set()
            now = time.perf_counter()
            for k in plan.once:
                self._tap(k, now)
            self.mash = set()
            self.hold_until = {}

    def _tap(self, k, now):
        if now >= self.next_tap_ok.get(k, 0.0):
            self.tap_until[k] = now + TAP_S
            self.next_tap_ok[k] = now + TAP_S + TAP_GAP_S

    def _cond(self, c: Cond, r: Rule | None, pc: Percept) -> bool:
        if c.kind == "always":
            v = True
        elif c.kind == "visual":
            p = pc.probs.get(c.arg, 0.0)
            if r is not None:
                r.p = p
                v = p > OFF if r.active else p > ON
            else:
                v = p > ON
        elif c.kind == "text":
            v = c.arg.lower() in pc.text.lower()
        elif c.kind == "readout":
            val = pc.readouts.get(c.arg)
            if val is None and c.arg in ("me_x", "me_y") and pc.me is not None:
                val = pc.me[0] if c.arg == "me_x" else pc.me[1]
            if val is None and c.arg == "t":
                val = pc.t
            if val is None and c.arg not in ("me_x", "me_y"):
                self.missing_readouts.add(c.arg)
            v = val is not None and OPS[c.op](val, c.value)
        elif c.kind == "stuck":
            v = pc.stuck_s > 1.2
        elif c.kind == "every":
            v = r is not None and pc.t - r.last_t >= c.value
        else:
            v = False
        return (not v) if c.negate else v

    def _apply(self, acts: list[Action], rising: bool, now: float, holds: set, blocked: set, repeat: float = 0.0):
        for a in acts:
            if repeat and a.verb == "tap" and now - self.last_goal_tap.get(a.key, 0.0) >= repeat:
                self.last_goal_tap[a.key] = now          # goal taps repeat while the goal state lasts
                self._tap(a.key, now)
                continue
            if a.verb == "hold":
                holds.add(a.key)
            elif a.verb == "release":
                blocked.add(a.key)
            elif a.verb == "mash":
                self.mash.add(a.key)
            elif a.verb == "tap" and rising:
                self._tap(a.key, now)
            elif a.verb == "hold_for" and rising:
                self.hold_until[a.key] = now + a.secs

    def tick(self, pc: Percept) -> list[str]:
        """Evaluate the plan; returns names of rules that fired (rising edges) this tick."""
        now = time.perf_counter()
        fired = []
        with self.lock:
            p = self.plan
            holds, blocked = set(p.hold), set()
            self.mash = set()
            for r in p.rules:
                v = self._cond(r.cond, r, pc)
                rising = v and not r.active
                if r.cond.kind == "every":
                    rising = v
                    if v:
                        r.last_t = pc.t
                r.active = v and r.cond.kind != "every"
                if rising:
                    r.fired += 1
                    fired.append(str(r.cond))
                if v:
                    self._apply(r.actions, rising, now, holds, blocked)
            # goal regulator
            self.goal_state = ""
            if p.goal:
                val = pc.readouts.get(p.goal["readout"])
                if val is None and p.goal["readout"] in ("me_x", "me_y") and pc.me is not None:
                    val = pc.me[0] if p.goal["readout"] == "me_x" else pc.me[1]
                if val is None:
                    self.missing_readouts.add(p.goal["readout"])
                else:
                    lower = p.goal["readout"] in self.lower_is_better
                    diff = (val - p.goal["target"]) if lower else (p.goal["target"] - val)
                    if diff > 0:
                        self.goal_state = "behind"
                        self._apply(p.goal["behind"], False, now, holds, blocked, repeat=GOAL_TAP_S)
                    elif diff < 0:
                        self.goal_state = "ahead"
                        self._apply(p.goal["ahead"], False, now, holds, blocked, repeat=GOAL_TAP_S)
                    else:
                        self.goal_state = "on target"
            # built-in unstuck reflex (System 1's own, when the LLM's orders do not handle "stuck"):
            # stuck against something -> jump if the game has a jump key, else back off with the reverse key
            if pc.stuck_s > 1.5 and not any(r.cond.kind == "stuck" for r in p.rules) and now - self.last_unstuck > 1.0:
                self.last_unstuck = now
                self.unstuck_n += 1
                if self.jump_keys:
                    k = self.jump_keys[self.unstuck_n % len(self.jump_keys)]
                    self.hold_until[k] = now + 0.35
                    self.events.append((pc.t, f"K0NTR0L unstuck reflex: jumped ({k})"))
                elif self.reverse_key:
                    self.hold_until[self.reverse_key] = now + 0.6
                    blocked |= {k for k in holds if k != self.reverse_key and k not in self.dir_keys.values()}
                    self.events.append((pc.t, f"K0NTR0L unstuck reflex: backed off ({self.reverse_key})"))
            # periodic taps
            for k, period in p.pulse.items():
                if now - self.last_pulse.get(k, 0.0) >= period:
                    self.last_pulse[k] = now
                    self._tap(k, now)
            # steering servo -> PWM duty on the direction keys
            self.duty = {}
            if p.steer:
                thing = p.steer.get("toward") or p.steer.get("away")
                me = pc.me if (pc.me is not None and pc.me_conf >= ME_MIN_CONF) else DEFAULT_ME
                area = AREAS.get(thing.lower())
                if area is not None:                       # screen area: move ME there
                    w = (area[0] if area[0] is not None else me[0], area[1] if area[1] is not None else me[1], 1.0)
                else:
                    w = pc.where.get(thing)
                if w is not None and w[2] > STEER_MIN_CONF:
                    sgn = 1.0 if "toward" in p.steer else -1.0
                    # offset always shifts the aim in screen terms (negative = further left), for toward and away
                    ex = sgn * (w[0] - me[0]) + p.steer.get("offset", 0.0)
                    ey = sgn * (w[1] - me[1]) if area is None or area[1] is not None else 0.0
                    for axis, e, neg, pos in ((0, ex, "left", "right"), (1, ey, "up", "down")):
                        kn, kp = self.dir_keys.get(neg), self.dir_keys.get(pos)
                        if not kn or not kp:
                            continue
                        if abs(e) > 0.04:
                            self.duty[kp if e > 0 else kn] = min(1.0, abs(e) * STEER_GAIN)
            self.holds, self.blocked = holds, blocked
        for f in fired:
            self.events.append((pc.t, f))
        return fired

    # ---------------------------------------------------------------- actuator thread
    def actuate(self, now: float | None = None) -> set[str]:
        now = time.perf_counter() if now is None else now
        with self.lock:
            down = set(self.holds)
            for k, until in list(self.hold_until.items()):
                if now < until:
                    down.add(k)
                else:
                    del self.hold_until[k]
            for k in self.mash:
                if now - self.last_mash.get(k, 0.0) >= MASH_S:
                    self.last_mash[k] = now
                    self._tap(k, now)
            if now >= self.next_pwm:                       # sigma-delta PWM on a 15 Hz clock
                self.next_pwm = now + 1.0 / PWM_HZ
                self.pwm_on = set()
                for k, d in self.duty.items():
                    self.acc[k] = self.acc.get(k, 0.0) + d
                    if self.acc[k] >= 1.0:
                        self.acc[k] -= 1.0
                        self.pwm_on.add(k)
                for k in list(self.acc):
                    if k not in self.duty:
                        self.acc[k] = 0.0
            down |= self.pwm_on
            down -= self.blocked
            for k, until in self.tap_until.items():
                if now < until:
                    down.add(k)
                elif k in down and now < until + TAP_GAP_S and k not in self.holds:
                    down.discard(k)
        if not self.enabled:
            down = set()
        self.kb.set(down)
        return down

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="actuator", daemon=True)
            self._thread.start()

    def _loop(self):
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.actuate(t0)
            except Exception:
                pass
            self._stop.wait(max(0.0, period - (time.perf_counter() - t0)))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        self.kb.release_all()

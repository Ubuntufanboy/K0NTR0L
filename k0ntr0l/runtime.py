"""K0NTR0L runtime: the fast loop (System 1). Grabs the newest frame, perceives, runs the LLM's standing orders, presses
keys - ~20 times a second - and keeps the event log the slow LLM (System 2) reads every few seconds.

    k = K0NTR0L(plugin, capture, keyboard, eyes)
    k.start()                       # background threads: capture, perception/control loop, key actuator, OCR
    k.set_orders({"hold": ["up"], "steer": {"toward": "the road"}, "rules": [...]})
    rep = k.report()                # text for the LLM: readouts, what K0NTR0L sees, events since the last report
    k.stop()                        # releases every key
"""
from __future__ import annotations

import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

from .control import ON, Controller, Percept, Plan, parse_plan

DIGITS = re.compile(r"[\d:./]+")
LETTERS = re.compile(r"[^A-Z]+")


@dataclass
class TurnLog:
    t0: float
    events: list[tuple[float, str]] = field(default_factory=list)
    key_ticks: Counter = field(default_factory=Counter)
    ticks: int = 0
    fired: Counter = field(default_factory=Counter)
    active: Counter = field(default_factory=Counter)      # ticks each rule condition was true


class K0NTR0L:
    def __init__(self, plugin, capture, keyboard, eyes, hz: float | None = None, recorder=None):
        self.plugin, self.cap, self.kb, self.eyes = plugin, capture, keyboard, eyes
        self.hz = hz or plugin.tick_hz
        self.ctrl = Controller(keyboard, plugin.key_list(), plugin.direction_keys(),
                               lower_is_better={n for n, r in plugin.readouts.items() if r.lower_is_better},
                               key_desc=plugin.keys)
        self.t0 = time.perf_counter()
        self.pc: Percept | None = None
        self.frame = None
        self.fid = -1
        self.turn = TurnLog(0.0)
        self.history: deque = deque(maxlen=600)
        self._prev_readouts: dict[str, float] = {}
        self._seen_text: set[str] = set()
        self._stmt_on: dict[str, bool] = {}
        self._stop = threading.Event()
        self._thread = None
        self.n_ticks = 0
        self.tick_ms: deque = deque(maxlen=2000)
        self.recorder = recorder
        self.lock = threading.Lock()
        self.paused = False

    @property
    def now(self) -> float:
        return time.perf_counter() - self.t0

    # ---------------------------------------------------------------- orders
    def set_orders(self, orders) -> Plan:
        plan = orders if isinstance(orders, Plan) else parse_plan(orders, self.plugin.key_list(),
                                                                   key_desc=self.plugin.keys)
        # embed new statements here (caller's thread) so the fast loop never stalls on the text tower
        self.eyes.enc.text(plan.statements() + plan.things() + list(self.plugin.watch))
        self.ctrl.set_plan(plan)
        self._event(f"new orders: {plan.summary()}")
        return plan

    # ---------------------------------------------------------------- the fast loop
    def tick(self) -> Percept | None:
        t_start = time.perf_counter()
        fid, frame, tcap = self.cap.grab(newer_than=self.fid, timeout=0.5)
        if frame is None or fid == self.fid:
            return None
        self.fid, self.frame = fid, frame
        plan = self.ctrl.plan
        stmts = list(dict.fromkeys(plan.statements() + list(self.plugin.watch)))     # plugin watch list: always scored
        pc = self.eyes.step(frame, tcap - self.t0, set(self.kb.down), stmts, plan.things())
        fired = self.ctrl.tick(pc) if not self.paused else []
        self.pc = pc
        self._detect_events(pc, fired)
        with self.lock:
            self.turn.ticks += 1
            for k in self.kb.down:
                self.turn.key_ticks[k] += 1
            for r in plan.rules:
                if r.active:
                    self.turn.active[str(r.cond)] += 1
        self.n_ticks += 1
        self.tick_ms.append((time.perf_counter() - t_start) * 1000)
        if self.recorder is not None:
            self.recorder(self, frame, pc)
        return pc

    def _event(self, text: str):
        with self.lock:
            self.turn.events.append((self.now, text))

    def _detect_events(self, pc: Percept, fired: list[str]):
        for f in fired:
            with self.lock:
                self.turn.fired[f] += 1
        while self.ctrl.events:                          # controller notes (e.g. the unstuck reflex)
            t_ev, txt = self.ctrl.events.pop(0)
            if txt.startswith("K0NTR0L"):
                self._event(txt)
        for k, v in pc.readouts.items():
            old = self._prev_readouts.get(k)
            if old is not None and v != old and not k.endswith("_of") and k != "clock" and k != "time":
                if k == "score":
                    if abs(v - old) >= 1:
                        self._event(f"score {old:g} -> {v:g}")
                else:
                    self._event(f"{k} {old:g} -> {v:g}")
            self._prev_readouts[k] = v
        if pc.text:
            for line in pc.text.split(" | "):
                key = LETTERS.sub(" ", line.strip().upper()).strip()
                words = [w for w in key.split() if len(w) >= 3]
                if not words:
                    continue                                     # numbers / unit noise: not news
                key = " ".join(words)
                if key not in self._seen_text:
                    self._seen_text.add(key)
                    if self.n_ticks > 5 and len(self._seen_text) < 400:
                        self._event(f'text appeared: "{line.strip()}"')
        for s, p in pc.probs.items():
            on = self._stmt_on.get(s, False)
            if not on and p > ON:
                self._stmt_on[s] = True
                if s in self.ctrl.plan.watch or s in self.plugin.watch:
                    self._event(f"now true: {s}")
            elif on and p < 1 - ON:
                self._stmt_on[s] = False
        if pc.stuck_s > 1.2 and (not self.history or self.history[-1].stuck_s <= 1.2):
            self._event("stuck: keys held but the screen is not changing")
        self.history.append(pc)

    def _loop(self):
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.tick()
            except Exception as e:                       # perception errors must not leave keys stuck
                self._event(f"K0NTR0L error: {type(e).__name__}: {e}")
                time.sleep(0.2)
            self._stop.wait(max(0.0, period - (time.perf_counter() - t0)))

    def start(self):
        self.cap.start()
        self.ctrl.start()
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="k0ntr0l", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.ctrl.stop()
        self.kb.release_all()

    # ---------------------------------------------------------------- reporting to System 2
    def new_turn(self) -> TurnLog:
        with self.lock:
            done, self.turn = self.turn, TurnLog(self.now)
        return done

    def rank(self, statements: list[str]) -> list[tuple[str, float]]:
        if self.frame is None:
            return [(s, 0.0) for s in statements]
        return self.eyes.rank(self.frame, statements)

    def hz_actual(self, window_s: float = 5.0) -> float:
        hist = [p.t for p in self.history]
        if len(hist) < 2:
            return 0.0
        recent = [t for t in hist if t > hist[-1] - window_s]
        return (len(recent) - 1) / max(1e-6, recent[-1] - recent[0]) if len(recent) > 1 else 0.0

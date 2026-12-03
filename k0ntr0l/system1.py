"""K0NTR0L System 1: the fast loop. Pixels in, buttons out, plus text answers for the LLM.

Every tick (~15 Hz):  grab frame -> frozen encoder -> token memory (now + previous frame)
  -> score readouts, rule conditions, watched statements, event detectors
  -> order engine (rules override base skills, one-shot actions) -> learned skill policy -> controller buttons.
The loop also keeps a short history so System 2 (the LLM) can be told what happened since its last turn.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from .io import GameIO
from .manifest import GameManifest
from .orders import OrderEngine, Plan
from .perception.encoder import FrozenEncoder
from .perception.heads import K0NTR0LHead
from .perception.text import TextEncoder

PREV_DT = 0.133



@dataclass
class Tick:
    t: float
    readouts: dict[str, tuple[str, float]]
    probs: dict[str, float]
    eff: dict[str, str]
    shots: list[str]
    ms: float


@dataclass
class TurnLog:
    events: list[str] = field(default_factory=list)
    seen: dict[str, list[float]] = field(default_factory=dict)
    fired: dict[str, int] = field(default_factory=dict)


class K0NTR0L:
    def __init__(self, manifest: GameManifest, head_path: str, io: GameIO | None = None, threads: int = 1,
                 cpus: list[int] | None = None):
        if cpus:                      # keep System 1 off the cores the LLM runs on
            os.sched_setaffinity(0, set(cpus))
        torch.set_num_threads(threads)
        self.m = manifest
        self.head, ck = K0NTR0LHead.load(head_path)
        self.encoder = FrozenEncoder(ck["encoder"], ck["res"])
        self.text = TextEncoder(ck["text_model"])
        self.known = ck.get("known_phrasings", [])          # phrasings seen in training (for "did you mean")
        self.known_emb = self.text.encode(self.known) if self.known else None
        self.io = io
        self.orders = OrderEngine(manifest)
        self.lock = threading.Lock()
        self._mem = None
        self._hist: deque = deque(maxlen=6)
        self._qcache: dict[str, torch.Tensor] = {}
        self.ro_statements = {name: [(opt, manifest.canonical(fid)) for opt, fid in opts.items()]
                              for name, opts in manifest.readouts.items()}
        # event detectors (manifest.events) K0NTR0L watches on its own to build the "since last turn" report
        self.event_statements = {fid: manifest.canonical(fid) for fid in manifest.events if fid in manifest.facts}
        self.ticks: deque[Tick] = deque(maxlen=600)
        self.turn = TurnLog()
        self._last_ro: dict[str, str] = {}
        self._ro_streak: dict[str, tuple[str, int]] = {}
        self._ev_state: dict[str, bool] = {}
        self._stop = False
        self.t0 = time.perf_counter()
        self.duty = (0.0, 0.0)
        self.hold_until: dict[str, float] = {}
        self._acc_s = 0.0
        self._acc_t = 0.0
        self.actuation = "pwm"            # "pwm" (30 Hz actuator thread) or "hold" (buttons held between ticks)
        self.tick_ms = deque(maxlen=5000)
        self.n_ticks = 0
        self.on_tick = None

    # ------------------------------------------------------------------ perception
    @torch.inference_mode()
    def _queries(self, statements: list[str]) -> torch.Tensor:
        miss = [s for s in dict.fromkeys(statements) if s not in self._qcache]
        if miss:
            emb = torch.from_numpy(self.text.encode(miss))
            q = self.head.q_txt(emb)
            for s, v in zip(miss, q):
                self._qcache[s] = v
        if not statements:
            return torch.zeros(0)
        return torch.stack([self._qcache[s] for s in statements])

    @torch.inference_mode()
    def _score_mem(self, mem, statements: list[str]) -> np.ndarray:
        if not statements:
            return np.zeros(0)
        q = self._queries(statements).unsqueeze(0)
        h = self.head
        k, v = h.read_s.k(mem), h.read_s.v(mem)
        z = q + h.read_s(q, mem, k, v)
        z = z + h.read_s2(z, mem)
        logit = h.out_s(torch.cat([z, q], -1)).squeeze(-1)[0] / h.temperature
        return torch.sigmoid(logit).numpy()

    @torch.inference_mode()
    def observe(self, frame: np.ndarray, now: float | None = None):
        tok = self.encoder(frame)                         # (1,N,C)
        now = time.perf_counter() if now is None else now
        # previous-frame tokens from ~PREV_DT ago (matches the training pairing of frames 133 ms apart)
        prev = tok
        if self._hist:
            prev = min(self._hist, key=lambda x: abs((now - x[0]) - PREV_DT))[1]
        self._hist.append((now, tok))
        mem = self.head.memory(torch.stack([tok, prev], 1))
        with self.lock:
            self._mem = mem
        return mem

    def ask(self, statements: list[str]) -> list[tuple[str, float]]:
        """Score arbitrary statements against the latest frame. Thread-safe; for the LLM / tools."""
        with self.lock:
            mem = self._mem
        if mem is None:
            return [(s, 0.0) for s in statements]
        p = self._score_mem(mem, statements)
        return list(zip(statements, [float(x) for x in p]))

    def familiarity(self, statement: str) -> tuple[float, str]:
        """How close a statement is to K0NTR0L's training vocabulary (cosine) + the nearest known phrasing."""
        if self.known_emb is None:
            return 1.0, statement
        e = self.text.encode([statement])[0]
        s = self.known_emb @ e
        i = int(s.argmax())
        return float(s[i]), self.known[i]

    # ------------------------------------------------------------------ control loop
    def step(self, frame: np.ndarray, now: float | None = None) -> dict[str, bool]:
        """One System-1 tick. `now` = frame timestamp (defaults to wall clock; pass game time when simulating)."""
        t_start = time.perf_counter()
        mem = self.observe(frame, now)
        ro_list = [(name, opt, st) for name, opts in self.ro_statements.items() for opt, st in opts]
        stmts = [st for _, _, st in ro_list] + list(self.event_statements.values()) + self.orders.statements()
        uniq = list(dict.fromkeys(stmts))
        p = dict(zip(uniq, self._score_mem(mem, uniq)))
        # readouts: argmax per group, debounced (3 consecutive ticks) for event reporting
        readouts: dict[str, tuple[str, float]] = {}
        for name, opts in self.ro_statements.items():
            ps = np.array([p[st] for _, st in opts])
            dist = ps / max(ps.sum(), 1e-6)
            j = int(ps.argmax())
            readouts[name] = (opts[j][0], float(dist[j]))
            cur, n = self._ro_streak.get(name, (None, 0))
            n = n + 1 if cur == opts[j][0] else 1
            self._ro_streak[name] = (opts[j][0], n)
            if n == 3 and self._last_ro.get(name) != opts[j][0]:
                if name in self._last_ro:
                    self._event(f"{name} {self._last_ro[name]} -> {opts[j][0]}")
                self._last_ro[name] = opts[j][0]
        for fid, st in self.event_statements.items():
            on = p[st] > (0.4 if self._ev_state.get(fid) else 0.6)
            if on and not self._ev_state.get(fid):
                self._event(self.m.events[fid])
            self._ev_state[fid] = on
        eff, shots = self.orders.tick(p, {n: self._last_ro.get(n, readouts[n][0]) for n in readouts})
        cond = torch.tensor([self.orders.cond_vector(eff)], dtype=torch.float32)
        with torch.inference_mode():
            sl, tl = self.head.policy(mem, cond)
        ps = torch.softmax(sl[0], -1).numpy()
        pt = torch.softmax(tl[0], -1).numpy()
        t_now = now if now is not None else time.perf_counter()
        with self.lock:
            self.duty = (float(ps[2] - ps[0]), float(pt[2] - pt[0]))     # (+positive/-negative side per axis)
            for act in shots:                                           # one-shot actions = short button taps
                self.hold_until[self.m.one_shots[act]] = t_now + 0.12
        for act in shots:
            self._event(f"{act.replace('_', ' ')} (rule)")
        (sn, _, sp), (tn, _, tp) = self.m.axes["steer"], self.m.axes["throttle"]
        steer = int(sl.argmax(-1)) - 1
        thr = int(tl.argmax(-1)) - 1
        buttons = {sn: steer < 0, sp: steer > 0, tn: thr < 0, tp: thr > 0}
        for btn in self.m.one_shots.values():
            buttons[btn] = self.hold_until.get(btn, -1.0) > t_now
        for st in self.orders.statements():
            self.turn.seen.setdefault(st, []).append(p.get(st, 0.0))
        ms = 1000 * (time.perf_counter() - t_start)
        self.tick_ms.append(ms)
        self.n_ticks += 1
        self.ticks.append(Tick(time.perf_counter() - self.t0, readouts, {k: float(v) for k, v in p.items()}, eff, shots, ms))
        if self.on_tick is not None:          # optional observer (e.g. a recorder); must be cheap
            self.on_tick(frame, self.ticks[-1])
        return buttons

    def actuate(self, now: float | None = None) -> dict[str, bool]:
        """Game-rate actuator (call at ~30 Hz). Sigma-delta modulates the policy's latest steering / throttle
        probabilities into button pulses, so a slow System-1 tick never means holding a stale button."""
        now = time.perf_counter() if now is None else now
        with self.lock:
            ds, dt = self.duty
            taps = {btn: now < until for btn, until in self.hold_until.items()}
        self._acc_s += ds
        self._acc_t += dt
        right = self._acc_s > 0.5
        left = self._acc_s < -0.5
        self._acc_s -= 1.0 if right else (-1.0 if left else 0.0)
        accel = self._acc_t > 0.5
        brake = self._acc_t < -0.5
        self._acc_t -= 1.0 if accel else (-1.0 if brake else 0.0)
        self._acc_s = max(-1.0, min(1.0, self._acc_s))
        self._acc_t = max(-1.0, min(1.0, self._acc_t))
        (sn, _, sp), (tn, _, tp) = self.m.axes["steer"], self.m.axes["throttle"]
        return {sn: left, sp: right, tn: brake, tp: accel, **taps}

    def _event(self, text: str):
        t = time.perf_counter() - self.t0
        self.turn.events.append(f"{t:.0f}s {text}")

    def tap(self, action: str):
        """Fire a one-shot action now (e.g. from a tool call)."""
        with self.lock:
            self.hold_until[self.m.one_shots[action]] = time.perf_counter() + 0.12

    def set_plan(self, plan: Plan):
        # embed new statements here (caller's thread) so the System-1 loop never stalls on the text encoder
        self._queries([r.cond for r in plan.rules] + list(plan.watch))
        self.orders.set_plan(plan)
        for r in plan.rules:
            r.fired = 0

    def new_turn(self) -> TurnLog:
        """Hand the accumulated turn log to System 2 and start a fresh one."""
        log, self.turn = self.turn, TurnLog()
        for r in self.orders.plan.rules:
            log.fired[r.cond] = r.fired
            r.fired = 0
        return log

    def run(self, hz: float | None = None, actuator_hz: float = 30.0):
        """Blocking System-1 loop until the game stops (+ a game-rate actuator thread in pwm mode)."""
        assert self.io is not None
        period = 1.0 / (hz or self.m.tick_hz)
        if self.actuation == "pwm":
            def actuator():
                ap = 1.0 / actuator_hz
                nxt = time.perf_counter()
                while not self._stop and self.io.running():
                    self.io.press(self.actuate())
                    nxt += ap
                    time.sleep(max(0.0, nxt - time.perf_counter()))
            threading.Thread(target=actuator, daemon=True).start()
        last = -1
        while not self._stop and self.io.running():
            t = time.perf_counter()
            n, frame = self.io.grab()
            if n != last:
                last = n
                b = self.step(frame)
                if self.actuation != "pwm":
                    self.io.press(b)
            dt = period - (time.perf_counter() - t)
            if dt > 0:
                time.sleep(dt)
        self._stop = True
        self.io.press({})

    def stop(self):
        self._stop = True

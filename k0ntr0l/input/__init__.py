"""Keyboard output backends. K0NTR0L's only way to act is pressing and releasing keys.

    kb = make_keyboard("xtest:window=SuperTuxKart")   # X11 (incl. Xvfb): XTest fake input, focuses the window
    kb = make_keyboard("uinput")                        # kernel virtual keyboard (X11 + Wayland, needs /dev/uinput)
    kb = make_keyboard("log")                           # dry run
    kb.set({"up", "left"})                              # hold exactly these keys (diffs vs. what is held)
    kb.release_all()

Every backend releases all keys on close, on interpreter exit and on SIGINT/SIGTERM, so a crash never leaves a key
stuck down on someone's desktop.
"""
from __future__ import annotations

import atexit
import os
import signal
import threading
import time
import weakref

from .keys import canon

_LIVE: "weakref.WeakSet[Keyboard]" = weakref.WeakSet()


def _release_everything(*_):
    for kb in list(_LIVE):
        try:
            kb.release_all()
        except Exception:
            pass


atexit.register(_release_everything)


def _install_signal_handlers():
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev = signal.getsignal(sig)

        def handler(signum, frame, prev=prev):
            _release_everything()
            if callable(prev):
                prev(signum, frame)
            else:
                raise SystemExit(128 + signum)
        try:
            signal.signal(sig, handler)
        except ValueError:
            pass


class Keyboard:
    """Base: tracks which keys are down and only sends changes."""
    name = "base"

    def __init__(self, keys: list[str] | None = None):
        self.allowed = {canon(k) for k in keys} if keys else None
        self.down: set[str] = set()
        self.n_events = 0
        self.lock = threading.Lock()
        _LIVE.add(self)
        _install_signal_handlers()

    # backend hooks
    def _press(self, key: str): raise NotImplementedError
    def _release(self, key: str): raise NotImplementedError
    def _flush(self): pass

    def set(self, keys) -> None:
        want = {canon(k) for k in keys}
        if self.allowed is not None:
            want &= self.allowed
        with self.lock:
            for k in sorted(self.down - want):
                self._release(k)
                self.n_events += 1
            for k in sorted(want - self.down):
                self._press(k)
                self.n_events += 1
            if want != self.down:
                self._flush()
            self.down = want

    def tap(self, key: str, hold_s: float = 0.05):
        k = canon(key)
        self.set(self.down | {k})
        time.sleep(hold_s)
        self.set(self.down - {k})

    def release_all(self):
        with self.lock:
            for k in sorted(self.down):
                try:
                    self._release(k)
                except Exception:
                    pass
            self.down = set()
            try:
                self._flush()
            except Exception:
                pass

    def close(self):
        self.release_all()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class LogKeyboard(Keyboard):
    name = "log"

    def __init__(self, keys=None, verbose=False):
        super().__init__(keys)
        self.verbose, self.log = verbose, []

    def _press(self, key):
        self.log.append((time.perf_counter(), key, 1))
        if self.verbose:
            print("press", key)

    def _release(self, key):
        self.log.append((time.perf_counter(), key, 0))
        if self.verbose:
            print("release", key)


def make_keyboard(spec: str = "auto", keys: list[str] | None = None) -> Keyboard:
    """'xtest[:display=:99][,window=<title substring>]', 'uinput', 'log', or 'auto' (XTest if $DISPLAY, else uinput)."""
    kind, _, rest = spec.partition(":")
    opts = dict(p.split("=", 1) for p in rest.split(",") if "=" in p)
    if kind == "auto":
        kind = "xtest" if (opts.get("display") or os.environ.get("DISPLAY")) else "uinput"
    if kind == "xtest":
        from .xtest import XTestKeyboard
        return XTestKeyboard(keys, display=opts.get("display"), window=opts.get("window"))
    if kind == "uinput":
        from .uinput import UInputKeyboard
        return UInputKeyboard(keys)
    if kind == "log":
        return LogKeyboard(keys, verbose=opts.get("verbose") == "1")
    raise ValueError(f"unknown keyboard backend {spec!r}")

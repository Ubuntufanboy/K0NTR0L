"""Frame sources. K0NTR0L's only way to perceive is pixels.

    cap = make_capture("obs:source=Game")                  # OBS via obs-websocket (the default for real games)
    cap = make_capture("obs:source=Game,width=640")        # ask OBS to scale before encoding (faster)
    cap = make_capture("x11:window=SuperTuxKart")          # direct X11 grab (no OBS)
    fid, rgb, t = cap.grab()                                # newest frame (H, W, 3 uint8), its id and capture time

All captures run a background thread that keeps only the newest frame, so a slow consumer never sees stale frames
and never blocks the capture.
"""
from __future__ import annotations

import threading
import time

import numpy as np


class Capture:
    """Base class: subclasses implement _read() -> RGB uint8 array; the thread keeps the newest one."""
    name = "base"

    def __init__(self, max_fps: float = 60.0):
        self.max_fps = max_fps
        self._frame, self._fid, self._t = None, 0, 0.0
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self.n_read, self.read_ms, self.errors = 0, [], 0
        self.last_error = ""

    def _read(self) -> np.ndarray:
        raise NotImplementedError

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name=f"capture-{self.name}", daemon=True)
            self._thread.start()
        return self

    def _loop(self):
        period = 1.0 / self.max_fps if self.max_fps else 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                img = self._read()
            except Exception as e:                     # keep going; report through .errors / .last_error
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"
                time.sleep(0.2)
                continue
            t1 = time.perf_counter()
            with self._cv:
                self._frame, self._fid, self._t = img, self._fid + 1, (t0 + t1) / 2
                self._cv.notify_all()
            self.n_read += 1
            self.read_ms.append((t1 - t0) * 1000)
            if len(self.read_ms) > 2000:
                del self.read_ms[:1000]
            dt = time.perf_counter() - t0
            if period > dt:
                time.sleep(period - dt)

    def grab(self, newer_than: int = -1, timeout: float = 1.0):
        """Newest frame as (frame_id, rgb, capture_time). If newer_than is given, wait (up to timeout) for a newer one."""
        if self._thread is None:
            self.start()
        with self._cv:
            end = time.perf_counter() + timeout
            while self._frame is None or self._fid <= newer_than:
                left = end - time.perf_counter()
                if left <= 0:
                    break
                self._cv.wait(left)
            return self._fid, self._frame, self._t

    def stats(self) -> dict:
        ms = sorted(self.read_ms[-300:]) or [0.0]
        return {"frames": self.n_read, "read_ms_p50": round(ms[len(ms) // 2], 1),
                "read_ms_p90": round(ms[int(len(ms) * 0.9)], 1), "errors": self.errors, "last_error": self.last_error}

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


class ArrayCapture(Capture):
    """Frames from a callable (tests, in-process games)."""
    name = "array"

    def __init__(self, fn, max_fps=60.0):
        super().__init__(max_fps)
        self.fn = fn

    def _read(self):
        return self.fn()


def make_capture(spec: str, **kw) -> Capture:
    kind, _, rest = spec.partition(":")
    opts = dict(p.split("=", 1) for p in rest.split(",") if "=" in p)
    opts.update(kw)
    if kind == "obs":
        from .obs import OBSCapture
        return OBSCapture(**opts)
    if kind == "x11":
        from .x11 import X11Capture
        return X11Capture(**opts)
    raise ValueError(f"unknown capture {spec!r}")

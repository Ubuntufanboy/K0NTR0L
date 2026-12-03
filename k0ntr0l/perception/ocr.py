"""On-screen text reader (OCR) + automatic HUD readouts.

Most games print what an instruction is about (place, lap, score, lives, time, ammo...) as text, so reading the
screen text is the most game-agnostic way to give the LLM numbers. A background thread OCRs the newest frame a few
times a second (CPU, RapidOCR/ONNX) and parses:

    "POS 3/6"   -> pos = 3 (of 6)        "LAP 2/3" -> lap = 2        "SCORE 001200" -> score = 1200
    "3rd"       -> place = 3             "1:23.4"  -> clock = 83.4   "LIVES 3" -> lives = 3

Plugins can add their own readouts with a regex (see k0ntr0l.plugin.Readout).
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

ORDINAL = re.compile(r"\b([1-9])\s*(?:ST|ND|RD|TH)\b")
FRACTION = re.compile(r"\b([A-Z][A-Z .]{0,11}?)\s*:?\s*(\d{1,3})\s*/\s*(\d{1,3})\b")
LABEL_NUM = re.compile(r"\b([A-Z][A-Z]{1,11})\s*[:=x]?\s*(-?\d{1,9})\b")
NUM_LABEL = re.compile(r"\b(\d{1,6})\s+([A-Z]{4,11})\b")
SPEED = re.compile(r"\b(\d{1,3})\s*(?:KM\s*/?\s*H|KMH|KPH|MPH|K[MN]\s*/?\s*[HN]?|KIN|KMN)\b")
CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\b")
LONE_FRACTION = re.compile(r"(?<![\d/])(\d{1,2})\s*/\s*(\d{1,2})(?![\d/])")
SKIP_UNITS = {"KM", "KMH", "MPH", "KPH", "KMN", "KIN", "KN", "FPS", "MS", "PX"}


def region_of(box, W, H) -> str:
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    cx, cy = (min(xs) + max(xs)) / 2 / W, (min(ys) + max(ys)) / 2 / H
    v = "top" if cy < 0.33 else ("bottom" if cy > 0.67 else "middle")
    h = "left" if cx < 0.33 else ("right" if cx > 0.67 else "center")
    return f"{v}-{h}"


def parse_readouts(lines: list[tuple[str, str]]) -> dict[str, float]:
    """lines: (text, region). Returns {name: value}; fraction readouts also give name_of (the denominator)."""
    out: dict[str, float] = {}
    for txt, region in lines:
        t = txt.upper().replace("O/", "0/")
        used = []
        for m in FRACTION.finditer(t):
            name = re.sub(r"[^A-Z]", "", m.group(1)).lower()
            if name and name.upper() not in SKIP_UNITS:
                out.setdefault(name, float(m.group(2)))
                out.setdefault(name + "_of", float(m.group(3)))
                used.append(m.span())
        for m in SPEED.finditer(t):
            out.setdefault("speed", float(m.group(1)))
            used.append(m.span())
        for m in ORDINAL.finditer(t):
            out.setdefault("place", float(m.group(1)))
        for m in CLOCK.finditer(t):
            out.setdefault("clock", int(m.group(1)) * 60 + int(m.group(2)) + (float("0." + m.group(3)) if m.group(3) else 0.0))
        for m in LABEL_NUM.finditer(t):
            if any(a <= m.start() < b for a, b in used):
                continue
            name = m.group(1).lower()
            if name.upper() in SKIP_UNITS:
                continue
            out.setdefault(name, float(m.group(2)))
        for m in NUM_LABEL.finditer(t):
            name = m.group(2).lower()
            if name.upper() not in SKIP_UNITS and name not in out:
                out[name] = float(m.group(1))
        if not any(k for k in out if k not in ("place", "clock")):
            for m in LONE_FRACTION.finditer(t):
                out.setdefault(f"fraction_{region}", float(m.group(1)))
    return out


@dataclass
class ScreenText:
    t: float = 0.0
    lines: list[tuple[str, str, float]] = field(default_factory=list)     # (text, region, confidence)
    readouts: dict[str, float] = field(default_factory=dict)
    ms: float = 0.0

    def joined(self, max_chars: int = 240) -> str:
        s = " | ".join(t for t, _, _ in self.lines)
        return s[:max_chars]


class OCRReader:
    """Background OCR of the newest frame at up to `hz` passes per second."""

    def __init__(self, hz: float = 3.0, min_conf: float = 0.6, custom: dict | None = None, max_width: int = 960,
                 threads: int = 4):
        self.hz, self.min_conf, self.custom, self.max_width = hz, min_conf, custom or {}, max_width
        self.threads = threads
        self.engine = None
        self.latest = ScreenText()
        self.stable: dict[str, float] = {}
        self._pending: dict[str, tuple[float, int]] = {}
        self._frame, self._frame_t = None, 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.n = 0

    def _engine(self):
        if self.engine is None:
            from rapidocr import RapidOCR
            params = {"Global.use_cls": False, "Global.text_score": 0.5}
            for k in ("EngineConfig.onnxruntime.intra_op_num_threads",):
                params[k] = self.threads
            try:
                self.engine = RapidOCR(params=params)
            except Exception:
                self.engine = RapidOCR()
        return self.engine

    def read(self, frame: np.ndarray, t: float | None = None) -> ScreenText:
        """Synchronous OCR of one frame."""
        H, W = frame.shape[:2]
        img = frame
        if W > self.max_width:
            from PIL import Image
            s = self.max_width / W
            img = np.asarray(Image.fromarray(frame).resize((self.max_width, int(H * s)), Image.BILINEAR))
            H, W = img.shape[:2]
        elif W < 480:                                      # tiny frames: upscale so HUD glyphs are readable
            from PIL import Image
            s = 2
            img = np.asarray(Image.fromarray(frame).resize((W * s, H * s), Image.BICUBIC))
            H, W = img.shape[:2]
        t0 = time.perf_counter()
        r = self._engine()(img[:, :, ::-1].copy(), use_cls=False)
        lines = []
        if r is not None and getattr(r, "txts", None):
            for box, txt, sc in zip(r.boxes, r.txts, r.scores):
                if sc >= self.min_conf and txt.strip():
                    lines.append((txt.strip(), region_of(box, W, H), float(sc)))
        lines.sort(key=lambda x: (x[1].split("-")[0] != "top", x[1]))
        ro = parse_readouts([(a, b) for a, b, _ in lines])
        joined = " ".join(a for a, _, _ in lines)
        for name, spec in self.custom.items():
            m = spec.regex().search(joined)
            if m:
                try:
                    ro[name] = float(m.group(1)) if spec.kind != "text" else m.group(1)
                except ValueError:
                    pass
        return ScreenText(t if t is not None else time.perf_counter(), lines, ro, (time.perf_counter() - t0) * 1000)

    # ---------------------------------------------------------------- background mode
    def submit(self, frame: np.ndarray, t: float):
        with self._lock:
            self._frame, self._frame_t = frame, t
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="ocr", daemon=True)
            self._thread.start()

    def _loop(self):
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                f, ft = self._frame, self._frame_t
            if f is not None:
                try:
                    st = self.read(f, ft)
                    self._update_stable(st.readouts)
                    st.readouts = dict(self.stable)
                    self.latest = st
                    self.n += 1
                except Exception as e:                     # OCR must never take K0NTR0L down
                    self.latest = ScreenText(ft, [(f"(ocr error: {type(e).__name__})", "top-left", 0.0)], dict(self.stable))
            dt = time.perf_counter() - t0
            self._stop.wait(max(0.0, period - dt))

    def _update_stable(self, ro: dict[str, float]):
        """A value replaces the stable one when seen twice in a row, or immediately if it moved by one step
        (place 3 -> 2) - OCR misreads are rarely consistent."""
        for k, v in ro.items():
            cur = self.stable.get(k)
            if cur is None or abs(v - cur) <= 1:
                self.stable[k] = v
                self._pending.pop(k, None)
            else:
                pv, n = self._pending.get(k, (None, 0))
                if pv == v:
                    self.stable[k] = v
                    self._pending.pop(k, None)
                else:
                    self._pending[k] = (v, 1)

    def close(self):
        self._stop.set()

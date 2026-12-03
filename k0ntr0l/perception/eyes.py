"""K0NTR0L's eyes for games it has never seen (cold start): VL encoder + OCR + motion, fused into a Percept.

    eyes = Eyes(plugin)                   # loads the encoder on the GPU, starts the OCR thread
    pc = eyes.step(frame, t, keys_down, statements=[...], things=[...])
    pc.probs["a car is right in front of me"] -> P(true);  pc.where["the road"] -> (x, y, confidence)
    pc.readouts["pos"] -> 3 ;  pc.me -> (x, y) of the controlled object (motion)

Statement probabilities ("level" score, the default since 2026-11-21): the encoder's cosine similarity with the
statement minus the MEDIAN of its similarities with a fixed set of generic game captions (GENERIC), squashed by a
logistic fitted on our own dev games (bench/state_bench.py --fit) - never on the game being played. A state that lasts
(in a menu, in a match) keeps its score for as long as it lasts, and one statement's score does not depend on which
other statements are being watched. Scores are smoothed over a few ticks.

The earlier "relative" score (each statement against its own last ~20 s in this game; Eyes(score="relative"))
turned every lasting state into "as usual": in the Touhou Hisoutensoku test it ranked "The window is in a UI menu"
near the top in the middle of a fight. On labelled Soku frames its AUROC for "in a match" was 0.20 (inverted) and at
the 0.6 rule threshold it fired as often on false statements as on true ones (also on the dev games).
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from ..control import Percept

BASELINE = "a screenshot of a video game"
# Reference captions for the level score (the first one is also the neutral caption for the heat maps). Fixed before
# it was measured (bench/state_bench.py); changing it needs a new --fit.
GENERIC = [BASELINE, "a video game menu screen", "a title screen with a logo", "a loading screen", "a dark screen",
           "a bright colourful scene", "a character standing on the ground", "a character jumping in the air",
           "an explosion", "text on the screen", "a score counter", "a health bar", "a road", "a city street",
           "a forest", "the sky with clouds", "outer space with stars", "a cartoon character", "pixel art",
           "a 3D rendered scene", "many small objects", "an empty background", "a building", "water",
           "two characters fighting", "a vehicle"]


def level_scores(sims_statements: np.ndarray, sims_generic: np.ndarray) -> np.ndarray:
    """Cosine with each statement minus the median cosine with the GENERIC captions (last axis = captions)."""
    return sims_statements - np.median(sims_generic, axis=-1, keepdims=True)
MOTION_TARGET = re.compile(r"moving|danger|threat|bullet|\bshots?\b|projectile|missile|incoming|fireball", re.I)
CALIB_FILE = os.path.join(os.path.dirname(__file__), "calibration.json")


class Eyes:
    def __init__(self, plugin, encoder: str | None = None, device: str | None = None, ocr: bool = True,
                 motion: bool = True, smooth: float = 0.5, ocr_hz: float = 3.0, score: str | None = None):
        from .vl import DEFAULT_MODEL, VLEncoder
        self.plugin = plugin
        self.enc = VLEncoder(encoder or DEFAULT_MODEL, device=device, grid=None)
        cal = {}
        if os.path.exists(CALIB_FILE):
            cal = json.load(open(CALIB_FILE)).get(self.enc.spec, {})
        self.a, self.c = float(cal.get("a", 40.0)), float(cal.get("c", 0.02))          # relative score's warm-up
        self.la, self.lc = float(cal.get("level_a", 17.5)), float(cal.get("level_c", 0.024))
        self.tau = float(cal.get("tau", 0.02))
        self.score = score or os.environ.get("K0NTR0L_VIS_SCORE", "level")
        if self.score not in ("level", "relative"):
            raise ValueError(f"score must be 'level' or 'relative', not {self.score!r}")
        self.ocr = None
        if ocr:
            from .ocr import OCRReader
            self.ocr = OCRReader(hz=ocr_hz, custom=getattr(plugin, "readouts", {}))
        self.motion = None
        if motion:
            from .motion import Motion
            self.motion = Motion(plugin.direction_keys(), plugin.jump_keys())
        self.smooth = smooth
        self._p: dict[str, float] = {}
        self._stats: dict[str, list] = {}
        self.heat: dict[str, np.ndarray] = {}
        self.near_scale = 0.35
        self.ms: list[float] = []
        self.enc.text(GENERIC)

    def _adaptive(self, s: str, m: float, t: float) -> float:
        """The pre-2026-11-21 score (Eyes(score="relative")): each statement against its own last ~20 s in THIS game.
        Kept for comparison only - a lasting state becomes "as usual" (see the module docstring)."""
        st = self._stats.get(s)
        if st is None:
            st = self._stats[s] = [m, 0.0, t, 0]          # mean, var, last t, n
        mu, var, last, n = st
        dt = max(1e-3, t - last)
        a = 1.0 - np.exp(-dt / 20.0)                      # ~20 s memory
        mu += a * (m - mu)
        var += a * ((m - mu) ** 2 - var)
        st[:] = [mu, var, t, n + 1]
        z = (m - mu) / max(np.sqrt(max(var, 0.0)), 0.004)
        p_rel = 1.0 / (1.0 + np.exp(-1.5 * (z - 0.5)))
        p_abs = float(self.prob(np.array(m)))
        w = min(1.0, n / 40.0)                            # trust history after ~2 s at 20 Hz
        return float(w * p_rel + (1 - w) * p_abs)

    def prob(self, margin: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.a * (margin - self.c)))

    def level_prob(self, level: np.ndarray) -> np.ndarray:
        """Level score -> P(true): 50% = cannot tell, 60% = the rule threshold (set at a 10% false-positive rate on
        our dev games). Discrimination on an unseen game is weak, so values stay within roughly 25-70%."""
        return 1.0 / (1.0 + np.exp(-self.la * (level - self.lc)))

    def step(self, frame: np.ndarray, t: float, keys_down: set[str], statements: list[str] = (),
             things: list[str] = ()) -> Percept:
        t0 = time.perf_counter()
        crop = self.plugin.crop
        if crop:
            H, W = frame.shape[:2]
            frame = frame[int(crop[1] * H):int(crop[3] * H), int(crop[0] * W):int(crop[2] * W)]
        pc = Percept(t=t)
        texts = list(dict.fromkeys([*GENERIC, *statements, *things]))
        g, P = self.enc.dense(frame)                    # global [1, D], patches [1, gh, gw, D] - one forward pass
        T = self.enc.text(texts)                        # [S, D]
        sims = g[0] @ T.T                               # [S]
        base = sims[0]
        ref = float(np.median(sims[:len(GENERIC)]))
        idx = {s: i for i, s in enumerate(texts)}
        for s in statements:
            if self.score == "level":
                p = float(self.level_prob(sims[idx[s]] - ref))
            else:
                p = self._adaptive(s, float(sims[idx[s]] - base), t)
            prev = self._p.get(s)
            p = p if prev is None else self.smooth * prev + (1 - self.smooth) * p
            self._p[s] = p
            pc.probs[s] = p
        if self.motion is not None:
            ms = self.motion.step(frame, t, keys_down)
            pc.me = ms.me
            pc.me_conf = ms.me_conf
            pc.stuck_s = ms.stuck_s
        if things:
            gh, gw = P.shape[1:3]
            ps = P[0] @ T.T                             # [gh, gw, S]
            X, Y = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
            me = pc.me if (pc.me is not None and pc.me_conf >= 6.0) else (0.5, 0.75)
            # nearer instances matter more: "toward the road" = the road just ahead of me, not the far bend
            near = np.exp(-np.hypot(X - me[0], (Y - me[1]) * 0.8) / self.near_scale)
            for th in things:
                if self.motion is not None and MOTION_TARGET.search(th) and ms.movers is not None:
                    # small fast things (bullets, shots) are invisible to CLIP at this resolution: use motion
                    mv = ms.movers
                    mh, mw = mv.shape
                    MX, MY = np.meshgrid((np.arange(mw) + 0.5) / mw, (np.arange(mh) + 0.5) / mh)
                    wv = mv * np.exp(-np.hypot(MX - me[0], (MY - me[1]) * 0.8) / 0.18)
                    mass = float(wv.sum())
                    if mass > 1e-6:
                        pc.where[th] = (float((wv * MX).sum() / mass), float((wv * MY).sum() / mass),
                                        float(min(1.0, mass / 20.0)))
                    else:
                        pc.where[th] = (me[0], me[1], 0.0)
                    continue
                v = ps[..., idx[th]] - ps[..., 0]
                w = np.exp((v - v.max()) / self.tau)
                w /= w.sum()
                conf = float(1.0 - (-(w * np.log(w + 1e-9)).sum() / np.log(w.size)))     # 1 - normalised entropy
                wn = w * near
                wn /= wn.sum() + 1e-12
                pc.where[th] = (float((wn * X).sum()), float((wn * Y).sum()), conf)
                self.heat[th] = v
        if self.ocr is not None:
            self.ocr.submit(frame, t)
            st = self.ocr.latest
            pc.readouts = dict(st.readouts)
            pc.text = st.joined()
        self.ms.append((time.perf_counter() - t0) * 1000)
        if len(self.ms) > 2000:
            del self.ms[:1000]
        return pc

    def rank(self, frame: np.ndarray, statements: list[str]) -> list[tuple[str, float]]:
        """One frame, no history: the level score (also used by `k0ntr0l look` and the LLM's rank tool)."""
        crop = self.plugin.crop
        if crop:
            H, W = frame.shape[:2]
            frame = frame[int(crop[1] * H):int(crop[3] * H), int(crop[0] * W):int(crop[2] * W)]
        E, _ = self.enc.dense(frame)
        s = (E @ self.enc.text([*GENERIC, *statements]).T)[0]
        p = self.level_prob(level_scores(s[len(GENERIC):], s[:len(GENERIC)]))
        return sorted(zip(statements, map(float, p)), key=lambda x: -x[1])

    def close(self):
        if self.ocr is not None:
            self.ocr.close()

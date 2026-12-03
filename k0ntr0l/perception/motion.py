"""Game-agnostic motion sense: where am I, is the screen moving, am I stuck?

* Self-localisation by action correlation ("what moves when I press the keys is me"). Each frame, optical flow minus
  the background (median) flow is compared with the direction K0NTR0L is commanding; agreeing pixels add evidence.
  The evidence map is advected along the flow, so it stays attached to a moving sprite, and decays slowly.
  Works when the camera follows me (I stay put while the world moves against my command) and when I move over a
  fixed background. "me" is the evidence peak once it is clearly above the rest.
* Scroll: median flow = how the world/camera moves.
* Stuck: almost nothing changes on screen while movement keys are held.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MotionState:
    me: tuple[float, float] | None = None       # normalised (x, y) of the controlled object, if found
    me_conf: float = 0.0
    scroll: tuple[float, float] = (0.0, 0.0)    # median flow, screen sizes per second (+ = content moves right/down)
    change: float = 0.0                         # mean abs pixel change (0..1) per frame
    stuck_s: float = 0.0                        # seconds of "movement keys held but nothing happens"
    movers: np.ndarray | None = None            # (H/4, W/4) how much things move on their own (not me, not the camera)


class Motion:
    def __init__(self, dir_keys: dict[str, str], jump_keys: list[str] | None = None, size: tuple[int, int] = (128, 96),
                 decay_s: float = 30.0, default_me: tuple[float, float] | None = None, min_conf: float = 4.0,
                 jump_frames: int = 12):
        import cv2
        self.cv2 = cv2
        self.dir_keys = dir_keys
        self.jump_keys = set(jump_keys or [])        # "jump" keys move me up: strong evidence in side-scrollers
        self.size, self.decay_s, self.min_conf = size, decay_s, min_conf
        self.prev, self.prev_t = None, None
        W, H = size
        self.heat = np.zeros((H, W), np.float32)
        self.act = np.zeros((H, W), np.float32)          # per-pixel recent change: static HUD/overlays stay ~0
        self.moved = np.zeros((H, W), np.float32)        # decayed max of |flow|: HUD text never moves, sprites do
        self.cf = np.zeros((H, W), np.float32)           # how often a pixel changes (HUD digits ~1/s, sprites ~always)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        self.gx, self.gy = gx, gy
        # broad prior: players are rarely at the very edge; lower-middle is most common (racers, shooters, platformers)
        self.prior = np.exp(-(((gx / W - 0.5) / 0.45) ** 2 + ((gy / H - 0.65) / 0.5) ** 2) / 2).astype(np.float32)
        self.state = MotionState(me=default_me)
        self.default_me = default_me
        self.jump_frames = jump_frames
        self._cand, self._cand_n = None, 0

    def step(self, frame: np.ndarray, t: float, keys_down: set[str]) -> MotionState:
        cv2 = self.cv2
        W, H = self.size
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (W, H), interpolation=cv2.INTER_AREA)
        st = self.state
        if self.prev is None:
            self.prev, self.prev_t = g, t
            return st
        dt = max(1e-3, t - self.prev_t)
        flow = cv2.calcOpticalFlowFarneback(self.prev, g, None, 0.5, 3, 11, 3, 5, 1.1, 0)
        diff = np.abs(g.astype(np.float32) - self.prev.astype(np.float32))
        change = float(diff.mean() / 255.0)
        k = float(np.exp(-dt / 1.5))
        self.act = k * self.act + (1 - k) * cv2.dilate(diff, np.ones((5, 5), np.uint8))
        k3 = float(np.exp(-dt / 3.0))
        self.cf = k3 * self.cf + (1 - k3) * cv2.dilate((diff > 8).astype(np.float32), np.ones((5, 5), np.uint8))
        self.prev, self.prev_t = g, t
        # background motion from textured pixels only (flow in flat sky/road areas is ~0 and meaningless)
        gxm = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        tex = gxm > 20
        bg = np.median(flow[tex], axis=0) if tex.sum() > 50 else np.median(flow.reshape(-1, 2), axis=0)
        st.scroll = (float(bg[0] / W / dt), float(bg[1] / H / dt))
        st.change = change
        cmd = np.array([(1 if self.dir_keys.get("right") in keys_down else 0) -
                        (1 if self.dir_keys.get("left") in keys_down else 0),
                        (1 if self.dir_keys.get("down") in keys_down else 0) -
                        (1 if (self.dir_keys.get("up") in keys_down or self.jump_keys & keys_down) else 0)], np.float32)
        fmag = np.hypot(flow[..., 0], flow[..., 1])
        self.moved = np.maximum(self.moved * float(np.exp(-dt / 10.0)), cv2.dilate(fmag, np.ones((7, 7), np.uint8)))
        # carry old evidence along with the motion (backward warp approximates forward advection)
        self.heat = cv2.remap(self.heat, self.gx - flow[..., 0], self.gy - flow[..., 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.heat *= float(np.exp(-dt / self.decay_s))
        if cmd.any():
            resid = flow - bg
            n = cmd / np.linalg.norm(cmd)
            along = resid[..., 0] * n[0] + resid[..., 1] * n[1]
            across = np.abs(resid[..., 0] * n[1] - resid[..., 1] * n[0])
            live = (self.act > 3.0) & (self.moved > 0.3) & (self.cf > 0.2)   # not HUD text / frames / slow counters
            ev = np.clip(along - 0.5 * across, 0, 3.0) * tex * live  # moves with my command, not sideways to it
            self.heat += cv2.GaussianBlur(ev, (0, 0), 1.5)
        self.heat *= (self.moved > 0.15)                          # evidence on never-moving pixels fades out
        sm = cv2.GaussianBlur(self.heat, (0, 0), 3.0) * self.prior
        peak = float(sm.max())
        st.me_conf = 0.0
        if peak > 0:
            mean = float(sm.mean()) + 1e-6
            conf = peak / mean
            if conf > self.min_conf and peak > 0.5:
                iy, ix = np.unravel_index(int(np.argmax(sm)), sm.shape)
                new = ((ix + 0.5) / W, (iy + 0.5) / H)
                if st.me is not None and np.hypot(new[0] - st.me[0], new[1] - st.me[1]) < 0.12:
                    st.me = new                                   # small moves: follow the sprite
                    self._cand_n = 0
                else:                                             # big jump: only after it persists
                    if self._cand is not None and np.hypot(new[0] - self._cand[0], new[1] - self._cand[1]) < 0.08:
                        self._cand_n += 1
                    else:
                        self._cand, self._cand_n = new, 1
                    if self._cand_n >= self.jump_frames:
                        st.me, self._cand_n = new, 0
                st.me_conf = conf
        # independent movers: residual motion on live, textured pixels, minus my own sprite
        mv = np.hypot(flow[..., 0] - bg[0], flow[..., 1] - bg[1]) * tex * (self.act > 3.0)
        if st.me is not None:
            mx, my = st.me[0] * W, st.me[1] * H
            mv *= np.hypot(self.gx - mx, self.gy - my) > 0.06 * W
        st.movers = cv2.resize(mv, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        if cmd.any() and change < 0.004 and abs(st.scroll[0]) < 0.01:
            st.stuck_s += dt
        else:
            st.stuck_s = 0.0
        return st

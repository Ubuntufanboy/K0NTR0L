"""Privileged scripted players for the test games. Used ONLY offline to generate varied labelled frames for perception
evaluation/training (they read game state, so they can never drive K0NTR0L at runtime)."""
from __future__ import annotations

import numpy as np


class HopperBot:
    def __init__(self, rng):
        self.rng, self.mode, self.until, self.jump_t = rng, "run", 0.0, 0

    def __call__(self, g):
        from .hopper.game import GROUND, T
        r = self.rng
        if g.t > self.until:
            self.mode = r.choice(["run", "run", "run", "back", "idle", "hop"])
            self.until = g.t + float(r.uniform(0.5, 4.0))
        keys = set()
        if self.mode in ("run", "hop"):
            keys.add("right")
        elif self.mode == "back":
            keys.add("left")
        c0 = int(g.px // T)
        danger = any(g.tiles[GROUND, c] == 0 for c in range(c0 + 1, c0 + 3)) or \
            any(g.tiles[GROUND - 1, c] == 2 for c in range(c0 + 1, c0 + 2)) or \
            any(e.alive and e.kind in ("beetle", "spike", "bird") and 0 < e.x - g.px < 50 and abs(e.y - g.py) < 30
                for e in g.ents)
        if (danger and r.random() < 0.85) or (self.mode == "hop" and r.random() < 0.2):
            self.jump_t = 8
        if self.jump_t > 0:
            keys.add("z")
            self.jump_t -= 1
        if r.random() < 0.03:
            keys.add("x")
        return keys


class SkylineBot:
    def __init__(self, rng):
        self.rng, self.lane, self.until, self.brake = rng, 0.0, 0.0, 0.0

    def __call__(self, g):
        r = self.rng
        me = g.me
        if g.t > self.until:
            self.lane = float(r.choice([r.uniform(-0.8, 0.8), r.uniform(-1.8, 1.8)], p=[0.85, 0.15]))
            self.until = g.t + float(r.uniform(1, 5))
            self.brake = float(r.uniform(0, 1)) < 0.1
        seg = g.seg_at(me.z)
        keys = {"up"} if not self.brake else {"down"}
        tgt = self.lane - seg.curve * 0.08
        if me.x < tgt - 0.08:
            keys.add("right")
        if me.x > tgt + 0.08:
            keys.add("left")
        if me.item and r.random() < 0.03:
            keys.add("space")
        return keys


class StarsweepBot:
    def __init__(self, rng):
        self.rng, self.wander, self.until, self.fire = rng, 0, 0.0, True

    def __call__(self, g):
        r = self.rng
        if g.t > self.until:
            self.wander = int(r.choice([-1, 0, 1]))
            self.vert = int(r.choice([-1, 0, 0, 1]))
            self.fire = r.random() < 0.8
            self.until = g.t + float(r.uniform(0.5, 3))
        keys = {"z"} if self.fire else set()
        near = [b for b in g.ebullets if abs(b.x - g.x) < 22 and 0 < g.y - b.y < 70]
        if near and r.random() < 0.8:
            keys.add("left" if near[0].x > g.x else "right")
        elif self.wander:
            keys.add("left" if self.wander < 0 else "right")
        if getattr(self, "vert", 0):
            keys.add("up" if self.vert < 0 else "down")
        if r.random() < 0.002:
            keys.add("x")
        return keys


class TumbleBot:
    """Uses Turbo Tumble's own expert (with a random style) through the window adapter."""

    def __init__(self, rng):
        self.rng, self.until, self.style = rng, 0.0, None

    def __call__(self, g):
        from .tumble.game import Style
        r = self.rng
        if g.t > self.until or self.style is None:
            self.style = Style(speed=float(r.uniform(0.5, 1.0)), lane=float(r.uniform(-0.8, 0.8)),
                               seek_boxes=bool(r.random() < 0.5))
            self.until = g.t + float(r.uniform(2, 6))
        b = g.g.ai_buttons(g.g.cars[0], self.style)
        keys = {k for k, v in (("up", b.get("accel")), ("down", b.get("brake")), ("left", b.get("left")),
                               ("right", b.get("right"))) if v}
        if g.g.cars[0].item and r.random() < 0.02:
            keys.add("space")
        return keys


BOTS = {"hopper": HopperBot, "skyline": SkylineBot, "starsweep": StarsweepBot, "tumble": TumbleBot}

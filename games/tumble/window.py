"""Turbo Tumble as a keyboard-driven desktop game (for games.play / OBS end-to-end tests)."""
from __future__ import annotations

from .game import TumbleGame, FPS as _FPS


class GAME:
    TITLE = "Turbo Tumble"
    FPS = _FPS
    KEYS = {"up": "accelerate", "down": "brake / reverse", "left": "steer left", "right": "steer right",
            "space": "use the item you are holding (boost, oil, rocket or shield)"}
    ABOUT = "Top-down kart racing against 5 computer cars, 3 laps. Drive through item boxes to get items."

    def __init__(self, seed=0, countdown=3.0, laps=3, com_skill=(0.80, 0.93), time_limit=200.0):
        self.g = TumbleGame(seed=seed, laps=laps, com_skill=com_skill, countdown=countdown, time_limit=time_limit)

    @property
    def t(self):
        return self.g.t

    @property
    def done(self):
        return self.g.done

    @done.setter
    def done(self, v):
        if v and not self.g.done:
            self.g._end("quit")

    @property
    def events(self):
        return self.g.events

    @property
    def result(self):
        return getattr(self.g, "result", None)

    def step(self, keys: set[str]):
        self.g.step({"accel": "up" in keys, "brake": "down" in keys, "left": "left" in keys,
                     "right": "right" in keys, "item": "space" in keys})

    def frame(self):
        return self.g.frame()

    def state(self):
        return self.g.state()

    def trace(self):
        me = self.g.cars[0]
        return {"place": self.g.places()[0], "lap": me.lap, "item": me.item, "lat": round(float(me.lat), 1),
                "v": round(float(me.v)), "offtrack": bool(me.offtrack)}

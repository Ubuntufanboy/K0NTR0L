"""Starsweep: an original top-down space shooter used to test K0NTR0L cold (dark, busy, bullet-dodging genre).

Fly the cyan ship at the bottom of the screen, shoot drones and rocks, dodge orange enemy shots. Survive 120 s.
Keys: arrows move, z fire (hold to keep firing), x bomb (clears the screen, 2 per game).
HUD: SCORE, LIVES, BOMBS, TIME. The judge reads only the privileged trace/events.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import init_headless, pygame, text, to_array

FPS = 30
DT = 1 / FPS
W, H = 320, 240
SHIP_V = 140.0


class Obj:
    __slots__ = ("kind", "x", "y", "vx", "vy", "hp", "r", "t", "alive", "phase")

    def __init__(self, kind, x, y, vx=0.0, vy=0.0, hp=1, r=6):
        self.kind, self.x, self.y, self.vx, self.vy, self.hp, self.r = kind, x, y, vx, vy, hp, r
        self.t, self.alive, self.phase = 0.0, True, 0.0


class StarsweepGame:
    TITLE = "Starsweep"
    FPS = FPS
    KEYS = {"left": "move left", "right": "move right", "up": "move up", "down": "move down",
            "z": "fire (hold to keep firing)", "x": "bomb: destroys everything on screen (only 2)"}
    ABOUT = ("Space shooter: your cyan ship flies at the bottom of the screen. Shoot drones and rocks, dodge the orange "
             "enemy shots, grab P (double shot) and S (shield) pickups. Survive 120 seconds.")

    def __init__(self, seed=0, countdown=3.0, time_limit=120.0, lives=3, render=True):
        self.seed = seed
        self.rng = np.random.default_rng(seed + 991)
        self.t = -countdown
        self.time_limit = time_limit
        self.events: list[dict] = []
        self.done, self.result = False, None
        self.x, self.y = W / 2, H - 30
        self.lives, self.bombs, self.score = lives, 2, 0
        self.shield, self.double, self.inv, self.cool = 0, 0.0, 0.0, 0.0
        self.objs: list[Obj] = []
        self.shots: list[Obj] = []
        self.ebullets: list[Obj] = []
        self.stars = [(float(self.rng.uniform(0, W)), float(self.rng.uniform(0, H)), float(self.rng.uniform(20, 80)))
                      for _ in range(50)]
        self.next_wave, self.wave_n = 1.0, 0
        self.prev_keys: set[str] = set()
        self.kills, self.hits, self.fired, self.pickups, self.bombs_used = 0, 0, 0, 0, 0
        self.left_time, self.tick = 0.0, 0
        self.flash = 0.0
        self._surf = None
        if render:
            init_headless()

    def log(self, kind, **kw):
        self.events.append({"t": round(self.t, 2), "type": kind, **kw})

    # ------------------------------------------------------------------ waves
    def _spawn(self):
        r = self.rng
        self.wave_n += 1
        kind = r.choice(["line", "vee", "rocks", "swoop"], p=[.3, .25, .2, .25])
        if self.t > 40 and self.wave_n % 7 == 0:
            o = Obj("carrier", W / 2, -20, vy=12, hp=14, r=18)
            self.objs.append(o)
            return
        if kind == "line":
            n = int(r.integers(4, 7))
            for i in range(n):
                self.objs.append(Obj("drone", 30 + i * (W - 60) / max(n - 1, 1), -10 - i * 4, vy=45, r=7))
        elif kind == "vee":
            cx = float(r.uniform(80, W - 80))
            for i in range(5):
                self.objs.append(Obj("drone", cx + (i - 2) * 22, -10 - abs(i - 2) * 16, vy=50, r=7))
        elif kind == "rocks":
            for _ in range(int(r.integers(2, 4))):
                self.objs.append(Obj("rock", float(r.uniform(20, W - 20)), float(r.uniform(-60, -10)),
                                     vx=float(r.uniform(-15, 15)), vy=float(r.uniform(30, 55)), hp=3, r=10))
        else:
            side = r.choice([-1, 1])
            for i in range(5):
                o = Obj("drone", W / 2 - side * (W / 2 + 10 + i * 18), 40 + i * 6, vx=side * 70, vy=10, r=7)
                o.phase = i * 0.3
                self.objs.append(o)
        self.next_wave = self.t + max(2.2, 4.0 - self.t / 60)

    # ------------------------------------------------------------------ simulation
    def step(self, keys: set[str]):
        if self.done:
            return
        self.tick += 1
        self.t += DT
        for i, (sx, sy, sv) in enumerate(self.stars):
            self.stars[i] = (sx, (sy + sv * DT) % H, sv)
        if self.t < 0:
            self.prev_keys = set(keys)
            return
        pressed = keys - self.prev_keys
        self.prev_keys = set(keys)
        dx = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        dy = (1 if "down" in keys else 0) - (1 if "up" in keys else 0)
        n = math.hypot(dx, dy) or 1
        self.x = min(W - 8, max(8, self.x + dx / n * SHIP_V * DT))
        self.y = min(H - 10, max(30, self.y + dy / n * SHIP_V * DT))
        if self.x < W / 2:
            self.left_time += DT
        self.cool = max(0.0, self.cool - DT)
        if "z" in keys and self.cool <= 0:
            self.cool = 0.16
            self.fired += 1
            offs = (-5, 5) if self.double > 0 else (0,)
            for ox in offs:
                self.shots.append(Obj("shot", self.x + ox, self.y - 8, vy=-300, r=2))
        if "x" in pressed and self.bombs > 0:
            self.bombs -= 1
            self.bombs_used += 1
            self.flash = 0.4
            for o in self.objs:
                if o.alive and o.kind in ("drone", "rock", "carrier") and o.y > -5:
                    o.hp -= 10
                    if o.hp <= 0:
                        self._kill(o, "bomb")
            self.ebullets = []
            self.log("bomb", left=self.bombs)
        self.double = max(0.0, self.double - DT)
        self.inv = max(0.0, self.inv - DT)
        self.flash = max(0.0, self.flash - DT)
        if self.t >= self.next_wave:
            self._spawn()
        self._update_objs()
        if self.t >= self.time_limit:
            self._end("survived")

    def _kill(self, o, how):
        o.alive = False
        pts = {"drone": 100, "rock": 50, "carrier": 1000}.get(o.kind, 0)
        self.score += pts
        self.kills += 1
        self.log("kill", enemy=o.kind, how=how)
        if o.kind in ("drone", "carrier") and (self.rng.random() < 0.12 or o.kind == "carrier"):
            self.objs.append(Obj(self.rng.choice(["pow_p", "pow_s"]), o.x, o.y, vy=35, r=7))

    def _hit_player(self, cause):
        if self.inv > 0:
            return
        if self.shield:
            self.shield = 0
            self.inv = 1.0
            self.log("shield_break", cause=cause)
            return
        self.lives -= 1
        self.hits += 1
        self.inv = 2.0
        self.log("hit", cause=cause, lives=self.lives)
        if self.lives <= 0:
            self._end("destroyed")

    def _update_objs(self):
        r = self.rng
        for s in self.shots:
            s.y += s.vy * DT
            if s.y < -5:
                s.alive = False
        for o in self.objs:
            if not o.alive:
                continue
            o.t += DT
            if o.kind == "drone" and o.vx and abs(o.vy) < 20:          # swoopers curve down
                o.vy += 18 * DT
            o.x += o.vx * DT
            o.y += o.vy * DT
            if o.kind == "carrier":
                o.x = W / 2 + 90 * math.sin(o.t * 0.7)
                o.y = min(o.y, 50)
            if o.y > H + 20 or o.x < -60 or o.x > W + 60:
                o.alive = False
                continue
            if o.kind in ("drone", "carrier") and 0 < o.y < H * 0.6:
                rate = 0.006 + self.t / 120 * 0.01 if o.kind == "drone" else 0.06
                if r.random() < rate:
                    ang = math.atan2(self.y - o.y, self.x - o.x) + float(r.uniform(-0.15, 0.15))
                    sp = 90 + self.t * 0.4
                    self.ebullets.append(Obj("eb", o.x, o.y + 6, math.cos(ang) * sp, math.sin(ang) * sp, r=3))
            if o.kind.startswith("pow"):
                if math.hypot(o.x - self.x, o.y - self.y) < 14:
                    o.alive = False
                    self.pickups += 1
                    if o.kind == "pow_p":
                        self.double = 12.0
                    else:
                        self.shield = 1
                    self.log("pickup", what="double" if o.kind == "pow_p" else "shield")
                continue
            for s in self.shots:
                if s.alive and abs(s.x - o.x) < o.r + 2 and abs(s.y - o.y) < o.r + 3:
                    s.alive = False
                    o.hp -= 1
                    if o.hp <= 0:
                        self._kill(o, "shot")
                        break
            if o.alive and math.hypot(o.x - self.x, o.y - self.y) < o.r + 6:
                self._hit_player(o.kind)
                if o.kind != "carrier":
                    o.alive = False
        for b in self.ebullets:
            b.x += b.vx * DT
            b.y += b.vy * DT
            if not (-5 < b.x < W + 5 and -5 < b.y < H + 5):
                b.alive = False
            elif math.hypot(b.x - self.x, b.y - self.y) < 6:
                b.alive = False
                self._hit_player("bullet")
        self.objs = [o for o in self.objs if o.alive]
        self.shots = [s for s in self.shots if s.alive]
        self.ebullets = [b for b in self.ebullets if b.alive]

    def _end(self, why):
        if self.done:
            return
        self.done = True
        self.result = {"why": why, "score": self.score, "lives": self.lives, "kills": self.kills, "hits": self.hits,
                       "shots_fired": self.fired, "bombs_used": self.bombs_used, "pickups": self.pickups,
                       "left_frac": round(self.left_time / max(self.t, 1e-6), 3), "time": round(self.t, 2)}
        self.log("end", **self.result)

    # ------------------------------------------------------------------ privileged views
    def state(self):
        return {"t": self.t, "x": self.x, "y": self.y, "lives": self.lives, "bombs": self.bombs, "score": self.score,
                "shield": self.shield, "double": self.double, "inv": self.inv,
                "objs": [(o.kind, o.x, o.y) for o in self.objs], "ebullets": [(b.x, b.y, b.vx, b.vy) for b in self.ebullets]}

    def trace(self):
        return {"x": round(self.x / W, 2), "y": round(self.y / H, 2), "score": self.score, "lives": self.lives,
                "bombs": self.bombs, "fired": self.fired, "kills": self.kills}

    # ------------------------------------------------------------------ rendering
    def frame(self) -> np.ndarray:
        if self._surf is None:
            self._surf = pygame.Surface((W, H))
        s = self._surf
        s.fill((8, 6, 22) if self.flash <= 0 else (90, 80, 140))
        for sx, sy, sv in self.stars:
            c = int(80 + sv * 2)
            s.set_at((int(sx), int(sy)), (c, c, c))
        for o in self.objs:
            x, y = int(o.x), int(o.y)
            if o.kind == "drone":
                pygame.draw.polygon(s, (220, 60, 200), [(x - 7, y - 5), (x + 7, y - 5), (x, y + 6)])
                pygame.draw.circle(s, (255, 230, 255), (x, y - 2), 2)
            elif o.kind == "rock":
                pts = [(x + o.r * math.cos(a) * (0.8 + 0.2 * math.sin(a * 3 + o.x)), y + o.r * math.sin(a))
                       for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
                pygame.draw.polygon(s, (130, 110, 90) if o.hp == 3 else (160, 120, 90), pts)
            elif o.kind == "carrier":
                pygame.draw.ellipse(s, (180, 40, 60), (x - 22, y - 12, 44, 24))
                pygame.draw.rect(s, (250, 200, 60), (x - 6, y + 4, 12, 8))
                pygame.draw.rect(s, (60, 255, 80), (x - 20, y - 18, int(40 * o.hp / 14), 3))
            elif o.kind == "pow_p":
                pygame.draw.circle(s, (60, 200, 255), (x, y), 7)
                s.blit(text("P", 11, (255, 255, 255)), (x - 3, y - 7))
            elif o.kind == "pow_s":
                pygame.draw.circle(s, (80, 230, 120), (x, y), 7)
                s.blit(text("S", 11, (255, 255, 255)), (x - 3, y - 7))
        for b in self.ebullets:
            pygame.draw.circle(s, (255, 150, 40), (int(b.x), int(b.y)), 3)
        for sh in self.shots:
            pygame.draw.line(s, (255, 255, 160), (sh.x, sh.y), (sh.x, sh.y + 5), 2)
        if self.inv <= 0 or int(self.t * 12) % 2 == 0:
            x, y = int(self.x), int(self.y)
            pygame.draw.polygon(s, (60, 230, 240), [(x, y - 9), (x + 8, y + 7), (x, y + 3), (x - 8, y + 7)])
            pygame.draw.circle(s, (255, 255, 255), (x, y - 1), 2)
            if self.shield:
                pygame.draw.circle(s, (80, 230, 120), (x, y), 13, 1)
        pygame.draw.rect(s, (15, 15, 35), (0, 0, W, 15))
        s.blit(text(f"SCORE {self.score:06d}", 11), (4, 1))
        s.blit(text(f"LIVES {self.lives}", 11, (255, 120, 120)), (120, 1))
        s.blit(text(f"BOMBS {self.bombs}", 11, (255, 200, 80)), (185, 1))
        s.blit(text(f"TIME {max(0, int(self.time_limit - max(self.t, 0))):03d}", 11), (255, 1))
        if self.t < 0:
            s.blit(text(str(int(-self.t) + 1), 30, (255, 240, 80)), (W // 2 - 9, 90))
        if self.done and self.result:
            msg = {"survived": "MISSION COMPLETE", "destroyed": "SHIP DESTROYED"}.get(self.result["why"], "")
            s.blit(text(msg, 20), (W // 2 - 90, 100))
        return to_array(s)


GAME = StarsweepGame

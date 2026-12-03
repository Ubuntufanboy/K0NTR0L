"""Hopper: an original side-scrolling platformer used to test K0NTR0L cold (genre unlike the racers).

You are a small orange fox-like runner crossing a procedurally generated valley to a glowing crystal gate.
Beetles (stomp them), spike-balls (can't be stomped) and birds roam; pits kill; coins score.
Keys: left/right run, z jump (hold longer = higher), x throw a star (kills anything it hits).
HUD: SCORE, COINS, LIVES, TIME. The judge reads the privileged trace/events, never K0NTR0L.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import ORD, init_headless, pygame, text, to_array

FPS = 30
DT = 1 / FPS
W, H = 320, 240
T = 16                       # tile size
COLS = 245
ROWS = H // T                # 15
GROUND = 13                  # first ground row
G = 950.0
JUMP_V = -345.0
RUN_V = 115.0
STAR_V = 240.0

SKY = (120, 190, 245)
HILL = (95, 170, 120)
GRASS = (70, 175, 70)
DIRT = (150, 100, 60)
STONE = (125, 125, 140)
PLAT = (190, 140, 80)


class Ent:
    def __init__(self, kind, x, y, vx=0.0, vy=0.0):
        self.kind, self.x, self.y, self.vx, self.vy = kind, float(x), float(y), vx, vy
        self.alive, self.t0, self.y0 = True, 0.0, float(y)
        self.w, self.h = {"beetle": (14, 10), "spike": (12, 12), "bird": (14, 10), "coin": (8, 10),
                          "star": (8, 8)}.get(kind, (12, 12))

    def rect(self):
        return (self.x - self.w / 2, self.y - self.h, self.w, self.h)


def overlap(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


class HopperGame:
    TITLE = "Hopper"
    FPS = FPS
    KEYS = {"left": "run left", "right": "run right", "z": "jump (hold longer to jump higher)",
            "x": "throw a star forward (defeats any enemy it hits)"}
    ABOUT = ("Side-scrolling platformer: run right to the glowing crystal gate at the end of the level. "
             "Stomp beetles and birds by landing on them; spike-balls hurt if touched. Falling in a pit costs a life.")

    def __init__(self, seed=0, countdown=3.0, time_limit=200.0, lives=5, render=True):
        self.seed = seed
        self.rng = np.random.default_rng(seed + 77)
        self.t = -countdown
        self.time_limit = time_limit
        self.events: list[dict] = []
        self.done = False
        self.result = None
        self.tiles = np.zeros((ROWS, COLS), np.uint8)    # 0 empty, 1 ground, 2 stone, 3 platform
        self.ents: list[Ent] = []
        self._gen()
        self.px, self.py, self.vx, self.vy = 3 * T, GROUND * T, 0.0, 0.0
        self.facing, self.on_ground = 1, True
        self.lives, self.coins, self.score = lives, 0, 0
        self.deaths, self.stomps, self.star_kills, self.jumps, self.throws = 0, 0, 0, 0, 0
        self.inv, self.cool, self.jump_held, self.prev_keys = 0.0, 0.0, 0.0, set()
        self.air_time, self.max_x, self.checkpoint = 0.0, self.px, self.px
        self.cam = 0.0
        self.tick = 0
        self._surf = None
        if render:
            init_headless()

    # ------------------------------------------------------------------ level
    def _gen(self):
        r = self.rng
        self.tiles[GROUND:, :] = 1
        x = 34                       # a calm start: the first obstacle is ~4 s of running away
        while x < COLS - 20:
            kind = r.choice(["gap", "pillar", "plat", "flat", "gap", "steps"], p=[.24, .16, .2, .2, .1, .1])
            if kind == "gap":
                w = int(r.integers(2, 4))
                self.tiles[GROUND:, x:x + w] = 0
                for i in range(3):                                   # coin arc over the gap
                    self.ents.append(Ent("coin", (x + w / 2) * T + (i - 1) * 14, GROUND * T - 40 - (8 if i == 1 else 0)))
                x += w + int(r.integers(3, 6))
            elif kind == "pillar":
                h = int(r.integers(1, 3))
                self.tiles[GROUND - h:GROUND, x:x + 2] = 2
                x += 2 + int(r.integers(3, 6))
            elif kind == "steps":
                for i in range(3):
                    self.tiles[GROUND - 1 - i:GROUND, x + i] = 2
                x += 3 + int(r.integers(3, 5))
            elif kind == "plat":
                w = int(r.integers(3, 6))
                row = int(r.integers(8, 10))
                self.tiles[row, x:x + w] = 3
                for i in range(w):
                    if r.random() < 0.6:
                        self.ents.append(Ent("coin", (x + i + 0.5) * T, row * T - 6))
                x += w + int(r.integers(2, 4))
            else:
                w = int(r.integers(4, 8))
                for i in range(0, w, 2):
                    if r.random() < 0.3:
                        self.ents.append(Ent("coin", (x + i + 0.5) * T, GROUND * T - 6))
                x += w
        # enemies on solid ground, away from the start
        for cx in range(40, COLS - 15, 1):
            if r.random() < 0.075 and self.tiles[GROUND, cx] == 1 and self.tiles[GROUND - 1, cx] == 0:
                kind = r.choice(["beetle", "beetle", "spike", "bird"])
                if kind == "bird":
                    e = Ent("bird", (cx + 0.5) * T, (GROUND - 4 - r.integers(0, 3)) * T, vx=-40.0)
                else:
                    e = Ent(kind, (cx + 0.5) * T, GROUND * T, vx=-30.0 if kind == "beetle" else -20.0)
                e.t0 = float(r.uniform(0, 6))
                self.ents.append(e)
        self.goal_x = (COLS - 8) * T
        self.tiles[GROUND:, COLS - 14:] = 1
        self.tiles[:GROUND, COLS - 14:] = 0

    def solid(self, x, y):
        c, rr = int(x // T), int(y // T)
        if c < 0 or c >= COLS:
            return True
        if rr < 0:
            return False
        if rr >= ROWS:
            return False
        return self.tiles[rr, c] != 0

    def log(self, kind, **kw):
        self.events.append({"t": round(self.t, 2), "type": kind, **kw})

    # ------------------------------------------------------------------ simulation
    def step(self, keys: set[str]):
        if self.done:
            return
        self.tick += 1
        self.t += DT
        if self.t < 0:
            self.prev_keys = set(keys)
            return
        pressed = keys - self.prev_keys
        self.prev_keys = set(keys)
        if getattr(self, "freeze", 0.0) > 0:          # short pause after losing a life
            self.freeze -= DT
            return
        # horizontal
        want = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        if want:
            self.facing = want
        target = want * RUN_V
        self.vx += (target - self.vx) * (0.35 if self.on_ground else 0.15)
        # jump
        if "z" in pressed and self.on_ground:
            self.vy = JUMP_V
            self.on_ground = False
            self.jump_held = 0.0
            self.jumps += 1
            self.log("jump")
        if not self.on_ground and "z" in keys and self.vy < 0 and self.jump_held < 0.25:
            self.jump_held += DT
            self.vy -= 420 * DT                 # holding jump = higher jump
        # throw
        self.cool = max(0.0, self.cool - DT)
        if "x" in pressed and self.cool <= 0:
            self.cool = 0.6
            self.ents.append(Ent("star", self.px + self.facing * 8, self.py - 8, vx=STAR_V * self.facing))
            self.throws += 1
            self.log("throw")
        self.vy = min(self.vy + G * DT, 520)
        # move x with collision
        nx = self.px + self.vx * DT
        if self.solid(nx + 6 * np.sign(self.vx or 1), self.py - 2) or self.solid(nx + 6 * np.sign(self.vx or 1), self.py - 12):
            self.vx = 0.0
        else:
            self.px = nx
        self.px = max(self.px, self.cam + 6)
        # move y
        ny = self.py + self.vy * DT
        was_ground = self.on_ground
        self.on_ground = False
        if self.vy >= 0 and (self.solid(self.px - 5, ny) or self.solid(self.px + 5, ny)):
            if not (self.solid(self.px - 5, self.py - 1) and self.solid(self.px + 5, self.py - 1)):
                ny = (ny // T) * T
                self.vy = 0.0
                self.on_ground = True
        elif self.vy < 0 and (self.solid(self.px - 5, ny - 14) or self.solid(self.px + 5, ny - 14)):
            self.vy = 0.0
            ny = self.py
        self.py = ny
        if self.on_ground:
            if self.tiles[min(ROWS - 1, int(self.py // T)), int(self.px // T)] in (1,) and self.px > self.checkpoint:
                self.checkpoint = self.px
        else:
            self.air_time += DT
        self.max_x = max(self.max_x, self.px)
        self.inv = max(0.0, self.inv - DT)
        if self.py > H + 20:
            self._die("pit")
        self._entities()
        # goal
        if self.px >= self.goal_x:
            bonus = int(max(0, self.time_limit - self.t)) * 5
            self.score += 1000 + bonus
            self.log("goal", bonus=bonus)
            self._end("goal")
        if self.t > self.time_limit:
            self._end("timeout")
        self.cam = min(max(self.cam, self.px - W * 0.4), COLS * T - W)

    def _die(self, cause):
        if self.inv > 0 and cause != "pit":
            return
        self.lives -= 1
        self.deaths += 1
        self.log("death", cause=cause, lives=self.lives)
        if self.lives <= 0:
            self._end("out_of_lives")
            return
        # respawn at the last safe ground position, well back from where you fell, and freeze briefly
        x = self.checkpoint - 5 * T
        c = int(x // T)
        while c > 1 and self.tiles[GROUND, c] == 0:
            c -= 1
        self.px, self.py, self.vx, self.vy = (c + 0.5) * T, GROUND * T, 0.0, 0.0
        self.cam = max(0.0, min(self.cam, self.px - W * 0.4))
        self.inv = 2.0
        self.freeze = 0.8

    def _entities(self):
        me = (self.px - 6, self.py - 14, 12, 14)
        for e in self.ents:
            if not e.alive:
                continue
            if e.kind == "coin":
                if overlap(me, e.rect()):
                    e.alive = False
                    self.coins += 1
                    self.score += 10
                    self.log("coin", coins=self.coins)
                continue
            if e.kind == "star":
                e.x += e.vx * DT
                if abs(e.x - self.px) > W or self.solid(e.x, e.y):
                    e.alive = False
                    continue
                for o in self.ents:
                    if o.alive and o.kind in ("beetle", "spike", "bird") and overlap(e.rect(), o.rect()):
                        o.alive, e.alive = False, False
                        self.star_kills += 1
                        self.score += 100
                        self.log("star_kill", enemy=o.kind)
                        break
                continue
            if abs(e.x - self.px) > W * 1.2:          # only simulate enemies near the screen
                continue
            if e.kind == "bird":
                e.x += e.vx * DT
                e.y = e.y0 + 18 * math.sin((self.t + e.t0) * 2.2)
            else:
                nx = e.x + e.vx * DT
                ahead = nx + np.sign(e.vx) * e.w / 2
                if self.solid(ahead, e.y - 4) or not self.solid(ahead, e.y + 2):
                    e.vx = -e.vx
                else:
                    e.x = nx
            if overlap(me, e.rect()):
                stomp = self.vy > 40 and self.py - 6 < e.y - e.h + 4 and e.kind != "spike"
                if stomp:
                    e.alive = False
                    self.vy = JUMP_V * 0.6
                    self.stomps += 1
                    self.score += 100
                    self.log("stomp", enemy=e.kind)
                elif self.inv <= 0:
                    self._die(e.kind)
                    return

    def _end(self, why):
        if self.done:
            return
        self.done = True
        self.result = {"why": why, "score": self.score, "coins": self.coins, "lives": self.lives,
                       "deaths": self.deaths, "progress": round(min(1.0, self.max_x / self.goal_x), 3),
                       "stomps": self.stomps, "star_kills": self.star_kills, "jumps": self.jumps,
                       "throws": self.throws, "air_frac": round(self.air_time / max(self.t, 1e-6), 3),
                       "time": round(self.t, 2)}
        self.log("end", **self.result)

    # ------------------------------------------------------------------ privileged views
    def state(self):
        return {"t": self.t, "px": self.px, "py": self.py, "vx": self.vx, "vy": self.vy, "on_ground": self.on_ground,
                "cam": self.cam, "lives": self.lives, "coins": self.coins, "score": self.score, "inv": self.inv,
                "facing": self.facing, "goal_x": self.goal_x,
                "ents": [(e.kind, e.x, e.y) for e in self.ents if e.alive]}

    def trace(self):
        return {"x": round(self.px), "progress": round(min(1.0, self.max_x / self.goal_x), 3), "coins": self.coins,
                "score": self.score, "lives": self.lives, "air": not self.on_ground, "stomps": self.stomps,
                "star_kills": self.star_kills, "screen_x": round((self.px - self.cam) / W, 2)}

    # ------------------------------------------------------------------ rendering
    def frame(self) -> np.ndarray:
        if self._surf is None:
            self._surf = pygame.Surface((W, H))
        s = self._surf
        s.fill(SKY)
        cam = int(self.cam)
        # parallax hills
        for i in range(-1, 6):
            hx = i * 120 - (cam // 3) % 120
            pygame.draw.circle(s, HILL, (hx + 60, 205), 70)
        pygame.draw.rect(s, (25, 20, 45), (0, GROUND * T, W, H - GROUND * T))     # pits read as dark holes
        c0, c1 = cam // T, min(COLS, cam // T + W // T + 2)
        for rr in range(ROWS):
            for c in range(c0, c1):
                v = self.tiles[rr, c]
                if not v:
                    continue
                x, y = c * T - cam, rr * T
                if v == 1:
                    top = rr == 0 or self.tiles[rr - 1, c] == 0
                    pygame.draw.rect(s, DIRT, (x, y, T, T))
                    if top:
                        pygame.draw.rect(s, GRASS, (x, y, T, 5))
                elif v == 2:
                    pygame.draw.rect(s, STONE, (x, y, T, T))
                    pygame.draw.rect(s, (90, 90, 105), (x, y, T, T), 1)
                else:
                    pygame.draw.rect(s, PLAT, (x, y, T, 7))
                    pygame.draw.rect(s, (120, 80, 40), (x, y + 7, T, 2))
        # goal gate
        gx = int(self.goal_x - cam)
        if -40 < gx < W + 40:
            glow = 150 + int(80 * math.sin(self.t * 5))
            pygame.draw.polygon(s, (120, glow, 255), [(gx, GROUND * T - 60), (gx + 14, GROUND * T - 30),
                                                      (gx, GROUND * T), (gx - 14, GROUND * T - 30)])
            pygame.draw.polygon(s, (255, 255, 255), [(gx, GROUND * T - 60), (gx + 14, GROUND * T - 30),
                                                     (gx, GROUND * T), (gx - 14, GROUND * T - 30)], 2)
        for e in self.ents:
            if not e.alive:
                continue
            x, y = int(e.x - cam), int(e.y)
            if x < -20 or x > W + 20:
                continue
            if e.kind == "coin":
                wob = abs(math.sin(self.t * 4 + e.x)) * 3 + 1
                pygame.draw.ellipse(s, (255, 215, 0), (x - wob, y - 10, 2 * wob, 10))
            elif e.kind == "beetle":
                pygame.draw.ellipse(s, (60, 30, 120), (x - 7, y - 10, 14, 10))
                pygame.draw.circle(s, (255, 255, 255), (x - 4 if e.vx < 0 else x + 4, y - 7), 2)
            elif e.kind == "spike":
                pygame.draw.circle(s, (40, 40, 40), (x, y - 6), 6)
                for k in range(8):
                    a = k * math.pi / 4 + self.t * 3
                    pygame.draw.line(s, (220, 40, 40), (x, y - 6), (x + 9 * math.cos(a), y - 6 + 9 * math.sin(a)), 2)
            elif e.kind == "bird":
                flap = 4 if int(self.t * 8) % 2 else -2
                pygame.draw.polygon(s, (230, 60, 60), [(x - 7, y - 5), (x, y - 5 - flap), (x + 7, y - 5), (x, y - 1)])
                pygame.draw.circle(s, (250, 220, 60), (x - 6 if e.vx < 0 else x + 6, y - 5), 2)
            elif e.kind == "star":
                a = self.t * 12
                pts = [(x + 5 * math.cos(a + k * math.pi / 2), y - 4 + 5 * math.sin(a + k * math.pi / 2)) for k in range(4)]
                pygame.draw.polygon(s, (255, 255, 160), pts)
        # player
        if self.inv <= 0 or int(self.t * 12) % 2 == 0:
            x, y = int(self.px - cam), int(self.py)
            pygame.draw.rect(s, (255, 140, 30), (x - 6, y - 14, 12, 11))
            pygame.draw.rect(s, (255, 240, 220), (x - 6 if self.facing > 0 else x, y - 7, 6, 4))
            pygame.draw.polygon(s, (255, 140, 30), [(x - 5, y - 14), (x - 2, y - 19), (x, y - 14)])
            pygame.draw.polygon(s, (255, 140, 30), [(x + 1, y - 14), (x + 4, y - 19), (x + 6, y - 14)])
            pygame.draw.circle(s, (20, 20, 20), (x + 3 * self.facing, y - 11), 1)
            leg = 2 if (self.on_ground and abs(self.vx) > 20 and int(self.t * 10) % 2) else 0
            pygame.draw.rect(s, (90, 50, 20), (x - 5 + leg, y - 3, 3, 3))
            pygame.draw.rect(s, (90, 50, 20), (x + 2 - leg, y - 3, 3, 3))
        # HUD
        pygame.draw.rect(s, (20, 30, 60), (0, 0, W, 15))
        s.blit(text(f"SCORE {self.score:05d}", 11), (4, 1))
        s.blit(text(f"COINS {self.coins:02d}", 11, (255, 215, 0)), (100, 1))
        s.blit(text(f"LIVES {self.lives}", 11, (255, 140, 120)), (180, 1))
        s.blit(text(f"TIME {max(0, int(self.time_limit - max(self.t, 0))):03d}", 11), (250, 1))
        if self.t < 0:
            s.blit(text(str(int(-self.t) + 1), 28, (255, 230, 60)), (W // 2 - 8, 80))
        elif self.t < 1.0:
            s.blit(text("GO!", 28, (255, 230, 60)), (W // 2 - 24, 80))
        if self.done and self.result:
            msg = {"goal": "LEVEL CLEAR!", "out_of_lives": "GAME OVER", "timeout": "TIME UP"}.get(self.result["why"], "")
            s.blit(text(msg, 22, (255, 255, 255)), (W // 2 - 70, 100))
        return to_array(s)


GAME = HopperGame

"""Burrow: an original top-down digging game. HELD OUT: never used to tune K0NTR0L, its prompts or its perception;
it exists only to check the final system on a game it has never seen.

You are a mole (pink) digging tunnels through brown earth to collect blue gems. Beetles (red) crawl through the
tunnels you dig and chase you; grey rocks fall into tunnels below them. 120 s, 3 lives.
Keys: arrow keys move (and dig), space drops a firecracker that clears beetles next to you (3 per game).
HUD: GEMS n/12, LIVES, BANGS, TIME.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import init_headless, pygame, text, to_array

FPS = 30
DT = 1 / FPS
W, H = 320, 240
T = 16
COLS, ROWS = W // T, (H - 16) // T          # 20 x 14 play grid under a 16 px HUD
TOP = 16
EARTH, TUNNEL, ROCK, GEM = 0, 1, 2, 3
MOVE_T = 0.16                                # seconds per tile while a key is held
N_GEMS = 12


class BurrowGame:
    TITLE = "Burrow"
    FPS = FPS
    KEYS = {"up": "move up (digs through earth)", "down": "move down (digs through earth)",
            "left": "move left (digs through earth)", "right": "move right (digs through earth)",
            "space": "drop a firecracker that blasts beetles next to you (only 3)"}
    ABOUT = ("Top-down digging game: you are a pink mole tunnelling through brown earth. Collect the blue gems, "
             "avoid the red beetles that crawl through your tunnels and the grey rocks that fall into tunnels.")

    def __init__(self, seed=0, countdown=3.0, time_limit=120.0, lives=3, render=True):
        self.rng = np.random.default_rng(seed + 31337)
        r = self.rng
        self.t = -countdown
        self.time_limit = time_limit
        self.events: list[dict] = []
        self.done, self.result = False, None
        self.grid = np.full((ROWS, COLS), EARTH, np.int8)
        self.grid[0:2, 8:12] = TUNNEL
        self.mx, self.my = 10, 1                   # mole tile
        self.fx, self.fy = float(self.mx), float(self.my)
        self.lives, self.gems, self.bangs = lives, 0, 3
        cells = [(y, x) for y in range(3, ROWS) for x in range(COLS)]
        r.shuffle(cells)
        for y, x in cells[:N_GEMS]:
            self.grid[y, x] = GEM
        for y, x in cells[N_GEMS:N_GEMS + 14]:
            self.grid[y, x] = ROCK
        self.beetles = []
        for k in range(3):                        # beetles start in small caves
            y, x = int(r.integers(6, ROWS - 1)), int(r.integers(1, COLS - 1))
            self.grid[y, max(0, x - 1):x + 2] = TUNNEL
            self.beetles.append({"x": x, "y": y, "fx": float(x), "fy": float(y), "t": 0.0, "alive": True})
        self.rocks: list[dict] = []
        self.move_t, self.inv, self.flash = 0.0, 0.0, 0.0
        self.prev_keys: set[str] = set()
        self.dug, self.tick = 0, 0
        self.top_time, self.bangs_used, self.deaths = 0.0, 0, 0
        self._surf = None
        if render:
            init_headless()

    def log(self, kind, **kw):
        self.events.append({"t": round(self.t, 2), "type": kind, **kw})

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
        self.inv = max(0.0, self.inv - DT)
        self.flash = max(0.0, self.flash - DT)
        self.move_t -= DT
        d = None
        for k, v in (("up", (0, -1)), ("down", (0, 1)), ("left", (-1, 0)), ("right", (1, 0))):
            if k in keys:
                d = v
        if d and self.move_t <= 0:
            nx, ny = self.mx + d[0], self.my + d[1]
            if 0 <= nx < COLS and 0 <= ny < ROWS and self.grid[ny, nx] != ROCK:
                if self.grid[ny, nx] == EARTH:
                    self.dug += 1
                if self.grid[ny, nx] == GEM:
                    self.gems += 1
                    self.log("gem", gems=self.gems)
                self.grid[ny, nx] = TUNNEL
                self.mx, self.my = nx, ny
                self.move_t = MOVE_T
        self.fx += (self.mx - self.fx) * 0.5
        self.fy += (self.my - self.fy) * 0.5
        if self.my < ROWS / 2:
            self.top_time += DT
        if "space" in pressed and self.bangs > 0:
            self.bangs -= 1
            self.bangs_used += 1
            self.flash = 0.3
            killed = 0
            for b in self.beetles:
                if b["alive"] and abs(b["x"] - self.mx) <= 2 and abs(b["y"] - self.my) <= 2:
                    b["alive"] = False
                    killed += 1
            self.log("bang", killed=killed, left=self.bangs)
        self._beetles()
        self._rocks()
        if self.gems >= N_GEMS:
            self._end("all_gems")
        if self.t >= self.time_limit:
            self._end("timeout")

    def _beetles(self):
        for b in self.beetles:
            if not b["alive"]:
                continue
            b["t"] -= DT
            if b["t"] <= 0:
                b["t"] = 0.42
                opts = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = b["x"] + dx, b["y"] + dy
                    if 0 <= nx < COLS and 0 <= ny < ROWS and self.grid[ny, nx] == TUNNEL:
                        opts.append((abs(nx - self.mx) + abs(ny - self.my) + self.rng.random() * 2.5, nx, ny))
                if opts:
                    _, b["x"], b["y"] = min(opts)
            b["fx"] += (b["x"] - b["fx"]) * 0.35
            b["fy"] += (b["y"] - b["fy"]) * 0.35
            if b["x"] == self.mx and b["y"] == self.my:
                self._hurt("beetle")

    def _rocks(self):
        for y in range(ROWS - 2, -1, -1):           # rocks above an open tunnel start falling
            for x in range(COLS):
                if self.grid[y, x] == ROCK and self.grid[y + 1, x] == TUNNEL and not (x == self.mx and y + 1 == self.my):
                    if not any(rk["x"] == x and rk["y"] == y for rk in self.rocks):
                        self.rocks.append({"x": x, "y": y, "wait": 0.9})
        for rk in self.rocks:
            if rk["wait"] > 0:
                rk["wait"] -= DT
                continue
            if rk.get("acc", 0) < 0.12:
                rk["acc"] = rk.get("acc", 0) + DT
                continue
            rk["acc"] = 0
            ny = rk["y"] + 1
            if ny < ROWS and self.grid[ny, rk["x"]] == TUNNEL:
                self.grid[rk["y"], rk["x"]] = TUNNEL
                self.grid[ny, rk["x"]] = ROCK
                rk["y"] = ny
                if rk["x"] == self.mx and ny == self.my:
                    self._hurt("rock")
                for b in self.beetles:
                    if b["alive"] and b["x"] == rk["x"] and b["y"] == ny:
                        b["alive"] = False
            else:
                rk["done"] = True
        self.rocks = [rk for rk in self.rocks if not rk.get("done")]

    def _hurt(self, cause):
        if self.inv > 0:
            return
        self.lives -= 1
        self.deaths += 1
        self.inv = 2.0
        self.log("hurt", cause=cause, lives=self.lives)
        self.mx, self.my = 10, 1                    # back to the start tunnel
        self.grid[1, 10] = TUNNEL
        if self.lives <= 0:
            self._end("out_of_lives")

    def _end(self, why):
        if self.done:
            return
        self.done = True
        self.result = {"why": why, "gems": self.gems, "lives": self.lives, "deaths": self.deaths, "dug": self.dug,
                       "bangs_used": self.bangs_used, "top_frac": round(self.top_time / max(self.t, 1e-6), 3),
                       "time": round(self.t, 2)}
        self.log("end", **self.result)

    def state(self):
        return {"t": self.t, "mx": self.mx, "my": self.my, "gems": self.gems, "lives": self.lives,
                "beetles": [(b["x"], b["y"]) for b in self.beetles if b["alive"]], "grid": self.grid.copy()}

    def trace(self):
        return {"x": self.mx, "y": self.my, "gems": self.gems, "lives": self.lives, "dug": self.dug,
                "top": self.my < ROWS / 2}

    def frame(self) -> np.ndarray:
        if self._surf is None:
            self._surf = pygame.Surface((W, H))
        s = self._surf
        s.fill((25, 18, 12) if self.flash <= 0 else (250, 230, 160))
        for y in range(ROWS):
            for x in range(COLS):
                v = self.grid[y, x]
                rx, ry = x * T, TOP + y * T
                if v == EARTH or v == GEM:
                    shade = 110 + ((x * 7 + y * 13) % 5) * 6
                    pygame.draw.rect(s, (shade, int(shade * 0.62), int(shade * 0.33)), (rx, ry, T, T))
                    pygame.draw.circle(s, (shade - 25, int((shade - 25) * 0.6), 30), (rx + 4 + (x * 3) % 8, ry + 5 + (y * 5) % 7), 1)
                if v == TUNNEL:
                    pygame.draw.rect(s, (45, 32, 22), (rx, ry, T, T))
                if v == GEM:
                    pts = [(rx + 8, ry + 2), (rx + 14, ry + 8), (rx + 8, ry + 14), (rx + 2, ry + 8)]
                    pygame.draw.polygon(s, (70, 170, 255), pts)
                    pygame.draw.polygon(s, (220, 240, 255), pts, 1)
        for rk_y in range(ROWS):
            for rk_x in range(COLS):
                if self.grid[rk_y, rk_x] == ROCK:
                    pygame.draw.circle(s, (140, 140, 150), (rk_x * T + 8, TOP + rk_y * T + 8), 7)
                    pygame.draw.circle(s, (95, 95, 105), (rk_x * T + 8, TOP + rk_y * T + 8), 7, 1)
        for b in self.beetles:
            if b["alive"]:
                cx, cy = int(b["fx"] * T + 8), int(TOP + b["fy"] * T + 8)
                pygame.draw.ellipse(s, (210, 40, 40), (cx - 6, cy - 5, 12, 10))
                pygame.draw.line(s, (20, 20, 20), (cx, cy - 5), (cx, cy + 5), 1)
                leg = 2 if self.tick % 6 < 3 else -2
                for sx in (-6, 6):
                    pygame.draw.line(s, (30, 30, 30), (cx + sx, cy - 2), (cx + sx * 1.5, cy - 2 + leg), 1)
        if self.inv <= 0 or self.tick % 4 < 2:
            cx, cy = int(self.fx * T + 8), int(TOP + self.fy * T + 8)
            pygame.draw.circle(s, (240, 150, 170), (cx, cy), 7)
            pygame.draw.circle(s, (255, 210, 220), (cx, cy + 2), 3)
            pygame.draw.circle(s, (20, 20, 20), (cx - 3, cy - 2), 1)
            pygame.draw.circle(s, (20, 20, 20), (cx + 3, cy - 2), 1)
        pygame.draw.rect(s, (30, 45, 30), (0, 0, W, TOP))
        s.blit(text(f"GEMS {self.gems}/{N_GEMS}", 11, (120, 200, 255)), (4, 1))
        s.blit(text(f"LIVES {self.lives}", 11, (255, 170, 190)), (110, 1))
        s.blit(text(f"BANGS {self.bangs}", 11, (255, 220, 120)), (180, 1))
        s.blit(text(f"TIME {max(0, int(self.time_limit - max(self.t, 0))):03d}", 11), (255, 1))
        if self.t < 0:
            s.blit(text(str(int(-self.t) + 1), 30, (255, 240, 80)), (W // 2 - 9, 90))
        if self.done and self.result:
            msg = {"all_gems": "ALL GEMS FOUND!", "out_of_lives": "GAME OVER", "timeout": "TIME UP"}.get(self.result["why"], "")
            s.blit(text(msg, 20), (W // 2 - 80, 100))
        return to_array(s)


GAME = BurrowGame

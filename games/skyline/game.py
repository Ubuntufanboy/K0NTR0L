"""Skyline Rush: an original pseudo-3D (chase camera) kart racer used to test K0NTR0L cold.

The view is behind your car like most 3D racers. 6 cars, 3 laps, item boxes give boost / missile / oil.
Keys: up accelerate, down brake, left/right steer, space use item.
HUD: POS n/6, LAP n/3, race time, speed, item slot. The judge reads only the privileged trace/events.
"""
from __future__ import annotations

import math

import numpy as np

from ..common import ORD, init_headless, pygame, text, to_array

FPS = 30
DT = 1 / FPS
W, H = 320, 240
SEG = 200.0                 # segment length (world units)
ROAD_W = 1000.0             # half road width
CAM_H = 1000.0
CAM_DEPTH = 0.84            # 1/tan(fov/2), fov ~ 100 deg
DRAW = 140                  # segments drawn
VMAX = 9000.0               # units / s
ACC = VMAX / 4.0
BRAKE = -VMAX
DECEL = -VMAX / 5.0
OFF_DECEL = -VMAX / 2.0
OFF_MAX = VMAX / 4.0
CENTRIFUGAL = 0.33
N_CARS = 6
LAPS = 3
ITEMS = ("boost", "missile", "oil")
CAR_COL = [(240, 240, 250), (230, 50, 60), (50, 110, 235), (250, 200, 40), (160, 70, 210), (40, 190, 180)]
CAR_NAMES = ["you", "red", "blue", "yellow", "purple", "teal"]


class Seg:
    __slots__ = ("curve", "y", "dark", "box", "decor")

    def __init__(self, curve, y, dark):
        self.curve, self.y, self.dark, self.box, self.decor = curve, y, dark, None, None


class Car:
    def __init__(self, cid, z, x, skill):
        self.cid, self.z, self.x, self.skill = cid, z, x, skill
        self.v, self.lap, self.item, self.spin, self.boost = 0.0, 0, None, 0.0, 0.0
        self.lane = x
        self.finished = None
        self.dist = z               # total distance (laps * L + z), for places
        self.steer = 0


class SkylineGame:
    TITLE = "Skyline Rush"
    FPS = FPS
    KEYS = {"up": "accelerate", "down": "brake", "left": "steer left", "right": "steer right",
            "space": "use the item you are holding (boost, missile or oil)"}
    ABOUT = ("3D kart race seen from behind your white car: 6 cars, 3 laps. Drive through the floating item boxes "
             "to get an item. POS shows your place, LAP the lap.")

    def __init__(self, seed=0, countdown=3.0, laps=LAPS, com_skill=(0.9, 1.0), time_limit=200.0, render=True):
        self.seed = seed
        self.rng = np.random.default_rng(seed + 4242)
        self.t = -countdown
        self.time_limit = time_limit
        self.laps = laps
        self.events: list[dict] = []
        self.done = False
        self.result = None
        self.finish_order: list[int] = []
        self.segs: list[Seg] = []
        self._build()
        self.L = len(self.segs) * SEG
        r = self.rng
        self.cars = []
        grid = list(range(N_CARS))                       # player starts last on the grid
        for slot in range(N_CARS):
            cid = (slot + 1) % N_CARS                   # slots 0..4 rivals, slot 5 the player
            z = self.L - 600.0 - slot * 520.0
            x = -0.45 if slot % 2 == 0 else 0.45
            car = Car(cid, z, x, 1.0 if cid == 0 else float(r.uniform(*com_skill)))
            car.lap = 0
            car.dist = z - self.L
            self.cars.append(car)
        self.cars.sort(key=lambda c: c.cid)
        self.me = self.cars[0]
        self.oils: list[list[float]] = []               # [z, x, ttl]
        self.missiles: list[dict] = []
        self.prev_keys: set[str] = set()
        self.tick = 0
        self.bg_off = 0.0
        self.offroad_t, self.item_uses, self.boxes_got = 0.0, 0, 0
        self._surf = None
        if render:
            init_headless()

    # ------------------------------------------------------------------ track
    def _build(self):
        r = self.rng
        y = 0.0

        def add(n, curve, dy):
            nonlocal y
            for i in range(n):
                k = i / max(n - 1, 1)
                ease = math.sin(k * math.pi)             # ease curve in/out
                y += dy * math.sin(k * math.pi * 2) * 0.5
                self.segs.append(Seg(curve * ease, y, (len(self.segs) // 3) % 2 == 0))

        add(40, 0, 0)
        while len(self.segs) < 1100:
            kind = r.choice(["straight", "curve", "curve", "s", "hill"])
            n = int(r.integers(40, 90))
            if kind == "straight":
                add(n, 0, 0)
            elif kind == "curve":
                add(n, float(r.choice([-1, 1]) * r.uniform(2.0, 5.5)), 0)
            elif kind == "s":
                c = float(r.choice([-1, 1]) * r.uniform(2.0, 4.0))
                add(n // 2, c, 0)
                add(n // 2, -c, 0)
            else:
                add(n, float(r.uniform(-2, 2)), float(r.choice([-1, 1]) * r.uniform(15, 35)))
        # flatten the end back to y=0 for a smooth loop
        dy = -self.segs[-1].y
        for i in range(60):
            self.segs.append(Seg(0.0, self.segs[-1].y + dy / 60, (len(self.segs) // 3) % 2 == 0))
        # item box rows and roadside decor
        n = len(self.segs)
        for frac in (0.17, 0.42, 0.67, 0.9):
            i = int(frac * n)
            self.segs[i].box = [[-0.55, 0.0], [0.0, 0.0], [0.55, 0.0]]      # [x, respawn timer]
        for i in range(0, n, 8):
            if r.random() < 0.7:
                self.segs[i].decor = (float(r.choice([-1, 1]) * r.uniform(1.4, 2.6)), int(r.integers(0, 3)))

    def seg_at(self, z):
        return self.segs[int(z // SEG) % len(self.segs)]

    def log(self, kind, **kw):
        self.events.append({"t": round(self.t, 2), "type": kind, **kw})

    def places(self):
        fin = {cid: i for i, cid in enumerate(self.finish_order)}
        ranked = sorted(self.cars, key=lambda c: (0, fin[c.cid]) if c.cid in fin else (1, -c.dist))
        return {c.cid: i + 1 for i, c in enumerate(ranked)}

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
        places = self.places()
        for car in self.cars:
            if car.cid == 0:
                self._drive_player(car, keys, pressed, places)
            else:
                self._drive_ai(car, places)
        self._items_update()
        self._collide()
        if self.t > self.time_limit:
            self._end("timeout")

    def _advance(self, car, dz):
        car.z += dz
        car.dist += dz
        if car.z >= self.L:
            car.z -= self.L
            car.lap += 1
            if car.cid == 0:
                self.log("lap", lap=car.lap)
            if car.lap > self.laps and car.finished is None:
                car.finished = self.t
                self.finish_order.append(car.cid)
                self.log("finish", car=CAR_NAMES[car.cid], place=len(self.finish_order))
                if car.cid == 0:
                    self._end("finished")

    def _physics(self, car, accel, brake, steer, vmax):
        seg = self.seg_at(car.z)
        spd = car.v / VMAX
        if car.spin > 0:
            car.spin -= DT
            car.v += (DECEL * 2) * DT
            steer = 0
        elif accel:
            car.v += ACC * DT
        elif brake:
            car.v += BRAKE * DT
        else:
            car.v += DECEL * DT
        car.x += steer * DT * 2.2 * min(1.0, spd * 1.4 + 0.15)
        car.x -= DT * spd * seg.curve * CENTRIFUGAL
        off = abs(car.x) > 1.0
        if off and car.v > OFF_MAX:
            car.v += OFF_DECEL * DT
        if car.boost > 0:
            car.boost -= DT
            vmax *= 1.45
            car.v += ACC * 1.5 * DT
        car.v = max(0.0, min(car.v, vmax))
        car.x = max(-2.2, min(2.2, car.x))
        return off

    def _drive_player(self, car, keys, pressed, places):
        if car.finished is not None:
            return
        steer = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        off = self._physics(car, "up" in keys, "down" in keys, steer, VMAX)
        if off:
            self.offroad_t += DT
        self._advance(car, car.v * DT)
        if "space" in pressed and car.item and car.spin <= 0:
            self._use(car, car.item)
        self._pickup(car)
        self.bg_off += self.seg_at(car.z).curve * car.v / VMAX * DT * 6

    def _drive_ai(self, car, places):
        seg = self.seg_at(car.z)
        if self.rng.random() < 0.006:
            car.lane = float(self.rng.uniform(-0.6, 0.6))
        # look ahead for the player / boxes / oil to dodge
        tx = car.lane
        for o in self.oils:
            dz = (o[0] - car.z) % self.L
            if dz < 1500 and abs(o[1] - car.x) < 0.35:
                tx = car.x + (0.5 if o[1] < car.x else -0.5)
        tx -= seg.curve * 0.06
        steer = max(-1, min(1, (tx - car.x) * 3.0))
        lead = max(c.dist for c in self.cars)
        band = 1.05 if lead - car.dist > self.L * 0.25 else 1.0
        if car.finished is not None:
            band = 0.6
        vmax = VMAX * car.skill * band
        self._physics(car, car.v < vmax, False, steer, vmax)
        self._advance(car, car.v * DT)
        self._pickup(car)
        if car.item and car.spin <= 0 and self.rng.random() < 0.01:
            if car.item == "missile":
                me = self.me
                gap = me.dist - car.dist
                if 0 < gap < 6000:
                    self._use(car, "missile")
            else:
                self._use(car, car.item)

    def _pickup(self, car):
        seg = self.seg_at(car.z)
        if not seg.box:
            return
        for b in seg.box:
            if b[1] <= 0 and abs(b[0] - car.x) < 0.22:
                b[1] = 4.0
                if car.item is None:
                    roll = self.rng.random()
                    car.item = "boost" if roll < 0.4 else ("missile" if roll < 0.75 else "oil")
                    if car.cid == 0:
                        self.boxes_got += 1
                        self.log("item_get", item=car.item)

    def _use(self, car, item):
        car.item = None
        if car.cid == 0:
            self.item_uses += 1
            self.log("item_use", item=item)
        if item == "boost":
            car.boost = 1.6
        elif item == "oil":
            self.oils.append([(car.z - 300) % self.L, car.x, 25.0, car.cid])
        elif item == "missile":
            ahead = [c for c in self.cars if c is not car and 0 < c.dist - car.dist < 9000 and c.finished is None]
            if ahead:
                target = min(ahead, key=lambda c: c.dist - car.dist)
                self.missiles.append({"z": car.z + 200, "dist": car.dist + 200, "x": car.x, "owner": car.cid,
                                      "target": target.cid})

    def _items_update(self):
        for seg in (s for s in self.segs if s.box):
            for b in seg.box:
                b[1] = max(0.0, b[1] - DT)
        for o in self.oils:
            o[2] -= DT
            for c in self.cars:
                dz = (c.z - o[0]) % self.L
                if (dz < 120 or dz > self.L - 40) and abs(c.x - o[1]) < 0.25 and c.spin <= 0:
                    c.spin = 1.0
                    o[2] = 0
                    self.log("oil_hit", car=CAR_NAMES[c.cid], owner=CAR_NAMES[o[3]])
        self.oils = [o for o in self.oils if o[2] > 0]
        for m in self.missiles:
            tgt = self.cars[m["target"]]
            m["dist"] += VMAX * 2.0 * DT
            m["z"] = (m["z"] + VMAX * 2.0 * DT) % self.L
            m["x"] += (tgt.x - m["x"]) * 0.2
            if m["dist"] >= tgt.dist:
                m["done"] = True
                if tgt.boost <= 0:
                    tgt.spin = 1.4
                    self.log("missile_hit", car=CAR_NAMES[tgt.cid], owner=CAR_NAMES[m["owner"]])
        self.missiles = [m for m in self.missiles if not m.get("done")]

    def _collide(self):
        for a in self.cars:
            for b in self.cars:
                if a is b or a.cid > b.cid:
                    continue
                dz = b.dist - a.dist
                if abs(dz) < 260 and abs(a.x - b.x) < 0.32:
                    back, front = (a, b) if dz > 0 else (b, a)
                    if back.v > front.v:
                        back.v = front.v * 0.9
                        back.x += 0.06 if back.x > front.x else -0.06
                        if 0 in (a.cid, b.cid):
                            self.log("bump", other=CAR_NAMES[b.cid if a.cid == 0 else a.cid])

    def _end(self, why):
        if self.done:
            return
        self.done = True
        pl = self.places()
        self.result = {"why": why, "place": pl[0], "time": round(self.t, 2), "item_uses": self.item_uses,
                       "boxes": self.boxes_got, "offroad_frac": round(self.offroad_t / max(self.t, 1e-6), 3)}
        self.log("end", **self.result)

    # ------------------------------------------------------------------ privileged views
    def state(self):
        pl = self.places()
        return {"t": self.t, "L": self.L, "laps": self.laps,
                "cars": [{"cid": c.cid, "z": c.z, "x": c.x, "v": c.v, "lap": c.lap, "dist": c.dist, "item": c.item,
                          "spin": c.spin, "boost": c.boost, "place": pl[c.cid], "finished": c.finished}
                         for c in self.cars],
                "oils": [list(o) for o in self.oils], "missiles": [dict(m) for m in self.missiles]}

    def trace(self):
        me = self.me
        return {"place": self.places()[0], "lap": me.lap, "x": round(me.x, 2), "v": round(me.v / VMAX, 2),
                "item": me.item, "offroad": abs(me.x) > 1.0, "spin": me.spin > 0, "boost": me.boost > 0}

    # ------------------------------------------------------------------ rendering
    def _project(self, wx, wy, wz, cx, cy, cz):
        dz = wz - cz
        if dz <= 1:
            return None
        sc = CAM_DEPTH / dz
        return (W / 2 + sc * (wx - cx) * W / 2, H / 2 - sc * (wy - cy) * H / 2, sc * ROAD_W * W / 2, sc)

    def frame(self) -> np.ndarray:
        if self._surf is None:
            self._surf = pygame.Surface((W, H))
        s = self._surf
        me = self.me
        self._drawn = []                        # (noun, box) for offline grounding labels
        if getattr(self, "_mask", None) is None:
            self._mask = pygame.Surface((W, H))
        self._mask.fill((0, 0, 0))
        # sky + mountains
        for i in range(0, H // 2 + 20, 4):
            k = i / (H / 2 + 20)
            pygame.draw.rect(s, (int(250 - 90 * k), int(130 + 40 * k), int(90 + 120 * k)), (0, i, W, 4))
        pygame.draw.circle(s, (255, 230, 150), (int(W * 0.7 - self.bg_off * 2) % (W + 60) - 30, 60), 22)
        for i in range(-1, 5):
            mx = int(i * 110 - (self.bg_off * 8) % 110)
            pygame.draw.polygon(s, (110, 70, 120), [(mx, 125), (mx + 55, 70 + (i % 3) * 12), (mx + 110, 125)])
        n = len(self.segs)
        base_i = int(me.z // SEG)
        base = self.segs[base_i % n]
        frac = (me.z % SEG) / SEG
        cam_y = CAM_H + (base.y + (self.segs[(base_i + 1) % n].y - base.y) * frac)
        cam_x = me.x * ROAD_W
        dx = -base.curve * frac
        x = 0.0
        maxy = H
        proj = []
        for k in range(DRAW):
            i = (base_i + k) % n
            seg = self.segs[i]
            z1 = (base_i + k) * SEG
            z2 = z1 + SEG
            p1 = self._project(x, seg.y, z1, cam_x, cam_y, me.z + (0 if k else 0) - 0)
            x += dx
            dx += seg.curve
            nxt = self.segs[(i + 1) % n]
            p2 = self._project(x, nxt.y, z2, cam_x, cam_y, me.z)
            proj.append((seg, p1, p2, maxy))
            if p1 is None or p2 is None or p2[1] >= maxy:
                continue
            y1, y2 = min(p1[1], H), p2[1]
            grass = (60, 160, 70) if seg.dark else (75, 180, 85)
            rumble = (220, 50, 50) if seg.dark else (245, 245, 245)
            road = (105, 105, 110) if seg.dark else (115, 115, 120)
            pygame.draw.rect(s, grass, (0, int(y2), W, int(y1 - y2) + 1))
            x1, w1, x2, w2 = p1[0], p1[2], p2[0], p2[2]
            r1, r2 = w1 * 0.12, w2 * 0.12
            pygame.draw.polygon(s, rumble, [(x1 - w1 - r1, y1), (x1 + w1 + r1, y1), (x2 + w2 + r2, y2), (x2 - w2 - r2, y2)])
            pygame.draw.polygon(s, road, [(x1 - w1, y1), (x1 + w1, y1), (x2 + w2, y2), (x2 - w2, y2)])
            pygame.draw.polygon(self._mask, (255, 255, 255), [(x1 - w1, y1), (x1 + w1, y1), (x2 + w2, y2), (x2 - w2, y2)])
            if seg.dark:
                l1, l2 = w1 * 0.03, w2 * 0.03
                for lx in (-1 / 3, 1 / 3):
                    pygame.draw.polygon(s, (240, 240, 240), [(x1 + lx * 2 * w1 - l1, y1), (x1 + lx * 2 * w1 + l1, y1),
                                                             (x2 + lx * 2 * w2 + l2, y2), (x2 + lx * 2 * w2 - l2, y2)])
            maxy = y2
        # sprites, far to near
        sprites = []
        for k, (seg, p1, p2, clip) in enumerate(proj):
            if p1 is None:
                continue
            i = (base_i + k) % n
            if seg.decor:
                sprites.append((k, "decor", seg.decor, p1, clip))
            if seg.box:
                for b in seg.box:
                    if b[1] <= 0:
                        sprites.append((k, "box", b[0], p1, clip))
        for c in self.cars:
            if c is me:
                continue
            dz = (c.z - me.z) % self.L
            k = int(dz // SEG)
            if 0 < dz < DRAW * SEG * 0.9 and k < len(proj) and proj[k][1] is not None:
                sprites.append((k, "car", c, proj[k][1], proj[k][3]))
        for o in self.oils:
            dz = (o[0] - me.z) % self.L
            k = int(dz // SEG)
            if 0 < dz < DRAW * SEG * 0.9 and k < len(proj) and proj[k][1] is not None:
                sprites.append((k, "oil", o[1], proj[k][1], proj[k][3]))
        for m in self.missiles:
            dz = (m["z"] - me.z) % self.L
            k = int(dz // SEG)
            if 0 < dz < DRAW * SEG * 0.9 and k < len(proj) and proj[k][1] is not None:
                sprites.append((k, "missile", m["x"], proj[k][1], proj[k][3]))
        for k, kind, obj, p, clip in sorted(sprites, key=lambda q: -q[0]):
            px, py, pw, sc = p
            if kind == "decor":
                ox, typ = obj
                sx = px + ox * pw
                hgt = pw * (1.2 if typ else 0.9)
                if py - hgt < clip:
                    if typ == 0:
                        pygame.draw.rect(s, (90, 60, 30), (sx - pw * 0.04, py - hgt * 0.4, pw * 0.08 + 1, hgt * 0.4))
                        pygame.draw.circle(s, (30, 110, 50), (int(sx), int(py - hgt * 0.6)), max(1, int(pw * 0.25)))
                    else:
                        pygame.draw.rect(s, (200, 200, 210), (sx - pw * 0.02, py - hgt, pw * 0.04 + 1, hgt))
                        pygame.draw.rect(s, (240, 200, 60), (sx - pw * 0.15, py - hgt, pw * 0.3 + 1, hgt * 0.15 + 1))
            elif kind == "box":
                sx, sz = px + obj * pw, max(2, pw * 0.22)
                if py - sz * 1.6 < clip:
                    col = pygame.Color(0)
                    col.hsva = ((self.tick * 10) % 360, 70, 100, 100)
                    pygame.draw.rect(s, col, (sx - sz / 2, py - sz * 1.6, sz, sz))
                    self._drawn.append(("an item box", (sx - sz / 2, py - sz * 1.6, sx + sz / 2, py - sz * 0.6)))
                    pygame.draw.rect(s, (255, 255, 255), (sx - sz / 2, py - sz * 1.6, sz, sz), max(1, int(sz / 8)))
                    if sz > 10:
                        s.blit(text("?", int(sz * 0.7), (255, 255, 255)), (sx - sz * 0.18, py - sz * 1.55))
            elif kind == "oil":
                sx, sz = px + obj * pw, max(2, pw * 0.3)
                pygame.draw.ellipse(s, (20, 15, 30), (sx - sz / 2, py - sz * 0.25, sz, sz * 0.3))
                self._drawn.append(("oil", (sx - sz / 2, py - sz * 0.25, sx + sz / 2, py + sz * 0.05)))
            elif kind == "missile":
                sx, sz = px + obj * pw, max(2, pw * 0.12)
                pygame.draw.ellipse(s, (255, 60, 40), (sx - sz / 2, py - sz * 1.2, sz, sz))
            else:
                c = obj
                frac_c = ((c.z - me.z) % SEG) / SEG
                sx = px + c.x * pw
                self._draw_car(s, sx, py, pw * 0.42, CAR_COL[c.cid], c.spin > 0, clip)
                if pw * 0.42 >= 2 and py - pw * 0.42 * 0.55 <= clip:
                    self._drawn.append(("a car", (sx - pw * 0.21, py - pw * 0.42 * 0.85 * 0.55, sx + pw * 0.21, py)))
        # player car
        steer = (1 if "right" in self.prev_keys else 0) - (1 if "left" in self.prev_keys else 0)
        bounce = 1 if (me.v > 100 and self.tick % 4 < 2) else 0
        self._draw_car(s, W / 2 + steer * 3, H - 8 - bounce, 46, CAR_COL[0], me.spin > 0, H, me.boost > 0)
        self._drawn.append(("the player", (W / 2 + steer * 3 - 23, H - 8 - bounce - 22, W / 2 + steer * 3 + 23, H - 8 - bounce)))
        self.road_mask = pygame.surfarray.array_red(self._mask).T > 0
        self._hud(s)
        return to_array(s)

    def _draw_car(self, s, cx, by, w, col, spin, clip, boost=False):
        if w < 2:
            return
        h = w * 0.55
        if by - h > clip:
            return
        if spin:
            a = (self.tick * 0.8) % (2 * math.pi)
            w = w * (0.6 + 0.4 * abs(math.cos(a)))
        pygame.draw.rect(s, (25, 25, 25), (cx - w / 2, by - h * 0.35, w * 0.22, h * 0.35))
        pygame.draw.rect(s, (25, 25, 25), (cx + w / 2 - w * 0.22, by - h * 0.35, w * 0.22, h * 0.35))
        pygame.draw.polygon(s, col, [(cx - w * 0.45, by - h * 0.2), (cx + w * 0.45, by - h * 0.2),
                                     (cx + w * 0.32, by - h * 0.85), (cx - w * 0.32, by - h * 0.85)])
        pygame.draw.rect(s, (40, 40, 60), (cx - w * 0.22, by - h * 0.8, w * 0.44, h * 0.25))
        pygame.draw.rect(s, (255, 60, 60), (cx - w * 0.42, by - h * 0.38, w * 0.12, h * 0.1))
        pygame.draw.rect(s, (255, 60, 60), (cx + w * 0.30, by - h * 0.38, w * 0.12, h * 0.1))
        if boost:
            pygame.draw.circle(s, (255, 160, 30), (int(cx - w * 0.2), int(by - h * 0.15)), max(2, int(w * 0.08)))
            pygame.draw.circle(s, (255, 160, 30), (int(cx + w * 0.2), int(by - h * 0.15)), max(2, int(w * 0.08)))

    def _hud(self, s):
        me = self.me
        pl = self.places()[0]
        s.blit(text(f"POS {pl}/{N_CARS}", 18, (255, 230, 80)), (5, 3))
        s.blit(text(f"LAP {min(max(me.lap, 1), self.laps)}/{self.laps}", 13), (5, 25))
        t = max(0.0, self.t)
        s.blit(text(f"{int(t // 60)}:{t % 60:04.1f}", 13), (W - 52, 4))
        s.blit(text(f"{int(me.v / VMAX * 180)} km/h", 12), (W - 62, H - 18))
        pygame.draw.rect(s, (30, 30, 40), (W - 60, 24, 54, 24))
        pygame.draw.rect(s, (230, 230, 230), (W - 60, 24, 54, 24), 1)
        if me.item:
            col = {"boost": (255, 160, 30), "missile": (255, 70, 60), "oil": (150, 110, 220)}[me.item]
            s.blit(text(me.item.upper(), 11, col), (W - 57, 30))
        if self.t < 0:
            s.blit(text(str(int(-self.t) + 1), 34, (255, 240, 80)), (W // 2 - 10, 70))
        elif self.t < 1.0:
            s.blit(text("GO!", 34, (120, 255, 120)), (W // 2 - 30, 70))
        if self.done and self.result and self.result["why"] == "finished":
            s.blit(text(f"FINISHED {ORD[self.result['place']]}", 22), (W // 2 - 80, 90))


GAME = SkylineGame

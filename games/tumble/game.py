"""Turbo Tumble: an original top-down kart racer used as K0NTR0L's test game.

The game is the only place that knows the true state. It exposes:
  * step(buttons)  -> advance one tick (1/30 s) given the player's controller buttons
  * frame()        -> HxWx3 uint8 screen (what a human / K0NTR0L sees)
  * state()        -> privileged dict, used ONLY by the offline labeller and the eval judge
  * events         -> privileged event log for the judge

Controller buttons (like a gamepad): left, right, accel, brake, item.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

FPS = 30
DT = 1.0 / FPS
N_CARS = 6
LAPS = 3

TRACK_W = 96.0      # world px
VMAX = 230.0        # px/s on asphalt
ACC = 170.0
BRAKE = 380.0
DRAG = 70.0
GRASS_F = 0.45
TURN = 2.9          # rad/s at low speed
TURN_HI = 0.40      # fraction of turn rate lost at VMAX
CAR_L, CAR_W = 22.0, 12.0
SPIN_T = 1.3
BOOST_T = 1.5
BOOST_F = 1.55
SHIELD_T = 6.0
ROCKET_V = 400.0
ITEMS = ("boost", "oil", "rocket", "shield")

FRAME_W, FRAME_H = 256, 256
HUD_H = 32
STRIP_W = 24
VIEW_W, VIEW_H = FRAME_W - STRIP_W, FRAME_H - HUD_H
ANCHOR = (VIEW_W // 2, 158)   # where the player's car sits in the view
ZOOM = 0.62

CAR_COLORS = [
    (250, 250, 250),  # player: white
    (230, 60, 60),    # red
    (60, 120, 240),   # blue
    (250, 200, 40),   # yellow
    (170, 80, 220),   # purple
    (40, 200, 200),   # teal
]
CAR_NAMES = ["you", "red", "blue", "yellow", "purple", "teal"]
ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}


_TEXT_CACHE: dict = {}


def text_surface(txt: str, size: int, color) -> "pygame.Surface":
    """Render text with Pillow's bundled font (pygame.font is broken on Python 3.14); cached."""
    key = (txt, size, tuple(color))
    surf = _TEXT_CACHE.get(key)
    if surf is None:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default(size=size)
        x0, y0, x1, y1 = font.getbbox(txt)
        img = Image.new("RGBA", (x1 + 2, y1 + 2), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((0, 0), txt, font=font, fill=tuple(color) + (255,))
        surf = pygame.image.frombytes(img.tobytes(), img.size, "RGBA").convert_alpha() if pygame.display.get_surface() \
            else pygame.image.frombytes(img.tobytes(), img.size, "RGBA")
        _TEXT_CACHE[key] = surf
    return surf


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------------------------- track
class Track:
    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        for _ in range(200):
            pts = self._gen(rng)
            if pts is not None:
                break
        else:
            raise RuntimeError("could not generate a track")
        self.pts = pts                                   # (n,2) uniformly spaced centerline
        self.n = len(pts)
        d = np.roll(pts, -1, axis=0) - pts
        self.seg = np.linalg.norm(d, axis=1)
        self.spacing = float(self.seg.mean())
        self.length = float(self.seg.sum())
        self.tan = d / self.seg[:, None]
        self.nrm = np.stack([-self.tan[:, 1], self.tan[:, 0]], axis=1)   # right-hand normal (y down)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg)[:-1]])
        ang = np.arctan2(self.tan[:, 1], self.tan[:, 0])
        dang = np.array([wrap(a) for a in (np.roll(ang, -1) - ang)])
        self.curv = np.abs(dang) / self.seg                                # unsigned curvature
        self.signed_curv = dang / self.seg
        self.box_rows = [0.17, 0.50, 0.80]                                # fractions of a lap

    @staticmethod
    def _gen(rng):
        n0 = 900
        th = np.linspace(0, 2 * np.pi, n0, endpoint=False)
        r0 = rng.uniform(560, 720)
        r = np.ones_like(th)
        for k in range(2, 6):
            r += rng.uniform(0.0, 0.24 / (k - 0.8)) * np.sin(k * th + rng.uniform(0, 2 * np.pi))
        if r.min() < 0.45:
            return None
        sx, sy = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)
        x = r0 * r * np.cos(th) * sx
        y = r0 * r * np.sin(th) * sy
        pts = np.stack([x, y], axis=1)
        # resample uniformly (8 px)
        d = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)
        s = np.concatenate([[0], np.cumsum(d)])
        L = s[-1]
        m = int(L // 8)
        ss = np.linspace(0, L, m, endpoint=False)
        closed = np.vstack([pts, pts[:1]])
        rx = np.interp(ss, s, closed[:, 0])
        ry = np.interp(ss, s, closed[:, 1])
        pts = np.stack([rx, ry], axis=1)
        if rng.random() < 0.5:                      # random driving direction (balances left/right turns)
            pts = pts[::-1].copy()
        # validity: curvature radius and no near self-overlap
        t = np.roll(pts, -1, 0) - pts
        ang = np.arctan2(t[:, 1], t[:, 0])
        dang = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)
        k = dang / 8.0
        ksm = np.convolve(np.r_[k[-3:], k, k[:3]], np.ones(7) / 7, "valid")
        if ksm.max() > 1 / 75.0:
            return None
        sub = pts[::4]
        D = np.linalg.norm(sub[:, None] - sub[None], axis=2)
        idx = np.arange(len(sub))
        gap = np.abs(idx[:, None] - idx[None])
        gap = np.minimum(gap, len(sub) - gap)
        if (D[gap > 30] < TRACK_W * 2.2).any():
            return None
        return pts

    def point(self, s: float) -> np.ndarray:
        s %= self.length
        i = int(s / self.spacing) % self.n
        f = (s - self.s[i]) / self.seg[i]
        return self.pts[i] * (1 - f) + self.pts[(i + 1) % self.n] * f

    def index(self, s: float) -> int:
        return int((s % self.length) / self.spacing) % self.n

    def locate(self, p: np.ndarray, hint: int, window: int = 25):
        """Nearest centerline index near `hint`; returns (idx, s, lateral offset)."""
        ids = (hint + np.arange(-window, window + 1)) % self.n
        d = self.pts[ids] - p
        j = ids[int(np.argmin((d * d).sum(1)))]
        v = p - self.pts[j]
        along = float(v @ self.tan[j])
        lat = float(v @ self.nrm[j])
        return int(j), float(self.s[j] + along), lat

    def max_curv_ahead(self, s: float, dist: float) -> float:
        i0 = self.index(s)
        m = max(1, int(dist / self.spacing))
        ids = (i0 + np.arange(m)) % self.n
        return float(self.curv[ids].max())


# --------------------------------------------------------------------------------------------- entities
@dataclass
class Car:
    cid: int
    pos: np.ndarray
    heading: float
    v: float = 0.0
    idx: int = 0
    s: float = 0.0
    lat: float = 0.0
    lap: int = 0
    finished: float | None = None
    item: str | None = None
    item_t: float = 0.0          # time the current item has been held
    spin: float = 0.0
    boost: float = 0.0
    shield: float = 0.0
    skill: float = 1.0
    lane: float = 0.0
    lane_target: float = 0.0
    item_delay: float = 0.0
    offtrack: bool = False
    band: float = 1.0
    prev_item_btn: bool = False
    spin_vis: float = 0.0

    def progress(self, L: float) -> float:
        return (self.lap - 1) * L + self.s


@dataclass
class Oil:
    pos: np.ndarray
    owner: int
    t: float = 0.0


@dataclass
class Rocket:
    pos: np.ndarray
    heading: float
    owner: int
    target: int | None
    t: float = 0.0


@dataclass
class Box:
    pos: np.ndarray
    respawn: float = 0.0


@dataclass
class Style:
    """Parameters for the built-in driving AI (used by COMs and for expert demos)."""
    speed: float = 1.0     # fraction of top speed
    lane: float = 0.0      # -1 (left edge) .. +1 (right edge)
    seek_boxes: bool = True


# --------------------------------------------------------------------------------------------- game
class TumbleGame:
    def __init__(self, seed: int = 0, n_cars: int = N_CARS, laps: int = LAPS, com_skill=(0.83, 0.95),
                 render: bool = True, time_limit: float = 240.0, countdown: float = 0.0):
        self.seed = seed
        self.rng = np.random.default_rng(seed + 1000)
        self.track = Track(seed)
        self.laps = laps
        self.t = -countdown
        self.tick = 0
        self.time_limit = time_limit
        self.events: list[dict] = []
        self.oils: list[Oil] = []
        self.rockets: list[Rocket] = []
        self.done = False
        self.finish_order: list[int] = []
        self._last_bump: dict[int, float] = {}
        tr = self.track
        # starting grid: two columns behind the start line
        self.cars: list[Car] = []
        order = list(range(n_cars))
        self.rng.shuffle(order)
        for slot, cid in enumerate(order):
            s = -30.0 - 26.0 * slot
            side = -1 if slot % 2 == 0 else 1
            p = tr.point(s) + tr.nrm[tr.index(s)] * side * TRACK_W * 0.22
            h = math.atan2(tr.tan[tr.index(s)][1], tr.tan[tr.index(s)][0])
            car = Car(cid=cid, pos=p.astype(float), heading=h)
            car.idx, car.s, car.lat = tr.locate(car.pos, tr.index(s), window=tr.n // 2)
            car.lap = 0 if car.s > tr.length / 2 else 1     # behind the start line -> lap 0
            if cid > 0:
                car.skill = float(self.rng.uniform(*com_skill))
                car.lane = car.lane_target = float(self.rng.uniform(-0.6, 0.6))
            self.cars.append(car)
        self.cars.sort(key=lambda c: c.cid)
        self.boxes: list[Box] = []
        for f in tr.box_rows:
            s = f * tr.length
            for off in (-0.3, 0.0, 0.3):
                self.boxes.append(Box(pos=tr.point(s) + tr.nrm[tr.index(s)] * off * TRACK_W))
        self.player_style = Style()
        self._render_ready = False
        if render:
            self._init_render()

    # ----------------------------------------------------------------------------- helpers
    def places(self) -> dict[int, int]:
        L = self.track.length
        fin = {cid: i for i, cid in enumerate(self.finish_order)}

        def key(c: Car):
            if c.cid in fin:
                return (0, fin[c.cid])
            return (1, -c.progress(L))

        ranked = sorted(self.cars, key=key)
        return {c.cid: i + 1 for i, c in enumerate(ranked)}

    def log(self, kind: str, **kw):
        self.events.append({"t": round(self.t, 2), "type": kind, **kw})

    # ----------------------------------------------------------------------------- built-in AI
    def ai_buttons(self, car: Car, style: Style) -> dict:
        tr = self.track
        v = car.v
        lane = style.lane
        # steer toward an item box row if we have no item
        if style.seek_boxes and car.item is None:
            for f in tr.box_rows:
                ds = (f * tr.length - car.s) % tr.length
                if 40 < ds < 220:
                    lane = min((-0.62, 0.0, 0.62), key=lambda x: abs(x - style.lane))
                    break
        look = 38 + 0.42 * v
        ts = car.s + look
        target = tr.point(ts) + tr.nrm[tr.index(ts)] * lane * TRACK_W * 0.5
        d = target - car.pos
        err = wrap(math.atan2(d[1], d[0]) - car.heading)
        steer = 1 if err > 0.05 else (-1 if err < -0.05 else 0)
        kmax = tr.max_curv_ahead(car.s, 60 + 0.9 * v)
        v_curve = 0.9 * TURN / (kmax + TURN * TURN_HI / VMAX + 1e-6)
        vt = min(style.speed * VMAX * car.skill * (car.band if car.cid else 1.0), v_curve)
        if car.offtrack:
            vt = min(vt, VMAX * GRASS_F)
        thr = 1 if v < vt - 4 else (-1 if v > vt + 22 else 0)
        return {"left": steer < 0, "right": steer > 0, "accel": thr > 0, "brake": thr < 0, "item": False}

    def com_item(self, car: Car, places: dict[int, int]) -> bool:
        if car.item is None or car.item_t < car.item_delay:
            return False
        L = self.track.length
        me = car.progress(L)
        if car.item in ("boost", "shield"):
            return car.item != "boost" or self.track.max_curv_ahead(car.s, 200) < 1 / 300
        if car.item == "oil":
            behind = [me - c.progress(L) for c in self.cars if c is not car and 0 < me - c.progress(L) < 140]
            return bool(behind) or car.item_t > 9
        if car.item == "rocket":
            ahead = [c.progress(L) - me for c in self.cars if c is not car and 0 < c.progress(L) - me < 450]
            return bool(ahead) or car.item_t > 7
        return False

    # ----------------------------------------------------------------------------- simulation
    def step(self, player_buttons: dict | None = None, player_ai: Style | None = None):
        """Advance one tick. player_buttons drives car 0; player_ai (expert) overrides if given."""
        if self.done:
            return
        tr = self.track
        places = self.places()
        racing = self.t >= 0.0
        for car in self.cars:
            if car.cid == 0:
                if player_ai is not None:
                    b = self.ai_buttons(car, player_ai)
                    b["item"] = self.com_item(car, places)
                else:
                    b = player_buttons or {}
            else:
                if car.finished is not None:
                    b = self.ai_buttons(car, Style(speed=0.6, lane=car.lane, seek_boxes=False))
                else:
                    car.lane += (car.lane_target - car.lane) * 0.02
                    if self.rng.random() < 0.004:
                        car.lane_target = float(self.rng.uniform(-0.6, 0.6))
                    b = self.ai_buttons(car, Style(speed=1.0, lane=car.lane))
                    b["item"] = self.com_item(car, places)
            if racing:
                self._drive(car, b, places)
        if racing:
            self._items()
            self._collide()
            places = self.places()
            # mild rubber band: COMs far behind the leader get a little extra speed
            lead = max(c.progress(tr.length) for c in self.cars)
            for c in self.cars:
                if c.cid != 0:
                    gap = lead - c.progress(tr.length)
                    c.band = 1.06 if gap > tr.length * 0.2 else (1.03 if gap > tr.length * 0.08 else 1.0)
        self.t += DT
        self.tick += 1
        if self.t > self.time_limit:
            self._end("timeout")

    def _drive(self, car: Car, b: dict, places: dict[int, int]):
        tr = self.track
        steer = (1 if b.get("right") else 0) - (1 if b.get("left") else 0)
        if car.finished is None and car.cid == 0 and b.get("item") and not car.prev_item_btn:
            self._use_item(car, places)
        elif car.cid != 0 and b.get("item"):
            self._use_item(car, places)
        if car.cid == 0:
            car.prev_item_btn = bool(b.get("item"))
        if car.item is not None:
            car.item_t += DT
        if car.spin > 0:
            car.spin -= DT
            car.spin_vis += 14 * DT
            car.v = max(0.0, car.v - 260 * DT)
        else:
            car.spin_vis = 0.0
            vmax = VMAX * (car.skill * car.band if car.cid else 1.0)
            if car.offtrack:
                vmax *= GRASS_F
            if car.boost > 0:
                vmax *= BOOST_F
                car.v = min(car.v + 2 * ACC * DT, vmax)
            if b.get("accel"):
                car.v += ACC * DT
            elif b.get("brake"):
                car.v -= BRAKE * DT
            else:
                car.v -= DRAG * DT
            if car.v > vmax:
                car.v = max(vmax, car.v - 420 * DT)
            car.v = max(0.0, car.v)
            rate = TURN * (1 - TURN_HI * min(car.v, VMAX) / VMAX) * min(1.0, 0.25 + car.v / 80)
            car.heading = wrap(car.heading + steer * rate * DT)
        car.boost = max(0.0, car.boost - DT)
        car.shield = max(0.0, car.shield - DT)
        car.pos = car.pos + car.v * DT * np.array([math.cos(car.heading), math.sin(car.heading)])
        prev_idx = car.idx
        car.idx, s, car.lat = tr.locate(car.pos, car.idx)
        # lap counting on index wrap
        if prev_idx > tr.n * 0.8 and car.idx < tr.n * 0.2:
            car.lap += 1
            if car.finished is None:
                if car.lap > self.laps:
                    car.finished = self.t
                    self.finish_order.append(car.cid)
                    self.log("finish", car=car.cid, place=len(self.finish_order))
                    if car.cid == 0:
                        self._end("finished")
                elif car.cid == 0:
                    self.log("lap", car=0, lap=car.lap, place=places[0])
        elif prev_idx < tr.n * 0.2 and car.idx > tr.n * 0.8:
            car.lap -= 1
        car.s = s
        was_off = car.offtrack
        car.offtrack = abs(car.lat) > TRACK_W / 2
        if car.cid == 0 and car.offtrack != was_off:
            self.log("offtrack" if car.offtrack else "ontrack", car=0)
        if abs(car.lat) > TRACK_W / 2 + 55:            # barrier
            j = car.idx
            side = 1 if car.lat > 0 else -1
            car.pos = tr.pts[j] + tr.nrm[j] * side * (TRACK_W / 2 + 54)
            car.v *= 0.55
            if car.cid == 0:
                self.log("wall", car=0)

    def _use_item(self, car: Car, places: dict[int, int]):
        if car.item is None or car.spin > 0:
            return
        it = car.item
        car.item = None
        car.item_t = 0.0
        target = None
        if it == "boost":
            car.boost = BOOST_T
        elif it == "shield":
            car.shield = SHIELD_T
        elif it == "oil":
            back = car.pos - 20 * np.array([math.cos(car.heading), math.sin(car.heading)])
            self.oils.append(Oil(pos=back, owner=car.cid))
        elif it == "rocket":
            me = places[car.cid]
            ahead = [c for c in self.cars if places[c.cid] == me - 1]
            target = ahead[0].cid if ahead else None
            front = car.pos + 16 * np.array([math.cos(car.heading), math.sin(car.heading)])
            self.rockets.append(Rocket(pos=front, heading=car.heading, owner=car.cid, target=target))
        self.log("use", car=car.cid, item=it, target=target, place=places[car.cid])

    def _hit(self, victim: Car, attacker: int, how: str):
        if victim.shield > 0:
            victim.shield = 0.0
            self.log("blocked", car=victim.cid, by=attacker, item=how)
            return
        victim.spin = SPIN_T
        self.log("hit", car=victim.cid, by=attacker, item=how)

    def _items(self):
        # boxes
        for bx in self.boxes:
            if bx.respawn > 0:
                bx.respawn -= DT
                continue
            for car in self.cars:
                if car.finished is None and np.hypot(*(car.pos - bx.pos)) < 15:
                    bx.respawn = 4.0
                    if car.item is None:
                        p = (self.places()[car.cid] - 1) / (len(self.cars) - 1)
                        w = np.array([0.2 + 0.3 * p, 0.35 - 0.25 * p, 0.15 + 0.35 * p, 0.30 - 0.15 * p])
                        car.item = ITEMS[int(self.rng.choice(4, p=w / w.sum()))]
                        car.item_t = 0.0
                        car.item_delay = float(self.rng.uniform(0.3, 2.5))
                        self.log("get", car=car.cid, item=car.item)
                    break
        # oil
        keep = []
        for o in self.oils:
            o.t += DT
            hit = False
            for car in self.cars:
                if car.cid == o.owner and o.t < 1.0:
                    continue
                if np.hypot(*(car.pos - o.pos)) < 13 and car.spin <= 0:
                    self._hit(car, o.owner, "oil")
                    hit = True
                    break
            if not hit and o.t < 25:
                keep.append(o)
        self.oils = keep
        # rockets
        keep = []
        for r in self.rockets:
            r.t += DT
            if r.target is not None:
                tc = self.cars[r.target]
                d = tc.pos - r.pos
                err = wrap(math.atan2(d[1], d[0]) - r.heading)
                r.heading = wrap(r.heading + max(-5 * DT, min(5 * DT, err)))
            r.pos = r.pos + ROCKET_V * DT * np.array([math.cos(r.heading), math.sin(r.heading)])
            hit = False
            for car in self.cars:
                if car.cid == r.owner and r.t < 0.4:
                    continue
                if np.hypot(*(car.pos - r.pos)) < 14:
                    if car.spin <= 0:
                        self._hit(car, r.owner, "rocket")
                    hit = True
                    break
            if not hit and r.t < 4.5:
                keep.append(r)
        self.rockets = keep

    def _collide(self):
        cs = self.cars
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = cs[i], cs[j]
                d = b.pos - a.pos
                dist = float(np.hypot(*d))
                if 1e-6 < dist < 13:
                    push = (13 - dist) / 2 * d / dist
                    a.pos = a.pos - push
                    b.pos = b.pos + push
                    a.v *= 0.97
                    b.v *= 0.97
                    if 0 in (a.cid, b.cid):
                        other = b.cid if a.cid == 0 else a.cid
                        if self.t - self._last_bump.get(other, -9.0) > 1.0:
                            self.log("bump", car=0, other=other)
                        self._last_bump[other] = self.t

    def _end(self, why: str):
        if self.done:
            return
        self.done = True
        pl = self.places()
        self.result = {"why": why, "place": pl[0], "time": round(self.t, 2), "places": pl}
        self.log("end", why=why, place=pl[0])

    # ----------------------------------------------------------------------------- privileged state
    def state(self) -> dict:
        """Ground truth. NEVER give this to K0NTR0L's runtime or the LLM."""
        tr = self.track
        pl = self.places()
        return {
            "t": self.t, "tick": self.tick, "track_len": tr.length, "laps": self.laps,
            "cars": [{"cid": c.cid, "pos": c.pos.copy(), "heading": c.heading, "v": c.v, "s": c.s, "lat": c.lat,
                      "lap": c.lap, "place": pl[c.cid], "item": c.item, "spin": c.spin, "boost": c.boost,
                      "shield": c.shield, "offtrack": c.offtrack, "finished": c.finished,
                      "progress": c.progress(tr.length)} for c in self.cars],
            "oils": [o.pos.copy() for o in self.oils],
            "rockets": [(r.pos.copy(), r.heading, r.owner, r.target) for r in self.rockets],
            "boxes": [(b.pos.copy(), b.respawn <= 0) for b in self.boxes],
        }

    # ----------------------------------------------------------------------------- rendering
    def _init_render(self):
        if not pygame.get_init():
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            pygame.init()
        tr = self.track
        lo = tr.pts.min(0) - 400
        hi = tr.pts.max(0) + 400
        self.world_off = lo
        W = int((hi[0] - lo[0]) * ZOOM) + 1
        H = int((hi[1] - lo[1]) * ZOOM) + 1
        rng = np.random.default_rng(self.seed + 7)
        # grass with low-frequency noise so motion is visible
        noise = rng.normal(0, 1, (H // 8 + 2, W // 8 + 2))
        noise = np.kron(noise, np.ones((8, 8)))[:H, :W]
        g = np.empty((H, W, 3), np.float32)
        g[..., 0] = 58 + 8 * noise
        g[..., 1] = 132 + 14 * noise
        g[..., 2] = 56 + 6 * noise
        surf = pygame.surfarray.make_surface(np.clip(g, 0, 255).astype(np.uint8).swapaxes(0, 1))
        P = (tr.pts - lo) * ZOOM
        r_edge = int(TRACK_W / 2 * ZOOM) + 2
        r_road = int(TRACK_W / 2 * ZOOM)
        for p in P:
            pygame.draw.circle(surf, (235, 235, 235), p, r_edge)   # white edge line
        for p in P:
            pygame.draw.circle(surf, (88, 88, 94), p, r_road)
        # dashed centre line
        for i in range(0, tr.n, 6):
            a, b = P[i], P[(i + 2) % tr.n]
            pygame.draw.line(surf, (150, 150, 150), a, b, 1)
        # chequered start/finish line
        j = 0
        for k in range(-6, 6):
            for row in range(2):
                c = (255, 255, 255) if (k + row) % 2 else (20, 20, 20)
                q = P[j] + tr.nrm[j] * (k + 0.5) * TRACK_W / 12 * ZOOM + tr.tan[j] * (row - 0.5) * 6 * ZOOM
                pygame.draw.circle(surf, c, q, 3)
        self.world = pygame.surfarray.array3d(surf).swapaxes(0, 1).copy()   # (H,W,3)
        self.wh, self.ww = self.world.shape[:2]
        u = np.arange(VIEW_W, dtype=np.float32) - ANCHOR[0]
        v = np.arange(VIEW_H, dtype=np.float32) - ANCHOR[1]
        self.du, self.dv = np.meshgrid(u, v)
        self.screen = pygame.Surface((FRAME_W, FRAME_H))
        self._render_ready = True

    def _to_view(self, p: np.ndarray, me: Car):
        """world point -> view pixel (heading points up)."""
        d = (p - me.pos) * ZOOM
        f = np.array([math.cos(me.heading), math.sin(me.heading)])
        r = np.array([-f[1], f[0]])
        return ANCHOR[0] + float(d @ r), ANCHOR[1] - float(d @ f)

    def _poly(self, center, heading_rel, L, W):
        c, s = math.cos(heading_rel), math.sin(heading_rel)
        # heading_rel = 0 means pointing up in view
        fwd = (s, -c)
        rgt = (c, s)
        pts = []
        for a, b in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
            pts.append((center[0] + fwd[0] * a + rgt[0] * b, center[1] + fwd[1] * a + rgt[1] * b))
        return pts, fwd

    def frame(self) -> np.ndarray:
        if not self._render_ready:
            self._init_render()
        me = self.cars[0]
        f = np.array([math.cos(me.heading), math.sin(me.heading)], np.float32)
        r = np.array([-f[1], f[0]], np.float32)
        c = (me.pos - self.world_off) * ZOOM
        X = (c[0] + self.du * r[0] - self.dv * f[0]).astype(np.int32)
        Y = (c[1] + self.du * r[1] - self.dv * f[1]).astype(np.int32)
        np.clip(X, 0, self.ww - 1, out=X)
        np.clip(Y, 0, self.wh - 1, out=Y)
        view = self.world[Y, X]
        scr = self.screen
        scr.fill((0, 0, 0))
        vs = pygame.surfarray.make_surface(view.swapaxes(0, 1))
        # boxes
        for bx in self.boxes:
            if bx.respawn > 0:
                continue
            x, y = self._to_view(bx.pos, me)
            if -10 < x < VIEW_W + 10 and -10 < y < VIEW_H + 10:
                hue = (self.tick * 9) % 360
                col = pygame.Color(0)
                col.hsva = (hue, 70, 100, 100)
                pts = [(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)]
                pygame.draw.polygon(vs, col, pts)
                pygame.draw.polygon(vs, (255, 255, 255), pts, 1)
        # oil
        for o in self.oils:
            x, y = self._to_view(o.pos, me)
            pygame.draw.ellipse(vs, (15, 12, 20), (x - 8, y - 6, 16, 12))
            pygame.draw.ellipse(vs, (70, 40, 110), (x - 4, y - 3, 6, 4))
        # cars (player last so it is on top)
        for car in sorted(self.cars, key=lambda c: c.cid == 0):
            x, y = self._to_view(car.pos, me)
            if not (-20 < x < VIEW_W + 20 and -20 < y < VIEW_H + 20):
                continue
            rel = wrap(car.heading - me.heading) + car.spin_vis
            L, W = CAR_L * ZOOM * 1.15, CAR_W * ZOOM * 1.15
            pts, fwd = self._poly((x, y), rel, L, W)
            pygame.draw.polygon(vs, CAR_COLORS[car.cid], pts)
            pygame.draw.polygon(vs, (10, 10, 10), pts, 1)
            nose = (x + fwd[0] * L * 0.25, y + fwd[1] * L * 0.25)
            pygame.draw.circle(vs, (30, 30, 40), nose, 2)
            if car.shield > 0:
                pygame.draw.circle(vs, (120, 230, 255), (x, y), int(L * 0.75), 2)
            if car.boost > 0:
                tail = (x - fwd[0] * L * 0.75, y - fwd[1] * L * 0.75)
                pygame.draw.circle(vs, (255, 150, 30), tail, 4)
        # rockets
        for rk in self.rockets:
            x, y = self._to_view(rk.pos, me)
            rel = wrap(rk.heading - me.heading)
            pts, fwd = self._poly((x, y), rel, 11, 5)
            pygame.draw.polygon(vs, (255, 40, 40), pts)
            pygame.draw.circle(vs, (255, 220, 60), (x - fwd[0] * 6, y - fwd[1] * 6), 3)
        scr.blit(vs, (0, HUD_H))
        self._hud(scr)
        return pygame.surfarray.array3d(scr).swapaxes(0, 1)

    def _hud(self, scr):
        me = self.cars[0]
        pl = self.places()
        if self.t < 0:
            scr.blit(text_surface(str(int(-self.t) + 1), 30, (255, 230, 60)), (VIEW_W // 2 - 8, HUD_H + 40))
        # place
        place = pl[0]
        col = [(255, 215, 0), (200, 200, 210), (205, 127, 50)][place - 1] if place <= 3 else (240, 240, 240)
        scr.blit(text_surface(ORD[place], 24, col), (3, 1))
        # lap
        lap = min(max(me.lap, 1), self.laps)
        scr.blit(text_surface(f"LAP {lap}/{self.laps}", 17, (240, 240, 240)), (60, 0))
        # speed bar
        pygame.draw.rect(scr, (60, 60, 60), (60, 22, 80, 7))
        pygame.draw.rect(scr, (80, 220, 90) if me.boost <= 0 else (255, 150, 30),
                         (60, 22, int(80 * min(me.v / (VMAX * BOOST_F), 1.0)), 7))
        # item slot
        x0, y0 = 150, 2
        pygame.draw.rect(scr, (50, 50, 60), (x0, y0, 28, 28))
        pygame.draw.rect(scr, (200, 200, 200), (x0, y0, 28, 28), 1)
        cx, cy = x0 + 14, y0 + 14
        it = me.item
        if it == "boost":
            pygame.draw.polygon(scr, (255, 150, 30), [(cx, cy - 11), (cx + 9, cy + 9), (cx, cy + 3), (cx - 9, cy + 9)])
        elif it == "oil":
            pygame.draw.ellipse(scr, (10, 10, 10), (cx - 11, cy - 7, 22, 14))
            pygame.draw.ellipse(scr, (120, 60, 170), (cx - 5, cy - 4, 8, 5))
        elif it == "rocket":
            pygame.draw.rect(scr, (255, 40, 40), (cx - 4, cy - 10, 8, 18))
            pygame.draw.polygon(scr, (255, 220, 60), [(cx - 4, cy + 8), (cx + 4, cy + 8), (cx, cy + 13)])
        elif it == "shield":
            pygame.draw.circle(scr, (120, 230, 255), (cx, cy), 10, 3)
        # status text
        status = "SPIN!" if me.spin > 0 else ("BOOST" if me.boost > 0 else ("SHIELD" if me.shield > 0 else ""))
        if me.lap == self.laps and status == "":
            status = "FINAL"
        if status:
            scr.blit(text_surface(status, 14, (255, 230, 60)), (184, 8))
        # progress strip: other cars relative to me, ahead = up
        L = self.track.length
        x0 = VIEW_W
        pygame.draw.rect(scr, (25, 25, 30), (x0, HUD_H, STRIP_W, VIEW_H))
        mid = HUD_H + VIEW_H // 2
        pygame.draw.line(scr, (90, 90, 90), (x0 + 2, mid), (x0 + STRIP_W - 2, mid), 1)
        my = me.progress(L)
        for car in self.cars:
            gap = car.progress(L) - my
            y = mid - gap / (L * 0.5) * (VIEW_H / 2)
            y = max(HUD_H + 4, min(HUD_H + VIEW_H - 4, y))
            rad = 5 if car.cid == 0 else 4
            pygame.draw.circle(scr, CAR_COLORS[car.cid], (x0 + STRIP_W // 2, int(y)), rad)
            if car.cid == 0:
                pygame.draw.circle(scr, (0, 0, 0), (x0 + STRIP_W // 2, int(y)), rad, 1)

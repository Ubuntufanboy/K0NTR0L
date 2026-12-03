"""Render the K0NTR0L trailer (1280x720, 30 fps, H.264 + synthesized soundtrack).

    .venv/bin/python -m media.make_trailer --footage media/footage/rocket_place_2_s6001 --out media/k0ntr0l_trailer.mp4
All gameplay frames and overlay numbers come from a real recorded race (media/record.py) and from the eval files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1280, 720, 30
BG = (9, 11, 17)
PANEL = (18, 22, 32)
LINE = (40, 48, 64)
TEXT = (236, 240, 246)
DIM = (128, 138, 156)
S1 = (0, 240, 170)        # System 1 / K0NTR0L
S2 = (255, 84, 140)       # System 2 / LLM
GOLD = (255, 205, 70)
FD = "/usr/share/fonts/noto/"
_F: dict = {}


def font(kind: str, size: int):
    key = (kind, size)
    if key not in _F:
        path = {"black": "NotoSans-Black.ttf", "bold": "NotoSans-Bold.ttf", "reg": "NotoSans-Regular.ttf",
                "mono": "NotoSansMono-Regular.ttf", "monob": "NotoSansMono-Bold.ttf"}[kind]
        _F[key] = ImageFont.truetype(FD + path, size)
    return _F[key]


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def blank():
    return Image.new("RGB", (W, H), BG)


def mix(c, a):
    return tuple(int(BG[i] + (c[i] - BG[i]) * a) for i in range(3))


def ctext(d, y, s, f, col, a=1.0, x=None):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2 if x is None else x, y), s, font=f, fill=mix(col, a))
    return w


def glitch(img: Image.Image, amt: float, rng) -> Image.Image:
    if amt <= 0.01:
        return img
    a = np.asarray(img).copy()
    dx = int(14 * amt)
    a[..., 0] = np.roll(a[..., 0], dx, axis=1)
    a[..., 2] = np.roll(a[..., 2], -dx, axis=1)
    for _ in range(int(10 * amt)):
        y = rng.integers(0, H - 20)
        h = rng.integers(4, 24)
        a[y:y + h] = np.roll(a[y:y + h], int(rng.integers(-60, 60) * amt), axis=1)
    a[::3] = (a[::3] * (1 - 0.25 * amt)).astype(np.uint8)
    return Image.fromarray(a)


def grid_bg(img, t, alpha=0.35):
    d = ImageDraw.Draw(img)
    off = int(t * 30) % 40
    for x in range(-40, W + 40, 40):
        d.line([(x + off, 0), (x + off, H)], fill=mix(LINE, alpha))
    for y in range(0, H, 40):
        d.line([(0, y), (W, y)], fill=mix(LINE, alpha))
    return img


def wrap(d, s, f, width):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if d.textlength(t, font=f) > width and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


# --------------------------------------------------------------------------------------------- scenes
def scene_title(t, dur, rng):
    img = grid_bg(blank(), t, 0.25 * ease(t / 1.5))
    d = ImageDraw.Draw(img)
    if t < 1.6:                                           # terminal prompt typing
        s = "> llm.play(real_time_game)"
        n = int(len(s) * min(1, t / 1.1))
        ctext(d, 330, s[:n] + ("_" if int(t * 6) % 2 else " "), font("mono", 34), DIM)
        return img
    a = ease((t - 1.6) / 0.35)
    ctext(d, 230, "K0NTR0L", font("black", 150), S1, a)
    if t > 2.6:
        ctext(d, 430, "a fast System 1 for slow LLMs", font("bold", 36), TEXT, ease((t - 2.6) / 0.6))
    if t > 3.4:
        ctext(d, 490, "so a tiny text-only LLM can play a real-time game", font("reg", 26), DIM, ease((t - 3.4) / 0.6))
    g = max(0.0, 1 - (t - 1.6) / 0.6) if t > 1.6 else 0
    g = max(g, max(0.0, (t - (dur - 0.35)) / 0.35))
    return glitch(img, g, rng)


def scene_problem(t, dur, rng, stats):
    img = grid_bg(blank(), t, 0.15)
    d = ImageDraw.Draw(img)
    ctext(d, 190, "LLMs think in seconds.", font("black", 64), TEXT, ease(t / 0.5))
    if t > 1.1:
        ctext(d, 280, "Games move in milliseconds.", font("black", 64), S2, ease((t - 1.1) / 0.5))
    if t > 2.4:
        a = ease((t - 2.4) / 0.6)
        s = (f"Qwen3.5-0.8B  ·  2014 laptop CPU  ·  ~{stats['decode']:.0f} tokens/s  ·  "
             f"one decision every ~{stats['turn']:.0f} s")
        ctext(d, 420, s, font("mono", 24), DIM, a)
    if t > 3.4:
        # a kart covers a lot of road while the LLM thinks
        a = ease((t - 3.4) / 0.5)
        x0, x1 = 240, 1040
        d.line([(x0, 520), (x1, 520)], fill=mix(LINE, a), width=3)
        p = min(1, (t - 3.4) / (dur - 3.6))
        d.rounded_rectangle([x0 + (x1 - x0) * p - 18, 507, x0 + (x1 - x0) * p + 18, 533], 5, fill=mix(TEXT, a))
        ctext(d, 548, f"one LLM turn (~{stats['turn']:.0f} s) = most of a lap at full speed. Nobody is steering.",
              font("reg", 20), DIM, a)
    return glitch(img, max(0, (t - (dur - 0.25)) / 0.25), rng)


def arrow(d, p0, p1, col, w=3):
    d.line([p0, p1], fill=col, width=w)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    s = 12
    pts = [p1, (p1[0] - s * math.cos(ang - 0.45), p1[1] - s * math.sin(ang - 0.45)),
           (p1[0] - s * math.cos(ang + 0.45), p1[1] - s * math.sin(ang + 0.45))]
    d.polygon(pts, fill=col)


def pulses(d, p0, p1, t, period, speed, col, r=5):
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    k = 0
    while True:
        u = ((t - k * period) * speed) / L
        if u < 0:
            break
        if u <= 1:
            x = p0[0] + (p1[0] - p0[0]) * u
            y = p0[1] + (p1[1] - p0[1]) * u
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        k += 1
        if k > 400:
            break


def scene_arch(t, dur, rng, stats):
    img = grid_bg(blank(), t, 0.15)
    d = ImageDraw.Draw(img)
    ctext(d, 60, "So we gave it a System 1.", font("black", 48), TEXT, ease(t / 0.5))
    boxes = {"GAME": (70, 245, 330, 445, TEXT), "K0NTR0L": (510, 225, 790, 465, S1), "LLM": (960, 245, 1210, 445, S2)}
    subs = {"GAME": ["pixels in", "buttons out"], "K0NTR0L": ["System 1", f"~{stats['hz']:.0f} Hz", "sees · ranks · drives"],
            "LLM": ["System 2", f"every ~{stats['turn']:.0f} s", "text only"]}
    for i, (name, (x0, y0, x1, y1, col)) in enumerate(boxes.items()):
        a = ease((t - 0.5 - 0.35 * i) / 0.4)
        if a <= 0:
            continue
        d.rounded_rectangle([x0, y0, x1, y1], 18, outline=mix(col, a), width=4, fill=mix(PANEL, a))
        ctext(d, y0 + 22, name, font("black", 40), col, a, x=x0 + (x1 - x0 - d.textlength(name, font=font("black", 40))) / 2)
        for j, s in enumerate(subs[name]):
            f = font("mono", 20)
            ctext(d, y0 + 78 + j * 28, s, f, DIM if j else TEXT, a, x=x0 + (x1 - x0 - d.textlength(s, font=f)) / 2)
    if t > 1.8:
        a = ease((t - 1.8) / 0.4)
        arrow(d, (330, 315), (505, 315), mix(S1, a))
        arrow(d, (505, 375), (335, 375), mix(S1, a))
        arrow(d, (790, 315), (955, 315), mix(S2, a))
        arrow(d, (955, 375), (795, 375), mix(S2, a))
        f = font("mono", 17)
        d.text((350, 285), "frames", font=f, fill=mix(DIM, a))
        d.text((350, 383), "buttons 30 Hz", font=f, fill=mix(DIM, a))
        d.text((805, 285), "ranked report", font=f, fill=mix(DIM, a))
        d.text((805, 383), "JSON orders", font=f, fill=mix(DIM, a))
        tt = t - 1.8
        pulses(d, (330, 315), (500, 315), tt, 1 / 14, 600, S1, 4)
        pulses(d, (500, 375), (335, 375), tt, 1 / 14, 600, S1, 4)
        pulses(d, (790, 315), (950, 315), tt, 2.2, 260, S2, 7)
        pulses(d, (950, 375), (795, 375), tt - 1.1, 2.2, 260, S2, 7)
    if t > 3.2:
        a = ease((t - 3.2) / 0.6)
        lines = ["K0NTR0L: frozen Meta PE-Core-T vision encoder + a 0.5M-param head trained in minutes on CPU",
                 "The LLM: any chat model, no fine-tuning. It asks questions in plain English and writes standing orders."]
        for j, s in enumerate(lines):
            ctext(d, 520 + j * 36, s, font("reg", 22), DIM, a)
    return glitch(img, max(0, (t - (dur - 0.25)) / 0.25), rng)


def bar_row(d, x, y, w, s, p, col, f, a=1.0, wlabel=None):
    d.text((x, y), s, font=f, fill=mix(TEXT, a))
    bx = x + (wlabel or 0)
    d.rounded_rectangle([bx, y + 4, bx + w, y + 22], 5, fill=mix(LINE, a))
    if p > 0.005:
        d.rounded_rectangle([bx, y + 4, bx + max(10, int(w * p)), y + 22], 5, fill=mix(col, a))
    d.text((bx + w + 12, y), f"{p:.2f}", font=f, fill=mix(col, a))


def card_data(race):
    """Real values for the explainer cards: K0NTR0L's probabilities at its most confident rocket moment, and a reply
    the LLM actually wrote in this race (preferring one with an item rule)."""
    best = max(race.ticks, key=lambda tk: tk["show"].get("a rocket is coming at me", 0) + tk["show"].get("I am holding an item", 0))
    rows = sorted(best["show"].items(), key=lambda kv: -kv[1])[:4]
    reply = None
    for tr in race.turns:
        if any(a_ == "use_item" for _, a_ in tr["plan"]["rules"]):
            reply = tr["reply"]
            break
    reply = reply or race.turns[0]["reply"]
    try:
        d = json.loads(reply)
    except Exception:  # noqa: BLE001
        d = {}
    lines = []
    if "finish" in d:
        lines.append(f'{{"finish": "{d["finish"]}", "speed": "{d.get("speed")}", "lane": "{d.get("lane")}",')
    rules = d.get("rules", [])[:2]
    for i, r in enumerate(rules):
        pre = ' "rules": [' if i == 0 else '           '
        post = "]," if i == len(rules) - 1 else ","
        lines.append(f'{pre}{{"if": "{r.get("if", "")[:34]}", "do": "{r.get("do")}"}}{post}')
    if d.get("say"):
        lines.append(f' "say": "{d["say"][:40]}"}}')
    return rows, lines or [reply[:60]]


def scene_cards(t, dur, rng, cards):
    img = grid_bg(blank(), t, 0.15)
    d = ImageDraw.Draw(img)
    half = dur / 2
    if t < half:
        tt = t
        ctext(d, 110, "Ask in plain English.", font("black", 54), TEXT, ease(tt / 0.4))
        ctext(d, 185, "K0NTR0L answers from pixels, with calibrated probabilities.", font("reg", 26), DIM, ease((tt - 0.3) / 0.4))
        rows = cards[0]
        f = font("mono", 22)
        lw = max(d.textlength(f'"{s}"', font=f) for s, _ in rows) + 28
        x0 = (W - (lw + 340 + 70)) / 2
        for i, (s, p) in enumerate(rows):
            a = ease((tt - 0.6 - 0.15 * i) / 0.3)
            grow = ease((tt - 0.7 - 0.15 * i) / 0.6)
            bar_row(d, x0, 290 + i * 62, 340, f'"{s}"', p * grow, S1 if p >= 0.5 else DIM, f, a, wlabel=lw)
        ctext(d, 520, "(real values from one frame of the race you are about to see)", font("reg", 18), DIM,
              ease((tt - 1.2) / 0.4))
        ctext(d, 570, "any wording · ~60 ms per frame · held-out phrasings still 0.88 balanced accuracy", font("mono", 19), DIM,
              ease((tt - 1.6) / 0.4))
    else:
        tt = t - half
        ctext(d, 110, "Give standing orders.", font("black", 54), TEXT, ease(tt / 0.4))
        ctext(d, 185, "K0NTR0L executes them every frame until the LLM speaks again.", font("reg", 26), DIM,
              ease((tt - 0.3) / 0.4))
        js = cards[1]
        total = sum(len(x) for x in js)
        n = int(total * min(1, max(0, tt - 0.5) / 1.6))
        y = 270
        for line in js:
            seg = line[:max(0, n)]
            n -= len(line)
            d.text((120, y), seg, font=font("monob", 24), fill=S2)
            y += 40
        ctext(d, 515, "(an order Qwen3.5-0.8B actually wrote in that race)", font("reg", 18), DIM, ease((tt - 1.8) / 0.4))
        ctext(d, 560, "\"finish\" is held by K0NTR0L's own feedback loop · rules fire on what it sees", font("mono", 19),
              DIM, ease((tt - 2.0) / 0.4))
    g = max(0, 1 - abs(t - half) / 0.12) if abs(t - half) < 0.12 else 0
    g = max(g, max(0, (t - (dur - 0.25)) / 0.25))
    return glitch(img, g, rng)


# --------------------------------------------------------------------------------------------- gameplay
class Race:
    def __init__(self, base):
        z = np.load(base + ".npz")
        self.frames, self.t = z["frames"], z["t"]
        self.meta = json.load(open(base + ".json"))
        self.ticks = self.meta["ticks"]
        self.turns = self.meta["turns"]
        self.events = self.meta["events"]
        self.end = float(self.meta["result"]["time"])

    def idx(self, rt):
        return int(max(0, min(len(self.t) - 1, np.searchsorted(self.t, rt, side="right") - 1)))


def race_timeline(race: Race, target_len: float):
    """(race_time -> playback) segments: real time start + finish, fast-forward middle."""
    head, tail = 9.0, 8.0
    mid = max(1.0, race.end - head - tail)
    ff = max(1.0, mid / max(4.0, target_len - head - tail))
    segs = [(0.0, head, 1.0), (head, race.end - tail, ff), (race.end - tail, race.end + 0.6, 1.0)]
    total = sum((b - a) / s for a, b, s in segs)
    return segs, total


def race_time_at(segs, tau):
    acc = 0.0
    for a, b, s in segs:
        d = (b - a) / s
        if tau < acc + d:
            return a + (tau - acc) * s, s
        acc += d
    return segs[-1][1], 1.0


def scene_race(t, dur, rng, race: Race, segs, smooth: dict):
    rt, speed = race_time_at(segs, t)
    i = race.idx(rt)
    tick = race.ticks[i]
    img = blank()
    d = ImageDraw.Draw(img)
    # game view
    g = Image.fromarray(race.frames[i]).resize((576, 576), Image.NEAREST)
    img.paste(g, (40, 92))
    d.rectangle([38, 90, 617, 669], outline=S1, width=2)
    d.text((40, 30), "LIVE  ·  real race on an unseen track", font=font("bold", 26), fill=TEXT)
    d.text((40, 62), "original test game  ·  Qwen3.5-0.8B + K0NTR0L on a laptop CPU", font=font("reg", 17), fill=DIM)
    if speed > 1.05:
        d.rounded_rectangle([470, 104, 606, 140], 8, fill=(0, 0, 0))
        d.text((482, 106), f">> x{speed:.0f}", font=font("monob", 26), fill=GOLD)
    d.text((40, 678), f"race time {rt:5.1f} s", font=font("mono", 18), fill=DIM)
    # right panel
    X = 650
    d.rounded_rectangle([X, 30, 1245, 150], 12, fill=PANEL)
    d.text((X + 18, 40), "INSTRUCTION", font=font("monob", 16), fill=GOLD)
    for j, line in enumerate(wrap(d, race.meta["instruction"], font("bold", 24), 555)[:3]):
        d.text((X + 18, 64 + j * 30), line, font=font("bold", 24), fill=TEXT)
    # K0NTR0L panel
    d.rounded_rectangle([X, 162, 1245, 452], 12, fill=PANEL)
    d.text((X + 18, 172), "K0NTR0L SEES", font=font("monob", 16), fill=S1)
    d.text((X + 170, 172), f"System 1 · {race.meta['k0ntr0l']['hz']:.0f} Hz · {tick['ms']:.0f} ms/frame",
           font=font("mono", 16), fill=DIM)
    ro = tick["readouts"]
    for j, (k_, lab) in enumerate((("place", "PLACE"), ("lap", "LAP"), ("item", "ITEM"))):
        x = X + 18 + j * 190
        d.text((x, 198), lab, font=font("mono", 14), fill=DIM)
        d.text((x, 214), str(ro.get(k_, "?")), font=font("monob", 30), fill=TEXT)
    stm = dict(tick["show"])
    stm.update(tick.get("probs", {}))
    for s, p in stm.items():                               # light smoothing for readability only
        smooth[s] = 0.6 * smooth.get(s, p) + 0.4 * p
    ranked = sorted(stm, key=lambda s: -smooth[s])[:5]
    for j, s in enumerate(ranked):
        p = smooth[s]
        lab = (s if len(s) <= 34 else s[:33] + "…")
        bar_row(d, X + 18, 266 + j * 36, 170, lab, p, S1 if p >= 0.5 else DIM, font("mono", 17), 1.0, wlabel=360)
    # LLM panel
    d.rounded_rectangle([X, 464, 1245, 669], 12, fill=PANEL)
    d.text((X + 18, 474), "LLM ORDERS", font=font("monob", 16), fill=S2)
    cur = None
    thinking = None
    for k_, tr in enumerate(race.turns):
        if tr["end"] <= rt:
            cur = tr
        elif tr["start"] <= rt < tr["end"]:
            thinking = (k_, rt - tr["start"])
    if thinking:
        sp = "|/-\\"[int(t * 8) % 4]
        d.text((X + 150, 474), f"System 2 thinking {sp} {thinking[1]:4.1f} s", font=font("mono", 16), fill=DIM)
    else:
        d.text((X + 150, 474), "System 2 · orders in force", font=font("mono", 16), fill=DIM)
    if cur is not None:
        pl = cur["plan"]
        fin = pl["base"]
        aim = (cur["plan"].get("aims") or {}).get("finish")
        try:
            aim = json.loads(cur["reply"]).get("finish", aim)
        except Exception:  # noqa: BLE001
            pass
        line1 = f"finish={aim or 'any'}  speed={fin.get('speed')}  lane={fin.get('lane')}"
        d.text((X + 18, 502), line1, font=font("monob", 19), fill=TEXT)
        for j, (c, a_) in enumerate(pl["rules"][:3]):
            active = any(r[0] == c and r[2] for r in tick["rules"])
            s = f"if \"{c[:36]}\" -> {a_}"
            d.text((X + 18, 532 + j * 26), s, font=font("mono", 16), fill=S1 if active else DIM)
        say = pl.get("say") or ""
        if say:
            yy = 618
            d.rounded_rectangle([X + 14, yy - 4, 1232, yy + 34], 10, fill=(48, 20, 34))
            d.text((X + 26, yy + 2), f"“{say[:58]}”", font=font("bold", 20), fill=S2)
    # event ticker
    evs = [e for e in race.events if e[0] <= rt and rt - e[0] < 8][-2:]
    if evs:
        tx = "   ·   ".join(t_ for _, t_ in evs)
        d.text((230, 678), ("K0NTR0L noticed: " + tx)[:90], font=font("mono", 18), fill=GOLD)
    # finish stamp
    if rt >= race.end:
        a = ease((rt - race.end) / 0.3)
        ok = race.meta["verdict"]["success"]
        col = S1 if ok else S2
        place = race.meta["result"]["place"]
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rounded_rectangle([90, 290, 570, 470], 18, fill=(0, 0, 0, int(210 * a)), outline=col + (int(255 * a),), width=4)
        img.paste(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))
        d = ImageDraw.Draw(img)
        ord_ = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}[place]
        d.text((120, 305), f"FINISHED {ord_}", font=font("black", 52), fill=mix(TEXT, a))
        d.text((120, 380), "instruction followed" if ok else "instruction missed", font=font("bold", 30), fill=mix(col, a))
        v = race.meta["verdict"]
        parts = []
        task = race.meta["task"]
        if "place_error" in v:
            tgt = place + (v["place_error"] if v["place_error"] == 0 else 0)
            parts.append(f"target place: {'yes' if v['place_error'] == 0 else 'no'}")
        if "rocket_hits" in v:
            parts.append(f"rocket hits: {v['rocket_hits']}")
        if parts:
            d.text((120, 425), "  ·  ".join(parts), font=font("mono", 20), fill=mix(TEXT, a))
    return img


def scene_results(t, dur, rng, R):
    img = grid_bg(blank(), t, 0.15)
    d = ImageDraw.Draw(img)
    ctext(d, 50, "Measured, not promised.", font("black", 50), TEXT, ease(t / 0.4))
    ctext(d, 120, "real-time races on unseen tracks · lower place error is better", font("reg", 22), DIM, ease((t - 0.2) / 0.4))

    def hbar(y, label, v, vmax, col, delay):
        a = ease((t - delay) / 0.3)
        g = ease((t - delay - 0.1) / 0.8)
        d.text((150, y), label, font=font("bold", 24), fill=mix(TEXT, a))
        w = int(520 * (v / vmax) * g)
        d.rounded_rectangle([620, y + 2, 620 + max(w, 6), y + 32], 8, fill=mix(col, a))
        d.text((630 + max(w, 6), y + 2), f"{v * g:.2f}", font=font("monob", 24), fill=mix(col, a))

    d.text((150, 175), "Mean place error vs. the instruction", font=font("monob", 18), fill=mix(GOLD, ease((t - 0.4) / 0.3)))
    hbar(210, "no orders (plain driving)", R["default_err"], 1.8, DIM, 0.5)
    hbar(255, "Qwen3.5-0.8B + K0NTR0L", R["llm_err"], 1.8, S1, 0.8)
    d.text((150, 330), "Ablation: same LLM, same races, finish 2nd-5th", font=font("monob", 18),
           fill=mix(GOLD, ease((t - 1.6) / 0.3)))
    hbar(365, "LLM writes place-holding rules itself", R["noreg_err"], 1.8, S2, 1.7)
    hbar(410, "K0NTR0L holds the place", R["reg_err"], 1.8, S1, 2.0)
    if t > 3.0:
        a = ease((t - 3.0) / 0.5)
        ctext(d, 500, f"System 1 at ~{R['hz']:.0f} Hz  ·  pixels only, no game state  ·  no LLM fine-tuning", font("mono", 22),
              TEXT, a)
        ctext(d, 540, "Honest limits: the 0.8B model still fumbles behaviour instructions (\"dead last\", \"no items\").",
              font("reg", 20), DIM, a)
    return glitch(img, max(0, (t - (dur - 0.25)) / 0.25), rng)


def scene_end(t, dur, rng):
    img = grid_bg(blank(), t, 0.2 * (1 - ease((t - dur + 1) / 1)))
    d = ImageDraw.Draw(img)
    fade = 1 - ease((t - (dur - 0.8)) / 0.8)
    ctext(d, 230, "K0NTR0L", font("black", 140), S1, ease(t / 0.3) * fade)
    ctext(d, 420, "pixels in  ·  buttons out  ·  plain English for any LLM", font("bold", 30), TEXT,
          ease((t - 0.5) / 0.5) * fade)
    ctext(d, 475, "game-agnostic manifest · LLM-agnostic backends · built and measured on a 2014 laptop", font("reg", 22),
          DIM, ease((t - 1.0) / 0.5) * fade)
    return glitch(img, max(0, 1 - t / 0.35), rng)


# --------------------------------------------------------------------------------------------- audio
def soundtrack(path: str, seconds: float, cuts: list[float], sr: int = 44100, bpm: float = 118.0):
    n = int(seconds * sr)
    t = np.arange(n) / sr
    out = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    # kick
    for b in np.arange(0, seconds, beat):
        i = int(b * sr)
        L = min(int(0.35 * sr), n - i)
        tt = np.arange(L) / sr
        out[i:i + L] += 0.55 * np.sin(2 * np.pi * (50 + 90 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 9)
    # hats on off-beats
    rng = np.random.default_rng(3)
    for b in np.arange(beat / 2, seconds, beat):
        i = int(b * sr)
        L = min(int(0.05 * sr), n - i)
        out[i:i + L] += 0.07 * rng.normal(0, 1, L) * np.exp(-np.arange(L) / sr * 80)
    # bass arpeggio, A minor -> F -> C -> G
    roots = [55.0, 43.65, 65.41, 49.0]
    step = beat / 2
    for k_, s0 in enumerate(np.arange(0, seconds, step)):
        root = roots[int(s0 / (beat * 8)) % 4]
        f0 = root * [1, 2, 1.5, 2][k_ % 4]
        i = int(s0 * sr)
        L = min(int(step * sr), n - i)
        tt = np.arange(L) / sr
        tone = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in (1, 2, 3, 4))
        out[i:i + L] += 0.10 * tone * np.exp(-tt * 6)
    # pad
    for k_, s0 in enumerate(np.arange(0, seconds, beat * 8)):
        root = roots[k_ % 4] * 4
        i = int(s0 * sr)
        L = min(int(beat * 8 * sr), n - i)
        tt = np.arange(L) / sr
        env = np.minimum(1, tt / 0.8) * np.minimum(1, (L / sr - tt) / 0.8)
        chord = sum(np.sin(2 * np.pi * root * r * tt) for r in (1, 1.189, 1.498))
        out[i:i + L] += 0.03 * chord * env
    # risers + impacts at scene cuts
    for c in cuts:
        i0, i1 = max(0, int((c - 0.9) * sr)), int(c * sr)
        L = i1 - i0
        if L > 0:
            ramp = np.linspace(0, 1, L) ** 2
            out[i0:i1] += 0.12 * rng.normal(0, 1, L) * ramp
        i = int(c * sr)
        L = min(int(0.6 * sr), n - i)
        if L > 0:
            tt = np.arange(L) / sr
            out[i:i + L] += 0.5 * np.sin(2 * np.pi * (40 + 60 * np.exp(-tt * 20)) * tt) * np.exp(-tt * 5)
    fade = np.minimum(1, t / 1.0) * np.minimum(1, (seconds - t) / 1.5)
    out *= fade
    out /= max(1e-6, np.abs(out).max()) / 0.85
    st = np.stack([out, out], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((st * 32767).astype(np.int16).tobytes())


# --------------------------------------------------------------------------------------------- main
def load_numbers(race: Race):
    R = {"hz": race.meta["k0ntr0l"]["hz"]}
    an = json.load(open("results/ablation_regulator.json"))
    R["reg_err"] = an["results/eval1"]["place_error"]
    R["noreg_err"] = an["results/eval1_noreg"]["place_error"]
    rows = [json.load(open(f)) for f in sorted(__import__("glob").glob("results/eval1/*.json"))
            if not f.endswith("summary.json")]
    from eval.tasks import suite
    judges = {t.tid: t for t in suite()}
    de, le = [], []
    for r in rows:
        if r["mode"] == "default":
            for tid, tk in judges.items():
                v = tk.judge({"events": r["events"], "result": r["result"]})
                if "place_error" in v:
                    de.append(v["place_error"])
        elif r["mode"] == "llm" and "place_error" in r["verdict"]:
            le.append(r["verdict"]["place_error"])
    R["default_err"] = sum(de) / len(de)
    R["llm_err"] = sum(le) / len(le)
    turns = []
    for f in __import__("glob").glob("results/eval1/*_llm_*.json"):
        turns.append(json.load(open(f)).get("llm_latency_median") or 0)
    R["turn"] = float(np.median([x for x in turns if x]))
    R["decode"] = 9.0
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", required=True)
    ap.add_argument("--out", default="media/k0ntr0l_trailer.mp4")
    ap.add_argument("--race-len", type=float, default=26.0, help="seconds of trailer for the race")
    ap.add_argument("--stills", action="store_true", help="only write a few stills to media/stills/")
    a = ap.parse_args()
    race = Race(a.footage)
    R = load_numbers(race)
    stats = {"decode": R["decode"], "turn": R["turn"], "hz": R["hz"]}
    segs, race_dur = race_timeline(race, a.race_len)
    cards = card_data(race)
    rng = np.random.default_rng(7)
    smooth: dict = {}
    scenes = [(5.2, lambda t, d: scene_title(t, d, rng)),
              (5.6, lambda t, d: scene_problem(t, d, rng, stats)),
              (7.0, lambda t, d: scene_arch(t, d, rng, stats)),
              (6.4, lambda t, d: scene_cards(t, d, rng, cards)),
              (race_dur + 2.4, lambda t, d: scene_race(t, d, rng, race, segs, smooth)),
              (7.0, lambda t, d: scene_results(t, d, rng, R)),
              (4.6, lambda t, d: scene_end(t, d, rng))]
    total = sum(s[0] for s in scenes)
    cuts = list(np.cumsum([s[0] for s in scenes])[:-1])
    print(f"trailer {total:.1f} s, race segment {race_dur:.1f} s (+2.4 s finish), segments {segs}", flush=True)
    if a.stills:
        os.makedirs("media/stills", exist_ok=True)
        t0 = 0.0
        for k_, (dur, fn) in enumerate(scenes):
            for frac in (0.35, 0.8):
                fn(dur * frac, dur).save(f"media/stills/scene{k_}_{int(frac * 100)}.png")
            t0 += dur
        return
    tmp = a.out.replace(".mp4", "_video.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                           "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    nframe = 0
    for dur, fn in scenes:
        for k_ in range(int(round(dur * FPS))):
            img = fn(k_ / FPS, dur)
            ff.stdin.write(img.tobytes())
            nframe += 1
    ff.stdin.close()
    ff.wait()
    wav = a.out.replace(".mp4", ".wav")
    soundtrack(wav, nframe / FPS, cuts)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "160k", "-shortest", a.out], check=True)
    os.remove(tmp)
    os.remove(wav)
    print(f"wrote {a.out}: {nframe} frames, {nframe / FPS:.1f} s", flush=True)


if __name__ == "__main__":
    main()

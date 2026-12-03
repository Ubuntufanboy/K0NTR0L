"""Collect labelled demonstration data for training K0NTR0L on Turbo Tumble (offline, headless).

The player car is driven by the game's built-in expert with a randomly changing driving style
(speed fraction, lane, seek item boxes) plus injected control noise (DAgger-lite: the *executed*
buttons are perturbed but the *labels* are the expert's corrective buttons).

Output shards (npz): frames uint8 (N,256,256,3) at 15 Hz contiguous per episode, ep/t indices,
style (speed, lane, seek), expert buttons (steer -1/0/1, throttle -1/0/1, item 0/1), facts bool (N,F).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from .facts import FACTS, label  # noqa: E402
from .game import FPS, TumbleGame, Style  # noqa: E402

FACT_IDS = list(FACTS)


def run_episode(seed: int, ep: int, rng: np.random.Generator, every: int = 2, max_t: float = 150.0):
    countdown = 3.0 if rng.random() < 0.3 else 0.0
    lo = float(rng.uniform(0.6, 0.82))
    g = TumbleGame(seed=seed, countdown=countdown, time_limit=max_t, com_skill=(lo, lo + 0.1))
    car = g.cars[0]
    style = Style()
    next_style = g.t
    target, next_target = 3, g.t
    noise_left = 0.0
    noise_b: dict = {}
    item_due = None
    rec = {k: [] for k in ("frames", "ep", "t", "style", "btn", "facts", "place")}
    while not g.done:
        if g.t >= next_target:                      # wander through all race positions
            target = int(rng.integers(1, 7))
            next_target = g.t + rng.uniform(8.0, 20.0)
        if g.t >= next_style:
            place = g.places()[0]
            if place > target:
                sp = 1.0
            elif place < target:
                sp = float(rng.choice([0.45, 0.6, 0.75]))
            else:
                sp = float(rng.choice([0.6, 0.75, 0.85, 0.9, 1.0]))
            style = Style(speed=sp, lane=float(rng.uniform(-0.8, 0.8)), seek_boxes=bool(rng.random() < 0.5))
            next_style = g.t + rng.uniform(1.5, 5.0)
        b = g.ai_buttons(car, style)
        # item schedule: use after a random delay
        if car.item is not None and item_due is None:
            item_due = g.t + rng.uniform(0.3, 10.0)
        press_item = item_due is not None and g.t >= item_due and car.item is not None and (g.tick % 2 == 0)
        if car.item is None:
            item_due = None
        b["item"] = press_item
        # control noise
        if noise_left <= 0 and rng.random() < 0.007 and g.t > 0:
            noise_left = rng.uniform(0.15, 0.5)
            st = int(rng.choice([-1, 1])); th = int(rng.choice([0, 1, 1, -1]))
            noise_b = {"left": st < 0, "right": st > 0, "accel": th > 0, "brake": th < 0}
        exe = dict(b)
        if noise_left > 0:
            exe.update(noise_b)
            noise_left -= 1.0 / FPS
        if g.tick % every == 0:
            rec["frames"].append(g.frame())
            rec["ep"].append(ep)
            rec["t"].append(g.t)
            rec["style"].append((style.speed, style.lane, float(style.seek_boxes)))
            steer = (1 if b["right"] else 0) - (1 if b["left"] else 0)
            thr = (1 if b["accel"] else 0) - (1 if b["brake"] else 0)
            rec["btn"].append((steer, thr, int(bool(car.item is not None and item_due is not None and g.t >= item_due))))
            f = label(g)
            rec["facts"].append([f[k] for k in FACT_IDS])
            rec["place"].append(g.places()[0])
        g.step(player_buttons=exe)
    return {k: np.asarray(v) for k, v in rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="seed range [a, b)")
    ap.add_argument("--eps-per-seed", type=int, default=1)
    ap.add_argument("--every", type=int, default=2, help="record every N ticks (2 = 15 Hz)")
    ap.add_argument("--shard", type=int, default=4, help="episodes per shard")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seeds[0] * 7919 + 1)
    buf, shard, ep = [], 0, 0
    t0 = time.time()
    for seed in range(*a.seeds):
        for _ in range(a.eps_per_seed):
            buf.append(run_episode(seed, ep, rng, every=a.every))
            ep += 1
            if len(buf) >= a.shard:
                _flush(buf, a.out, shard); shard += 1; buf = []
            print(f"ep {ep} seed {seed} frames {sum(len(b['t']) for b in buf)} elapsed {time.time()-t0:.0f}s", flush=True)
    if buf:
        _flush(buf, a.out, shard)
    with open(os.path.join(a.out, "facts.txt"), "w") as f:
        f.write("\n".join(FACT_IDS))


def _flush(buf, out, shard):
    d = {k: np.concatenate([b[k] for b in buf]) for k in buf[0]}
    np.savez_compressed(os.path.join(out, f"shard_{shard:03d}.npz"), **d)


if __name__ == "__main__":
    main()

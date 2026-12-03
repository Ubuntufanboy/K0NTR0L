"""Generate labelled frames from the test games (privileged scripted bots + visible-fact labellers).

Used ONLY offline: to measure how well K0NTR0L's zero-shot perception reads games it has never seen, and to train
anything game-agnostic on games held out from the evaluation.

    python -m eval.perception_data --game hopper --episodes 6 --every 6 --out data/perception
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import time

import numpy as np

GAMES = {
    "hopper": ("games.hopper.game", "games.hopper.facts"),
    "skyline": ("games.skyline.game", "games.skyline.facts"),
    "starsweep": ("games.starsweep.game", "games.starsweep.facts"),
    "tumble": ("games.tumble.window", "games.tumble.facts"),
}


def facts_of(game: str) -> dict[str, list[str]]:
    mod = importlib.import_module(GAMES[game][1])
    out = {}
    for k, v in mod.FACTS.items():
        if isinstance(v, dict):                                  # Turbo Tumble's richer catalog
            out[k] = list(v["train"][:2]) + list(v.get("heldout", [])[:1])
        else:
            out[k] = list(v)
    return out


def label_of(game: str, g) -> dict[str, bool]:
    mod = importlib.import_module(GAMES[game][1])
    return mod.label(g.g if game == "tumble" else g)


def objects_of(game: str, g):
    mod = importlib.import_module(GAMES[game][1])
    if hasattr(mod, "objects"):
        return mod.objects(g)
    return []


def run(game: str, episodes: int, every: int, out: str, seed0: int = 100, max_t: float = 150.0):
    from games.bots import BOTS
    gmod = importlib.import_module(GAMES[game][0])
    facts = facts_of(game)
    names = list(facts)
    os.makedirs(out, exist_ok=True)
    frames, labels, objs, meta, masks = [], [], [], [], []
    t0 = time.time()
    for ep in range(episodes):
        seed = seed0 + ep
        rng = np.random.default_rng(seed)
        g = gmod.GAME(seed=seed, countdown=2.0)
        bot = BOTS[game](rng)
        i = 0
        while not g.done and g.t < max_t:
            keys = bot(g)
            g.step(keys)
            i += 1
            if i % every == 0:
                fr = g.frame()
                lab = label_of(game, g)
                frames.append(fr)
                labels.append([bool(lab.get(n, False)) for n in names])
                objs.append([(n, [round(float(v), 1) for v in b]) for n, b in objects_of(game, g)])
                meta.append({"ep": ep, "seed": seed, "t": round(float(g.t), 2), "keys": sorted(keys)})
                m = getattr(g, "road_mask", None)
                if m is not None:
                    masks.append(m[::4, ::4])
    path = os.path.join(out, f"{game}.npz")
    extra = {"road_mask": np.stack(masks)} if masks else {}
    np.savez_compressed(path, frames=np.stack(frames), labels=np.array(labels, bool), **extra)
    json.dump({"game": game, "facts": facts, "names": names, "objects": objs, "meta": meta},
              open(os.path.join(out, f"{game}.json"), "w"))
    lab = np.array(labels, bool)
    print(f"{game}: {len(frames)} frames in {time.time() - t0:.0f}s; positive rate per fact:",
          {n: round(float(lab[:, j].mean()), 2) for j, n in enumerate(names)}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="all")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--out", default="data/perception")
    a = ap.parse_args()
    for gname in (GAMES if a.game == "all" else [a.game]):
        run(gname, a.episodes, a.every, a.out)


if __name__ == "__main__":
    main()

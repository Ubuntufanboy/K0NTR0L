"""Dense (per-patch) grounding vs crop grid: pointing accuracy on the test games + speed on this GPU.

    python -m bench.dense_bench --model open_clip:ViT-B-16-SigLIP2-256/webli
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from k0ntr0l.perception.eyes import BASELINE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/perception")
    ap.add_argument("--games", default="hopper,skyline,starsweep")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--size", type=int, default=0)
    a = ap.parse_args()
    from k0ntr0l.perception.vl import VLEncoder
    enc = VLEncoder(a.model, grid=None)
    size = a.size or enc.size
    f0 = np.zeros((240, 320, 3), np.uint8)
    for _ in range(3):
        enc.dense(f0, size)
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        enc.dense(f0, size)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 30 * 1000
    t0 = time.perf_counter()
    for _ in range(30):
        enc.images([f0])
    torch.cuda.synchronize()
    ms_global = (time.perf_counter() - t0) / 30 * 1000
    print(f"{a.model} @ {size}: dense {ms:.1f} ms/frame, global-only {ms_global:.1f} ms/frame", flush=True)
    res = {"model": a.model, "size": size, "ms_dense": round(ms, 1), "ms_global": round(ms_global, 1), "games": {}}
    for game in a.games.split(","):
        d = np.load(os.path.join(a.data, f"{game}.npz"))
        frames = d["frames"]                       # decompress once (npz re-reads on every access)
        meta = json.load(open(os.path.join(a.data, f"{game}.json")))
        objs = meta["objects"]
        idx = [i for i in range(len(objs)) if objs[i]][:a.n * 3:3]
        H, W = frames.shape[1:3]
        nouns = sorted({n for i in idx for n, _ in objs[i]})
        T = enc.text(nouns + [BASELINE])
        hits = {n: [] for n in nouns}
        chance = {n: [] for n in nouns}
        for k in range(0, len(idx), 16):
            chunk = idx[k:k + 16]
            _, P = enc.dense([frames[i] for i in chunk], size)
            gh, gw = P.shape[1:3]
            for j, i in enumerate(chunk):
                gt = {}
                for n, b in objs[i]:
                    gt.setdefault(n, []).append(b)
                for n, boxes in gt.items():
                    heat = P[j] @ T[nouns.index(n)] - P[j] @ T[-1]
                    iy, ix = np.unravel_index(int(np.argmax(heat)), heat.shape)
                    cx, cy = (ix + 0.5) / gw * W, (iy + 0.5) / gh * H
                    pad = 0.5 * W / gw
                    inside = any(b[0] - pad <= cx <= b[2] + pad and b[1] - pad <= cy <= b[3] + pad for b in boxes)
                    hits[n].append(inside)
                    # chance: fraction of patch centres that would count as a hit
                    xs = (np.arange(gw) + 0.5) / gw * W
                    ys = (np.arange(gh) + 0.5) / gh * H
                    X, Y = np.meshgrid(xs, ys)
                    m = np.zeros_like(X, bool)
                    for b in boxes:
                        m |= (X >= b[0] - pad) & (X <= b[2] + pad) & (Y >= b[1] - pad) & (Y <= b[3] + pad)
                    chance[n].append(float(m.mean()))
        res["games"][game] = {n: {"hit": round(float(np.mean(hits[n])), 3), "chance": round(float(np.mean(chance[n])), 3),
                                  "n": len(hits[n])} for n in nouns if hits[n]}
        print(game, res["games"][game], flush=True)
    out = "results/dense_bench.json"
    allr = json.load(open(out)) if os.path.exists(out) else {}
    allr[f"{a.model}@{size}"] = res
    json.dump(allr, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()

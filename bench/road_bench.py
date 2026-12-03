"""Does dense grounding find the road in a chase-cam racer it was never tuned on? (Skyline road masks = truth)

For each phrase: x of the heat-weighted centroid in the lower 60% of the frame vs. the true road centre there.
    python -m bench.road_bench
"""
import json, sys
import numpy as np
from k0ntr0l.perception.eyes import BASELINE
from k0ntr0l.perception.vl import VLEncoder

enc = VLEncoder(sys.argv[1] if len(sys.argv) > 1 else "open_clip:ViT-B-16-SigLIP2-256/webli", grid=None)
d = np.load("data/perception/skyline.npz")
F, M = d["frames"], d["road_mask"]
idx = np.arange(0, len(F), 7)[:300]
phrases = ["the road", "the gray road", "asphalt road", "the race track", "the road ahead"]
T = enc.text(phrases + [BASELINE])
errs = {p: [] for p in phrases}
signs = {p: [] for p in phrases}
for k in range(0, len(idx), 16):
    ch = idx[k:k + 16]
    _, P = enc.dense([F[i] for i in ch])
    gh, gw = P.shape[1:3]
    for j, i in enumerate(ch):
        m = M[i]                                       # (60, 80) road mask (downsampled 4x)
        rows = m[int(m.shape[0] * 0.55):]
        xs = np.nonzero(rows)[1]
        if len(xs) < 20:
            continue
        true_x = xs.mean() / m.shape[1]
        for pi, ph in enumerate(phrases):
            v = P[j] @ T[pi] - P[j] @ T[-1]
            v = v[int(gh * 0.4):]                      # lower 60%
            w = np.exp((v - v.max()) / 0.02); w /= w.sum()
            X = (np.arange(gw) + 0.5) / gw
            x = float((w.sum(0) * X).sum())
            errs[ph].append(abs(x - true_x))
            signs[ph].append(np.sign(x - 0.5) == np.sign(true_x - 0.5) if abs(true_x - 0.5) > 0.08 else None)
out = {}
for ph in phrases:
    s = [v for v in signs[ph] if v is not None]
    out[ph] = {"mean_abs_err": round(float(np.mean(errs[ph])), 3), "side_correct": round(float(np.mean(s)), 3), "n_side": len(s)}
    print(ph, out[ph])
json.dump(out, open("results/road_bench.json", "w"), indent=1)

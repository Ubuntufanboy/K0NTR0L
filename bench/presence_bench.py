"""When is a steer target actually on screen? Peak patch margin (best patch vs. neutral caption) for present vs.
absent objects on the test games -> threshold for gating the steer servo.
    python -m bench.presence_bench
"""
import json
import numpy as np
from bench.encoder_bench import auroc
from k0ntr0l.perception.eyes import BASELINE
from k0ntr0l.perception.vl import VLEncoder

enc = VLEncoder("open_clip:ViT-B-16-SigLIP2-256/webli", grid=None)
QUERIES = {"hopper": {"an enemy": "an enemy", "coins": "a coin", "the crystal gate": "the goal"},
           "starsweep": {"enemy bullets": "a bullet", "enemies": "an enemy", "asteroids": "an asteroid",
                         "power-ups": "a power-up"},
           "skyline": {"other cars": "a car", "item boxes": "an item box"}}
res, allp, alla = {}, [], []
for game, qs in QUERIES.items():
    d = np.load(f"data/perception/{game}.npz")
    F = d["frames"]
    meta = json.load(open(f"data/perception/{game}.json"))
    idx = np.arange(0, len(F), max(1, len(F) // 400))[:400]
    T = enc.text(list(qs) + [BASELINE])
    peaks = {q: [] for q in qs}
    pres = {q: [] for q in qs}
    for k in range(0, len(idx), 16):
        ch = idx[k:k + 16]
        _, P = enc.dense([F[i] for i in ch])
        for j, i in enumerate(ch):
            nouns = {n for n, _ in meta["objects"][i]}
            for qi, (q, noun) in enumerate(qs.items()):
                v = P[j] @ T[qi] - P[j] @ T[-1]
                peaks[q].append(float(v.max()))
                pres[q].append(noun in nouns)
    res[game] = {}
    for q in qs:
        p, y = np.array(peaks[q]), np.array(pres[q])
        res[game][q] = {"auroc": None if auroc(p, y) is None else round(auroc(p, y), 3),
                        "present_med": round(float(np.median(p[y])), 4) if y.any() else None,
                        "absent_med": round(float(np.median(p[~y])), 4) if (~y).any() else None,
                        "pos_rate": round(float(y.mean()), 2)}
        allp += list(p[y]); alla += list(p[~y])
    print(game, res[game], flush=True)
allp, alla = np.array(allp), np.array(alla)
for thr in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
    print(f"thr {thr}: keep present {np.mean(allp > thr):.2f}, reject absent {np.mean(alla <= thr):.2f}")
json.dump(res, open("results/presence_bench.json", "w"), indent=1)

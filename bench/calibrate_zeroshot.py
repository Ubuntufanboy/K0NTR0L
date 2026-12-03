"""Fit the cold-start probability calibration for one encoder: P(true) = sigmoid(a * (margin - c)), where
margin = cos(frame, statement) - cos(frame, "a screenshot of a video game").

Fitted on our test games' visible-fact labels; reported leave-one-game-out, so the numbers say how well the
calibration transfers to a game it was not fitted on (like the mystery game).

    python -m bench.calibrate_zeroshot --model open_clip:ViT-B-16-SigLIP2-256/webli
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from k0ntr0l.perception.eyes import BASELINE, CALIB_FILE


def fit_logistic(m: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, iters: int = 3000, lr: float = 0.5):
    """1-D logistic regression on standardised margins (balanced weights). Returns a, c in margin units."""
    mu, sd = m.mean(), m.std() + 1e-9
    x = (m - mu) / sd
    w = np.ones_like(x) if w is None else w
    A, B = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A * x + B)))
        g = (p - y) * w
        A -= lr * (g * x).sum() / w.sum()
        B -= lr * g.sum() / w.sum()
    a = A / sd
    c = mu - B * sd / A
    return float(a), float(c)


def ece(p, y, bins=10):
    e, n = 0.0, len(p)
    for i in range(bins):
        s = (p >= i / bins) & (p < (i + 1) / bins + (1e-9 if i == bins - 1 else 0))
        if s.any():
            e += s.sum() / n * abs(p[s].mean() - y[s].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/perception")
    ap.add_argument("--games", default="hopper,skyline,starsweep,tumble")
    ap.add_argument("--max-frames", type=int, default=800)
    ap.add_argument("--out", default="results/calibration_zeroshot.json")
    a = ap.parse_args()
    from k0ntr0l.perception.vl import VLEncoder
    enc = VLEncoder(a.model, grid=None)
    per = {}
    for game in a.games.split(","):
        d = np.load(os.path.join(a.data, f"{game}.npz"))
        meta = json.load(open(os.path.join(a.data, f"{game}.json")))
        rng = np.random.default_rng(1)
        idx = np.sort(rng.choice(len(d["frames"]), size=min(a.max_frames, len(d["frames"])), replace=False))
        E = enc.images(list(d["frames"][idx]))
        base = E @ enc.text([BASELINE])[0]
        M, Y, W = [], [], []
        for j, name in enumerate(meta["names"]):
            y = d["labels"][idx, j].astype(float)
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            for ph in meta["facts"][name]:
                m = E @ enc.text([ph])[0] - base
                M.append(m)
                Y.append(y)
                # balance positives / negatives per statement so frequent facts don't dominate
                W.append(np.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean())))
        per[game] = (np.concatenate(M), np.concatenate(Y), np.concatenate(W))
        print(game, "statements x frames:", len(per[game][0]), flush=True)
    res = {"model": a.model, "leave_one_game_out": {}}
    for held in per:
        m = np.concatenate([per[g][0] for g in per if g != held])
        y = np.concatenate([per[g][1] for g in per if g != held])
        w = np.concatenate([per[g][2] for g in per if g != held])
        ca, cc = fit_logistic(m, y, w)
        mh, yh, wh = per[held]
        p = 1 / (1 + np.exp(-ca * (mh - cc)))
        on = p > 0.6
        tpr = float((on & (yh > 0)).sum() / max(1, (yh > 0).sum()))
        fpr = float((on & (yh == 0)).sum() / max(1, (yh == 0).sum()))
        res["leave_one_game_out"][held] = {"a": round(ca, 2), "c": round(cc, 4), "ece": round(ece(p, yh), 3),
                                           "tpr_at_0.6": round(tpr, 3), "fpr_at_0.6": round(fpr, 3),
                                           "balanced_acc_0.5": round(float(((p > 0.5) == (yh > 0)).astype(float).dot(wh) / wh.sum()), 3)}
        print(held, res["leave_one_game_out"][held], flush=True)
    m = np.concatenate([v[0] for v in per.values()])
    y = np.concatenate([v[1] for v in per.values()])
    w = np.concatenate([v[2] for v in per.values()])
    ca, cc = fit_logistic(m, y, w)
    res["all"] = {"a": round(ca, 2), "c": round(cc, 4)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    cal = json.load(open(CALIB_FILE)) if os.path.exists(CALIB_FILE) else {}
    cal[a.model] = {"a": round(ca, 3), "c": round(cc, 5), "tau": cal.get(a.model, {}).get("tau", 0.01)}
    json.dump(cal, open(CALIB_FILE, "w"), indent=1)
    print("saved calibration", cal[a.model], flush=True)


if __name__ == "__main__":
    main()

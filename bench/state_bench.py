"""Which statement score gives the LLM a truthful picture of what is on screen? (and --fit: the level calibration)

The Soku test (2026-11-21) showed the history-relative score ("50% = as usual") ranking "The window is in a UI menu"
near the top in the middle of a fight: a lasting state becomes "as usual" after ~20 s, so its score is noise. This
bench replays labelled frames in time order through each score and reports

  stmt AUROC   per statement, across frames: does the score track the truth over time?
  rank AUROC   per frame, across statements: are the true statements listed above the false ones? (what the LLM
               reads in "K0NTR0L SEES")
  TPR / FPR    how often a statement crosses the 0.6 rule threshold when it is true / false

on two sets:
  soku  frames cut from public Touhou Hisoutensoku videos (not in the repo), labelled match / menu / dialogue /
        other and black; the statements are the ones the plugin and the LLM used in the real run
  dev   our own dev games' visible-fact labels (data/perception)

--fit sets the level calibration (calibration.json level_a / level_c) on the dev games only: 50% where a balanced
logistic puts it, 60% (the rule threshold) at the score that 10% of false statements exceed.

    python -m bench.state_bench [--fit] --soku data/soku_web --out results/state_bench.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from k0ntr0l.perception.eyes import BASELINE, CALIB_FILE, GENERIC, level_scores

MENU = ["The window is in a UI menu", "Menu open", "Is menu open"]
MATCH = ["The game is clearly in a match", "Is match running"]
BLACK = ["The screen is entirely black"]
OTHER = ["Youmus health is low", "Cirnos health is low", "Enemy visible", "Hit confirmation", "Enemy distance",
         "Health bars", "Countdown remaining",
         "The card in the bottom left side of the screen has a yellow shining border and isn't dull"]
SOKU_STATEMENTS = MENU + MATCH + BLACK + OTHER
DEV_GAMES = ["hopper", "skyline", "starsweep", "tumble"]


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def relative_replay(M, t, ep, a_cal, c_cal):
    """The pre-2026-11-21 score (Eyes._adaptive) at the frames' own timestamps. Trust in history ramps over the
    first 2 s of each episode like n/40 ticks at 20 Hz."""
    P = np.zeros_like(M)
    for s in range(M.shape[1]):
        mu = var = last = t0 = prev = None
        for k in range(M.shape[0]):
            m = M[k, s]
            if ep[k] != prev:
                mu, var, last, t0, prev = m, 0.0, t[k], t[k], ep[k]
            dt = max(1e-3, t[k] - last)
            a = 1.0 - np.exp(-dt / 20.0)
            mu += a * (m - mu)
            var += a * ((m - mu) ** 2 - var)
            last = t[k]
            z = (m - mu) / max(np.sqrt(max(var, 0.0)), 0.004)
            w = min(1.0, (t[k] - t0) / 2.0)
            P[k, s] = w / (1 + np.exp(-1.5 * (z - 0.5))) + (1 - w) / (1 + np.exp(-a_cal * (m - c_cal)))
    return P


def flat(P, Y):
    ok = ~np.isnan(Y)
    return P[ok], Y[ok] > 0


def evaluate(P, Y, on=0.6):
    """Y [N, S]: 1 true, 0 false, nan unknown."""
    st = [auroc(P[~np.isnan(Y[:, s]), s], Y[~np.isnan(Y[:, s]), s] > 0) for s in range(Y.shape[1])]
    rk = []
    for k in range(Y.shape[0]):
        ok = ~np.isnan(Y[k])
        if ok.sum() >= 2:
            v = auroc(P[k, ok], Y[k, ok] > 0)
            if not np.isnan(v):
                rk.append(v)
    p, y = flat(P, Y)
    return {"stmt_auroc": round(float(np.nanmean(st)), 3), "rank_auroc": round(float(np.mean(rk)), 3) if rk else None,
            "tpr@0.6": round(float((p[y] > on).mean()), 3), "fpr@0.6": round(float((p[~y] > on).mean()), 3),
            "per_stmt": [None if np.isnan(v) else round(v, 3) for v in st]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soku", default="data/soku_web")
    ap.add_argument("--dev", default="data/perception")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fit", action="store_true", help="write level_a / level_c for this encoder to calibration.json")
    ap.add_argument("--out", default="results/state_bench.json")
    a = ap.parse_args()
    from PIL import Image

    from bench.calibrate_zeroshot import fit_logistic
    from k0ntr0l.perception.vl import DEFAULT_MODEL, VLEncoder
    enc = VLEncoder(a.model or DEFAULT_MODEL, grid=None)
    tag = enc.spec.replace("/", "_").replace(":", "_")
    cal_all = json.load(open(CALIB_FILE)) if os.path.exists(CALIB_FILE) else {}
    cal = cal_all.get(enc.spec, {})

    def embed(frames, cache):
        if os.path.exists(cache):
            return np.load(cache)
        G = np.concatenate([enc.dense(f)[0] for f in frames])
        np.save(cache, G)
        return G

    sets = {}
    for g in DEV_GAMES:
        d = np.load(os.path.join(a.dev, f"{g}.npz"))
        meta = json.load(open(os.path.join(a.dev, f"{g}.json")))
        sets[g] = dict(G=embed(d["frames"], os.path.join(a.dev, f"emb_{g}_{tag}.npy")), Y=d["labels"].astype(float),
                       stm=[meta["facts"][n][0] for n in meta["names"]],
                       t=np.array([m["t"] for m in meta["meta"]]), ep=[m["ep"] for m in meta["meta"]])
    if os.path.isdir(a.soku):
        L = json.load(open(os.path.join(a.soku, "labels.json")))
        G = embed((np.asarray(Image.open(os.path.join(a.soku, l["file"])).convert("RGB")) for l in L),
                  os.path.join(a.soku, f"emb_{tag}.npy"))
        cls = np.array([l["cls"] for l in L])
        black = np.array([l["black"] for l in L])
        Y = np.full((len(L), len(SOKU_STATEMENTS)), np.nan)
        for j, s in enumerate(SOKU_STATEMENTS):
            if s in MENU:                                   # dialogue / loading screens: not labelled for "menu"
                Y[cls == "menu", j], Y[(cls == "match") | black, j] = 1, 0
            elif s in MATCH:
                Y[:, j] = cls == "match"
            elif s in BLACK:
                Y[:, j] = black
        sets["soku"] = dict(G=G, Y=Y, stm=SOKU_STATEMENTS, t=np.array([l["t"] for l in L]),
                            ep=[l["video"] for l in L], cls=cls, black=black)

    TG = enc.text(GENERIC)
    for D in sets.values():
        S = D["G"] @ enc.text(D["stm"]).T
        SG = D["G"] @ TG.T
        D["margin"] = S - SG[:, :1]                         # vs the single neutral caption (pre-2026-11-21)
        D["level"] = level_scores(S, SG)

    if a.fit:
        x = np.concatenate([flat(sets[g]["level"], sets[g]["Y"])[0] for g in DEV_GAMES])
        y = np.concatenate([flat(sets[g]["level"], sets[g]["Y"])[1] for g in DEV_GAMES])
        w = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        _, c = fit_logistic(x, y, w)
        thr = float(np.quantile(x[~y], 0.90))
        la = float(np.log(1.5) / max(1e-4, thr - c))
        cal.update({"level_a": round(la, 2), "level_c": round(float(c), 5)})
        cal_all[enc.spec] = cal
        json.dump(cal_all, open(CALIB_FILE, "w"), indent=1)
        print(f"saved level calibration: a={la:.2f} c={c:.5f} (60% at level {thr:.4f})")
    la, lc = float(cal.get("level_a", 17.5)), float(cal.get("level_c", 0.024))
    a_cal, c_cal = float(cal.get("a", 40.0)), float(cal.get("c", 0.02))

    res = {"model": enc.spec, "level_a": la, "level_c": lc, "sets": {}}
    for name, D in sets.items():
        scores = {"relative (until 2026-11-21)": relative_replay(D["margin"], D["t"], D["ep"], a_cal, c_cal),
                  "level (shipped)": 1 / (1 + np.exp(-la * (D["level"] - lc)))}
        r = {}
        for sname, P in scores.items():
            r[sname] = evaluate(P, D["Y"])
            if name == "soku":
                si = {s: i for i, s in enumerate(SOKU_STATEMENTS)}
                rank = (-P).argsort(1).argsort(1)
                mt, mn = D["cls"] == "match", D["cls"] == "menu"
                mi, ma = si[MENU[0]], si[MATCH[0]]
                r[sname]["per_stmt"] = dict(zip(SOKU_STATEMENTS, r[sname]["per_stmt"]))
                r[sname]["during a match"] = {
                    "menu ranked above match": round(float((P[mt, mi] > P[mt, ma]).mean()), 3),
                    "menu in top 3": round(float((rank[mt, mi] < 3).mean()), 3),
                    "mean P menu": round(float(P[mt, mi].mean()), 3), "mean P match": round(float(P[mt, ma].mean()), 3)}
                r[sname]["in a menu"] = {
                    "menu ranked above match": round(float((P[mn, mi] > P[mn, ma]).mean()), 3),
                    "mean P menu": round(float(P[mn, mi].mean()), 3), "mean P match": round(float(P[mn, ma].mean()), 3)}
            else:
                del r[sname]["per_stmt"]
        res["sets"][name] = r
    if "soku" in sets:
        res["soku_frames"] = {c: int((sets["soku"]["cls"] == c).sum()) for c in sorted(set(sets["soku"]["cls"]))} | \
                             {"black": int(sets["soku"]["black"].sum())}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{'set':10s} {'score':28s} stmtAUROC rankAUROC TPR@.6 FPR@.6")
    for name, r in res["sets"].items():
        for sname, v in r.items():
            print(f"{name:10s} {sname:28s} {v['stmt_auroc']:9.3f} {v['rank_auroc'] or float('nan'):9.3f}"
                  f" {v['tpr@0.6']:6.2f} {v['fpr@0.6']:6.2f}")
    if "soku" in sets:
        for sname, v in res["sets"]["soku"].items():
            print(f"soku {sname}: during a match {v['during a match']}; in a menu {v['in a menu']}")


if __name__ == "__main__":
    main()

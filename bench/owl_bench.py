"""Can an open-vocabulary detector (OWLv2) find named things on a game it has never seen, where SigLIP2's dense heat
map cannot (small sprites)? Tested on Touhou Hisoutensoku frames (data/soku_web, cut from public videos; not in the
repo).

  locate    47 hand-boxed match frames (owl_boxes.json): does the best point for "Cirno" / "Youmu" / "the enemy"
            land inside that character's box (+0.03 margin)? "wrong char" = it landed on the OTHER fighter instead.
  identify  all match frames, labelled by fight: Cirno fights (Youmu arcade frames 139-230, the whole Cirno-vs-Reisen
            replay) vs every other opponent. AUROC of each score for the Cirno queries.

SigLIP2 baseline = what K0NTR0L does now: dense patch similarity minus the neutral caption, softmax centroid
(tau from calibration.json) or the single best patch; presence = the level score of the query as a statement.
(K0NTR0L also weights the heat map toward "me"; single frames have no "me", so that is left out for both.)

    python -m bench.owl_bench --frames data/soku_web --out results/owl_bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from k0ntr0l.perception.eyes import BASELINE, CALIB_FILE, GENERIC, level_scores

TARGETS = {"Cirno": ["Cirno", "a girl with blue hair and ice wings", "a fairy with blue hair"],
           "Youmu": ["Youmu", "a girl with white hair holding a sword", "a swordswoman with silver hair"],
           "enemy": ["the enemy"]}
ANY = ["an anime character", "a character"]
QUERIES = [q for qs in TARGETS.values() for q in qs] + ANY
OWL = "google/owlv2-base-patch16-ensemble"


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def inside(p, box, m=0.03):
    return box[0] - m <= p[0] <= box[2] + m and box[1] - m <= p[1] <= box[3] + m


class OwlScorer:
    def __init__(self, name=OWL, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.device = torch, device
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()
        self.ms = []

    def __call__(self, im, queries):
        """-> scores [N, Q], centres [N, 2] as fractions of the (unpadded) frame. OWLv2 pads to a square at the
        bottom/right, so its normalised boxes are rescaled by side / width and side / height."""
        torch = self.torch
        W, H = im.size
        S = max(W, H)
        inp = self.proc(text=[queries], images=im, return_tensors="pt").to(self.device)
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = self.model(**inp)
            torch.cuda.synchronize()
            self.ms.append((time.perf_counter() - t0) * 1000)
        sc = out.logits[0].sigmoid().cpu().numpy()
        b = out.pred_boxes[0].cpu().numpy()
        c = np.stack([b[:, 0] * S / W, b[:, 1] * S / H], 1)
        return sc, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/soku_web")
    ap.add_argument("--out", default="results/owl_bench.json")
    a = ap.parse_args()
    from PIL import Image

    from k0ntr0l.perception.vl import DEFAULT_MODEL, VLEncoder
    L = [l for l in json.load(open(os.path.join(a.frames, "labels.json"))) if l["cls"] == "match"]
    boxes = {b["file"]: b for b in json.load(open(os.path.join(a.frames, "owl_boxes.json")))}
    enc = VLEncoder(DEFAULT_MODEL, grid=None)
    tau = float(json.load(open(CALIB_FILE)).get(enc.spec, {}).get("tau", 0.01))
    TQ, TB, TG = enc.text(QUERIES), enc.text([BASELINE])[0], enc.text(GENERIC)
    owl = OwlScorer()

    rows = []
    for k, l in enumerate(L):
        im = Image.open(os.path.join(a.frames, l["file"])).convert("RGB")
        sc, cen = owl(im, QUERIES)
        g, P = enc.dense(np.asarray(im))
        gh, gw = P.shape[1:3]
        X, Y = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
        V = P[0] @ TQ.T - (P[0] @ TB)[..., None]                       # [gh, gw, Q]
        r = {"file": l["file"], "video": l["video"], "i": l["i"], "owl": {}, "sig": {}}
        lev = level_scores(g[0] @ TQ.T, g[0] @ TG.T)
        for j, q in enumerate(QUERIES):
            order = np.argsort(-sc[:, j])
            top = [order[0]]
            for n in order[1:50]:                                      # 2nd box: a different place
                if np.hypot(*(cen[n] - cen[top[0]])) > 0.1:
                    top.append(n)
                    break
            v = V[..., j]
            w = np.exp((v - v.max()) / tau)
            w /= w.sum()
            pk = np.unravel_index(v.argmax(), v.shape)
            r["owl"][q] = {"score": float(sc[order[0], j]), "pts": [cen[n].tolist() for n in top]}
            r["sig"][q] = {"level": float(lev[j]), "peak": float(v.max()),
                           "centroid": [float((w * X).sum()), float((w * Y).sum())],
                           "peak_pt": [float(X[pk]), float(Y[pk])]}
        rows.append(r)
        if k % 200 == 0:
            print(f"{k}/{len(L)} frames, OWLv2 {np.median(owl.ms):.0f} ms/frame", flush=True)

    res = {"owl_model": OWL, "owl_ms_median": round(float(np.median(owl.ms[5:])), 1), "locate": {}, "identify": {}}
    # ---- locate (hand-boxed frames)
    byfile = {r["file"]: r for r in rows}
    methods = {"OWLv2 top box": lambda r, q: r["owl"][q]["pts"][0],
               "SigLIP2 centroid (shipped)": lambda r, q: r["sig"][q]["centroid"],
               "SigLIP2 best patch": lambda r, q: r["sig"][q]["peak_pt"]}
    for tgt, qs in TARGETS.items():
        for q in qs:
            for mname, f in methods.items():
                hit = wrong = n = 0
                dist = []
                for fn, b in boxes.items():
                    bx = b["boxes"]
                    if tgt == "enemy":
                        if b["group"] == "C2" or "Youmu" not in bx:
                            continue
                        foes = [n_ for n_ in bx if n_ != "Youmu"]
                        if not foes:
                            continue
                        tb, other = bx[foes[0]], bx["Youmu"]
                    else:
                        if tgt not in bx:
                            continue
                        tb = bx[tgt]
                        others = [v for n_, v in bx.items() if n_ != tgt]
                        other = others[0] if others else None
                    p = f(byfile[fn], q)
                    n += 1
                    hit += inside(p, tb)
                    wrong += other is not None and inside(p, other) and not inside(p, tb)
                    dist.append(np.hypot(p[0] - (tb[0] + tb[2]) / 2, p[1] - (tb[1] + tb[3]) / 2))
                res["locate"].setdefault(tgt, {}).setdefault(q, {})[mname] = {
                    "n": n, "hit": round(hit / n, 3), "wrong_char": round(wrong / n, 3),
                    "median_dist": round(float(np.median(dist)), 3)}
    # both fighters by a generic query: how many of the boxed fighters do the top-2 points cover?
    for q in ANY:
        cov = {"OWLv2 top-2 boxes": 0}
        tot = 0
        for fn, b in boxes.items():
            for nm, bx in b["boxes"].items():
                tot += 1
                cov["OWLv2 top-2 boxes"] += any(inside(p, bx) for p in byfile[fn]["owl"][q]["pts"])
        res["locate"].setdefault("any fighter (top-2)", {})[q] = {k_: round(v / tot, 3) for k_, v in cov.items()} | {"n": tot}
    # ---- identify (fight-level labels over all match frames)
    y = np.array([(r["video"] == "JklAy-huyRg") or (r["video"] == "youmu" and 139 <= r["i"] <= 230) for r in rows])
    res["identify"]["n_pos_neg"] = [int(y.sum()), int((~y).sum())]
    for q in TARGETS["Cirno"]:
        res["identify"][q] = {"OWLv2 max box score": round(auroc([r["owl"][q]["score"] for r in rows], y), 3),
                              "SigLIP2 level (shipped)": round(auroc([r["sig"][q]["level"] for r in rows], y), 3),
                              "SigLIP2 best patch": round(auroc([r["sig"][q]["peak"] for r in rows], y), 3)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump(rows, open(os.path.join(a.frames, "owl_rows.json"), "w"))
    print(f"OWLv2 {OWL}: {res['owl_ms_median']} ms/frame on this GPU")
    print("LOCATE (hit = inside the character's box; wrong = on the other fighter)")
    for tgt, d in res["locate"].items():
        for q, m in d.items():
            if tgt.startswith("any"):
                print(f"  {tgt:10s} {q!r:42s} {m}")
                continue
            print(f"  {tgt:6s} {q!r:42s} " + " | ".join(f"{mn.split(' (')[0]}: {v['hit']:.2f} hit {v['wrong_char']:.2f} wrong"
                                                       for mn, v in m.items()) + f"  (n={next(iter(m.values()))['n']})")
    print(f"IDENTIFY Cirno fights vs others, AUROC (pos, neg = {res['identify']['n_pos_neg']})")
    for q in TARGETS["Cirno"]:
        print(f"  {q!r:42s} {res['identify'][q]}")


if __name__ == "__main__":
    main()

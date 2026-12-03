"""Pick K0NTR0L's cold-start vision-language encoder: speed on this GPU + zero-shot reading of unseen games.

For every encoder and every test game (none of which any encoder was tuned on):
  * statement AUROC: how well cos(frame, statement) ranks frames where a visible fact is true above those where it is
    false (per phrasing, then averaged). 0.5 = chance.
  * template effect: the same with "a video game screenshot: <statement>".
  * pointing: for object nouns ("a car", "an enemy", ...), does the best-matching crop contain such an object?
    compared with the chance rate of a random crop.
  * latency: ms per frame for the full runtime batch (frame + crop grid), batch 1.

    python -m bench.encoder_bench --models "open_clip:ViT-B-16-SigLIP2-256/webli,open_clip:PE-Core-B-16/meta"
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos, neg = scores[labels], scores[~labels]
    if len(pos) < 5 or len(neg) < 5:
        return None
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def box_overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def evaluate(spec: str, data_dir: str, games: list[str], max_frames: int, point_frames: int):
    from k0ntr0l.perception.vl import VLEncoder
    t0 = time.time()
    enc = VLEncoder(spec)
    load_s = time.time() - t0
    res = {"model": spec, "load_s": round(load_s, 1), "games": {}}
    for game in games:
        d = np.load(os.path.join(data_dir, f"{game}.npz"))
        meta = json.load(open(os.path.join(data_dir, f"{game}.json")))
        frames, labels = d["frames"], d["labels"]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(frames), size=min(max_frames, len(frames)), replace=False))
        F = frames[idx]
        L = labels[idx]
        if "ms_per_frame" not in res:
            res["ms_per_frame"] = round(enc.bench(F[0]), 1)
            res["ms_frame_only"] = None
        E = enc.images(list(F))                                      # [N, D]
        g = {"facts": {}}
        for j, name in enumerate(meta["names"]):
            phr = meta["facts"][name]
            a_plain, a_tmpl = [], []
            for p in phr:
                s = E @ enc.text([p])[0]
                a = auroc(s, L[:, j])
                if a is not None:
                    a_plain.append(a)
                s2 = E @ enc.text([f"a video game screenshot: {p}"])[0]
                a2 = auroc(s2, L[:, j])
                if a2 is not None:
                    a_tmpl.append(a2)
            ens = enc.text(phr).mean(0)
            a_ens = auroc(E @ ens, L[:, j])
            if a_plain:
                g["facts"][name] = {"plain": round(float(np.mean(a_plain)), 3), "template": round(float(np.mean(a_tmpl)), 3),
                                    "ensemble": round(a_ens, 3) if a_ens is not None else None,
                                    "pos_rate": round(float(L[:, j].mean()), 3)}
        vals = [v["plain"] for v in g["facts"].values()]
        g["mean_auroc"] = round(float(np.mean(vals)), 3) if vals else None
        g["mean_auroc_template"] = round(float(np.mean([v["template"] for v in g["facts"].values()])), 3) if vals else None
        g["frac_auroc_ge_0.75"] = round(float(np.mean([v >= 0.75 for v in vals])), 3) if vals else None
        # pointing with the crop grid
        objs = meta.get("objects", [])
        if objs and any(objs):
            Hh, Ww = frames.shape[1:3]
            pidx = [i for i in idx[:point_frames] if objs[i]]
            nouns = sorted({n for i in pidx for n, _ in objs[i]})
            if pidx:
                EC = enc.images([frames[i] for i in pidx], crops=True)[:, 1:, :]      # [N, C, D]
                T = enc.text(nouns)
                hits, chance = {n: [] for n in nouns}, {n: [] for n in nouns}
                for k, i in enumerate(pidx):
                    gt = {}
                    for n, b in objs[i]:
                        gt.setdefault(n, []).append((b[0] / Ww, b[1] / Hh, b[2] / Ww, b[3] / Hh))
                    for n, boxes in gt.items():
                        sims = EC[k] @ T[nouns.index(n)]
                        best = enc.boxes[int(np.argmax(sims))]
                        cont = [any(box_overlap(cb, b) > 0.5 * (b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
                                for cb in enc.boxes]
                        hits[n].append(cont[int(np.argmax(sims))])
                        chance[n].append(float(np.mean(cont)))
                g["pointing"] = {n: {"hit": round(float(np.mean(hits[n])), 3), "chance": round(float(np.mean(chance[n])), 3),
                                     "n": len(hits[n])} for n in nouns if hits[n]}
        res["games"][game] = g
        print(f"  {game}: AUROC plain {g['mean_auroc']} template {g['mean_auroc_template']} "
              f">=.75: {g['frac_auroc_ge_0.75']} pointing {g.get('pointing')}", flush=True)
    allv = [v["plain"] for gm in res["games"].values() for v in gm["facts"].values()]
    res["mean_auroc_all"] = round(float(np.mean(allv)), 3)
    del enc
    import torch
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--data", default="data/perception")
    ap.add_argument("--games", default="hopper,skyline,starsweep,tumble")
    ap.add_argument("--max-frames", type=int, default=800)
    ap.add_argument("--point-frames", type=int, default=150)
    ap.add_argument("--out", default="results/encoder_bench.json")
    a = ap.parse_args()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.models.split(","):
        print(spec, flush=True)
        try:
            r = evaluate(spec, a.data, a.games.split(","), a.max_frames, a.point_frames)
        except Exception as e:
            print("  FAILED", type(e).__name__, e, flush=True)
            continue
        print(f"  => {r['ms_per_frame']} ms/frame (frame + crops), mean AUROC {r['mean_auroc_all']}", flush=True)
        out[spec] = r
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

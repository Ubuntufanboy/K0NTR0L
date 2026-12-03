"""Can a small trained "reader" head read statements on a game it has NEVER seen better than zero-shot?

Leave-one-game-out: train on 3 test games' visible-fact labels (frozen encoder features), evaluate per-statement
AUROC + calibration on the 4th game with that game's own phrasings. Compared with the zero-shot score.

    python -m bench.reader_head --model open_clip:ViT-B-16-SigLIP2-256/webli
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from bench.encoder_bench import auroc
from k0ntr0l.perception.eyes import BASELINE


def features(enc, frames, pool=8, bs=32):
    G, P = [], []
    for i in range(0, len(frames), bs):
        g, p = enc.dense(list(frames[i:i + bs]))
        n = p.shape[1]
        k = n // pool
        p = p[:, :k * pool, :k * pool].reshape(p.shape[0], pool, k, pool, k, -1).mean((2, 4))
        p /= np.linalg.norm(p, axis=-1, keepdims=True) + 1e-6
        G.append(g.astype(np.float16))
        P.append(p.reshape(p.shape[0], pool * pool, -1).astype(np.float16))
    return np.concatenate(G), np.concatenate(P)


def build(enc, data, game, max_frames):
    d = np.load(os.path.join(data, f"{game}.npz"))
    meta = json.load(open(os.path.join(data, f"{game}.json")))
    frames, labels = d["frames"], d["labels"]
    rng = np.random.default_rng(3)
    idx = np.sort(rng.choice(len(frames), size=min(max_frames, len(frames)), replace=False))
    G, P = features(enc, frames[idx])
    stmts, lab = [], []
    for j, name in enumerate(meta["names"]):
        y = labels[idx, j]
        if y.sum() < 5 or (~y).sum() < 5:
            continue
        for ph in meta["facts"][name]:
            stmts.append(ph)
            lab.append(y)
    T = enc.text(stmts)
    base = enc.text([BASELINE])[0]
    return {"G": G, "P": P, "T": T, "Y": np.stack(lab, 1), "stmts": stmts, "base": base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="open_clip:ViT-B-16-SigLIP2-256/webli")
    ap.add_argument("--data", default="data/perception")
    ap.add_argument("--games", default="hopper,skyline,starsweep,tumble")
    ap.add_argument("--max-frames", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default="results/reader_head.json")
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    from k0ntr0l.perception.vl import VLEncoder
    enc = VLEncoder(a.model, grid=None)
    D = {g: build(enc, a.data, g, a.max_frames) for g in a.games.split(",")}
    dev = "cuda"

    class Reader(nn.Module):
        def __init__(self, dim, d=192):
            super().__init__()
            self.q = nn.Linear(dim, d)
            self.k = nn.Linear(dim, d)
            self.v = nn.Linear(dim, d)
            self.mlp = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 1))
            self.t = nn.Linear(dim, d)

        def forward(self, G, P, T, z):
            # G [B,D], P [B,N,D], T [B,D], z [B] zero-shot margin
            q = self.q(T)[:, None]
            att = torch.softmax((q * self.k(P)).sum(-1) / q.shape[-1] ** 0.5, -1)        # [B,N]
            r = (att[..., None] * self.v(P)).sum(1)
            pmax = (P @ T[..., None]).squeeze(-1).max(1).values                          # best-patch match
            h = torch.cat([r, self.t(T), z[:, None] * 30, pmax[:, None] * 10], -1)
            return self.mlp(h).squeeze(-1) + 40 * z                                     # residual on zero-shot

    res = {"model": a.model, "held_out": {}}
    for held in D:
        tr = [g for g in D if g != held]
        net = Reader(D[held]["G"].shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
        Gs = {g: torch.tensor(D[g]["G"], device=dev).float() for g in D}
        Ps = {g: torch.tensor(D[g]["P"], device=dev).float() for g in D}
        Ts = {g: torch.tensor(D[g]["T"], device=dev).float() for g in D}
        Ys = {g: torch.tensor(D[g]["Y"], device=dev).float() for g in D}
        Bs = {g: torch.tensor(D[g]["base"], device=dev).float() for g in D}
        rng = np.random.default_rng(0)
        for step in range(a.steps):
            g = tr[step % len(tr)]
            n, s = D[g]["Y"].shape
            fi = torch.tensor(rng.integers(0, n, 256), device=dev)
            si = torch.tensor(rng.integers(0, s, 256), device=dev)
            Gb, Pb, Tb, yb = Gs[g][fi], Ps[g][fi], Ts[g][si], Ys[g][fi, si]
            z = (Gb * Tb).sum(-1) - Gb @ Bs[g]
            logit = net(Gb, Pb, Tb, z)
            pos = yb.mean().clamp(0.05, 0.95)
            w = torch.where(yb > 0, 0.5 / pos, 0.5 / (1 - pos))
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, yb, reduction="none") * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        h = D[held]
        zs, rd = [], []
        with torch.no_grad():
            G, P = Gs[held], Ps[held]
            for j in range(len(h["stmts"])):
                T = Ts[held][j][None].expand(G.shape[0], -1)
                z = (G * T).sum(-1) - G @ Bs[held]
                logit = net(G, P, T, z).cpu().numpy()
                y = h["Y"][:, j].astype(bool)
                zs.append(auroc(z.cpu().numpy(), y))
                rd.append(auroc(logit, y))
        zs = [x for x in zs if x is not None]
        rd = [x for x in rd if x is not None]
        res["held_out"][held] = {"zero_shot_auroc": round(float(np.mean(zs)), 3), "reader_auroc": round(float(np.mean(rd)), 3),
                                 "n_statements": len(rd)}
        print(held, res["held_out"][held], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

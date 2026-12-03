"""Train K0NTR0L's heads (statement scorer + skill policy) on frozen encoder features.

Generic: any game that provides labelled shards (frames, facts, style, btn, ep) plus a fact catalog
{fact_id: {"train": [...], "heldout": [...]}} can be onboarded with this script.

    python -m k0ntr0l.train.train_heads --game tumble --train data/tumble/train --val data/tumble/val \
        --out models/tumble_head.pt
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..perception.encoder import DEFAULT_ENCODER, FrozenEncoder
from ..perception.heads import K0NTR0LHead
from ..perception.text import TextEncoder


@torch.inference_mode()
def soft_labels(btn: np.ndarray, ep: np.ndarray, window: int, start: int = 1) -> dict:
    """Duty-cycle targets: the expert's button distribution over the next `window` records (full 15 Hz rate).
    A bang-bang label is one sample of a duty cycle; its mean over ~250 ms is what a ~10 Hz controller should do."""
    n = len(ep)
    out = {"steer_soft": np.zeros((n, 3), np.float32), "thr_soft": np.zeros((n, 3), np.float32)}
    for i in range(n):
        js = [j for j in range(i + start, min(i + start + window, n)) if ep[j] == ep[i]] or [i]
        for j in js:
            out["steer_soft"][i, btn[j, 0] + 1] += 1
            out["thr_soft"][i, btn[j, 1] + 1] += 1
        out["steer_soft"][i] /= len(js)
        out["thr_soft"][i] /= len(js)
    return out


def load_features(path: str, enc: FrozenEncoder, cache_dir: str, tag: str, bs: int = 32, stride: int = 2,
                  soft_window: int = 4):
    """Load labelled shards one at a time, replacing frames by frozen-encoder tokens (cached per shard)."""
    fs = sorted(glob.glob(os.path.join(path, "shard_*.npz")))
    feats, meta = [], []
    t0 = time.time()
    for f in fs:
        cpath = os.path.join(cache_dir, f"{os.path.basename(path.rstrip('/'))}_{os.path.basename(f)[:-4]}_{tag}_s{stride}.pt")
        d = np.load(f)
        m = {k: d[k][::stride] for k in d.files if k != "frames"}
        m.update({k: v[::stride] for k, v in soft_labels(d["btn"], d["ep"], soft_window).items()})
        if os.path.exists(cpath):
            X = torch.load(cpath)
        else:
            frames = d["frames"][::stride]
            X = torch.cat([enc(frames[i:i + bs]).half() for i in range(0, len(frames), bs)])
            del frames
            torch.save(X, cpath)
        feats.append(X)
        meta.append(m)
        print(f"  {f}: {len(X)} frames, {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([m[k] for m in meta]) for k in meta[0]}
    ids = open(os.path.join(path, "facts.txt")).read().split()
    return torch.cat(feats), out, ids


def prev_index(ep: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """index of the frame `gap` records earlier in the same episode (or itself at episode start)."""
    idx = np.arange(len(ep))
    j = np.maximum(idx - gap, 0)
    bad = ep[j] != ep[idx]
    j[bad] = idx[bad]
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="tumble")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=DEFAULT_ENCODER[0])
    ap.add_argument("--res", type=int, default=DEFAULT_ENCODER[1])
    ap.add_argument("--text", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--act-ahead", type=int, default=1, help="train policy on the expert action N records later")
    ap.add_argument("--stride", type=int, default=2, help="use every Nth recorded frame (15 Hz / 2 = 7.5 Hz)")
    ap.add_argument("--max-posw", type=float, default=3.0)
    ap.add_argument("--soft-window", type=int, default=4, help="duty-cycle label window (records at 15 Hz)")
    ap.add_argument("--soft", action="store_true", help="train the policy on duty-cycle (soft) labels")
    ap.add_argument("--policy-only", action="store_true", help="fine-tune only the policy branch of --init")
    ap.add_argument("--init", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    facts_mod = importlib.import_module(f"games.{a.game}.facts")
    FACTS = facts_mod.FACTS

    enc = FrozenEncoder(a.encoder, a.res)
    os.makedirs(a.cache, exist_ok=True)
    tag = f"{a.encoder.split('.')[0]}_{a.res}"
    Xtr, tr, ids = load_features(a.train, enc, a.cache, tag, stride=a.stride, soft_window=a.soft_window)
    Xva, va, ids_v = load_features(a.val, enc, a.cache, tag, stride=a.stride, soft_window=a.soft_window)
    assert ids == ids_v and all(i in FACTS for i in ids)
    print(f"train {len(Xtr)} frames, val {len(Xva)} frames, {len(ids)} facts, tokens {tuple(Xtr.shape[1:])}", flush=True)

    te = TextEncoder(a.text)
    phr_tr = [(i, p) for i, f in enumerate(ids) for p in FACTS[f]["train"]]
    phr_ho = [(i, p) for i, f in enumerate(ids) for p in FACTS[f]["heldout"]]
    E_tr = torch.from_numpy(te.encode([p for _, p in phr_tr]))
    E_ho = torch.from_numpy(te.encode([p for _, p in phr_ho]))
    fact_of_tr = torch.tensor([i for i, _ in phr_tr])
    by_fact = [torch.nonzero(fact_of_tr == i).flatten() for i in range(len(ids))]

    Ytr = torch.from_numpy(tr["facts"].astype(np.float32))
    Yva = torch.from_numpy(va["facts"].astype(np.float32))
    Ctr = torch.from_numpy(tr["style"].astype(np.float32))
    Cva = torch.from_numpy(va["style"].astype(np.float32))
    # style (speed, lane, seek) -> cond vector matching the manifest skills (speed:[s], lane:[lane, seek])
    def ahead(btn, ep, k):
        j = np.minimum(np.arange(len(ep)) + k, len(ep) - 1)
        j[ep[j] != ep] = np.arange(len(ep))[ep[j] != ep]
        return btn[j]
    Btr = torch.from_numpy(ahead(tr["btn"][:, :2], tr["ep"], a.act_ahead).astype(np.int64) + 1)
    Bva = torch.from_numpy(ahead(va["btn"][:, :2], va["ep"], a.act_ahead).astype(np.int64) + 1)

    Str = torch.from_numpy(tr["steer_soft"])
    Ttr = torch.from_numpy(tr["thr_soft"])
    n_tok, vis_dim = Xtr.shape[1], Xtr.shape[2]
    if a.init:
        head, _ = K0NTR0LHead.load(a.init)
    else:
        head = K0NTR0LHead(n_tok, vis_dim, E_tr.shape[1], Ctr.shape[1], d=a.d)
    pol_params = [p for n_, p in head.named_parameters() if n_.startswith(("q_pol", "read_p", "out_p"))]
    if a.policy_only:
        for p_ in head.parameters():
            p_.requires_grad_(False)
        for p_ in pol_params:
            p_.requires_grad_(True)
    opt = torch.optim.AdamW([p_ for p_ in head.parameters() if p_.requires_grad], 1e-3, weight_decay=1e-3)
    steps = a.epochs * (len(Xtr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    pos = Ytr.mean(0).clamp(1e-3, 1 - 1e-3)
    posw = ((1 - pos) / pos).clamp(min=1.0, max=a.max_posw)
    # balance steer classes a bit (most frames are 'straight')
    sw = torch.bincount(Btr[:, 0], minlength=3).float()
    sw = (sw.sum() / (3 * sw)).clamp(max=4.0)
    rng = np.random.default_rng(0)
    print(f"head params {sum(p.numel() for p in head.parameters())/1e6:.2f}M, steps {steps}", flush=True)

    ep_tr = tr["ep"]
    ep_va = va["ep"]
    step = 0
    t0 = time.time()
    for epoch in range(a.epochs):
        head.train()
        perm = rng.permutation(len(Xtr))
        gaps = rng.integers(1, 3, size=len(Xtr))
        jprev = prev_index(ep_tr, gaps)
        tot = {"s": 0.0, "p": 0.0, "n": 0}
        for b0 in range(0, len(perm) - a.bs + 1, a.bs):
            idx = perm[b0:b0 + a.bs]
            toks = torch.stack([Xtr[idx], Xtr[jprev[idx]]], 1)
            if a.policy_only:
                with torch.no_grad():
                    mem = head.memory(toks)
                ls = torch.zeros(())
            else:
                mem = head.memory(toks)
                # one random training phrasing per fact per sample
                choice = torch.stack([by_fact[f][torch.randint(len(by_fact[f]), (len(idx),))] for f in range(len(ids))], 1)
                q = E_tr[choice]                                   # (B,F,txt)
                q = F.normalize(q + 0.03 * torch.randn_like(q), dim=-1)
                logit = head.score(mem, q)
                ls = F.binary_cross_entropy_with_logits(logit, Ytr[idx], pos_weight=posw)
            sl, tl = head.policy(mem, Ctr[idx])
            if a.soft:
                lp = -(Str[idx] * F.log_softmax(sl, -1)).sum(-1).mean() - (Ttr[idx] * F.log_softmax(tl, -1)).sum(-1).mean()
            else:
                lp = F.cross_entropy(sl, Btr[idx, 0], weight=sw) + F.cross_entropy(tl, Btr[idx, 1])
            loss = ls + 0.5 * lp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot["s"] += ls.item(); tot["p"] += lp.item(); tot["n"] += 1
        sub = np.arange(0, len(Xva), 4)
        m = evaluate(head, Xva[sub], ep_va[sub], Yva[sub], Cva[sub], Bva[sub], E_tr, fact_of_tr, E_ho,
                     torch.tensor([i for i, _ in phr_ho]), ids)
        print(f"epoch {epoch} {time.time()-t0:.0f}s loss_s {tot['s']/tot['n']:.3f} loss_p {tot['p']/tot['n']:.3f} | "
              f"val bal_acc train-phr {m['bal_acc_train_phr']:.3f} heldout-phr {m['bal_acc_heldout_phr']:.3f} "
              f"place {m['place_acc']:.3f} lap {m['lap_acc']:.3f} item {m['item_acc']:.3f} "
              f"steer {m['steer_acc']:.3f} thr {m['thr_acc']:.3f}", flush=True)

    # temperature calibration on val (train phrasings); a policy-only fine-tune keeps the scorer's temperature
    if not a.policy_only:
        T = calibrate(head, Xva, ep_va, Yva, E_tr, fact_of_tr)
        head.temperature.data[:] = T
    T = float(head.temperature)
    m = evaluate(head, Xva, ep_va, Yva, Cva, Bva, E_tr, fact_of_tr, E_ho, torch.tensor([i for i, _ in phr_ho]), ids)
    m["temperature"] = T
    print(json.dumps({k: v for k, v in m.items() if k != "per_fact"}), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    head.save(a.out, {"encoder": a.encoder, "res": a.res, "text_model": a.text, "fact_ids": ids,
                      "known_phrasings": [p for _, p in phr_tr], "metrics": m})
    with open(a.out.replace(".pt", "_metrics.json"), "w") as f:
        json.dump(m, f, indent=1)


@torch.inference_mode()
def all_logits(head, X, ep, E, fact_of, bs=128):
    """logits for every (frame, phrasing) pair -> (N, P)."""
    head.eval()
    j = prev_index(ep, np.full(len(ep), 1))
    out = []
    for i in range(0, len(X), bs):
        idx = np.arange(i, min(i + bs, len(X)))
        mem = head.memory(torch.stack([X[idx], X[j[idx]]], 1))
        out.append(head.score(mem, E))
    return torch.cat(out)


def bal_acc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = y > 0.5, y < 0.5
    if pos.sum() < 3 or neg.sum() < 3:
        return float("nan")
    return 0.5 * ((p[pos] > 0.5).mean() + (p[neg] <= 0.5).mean())


@torch.inference_mode()
def evaluate(head, X, ep, Y, C, B, E_tr, fact_tr, E_ho, fact_ho, ids):
    T = float(head.temperature)
    Ltr = torch.sigmoid(all_logits(head, X, ep, E_tr, fact_tr) / T).numpy()
    Lho = torch.sigmoid(all_logits(head, X, ep, E_ho, fact_ho) / T).numpy()
    Yn = Y.numpy()
    per = {}
    for name, L, fo in (("train_phr", Ltr, fact_tr.numpy()), ("heldout_phr", Lho, fact_ho.numpy())):
        accs = []
        for c in range(L.shape[1]):
            a_ = bal_acc(L[:, c], Yn[:, fo[c]])
            accs.append(a_)
            per.setdefault(ids[fo[c]], {}).setdefault(name, []).append(round(a_, 3) if a_ == a_ else None)
        per["_" + name] = float(np.nanmean(accs))
        if name == "train_phr":
            for c in range(L.shape[1]):
                f = ids[fo[c]]
                pr = L[:, c] >= 0.6
                yt = Yn[:, fo[c]] > 0.5
                d = per.setdefault(f, {}).setdefault("pr@0.6", [0, 0, 0])
                d[0] += int((pr & yt).sum()); d[1] += int(pr.sum()); d[2] += int(yt.sum())
    # readouts with the canonical phrasing (first train phrasing of each fact)
    canon = {}
    for c, f in enumerate(fact_tr.numpy()):
        canon.setdefault(int(f), c)

    def group(prefixes):
        cols = [canon[ids.index(p)] for p in prefixes]
        tgt = [ids.index(p) for p in prefixes]
        return float((Ltr[:, cols].argmax(1) == Yn[:, tgt].argmax(1)).mean())

    place = group([f"place_{k}" for k in range(1, 7)])
    lap = group([f"lap_{k}" for k in range(1, 4)])
    item = group(["no_item", "item_boost", "item_oil", "item_rocket", "item_shield"])
    # calibration error (ECE, 10 bins) on train phrasings
    yy = np.concatenate([Yn[:, f] for f in fact_tr.numpy()])
    pp = Ltr.T.reshape(-1)
    bins = np.clip((pp * 10).astype(int), 0, 9)
    ece = sum(abs(pp[bins == b].mean() - yy[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    # policy
    j = prev_index(ep, np.full(len(ep), 1))
    sa = ta = 0
    for i in range(0, len(X), 256):
        idx = np.arange(i, min(i + 256, len(X)))
        mem = head.memory(torch.stack([X[idx], X[j[idx]]], 1))
        sl, tl = head.policy(mem, C[idx])
        sa += (sl.argmax(-1) == B[idx, 0]).sum().item()
        ta += (tl.argmax(-1) == B[idx, 1]).sum().item()
    for f, d in per.items():
        if isinstance(d, dict) and "pr@0.6" in d:
            tp, npred, npos = d.pop("pr@0.6")
            d["precision@0.6"] = round(tp / npred, 3) if npred else None
            d["recall@0.6"] = round(tp / npos, 3) if npos else None
    return {"bal_acc_train_phr": per.pop("_train_phr"), "bal_acc_heldout_phr": per.pop("_heldout_phr"),
            "place_acc": place, "lap_acc": lap, "item_acc": item, "ece": float(ece),
            "steer_acc": sa / len(X), "thr_acc": ta / len(X), "per_fact": per}


@torch.inference_mode()
def calibrate(head, X, ep, Y, E, fact_of) -> float:
    L = all_logits(head, X, ep, E, fact_of)
    y = Y[:, fact_of]
    best, bt = 1e9, 1.0
    for T in np.linspace(0.5, 3.0, 26):
        nll = F.binary_cross_entropy_with_logits(L / T, y).item()
        if nll < best:
            best, bt = nll, float(T)
    print(f"temperature {bt:.2f} (val nll {best:.4f})", flush=True)
    return bt


if __name__ == "__main__":
    main()

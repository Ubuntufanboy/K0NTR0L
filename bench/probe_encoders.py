"""Pick K0NTR0L's frozen vision encoder by measurement.

For each candidate: extract frozen patch tokens for labelled Turbo Tumble frames, train a small attentive
probe (one learned query per visible fact, cross-attending over the tokens) on training tracks, and report
balanced accuracy on held-out tracks, plus readout accuracy (place / item / lap) and per-frame latency.
"""
import glob, json, sys, time
import numpy as np, torch, timm, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def load(split, step):
    fs = sorted(glob.glob(f"data/tumble/{split}/*.npz"))
    d = [np.load(f) for f in fs]
    fr = np.concatenate([x["frames"] for x in d])[::step]
    fa = np.concatenate([x["facts"] for x in d])[::step].astype(np.float32)
    return fr, fa

IDS = open("data/tumble/probe_train/facts.txt").read().split()
tr_fr, tr_y = load("probe_train", 3)
va_fr, va_y = load("probe_val", 2)
print("train", tr_fr.shape, "val", va_fr.shape, flush=True)

def encoder(name, res):
    kw = {"img_size": res} if name.startswith("vit_") else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
    if hasattr(m, "reparameterize"): m.reparameterize()
    cfg = timm.data.resolve_data_config({}, model=m)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    def run(frames):
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
        f = m.forward_features((x - mean) / std)
        if f.ndim == 4: f = f.flatten(2).transpose(1, 2)            # (B, HW, C)
        else: f = f[:, getattr(m, "num_prefix_tokens", 0):]            # drop cls/reg tokens
        return f
    return run

@torch.no_grad()
def extract(run, frames, bs=32):
    out = []
    for i in range(0, len(frames), bs):
        out.append(run(frames[i:i + bs]).half())
    return torch.cat(out)

class Probe(nn.Module):
    def __init__(self, n_tok, dim, n_fact, d=128):
        super().__init__()
        self.norm = nn.LayerNorm(dim); self.proj = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d)); self.q = nn.Parameter(torch.randn(n_fact, d) * 0.02)
        self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.out = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
    def forward(self, t):
        h = self.proj(self.norm(t.float())) + self.pos
        att = torch.einsum("fd,bnd->bfn", self.q, self.k(h)) / self.q.shape[1] ** 0.5
        z = torch.einsum("bfn,bnd->bfd", att.softmax(-1), self.v(h))
        return self.out(self.mlp(z)).squeeze(-1)

def bal_acc(p, y):
    r = []
    for i in range(y.shape[1]):
        pos, neg = y[:, i] > 0.5, y[:, i] < 0.5
        if pos.sum() >= 5 and neg.sum() >= 5:
            r.append(0.5 * ((p[pos, i] > 0).mean() + (p[neg, i] <= 0).mean()))
        else: r.append(np.nan)
    return np.array(r)

def group_acc(p, y, prefix):
    cols = [i for i, k in enumerate(IDS) if k.startswith(prefix)]
    return float((p[:, cols].argmax(1) == y[:, cols].argmax(1)).mean())

def probe(name, res):
    run = encoder(name, res)
    torch.set_num_threads(1)
    with torch.no_grad():
        x1 = tr_fr[:1]; run(x1); ts = []
        for _ in range(10):
            t0 = time.perf_counter(); run(x1); ts.append(time.perf_counter() - t0)
    lat = 1000 * sorted(ts)[5]
    torch.set_num_threads(4)
    t0 = time.time(); Xtr = extract(run, tr_fr); Xva = extract(run, va_fr); tex = time.time() - t0
    ytr, yva = torch.from_numpy(tr_y), torch.from_numpy(va_y)
    P = Probe(Xtr.shape[1], Xtr.shape[2], ytr.shape[1])
    opt = torch.optim.AdamW(P.parameters(), 1e-3, weight_decay=1e-4)
    posw = ((1 - ytr.mean(0)) / ytr.mean(0).clamp(min=1e-3)).clamp(max=20)
    for ep in range(12):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            j = perm[i:i + 64]
            loss = F.binary_cross_entropy_with_logits(P(Xtr[j]), ytr[j], pos_weight=posw)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pv = torch.cat([P(Xva[i:i + 256]) for i in range(0, len(Xva), 256)]).numpy()
    ba = bal_acc(pv, va_y)
    res_ = dict(model=name, res=res, latency_ms_1t=round(lat, 1), tokens=list(Xtr.shape[1:]), extract_s=round(tex),
                mean_bal_acc=round(float(np.nanmean(ba)), 3),
                place_acc=round(group_acc(pv, va_y, "place_"), 3), lap_acc=round(group_acc(pv, va_y, "lap_"), 3),
                item_acc=round(group_acc(pv, va_y, "item_") if False else float(((pv[:, [IDS.index(k) for k in ['no_item','item_boost','item_oil','item_rocket','item_shield']]].argmax(1)) == (va_y[:, [IDS.index(k) for k in ['no_item','item_boost','item_oil','item_rocket','item_shield']]].argmax(1))).mean()), 3),
                per_fact={k: (None if np.isnan(b) else round(float(b), 3)) for k, b in zip(IDS, ba)})
    print(json.dumps({k: v for k, v in res_.items() if k != "per_fact"}), flush=True)
    return res_

if __name__ == "__main__":
    cands = [("mobilenetv4_conv_small.e2400_r224_in1k", 224), ("vit_pe_core_tiny_patch16_384.fb", 192),
             ("vit_pe_core_tiny_patch16_384.fb", 224), ("vit_small_patch16_dinov3.lvd1689m", 160),
             ("fastvit_mci0.apple_mclip2_dfndr2b", 192)]
    if len(sys.argv) > 1: cands = [c for c in cands if any(a in c[0] for a in sys.argv[1:])]
    rows = [probe(*c) for c in cands]
    json.dump(rows, open("results/encoder_probe.json", "w"), indent=1)

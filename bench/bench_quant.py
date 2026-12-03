"""Does an int8 (dynamic-quantized ONNX) encoder cut K0NTR0L's per-frame latency under LLM load, and does the
trained head still read the screen correctly with it?

    .venv/bin/python bench/bench_quant.py [--load]
"""
import argparse
import glob
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

from k0ntr0l.perception.encoder import FrozenEncoder  # noqa: E402
from k0ntr0l.perception.heads import K0NTR0LHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--load", action="store_true", help="run bench/ollama_load.py in the background")
a = ap.parse_args()
torch.set_num_threads(1)
fp32, int8 = "models/encoder_pe_t_192.onnx", "models/encoder_pe_t_192_int8.onnx"
if not os.path.exists(int8):
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
enc = FrozenEncoder()


def session(p):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])


def prep(frames):
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(enc.res, enc.res), mode="bilinear", antialias=True, align_corners=False)
    return ((x - enc.mean) / enc.std).numpy()


s32, s8 = session(fp32), session(int8)
d = np.load(sorted(glob.glob("data/tumble/val/shard_*.npz"))[0])
frames, facts, ep = d["frames"][::6][:300], d["facts"][::6][:300].astype(bool), d["ep"][::6][:300]
ids = open("data/tumble/val/facts.txt").read().split()
head, ck = K0NTR0LHead.load("models/tumble_head.pt")
from k0ntr0l.perception.text import TextEncoder  # noqa: E402

te = TextEncoder(ck["text_model"])
from games.tumble.facts import FACTS  # noqa: E402

E = torch.from_numpy(te.encode([FACTS[f]["train"][0] for f in ids]))


def accuracy(run):
    toks = [torch.from_numpy(run(prep(frames[i:i + 1]))) for i in range(len(frames))]
    ok = []
    with torch.inference_mode():
        for i in range(len(frames)):
            j = i - 1 if i > 0 and ep[i - 1] == ep[i] else i
            mem = head.memory(torch.stack([toks[i], toks[j]], 1))
            p = torch.sigmoid(head.score(mem, E)[0] / head.temperature).numpy()
            ok.append((p > 0.5) == facts[i])
    ok = np.array(ok)
    pos, neg = facts, ~facts
    bal = np.nanmean([0.5 * (ok[pos[:, c], c].mean() + ok[neg[:, c], c].mean())
                      for c in range(len(ids)) if pos[:, c].sum() >= 3 and neg[:, c].sum() >= 3])
    place = [ids.index(f"place_{k}") for k in range(1, 7)]
    return bal


def latency(run, n=40):
    x = prep(frames[:1])
    for _ in range(5):
        run(x)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        run(x)
        ts.append(time.perf_counter() - t0)
    return 1000 * np.median(ts), 1000 * np.percentile(ts, 95)


runs = {"torch fp32": lambda x: enc.model.forward_features(torch.from_numpy(x))[:, enc.prefix:].numpy(),
        "onnx fp32": lambda x: s32.run(None, {"x": x})[0],
        "onnx int8": lambda x: s8.run(None, {"x": x})[0]}
with torch.inference_mode():
    acc = {k: accuracy(r) for k, r in runs.items()}
load = subprocess.Popen([sys.executable, "bench/ollama_load.py"]) if a.load else None
if load:
    time.sleep(8)
try:
    with torch.inference_mode():
        for k, r in runs.items():
            m, p95 = latency(r)
            print(f"{k:11s} | {'LLM load' if load else 'no LLM  '} | {m:6.1f} ms (p95 {p95:6.1f}) | head bal-acc {acc[k]:.3f}",
                  flush=True)
finally:
    if load:
        load.terminate()

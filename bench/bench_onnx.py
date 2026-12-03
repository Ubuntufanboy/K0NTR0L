"""Export K0NTR0L's frozen encoder to ONNX and compare CPU latency against PyTorch eager.

    .venv/bin/python bench/bench_onnx.py [--cpus 0 1]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k0ntr0l.perception.encoder import FrozenEncoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cpus", type=int, nargs="*", default=None)
ap.add_argument("--out", default="models/encoder_pe_t_192.onnx")
a = ap.parse_args()
if a.cpus:
    os.sched_setaffinity(0, set(a.cpus))
torch.set_num_threads(1)
enc = FrozenEncoder()
x = torch.randn(1, 3, enc.res, enc.res)


class Wrap(torch.nn.Module):
    def __init__(self, m, prefix):
        super().__init__()
        self.m, self.prefix = m, prefix

    def forward(self, x):
        return self.m.forward_features(x)[:, self.prefix:]


w = Wrap(enc.model, enc.prefix).eval()
if not os.path.exists(a.out):
    torch.onnx.export(w, (x,), a.out, input_names=["x"], output_names=["tokens"], opset_version=18, dynamo=False)
import onnxruntime as ort  # noqa: E402

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
xn = x.numpy()
with torch.inference_mode():
    ref = w(x).numpy()
out = sess.run(None, {"x": xn})[0]
print("max abs diff vs torch:", float(np.abs(out - ref).max()))


def bench(fn, n=30):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1000 * np.median(ts), 1000 * np.percentile(ts, 95)


with torch.inference_mode():
    tt = bench(lambda: w(x))
to = bench(lambda: sess.run(None, {"x": xn}))
print(f"cpus={a.cpus} torch eager: {tt[0]:.1f} ms (p95 {tt[1]:.1f}) | onnxruntime: {to[0]:.1f} ms (p95 {to[1]:.1f})")

"""Run many end-to-end games in a row and collect a summary (each run isolated: a failure never stops the batch).

    python -m eval.matrix --tasks skyline/place_3,hopper/goal --seeds 31,32 --llm ollama:qwen3.5:9b@127.0.0.1:11435 \
        --out results/matrix_dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback


def run_isolated(task, seed, llm, display, run_dir, mode="llm", orders=None, timeout=420):
    """One game per subprocess: every run loads its own encoder/OCR, and a long batch in one process leaks memory
    (15 GB box without swap: the OOM killer took Ollama down)."""
    cmd = [sys.executable, "-m", "eval.play_eval", "--task", task, "--seed", str(seed), "--llm", llm,
           "--display", display, "--out", run_dir, "--mode", mode]
    if orders is not None:
        cmd += ["--orders", orders]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    for ln in p.stdout.splitlines():
        if ln.startswith(("==", "[brief")):
            print(ln, flush=True)
    game, tid = task.split("/")
    path = os.path.join(run_dir, f"{game}_{tid}_s{seed}_{mode}.json")
    if p.returncode != 0 or not os.path.exists(path):
        raise RuntimeError(f"exit {p.returncode}: {p.stderr[-600:]}")
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="31")
    ap.add_argument("--llm", default="ollama:qwen3.5:9b@127.0.0.1:11435")
    ap.add_argument("--display", default=":99")
    ap.add_argument("--out", default="results/matrix.jsonl")
    ap.add_argument("--run-dir", default="results/play")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for task in a.tasks.split(","):
            try:
                r = run_isolated(task, seed, a.llm, a.display, a.run_dir)
                row = {"task": task, "seed": seed, "llm": a.llm, "verdict": r["verdict"], "llm_turns": r["llm_turns"],
                       "llm_latency_median": r["llm_latency_median"], "k0ntr0l": r["k0ntr0l"],
                       "first_orders": r["turns"][0]["plan"] if r["turns"] else None}
            except Exception as e:
                row = {"task": task, "seed": seed, "llm": a.llm, "error": f"{type(e).__name__}: {e}",
                       "trace": traceback.format_exc()[-800:]}
                print("RUN FAILED", task, seed, row["error"], flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
    print("MATRIX_DONE", flush=True)


if __name__ == "__main__":
    main()

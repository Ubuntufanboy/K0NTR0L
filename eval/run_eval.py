"""Run the instruction-following suite and summarise.

    python -m eval.run_eval --modes default oracle llm --seeds 6001 6002 --out results/eval1

`default` (no plan) and `oracle` (hand-written plan) bracket the LLM: default = chance with plain driving,
oracle = what System 1 achieves with ideal orders. The LLM's score should be read against both.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from .run_race import run
from .tasks import suite


def summarise(out_dir: str) -> str:
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))) if not f.endswith("summary.json")]
    judges = {t.tid: t.judge for t in suite()}
    by = defaultdict(list)
    for r in rows:
        if r["mode"] == "default":
            # the default plan ignores instructions, so one race is a chance baseline for EVERY task
            for tid, judge in judges.items():
                rr = dict(r, task=tid, verdict=judge({"events": r["events"], "result": r["result"]}))
                by[(r["mode"], tid)].append(rr)
        else:
            by[(r["mode"], r["task"])].append(r)
    modes = sorted({m for m, _ in by})
    tasks = [t.tid for t in suite() if any((m, t.tid) in by for m in modes)]
    lines = ["| task | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    tot = defaultdict(lambda: [0, 0])
    perr = defaultdict(list)
    for t in tasks:
        cells = []
        for m in modes:
            rs = by.get((m, t), [])
            s = sum(bool(r["verdict"]["success"]) for r in rs)
            tot[m][0] += s
            tot[m][1] += len(rs)
            places = ",".join(str(r["result"]["place"]) for r in rs)
            for r in rs:
                if "place_error" in r["verdict"]:
                    perr[m].append(r["verdict"]["place_error"])
            cells.append(f"{s}/{len(rs)} (P:{places})" if rs else "-")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("| **success rate** | " + " | ".join(f"**{tot[m][0]}/{tot[m][1]}**" for m in modes) + " |")
    lines.append("| mean place error | " + " | ".join(
        f"{sum(perr[m]) / len(perr[m]):.2f}" if perr[m] else "-" for m in modes) + " |")
    hz = defaultdict(list)
    lat = defaultdict(list)
    for r in rows:
        hz[r["mode"]].append(r["k0ntr0l"]["hz"])
        if r.get("llm_latency_median"):
            lat[r["mode"]].append(r["llm_latency_median"])
    lines.append("| K0NTR0L Hz (mean) | " + " | ".join(f"{sum(hz[m]) / len(hz[m]):.1f}" for m in modes) + " |")
    lines.append("| LLM turn latency s (median) | " + " | ".join(
        f"{sorted(lat[m])[len(lat[m]) // 2]:.1f}" if lat[m] else "-" for m in modes) + " |")
    md = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md + "\n")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["default", "oracle", "llm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[6001])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--head", default="models/tumble_head.pt")
    ap.add_argument("--llm", default="ollama:qwen3.5:0.8b")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        tids = a.tasks or [t.tid for t in suite()]
        for seed in a.seeds:
            for tid in tids:
                for mode in a.modes:
                    if mode == "default" and tid != tids[0]:
                        continue                     # one default race per seed is judged for all tasks
                    try:
                        run(tid, seed, mode, a.head, a.llm, out_dir=a.out, verbose=False)
                    except Exception as e:  # keep going; record the failure
                        print(f"FAILED {mode} {tid} {seed}: {e}", flush=True)
                    print(f"done {mode} {tid} seed {seed}", flush=True)
    print(summarise(a.out))


if __name__ == "__main__":
    main()

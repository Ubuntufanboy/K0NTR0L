"""Do-nothing baseline: K0NTR0L runs but presses no keys (empty orders). One game per (game, seed); the same log is
judged against every task of that game - tells which instructions are satisfied by doing nothing.

    python -m eval.baseline --games skyline,hopper,starsweep,tumble --seeds 36 --out results/baseline.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from eval.matrix import run_isolated
from eval.play_eval import read_log
from eval.tasks2 import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", default="results/baseline.jsonl")
    ap.add_argument("--run-dir", default="results/baseline")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for game in a.games.split(","):
            tasks = [t for t in TASKS if t.game == game]
            run_isolated(f"{game}/{tasks[0].id}", seed, "-", ":99", a.run_dir, mode="orders", orders=json.dumps({}))
            log = os.path.join(a.run_dir, f"{game}_{tasks[0].id}_s{seed}_orders.game.jsonl")
            ev, tr, res = read_log(log)
            for t in tasks:
                v = t.judge(res, ev, tr)
                row = {"task": f"{game}/{t.id}", "seed": seed, "mode": "do-nothing", "verdict": v}
                print("==", row, flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
    print("BASELINE_DONE", flush=True)


if __name__ == "__main__":
    main()

"""Summarise end-to-end runs (results/play/*.json) into a markdown table.
    python -m eval.summarize results/play --seeds 31 --mode llm
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--games", default=None)
    a = ap.parse_args()
    seeds = {int(s) for s in a.seeds.split(",")} if a.seeds else None
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        d = json.load(open(p))
        if seeds and d["seed"] not in seeds or (a.mode and d["mode"] != a.mode):
            continue
        if a.games and d["task"].split("/")[0] not in a.games.split(","):
            continue
        rows.append(d)
    print("| task | seed | mode | passed | score | key facts | LLM turns | median turn s | K0NTR0L Hz |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in rows:
        v = d["verdict"]
        facts = {k: v[k] for k in v if k not in ("passed", "score", "type", "wall_s", "lag_s", "time")}
        facts = ", ".join(f"{k}={facts[k]}" for k in list(facts)[:5])
        print(f"| {d['task']} | {d['seed']} | {d['mode']} | {'yes' if v.get('passed') else 'no'} | "
              f"{float(v.get('score', 0)):.2f} | {facts} | {d.get('llm_turns')} | {d.get('llm_latency_median')} | "
              f"{d['k0ntr0l'].get('hz')} |")
    if rows:
        print(f"\npassed {sum(bool(d['verdict'].get('passed')) for d in rows)}/{len(rows)}, mean score "
              f"{statistics.mean(float(d['verdict'].get('score', 0)) for d in rows):.2f}")


if __name__ == "__main__":
    main()

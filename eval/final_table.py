"""Final markdown tables: LLM runs vs. the do-nothing baseline, per task.
    python -m eval.final_table
"""
from __future__ import annotations

import glob
import json
import os

from eval.tasks2 import TASKS


def verdict(task, seed, mode="llm", d="results/play"):
    g, t = task.split("/")
    p = os.path.join(d, f"{g}_{t}_s{seed}_{mode}.json")
    return json.load(open(p))["verdict"] if os.path.exists(p) else None


def baseline(task, seed, path="results/baseline.jsonl"):
    if not os.path.exists(path):
        return None
    for ln in open(path):
        r = json.loads(ln)
        if r["task"] == task and r["seed"] == seed:
            return r["verdict"]
    return None


def cell(v):
    if v is None:
        return "–"
    return ("**✓**" if v.get("passed") else "✗") + f" {float(v.get('score', 0)):.2f}"


def main():
    print("### Dev games (seed 36, final code)\n")
    print("| task | do-nothing | LLM + K0NTR0L |")
    print("|---|---|---|")
    n = [0, 0, 0]
    for t in TASKS:
        if t.game == "burrow":
            continue
        tid = f"{t.game}/{t.id}"
        b, l = baseline(tid, 36), verdict(tid, 36)
        n[0] += bool(b and b.get("passed"))
        n[1] += bool(l and l.get("passed"))
        n[2] += l is not None
        print(f"| {tid}: \"{t.instruction}\" | {cell(b)} | {cell(l)} |")
    print(f"| **passed** | **{n[0]}/{n[2]}** | **{n[1]}/{n[2]}** |\n")
    print("### Held-out Burrow\n")
    print("| task | do-nothing (41, 42) | frozen (41, 42) | post-freeze (43, 44) | final (45, 46) |")
    print("|---|---|---|---|---|")
    tot = {k: 0 for k in ("b", "f", "p", "x")}
    for t in TASKS:
        if t.game != "burrow":
            continue
        tid = f"burrow/{t.id}"
        cols = [[baseline(tid, s) for s in (41, 42)], [verdict(tid, s) for s in (41, 42)],
                [verdict(tid, s) for s in (43, 44)], [verdict(tid, s) for s in (45, 46)]]
        for key, c in zip("bfpx", cols):
            tot[key] += sum(bool(v and v.get("passed")) for v in c)
        print(f"| {t.id}: \"{t.instruction}\" | " + " | ".join(" / ".join(cell(v) for v in c) for c in cols) + " |")
    print(f"| **passed** | **{tot['b']}/8** | **{tot['f']}/8** | **{tot['p']}/8** | **{tot['x']}/8** |")


if __name__ == "__main__":
    main()

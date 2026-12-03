"""Separate 'did the LLM give the right orders?' from 'did the race go its way?' for place-target tasks.

    python -m eval.analyze results/eval1 [results/eval1_noreg]
For every LLM race on a place task: exact target match per turn (finish == target, or for the no-regulator
ablation: the orders produce the right speed for every place), the target in force at the finish, and a class:
  right orders + right place | right orders + wrong place | wrong orders + lucky pass | wrong + wrong
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter

from games.tumble.manifest import manifest, manifest_no_regulator
from k0ntr0l.orders import parse_plan

from .prompt_lab import place_score
from .tasks import suite

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}
TASKS = {t.tid: t for t in suite()}


def target_of(tid: str):
    t = TASKS[tid]
    return t.target_place if tid.startswith(("place_", "last")) else None


def analyze(d: str) -> dict:
    rows, turn_ok, turn_n = [], 0, 0
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        if f.endswith("summary.json"):
            continue
        r = json.load(open(f))
        if not r["mode"].startswith("llm"):
            continue
        k = target_of(r["task"])
        if k is None:
            continue
        m = manifest_no_regulator() if r["mode"] == "llm_noreg" else manifest()
        prev = None
        oks = []
        for t in r["turns"]:
            plan = parse_plan(t["reply"], m, prev)
            prev = plan
            if m.regulators:
                ok = plan.aims.get("finish") == ORD[k]
            else:
                ok = place_score(plan, k) == 1.0          # rules produce the right speed for every place
            oks.append(ok)
        turn_ok += sum(oks)
        turn_n += len(oks)
        final_ok = oks[-1] if oks else False
        placed = r["result"]["place"] == k
        cls = ("right orders + right place" if final_ok and placed else "right orders + wrong place" if final_ok
               else "wrong orders + lucky pass" if placed else "wrong orders + wrong place")
        rows.append({"task": r["task"], "seed": r["seed"], "mode": r["mode"], "target": k, "place": r["result"]["place"],
                     "turns_right": f"{sum(oks)}/{len(oks)}", "final_orders_right": final_ok, "class": cls})
    out = {"dir": d, "exact_target_turns": f"{turn_ok}/{turn_n}",
           "exact_target_rate": round(turn_ok / max(turn_n, 1), 3),
           "mean_place_error": round(sum(abs(x["place"] - x["target"]) for x in rows) / max(len(rows), 1), 2),
           "classes": dict(Counter(x["class"] for x in rows)), "races": rows}
    json.dump(out, open(d.rstrip("/") + "_analysis.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        a = analyze(d)
        print(json.dumps({k: v for k, v in a.items() if k != "races"}))
        for x in a["races"]:
            print("  ", x)

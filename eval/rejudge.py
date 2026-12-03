"""Re-judge finished runs from their privileged game logs (e.g. after fixing a judge).
    python -m eval.rejudge results/play/*.json
"""
import json
import sys

from eval.play_eval import read_log
from eval.tasks2 import BY_ID

for path in sys.argv[1:]:
    if path.endswith((".game.jsonl", ".ticks.jsonl")):
        continue
    d = json.load(open(path))
    ev, tr, res = read_log(path.replace(".json", ".game.jsonl"))
    old = d["verdict"]
    d["verdict"] = BY_ID[d["task"]].judge(res, ev, tr)
    d["events"] = ev
    json.dump(d, open(path, "w"), indent=1, default=str)
    if old.get("passed") != d["verdict"].get("passed") or old.get("score") != d["verdict"].get("score"):
        print(f"{path}: {old.get('passed')} -> {d['verdict'].get('passed')}  {d['verdict']}")

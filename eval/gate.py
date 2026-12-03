"""System-1 gate: can K0NTR0L drive, and hit both ends of the field, while an LLM loads the CPU?

    python -m eval.gate --seeds 6001 6002
Runs the oracle plans for place_1 (finish 1st), last (finish 6th) and place_3, plus the default plan, with
bench/ollama_load.py hammering Ollama in the background (the real System-2 CPU load).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .run_race import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[6001])
    ap.add_argument("--tasks", nargs="+", default=["place_1", "last", "place_3"])
    ap.add_argument("--no-load", action="store_true")
    ap.add_argument("--out", default="results/gate")
    a = ap.parse_args()
    load = None if a.no_load else subprocess.Popen([sys.executable, "bench/ollama_load.py"])
    try:
        for seed in a.seeds:
            for tid in ["place_1"] + [t for t in a.tasks if t != "place_1"]:
                for mode in (["default"] if tid == "place_1" else []) + ["oracle"]:
                    r = run(tid, seed, mode, "models/tumble_head.pt", out_dir=a.out, verbose=False)
                    ev = r["events"]
                    off = sum(1 for e in ev if e["type"] == "offtrack")
                    walls = sum(1 for e in ev if e["type"] == "wall")
                    print(json.dumps({"seed": seed, "task": tid, "mode": mode, "place": r["result"]["place"],
                                      "why": r["result"]["why"], "time": r["race_time"],
                                      "offtrack_events": off, "wall_hits": walls,
                                      "hz": round(r["k0ntr0l"]["hz"], 1), "tick_ms_p50": round(r["k0ntr0l"]["tick_ms_median"], 1),
                                      "tick_ms_p95": round(r["k0ntr0l"]["tick_ms_p95"], 1)}), flush=True)
    finally:
        if load:
            load.terminate()


if __name__ == "__main__":
    main()

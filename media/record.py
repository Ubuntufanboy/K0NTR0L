"""Record a real LLM-driven race for the trailer: every K0NTR0L tick (frame + what it saw) and every LLM turn.

    .venv/bin/python -m media.record --task rocket_place_2 --seed 6001
Saves media/footage/<task>_s<seed>.npz (frames) and .json (ticks, events, LLM turns, result). Nothing is staged:
the overlay data in the trailer is exactly what K0NTR0L computed and what the LLM wrote during this race.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from eval.run_race import run

SHOWCASE = ["a car is right behind me", "a car is right in front of me", "an item box is ahead",
            "a rocket is coming at me", "there is oil on the road ahead", "I am off the track",
            "I am holding an item", "the road bends left ahead", "the road bends right ahead"]


class Recorder:
    def __init__(self):
        self.k = None
        self.frames, self.wall, self.ticks, self.events = [], [], [], []

    def hook(self, k, agent):
        if self.k is not None:
            return
        self.k = k
        k._queries(SHOWCASE)                      # embed once, off the System-1 thread
        k.on_tick = self.on_tick
        orig = k._event

        def event(text):
            self.events.append((time.perf_counter(), text))
            orig(text)
        k._event = event

    def on_tick(self, frame, tick):
        k = self.k
        show = dict(zip(SHOWCASE, (float(x) for x in k._score_mem(k._mem, SHOWCASE))))
        self.frames.append(frame.copy())
        self.wall.append(time.perf_counter())
        rules = [(r.cond, r.action, bool(r.active)) for r in k.orders.plan.rules]
        self.ticks.append({"readouts": {n: v[0] for n, v in tick.readouts.items()},
                           "eff": tick.eff, "aims": dict(k.orders.plan.aims), "rules": rules,
                           "probs": {s: round(tick.probs.get(s, 0.0), 3) for s in [r[0] for r in rules] + k.orders.plan.watch},
                           "show": {s: round(p, 3) for s, p in show.items()}, "shots": tick.shots, "ms": round(tick.ms, 1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rocket_place_2")
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--out", default="media/footage")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = Recorder()
    res = run(a.task, a.seed, "llm", "models/tumble_head.pt", out_dir="results/trailer_races", verbose=True,
              hook=rec.hook)
    go = rec.k.t0                                 # race clock zero (set at GO)
    keep = [i for i, w in enumerate(rec.wall) if w >= go]
    name = os.path.join(a.out, f"{a.task}_s{a.seed}")
    np.savez_compressed(name + ".npz", frames=np.stack([rec.frames[i] for i in keep]),
                        t=np.array([rec.wall[i] - go for i in keep]))
    turns = []
    for i, t in enumerate(res.get("turns", [])):
        end = 0.0 if i == 0 else t["t"]           # turn 0 is the pre-race briefing
        turns.append({"start": max(0.0, end - t["latency_s"]) if i else 0.0, "end": end, "reply": t["reply"],
                      "plan": t["plan"], "report": t["report"]})
    meta = {"task": a.task, "seed": a.seed, "instruction": res["instruction"], "verdict": res["verdict"],
            "result": res["result"], "k0ntr0l": res["k0ntr0l"], "llm_latency_median": res.get("llm_latency_median"),
            "ticks": [rec.ticks[i] for i in keep],
            "events": [(round(w - go, 2), txt) for w, txt in rec.events if w >= go],
            "turns": turns, "game_events": res["events"]}
    json.dump(meta, open(name + ".json", "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"saved {name}: {len(keep)} frames, verdict {res['verdict']}", flush=True)


if __name__ == "__main__":
    main()

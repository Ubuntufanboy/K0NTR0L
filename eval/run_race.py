"""Run one real-time race: Turbo Tumble (own process) + K0NTR0L (System 1) + optional LLM (System 2).

    python -m eval.run_race --task place_3 --seed 5001 --mode llm --display
modes: llm (LLM writes the plans), oracle (hand-written plan for the task), default (no plan, plain driving)
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np

from games.tumble.manifest import manifest, manifest_no_regulator
from games.tumble.server import GameServer
from k0ntr0l.io import SharedMemoryGameIO
from k0ntr0l.llm.agent import Agent
from k0ntr0l.llm.backends import make_backend
from k0ntr0l.orders import parse_plan
from k0ntr0l.system1 import K0NTR0L

from .tasks import suite


def run(task_id: str, seed: int, mode: str, head: str, llm: str = "ollama:qwen3.5:0.8b", display: bool = False,
        out_dir: str = "results/races", k_threads: int = 1, llm_threads: int = 2, verbose: bool = True,
        hz: float | None = None, cpus: list[int] | None = None, hook=None, instruction: str | None = None) -> dict:
    """hook(k, agent) is called after construction, before the race starts (e.g. to attach a recorder).
    instruction overrides the task's instruction text (the task's judge still applies)."""
    cpus = cpus if cpus is not None else [int(c) for c in os.environ.get("K0NTR0L_CPUS", "").split(",") if c]
    tasks = {t.tid: t for t in suite()}
    task = tasks[task_id]
    m = manifest_no_regulator() if mode == "llm_noreg" else manifest()
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = f"{stamp}_{mode}_{task_id}_s{seed}"
    srv = GameServer(seed=seed, display=display, cpus=cpus).start()
    io = SharedMemoryGameIO(srv.frame_name, srv.button_name, m.frame_shape, m.buttons)
    k = K0NTR0L(m, head, io, threads=k_threads, cpus=cpus)
    for _ in range(3):                              # look at the starting grid
        k.step(io.grab()[1])
    agent = None
    t_brief = 0.0
    if hook is not None:
        hook(k, None)
    if mode in ("llm", "llm_noreg"):
        backend = make_backend(llm, threads=llm_threads) if llm.startswith("ollama") else make_backend(llm)
        agent = Agent(k, backend, instruction or task.instruction, log_path=os.path.join(out_dir, tag + "_turns.jsonl"))
        if hook is not None:
            hook(k, agent)
        t0 = time.perf_counter()
        rec = agent.turn()                          # pre-race briefing turn (race clock not running yet)
        t_brief = time.perf_counter() - t0
        if verbose:
            print(f"[brief {t_brief:.1f}s] {rec['reply']}", flush=True)
    elif mode == "oracle":
        k.set_plan(parse_plan(json.dumps(task.oracle), m, None))
    srv.go()
    k.t0 = time.perf_counter()
    th = threading.Thread(target=k.run, kwargs={"hz": hz}, daemon=True)
    th.start()
    ath = None
    if mode == "oracle" and task.phases:
        def phaser():
            todo = list(task.phases)
            while todo and io.running():
                ro, opt, plan = todo[0]
                if k._last_ro.get(ro) == opt:
                    k.set_plan(parse_plan(json.dumps(plan), m, k.orders.plan))
                    todo.pop(0)
                time.sleep(0.2)
        threading.Thread(target=phaser, daemon=True).start()
    if agent is not None:
        agent.t0 = k.t0

        def loop():
            while io.running() and not agent._stop:
                rec = agent.turn()
                if verbose:
                    print(f"[t={rec['t']:.0f}s llm {rec['latency_s']:.1f}s] {rec['reply']}", flush=True)
        ath = threading.Thread(target=loop, daemon=True)
        ath.start()
    res = srv.result(timeout=400)
    k.stop()
    if agent is not None:
        agent.stop()
    th.join(timeout=3)
    srv.close()
    if res is None:
        raise RuntimeError("game did not finish")
    verdict = task.judge(res)
    ms = np.array(k.tick_ms) if k.tick_ms else np.zeros(1)
    n_ticks = k.n_ticks
    race_t = res["result"]["time"]
    out = {"task": task_id, "instruction": task.instruction, "seed": seed, "mode": mode,
           "llm": llm if mode.startswith("llm") else None,
           "verdict": verdict, "result": res["result"], "race_time": race_t,
           "k0ntr0l": {"tick_ms_median": float(np.median(ms)), "tick_ms_p95": float(np.percentile(ms, 95)),
                       "ticks": n_ticks, "hz": n_ticks / max(race_t, 1e-6)},
           "brief_s": round(t_brief, 2), "lag_frames": res.get("lag_frames")}
    if agent is not None:
        lat = [t["latency_s"] for t in agent.turns]
        out["llm_turns"] = len(agent.turns)
        out["llm_latency_median"] = float(np.median(lat)) if lat else None
        out["turns"] = agent.turns
    out["events"] = res["events"]
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    if verbose:
        print(json.dumps({k_: v for k_, v in out.items() if k_ not in ("turns", "events")}, default=str), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="place_3")
    ap.add_argument("--seed", type=int, default=5001)
    ap.add_argument("--mode", default="llm", choices=["llm", "llm_noreg", "oracle", "default"])
    ap.add_argument("--head", default="models/tumble_head.pt")
    ap.add_argument("--llm", default="ollama:qwen3.5:0.8b")
    ap.add_argument("--display", action="store_true")
    ap.add_argument("--out", default="results/races")
    a = ap.parse_args()
    run(a.task, a.seed, a.mode, a.head, a.llm, a.display, a.out)


if __name__ == "__main__":
    main()

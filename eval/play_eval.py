"""End-to-end, cold-start run of K0NTR0L on one of the test games - exactly the path a real game takes:

    game window (X display) --OBS window capture (obs-websocket)--> K0NTR0L --XTest keys--> game window
                                                    ^ standing orders | reports v
                                                         LLM (Ollama on the GPU)

K0NTR0L gets only what a user would type into a plugin: the window title, the keys and their descriptions,
a one-line "about", and the instruction. The judge reads the game's privileged log after the run.

    DISPLAY=:99 python -m eval.play_eval --task skyline/place_3 --seed 1 --llm ollama:qwen3.5:9b@127.0.0.1:11435
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time


def read_log(path: str):
    """Privileged game log -> (events, traces, result). games.play writes events as {"type": <event type>, ...}."""
    events, traces, result = [], [], {}
    for ln in open(path):
        r = json.loads(ln)
        t = r.get("type")
        if t == "trace":
            traces.append(r)
        elif t == "result":
            result = r
        elif t not in ("meta", "go"):
            events.append(r)
    return events, traces, result


def plugin_for(game: str):
    from games.play import load
    from k0ntr0l.plugin import GamePlugin
    G = load(game)
    return GamePlugin(name=G.TITLE, keys=dict(G.KEYS), about=getattr(G, "ABOUT", ""), window=G.TITLE)


def run(task_id: str, seed: int, llm: str, mode: str = "llm", display: str = ":99", out_dir: str = "results/play",
        width: int = 640, encoder: str | None = None, orders: str | None = None, verbose: bool = True,
        instruction: str | None = None, record: str | None = None) -> dict:
    from eval.tasks2 import BY_ID
    from k0ntr0l.capture.obs import OBSCapture
    from k0ntr0l.input import make_keyboard
    from k0ntr0l.perception.eyes import Eyes
    from k0ntr0l.runtime import K0NTR0L

    task = BY_ID[task_id]
    instr = instruction or task.instruction
    plugin = plugin_for(task.game)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{task.game}_{task.id}_s{seed}_{mode}"
    log_path = os.path.join(out_dir, tag + ".game.jsonl")
    env = dict(os.environ, DISPLAY=display, SDL_VIDEO_WINDOW_POS="0,0")
    game = subprocess.Popen([sys.executable, "-m", "games.play", task.game, "--seed", str(seed), "--scale", "3",
                             "--log", log_path, "--wait-go"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, env=env)
    line = game.stdout.readline()
    assert line.strip() == "ready", line
    time.sleep(0.5)
    cap = OBSCapture(window=plugin.window, method="auto", x_display=display, width=width)
    kb = make_keyboard(f"xtest:display={display},window={plugin.window}", plugin.key_list())
    eyes = Eyes(plugin, encoder=encoder)
    tele = open(os.path.join(out_dir, tag + ".ticks.jsonl"), "w")

    def recorder(kk, frame, pc):                         # per-tick telemetry for debugging System 1
        rec = {"t": round(pc.t, 3), "keys": sorted(kk.kb.down), "duty": {a: round(b, 2) for a, b in kk.ctrl.duty.items()},
               "me": None if pc.me is None else [round(pc.me[0], 3), round(pc.me[1], 3)],
               "me_conf": round(kk.eyes.motion.state.me_conf, 1) if kk.eyes.motion else None,
               "where": {a: [round(x, 3) for x in b] for a, b in pc.where.items()},
               "probs": {a: round(b, 3) for a, b in pc.probs.items()}, "ro": pc.readouts}
        tele.write(json.dumps(rec) + "\n")

    k = K0NTR0L(plugin, cap, kb, eyes, recorder=recorder)
    strat = None
    if mode == "llm":
        from k0ntr0l.llm.backends import make_backend
        from k0ntr0l.llm.strategist import Strategist
        strat = Strategist(make_backend(llm), plugin, instr)
    k.start()
    t_brief = None
    if strat is not None:
        t0 = time.perf_counter()
        rec = strat.turn(k, briefing=True)                  # first orders while the title card is up
        t_brief = round(time.perf_counter() - t0, 2)
        if verbose:
            print(f"[brief {t_brief}s] {rec.get('plan')}  say: {rec.get('say')}", flush=True)
    elif orders is not None:
        k.set_orders(json.loads(orders))
    game.stdin.write("go\n")
    game.stdin.flush()
    k.t0 = time.perf_counter()
    k.n_ticks = 0                                        # Hz = ticks during the game only (not the briefing)
    finished = {"v": False}

    def done():
        return finished["v"] or game.poll() is not None

    if strat is not None:
        strat.start(k, until=done)
    result_line = None
    last_print = 0
    while True:
        line = game.stdout.readline()
        if not line:
            break
        if line.startswith("result"):
            result_line = line
            finished["v"] = True
            break
        if verbose and time.time() - last_print > 10:
            last_print = time.time()
    finished["v"] = True
    if strat is not None:
        strat.stop()
    k.stop()
    game.wait(timeout=30)
    cap.close()
    try:
        cap.obs.cl.remove_input(cap.source)
    except Exception:
        pass
    eyes.close()
    tele.close()
    # ---- judge (privileged log, after the run)
    events, traces, result = read_log(log_path)
    verdict = task.judge(result, events, traces)
    lat = [t["latency_s"] for t in (strat.turns if strat else [])]
    out = {"task": task_id, "seed": seed, "mode": mode, "llm": llm if strat else None, "instruction": instr,
           "verdict": verdict, "result": result,
           "k0ntr0l": {"ticks": k.n_ticks, "hz": round(k.n_ticks / max(1e-6, result.get("wall_s", 1)), 1),
                       "tick_ms_p50": round(statistics.median(k.tick_ms), 1) if k.tick_ms else None,
                       "eyes_ms_p50": round(statistics.median(eyes.ms), 1) if eyes.ms else None,
                       "capture": cap.stats(), "ocr_passes": eyes.ocr.n if eyes.ocr else 0},
           "llm_turns": len(lat), "llm_latency_median": round(statistics.median(lat), 2) if lat else None,
           "brief_s": t_brief,
           "turns": strat.turns if strat else [], "events": events}
    json.dump(out, open(os.path.join(out_dir, tag + ".json"), "w"), indent=1, default=str)
    if verbose:
        print(f"== {task_id} seed {seed} [{mode}]: {verdict} | {k.n_ticks} ticks, LLM turns {len(lat)} "
              f"(median {out['llm_latency_median']}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mode", default="llm", choices=["llm", "orders"])
    ap.add_argument("--orders", default=None, help="fixed JSON orders for --mode orders")
    ap.add_argument("--llm", default="ollama:qwen3.5:9b@127.0.0.1:11435")
    ap.add_argument("--display", default=":99")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--out", default="results/play")
    a = ap.parse_args()
    run(a.task, a.seed, a.llm, a.mode, a.display, a.out, encoder=a.encoder, orders=a.orders)


if __name__ == "__main__":
    main()

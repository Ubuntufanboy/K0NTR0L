"""Plumbing gate: how fast can K0NTR0L see, and how long from a key press to seeing its effect?

Starts a probe window (black; white while SPACE is held), captures it through OBS (obs-websocket screenshots),
presses SPACE with the chosen keyboard backend and times until a captured frame turns white.

    DISPLAY=:99 python -m bench.latency_probe --kb xtest --out results/plumbing.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

PROBE = r'''
import os, pygame
os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "0,0")
pygame.init()
s = pygame.display.set_mode((320, 240)); pygame.display.set_caption("K0NTR0L probe")
clock = pygame.time.Clock(); on = False
while True:
    for e in pygame.event.get():
        if e.type == pygame.QUIT: raise SystemExit
        if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE: on = True
        if e.type == pygame.KEYUP and e.key == pygame.K_SPACE: on = False
    s.fill((255, 255, 255) if on else (0, 0, 0)); pygame.display.flip(); clock.tick(%d)
'''


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * q))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="xtest:window=K0NTR0L probe")
    ap.add_argument("--game-fps", type=int, default=60)
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--method", default="auto")
    ap.add_argument("--out", default="results/plumbing.json")
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    from k0ntr0l.capture.obs import OBS
    from k0ntr0l.input import make_keyboard

    probe = subprocess.Popen([sys.executable, "-c", PROBE % a.game_fps])
    time.sleep(2.0)
    out = {"display": os.environ.get("DISPLAY"), "game_fps": a.game_fps}
    try:
        obs = OBS()
        out["obs"] = obs.version()
        src = obs.ensure_window_capture("K0NTR0L probe", name="K0NTR0L Probe", method=a.method)
        out["capture_method"] = obs.cl.get_input_settings(src).input_kind
        time.sleep(1.0)
        # 1) raw screenshot throughput for formats / sizes
        thr = {}
        for fmt, w, h in [("jpg", 320, 240), ("png", 320, 240), ("bmp", 320, 240), ("jpg", 640, 480),
                          ("bmp", 640, 480), ("jpg", 1280, 960)]:
            ts = []
            for _ in range(40):
                t0 = time.perf_counter()
                obs.screenshot(src, w, h, fmt, 85)
                ts.append((time.perf_counter() - t0) * 1000)
            thr[f"{fmt}_{w}x{h}"] = {"ms_p50": pct(ts, .5), "ms_p90": pct(ts, .9), "fps": round(1000 / statistics.median(ts), 1)}
            print(fmt, w, h, thr[f"{fmt}_{w}x{h}"], flush=True)
        out["screenshot"] = thr
        # 2) key -> captured-frame latency
        kb = make_keyboard(a.kb, ["space"])
        lat = []
        for i in range(a.trials):
            kb.set(set())
            t_rel = time.perf_counter()
            while obs.screenshot(src, 64, 48, "bmp").mean() > 60 and time.perf_counter() - t_rel < 2:
                pass
            time.sleep(0.15 + 0.037 * (i % 5))          # de-phase against the OBS / game frame clocks
            t0 = time.perf_counter()
            kb.set({"space"})
            while True:
                img = obs.screenshot(src, 64, 48, "bmp")
                t1 = time.perf_counter()
                if img.mean() > 128 or t1 - t0 > 2:
                    break
            lat.append((t1 - t0) * 1000)
        kb.release_all()
        out["key_to_frame_ms"] = {"p10": pct(lat, .1), "p50": pct(lat, .5), "p90": pct(lat, .9), "max": round(max(lat), 1),
                                  "n": len(lat), "backend": a.kb}
        print("key->frame", out["key_to_frame_ms"], flush=True)
        obs.cl.remove_input(src)
    finally:
        probe.terminate()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    prev = json.load(open(a.out)) if os.path.exists(a.out) else {}
    prev[a.kb.split(":")[0] + f"_{a.game_fps}fps_" + out.get("capture_method", "")] = out
    json.dump(prev, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

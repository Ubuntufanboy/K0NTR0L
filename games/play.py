"""Run one of the K0NTR0L test games as an ordinary desktop window driven by the real keyboard.

This is how the mini-games are tested end to end: the game is just a window; OBS captures it; K0NTR0L presses keys
through XTest/uinput exactly as it would for a commercial game. The only extra is a privileged log (events + a 2 Hz
state trace) written for the judge after the run - K0NTR0L never reads it.

    DISPLAY=:99 python -m games.play tumble --seed 7 --scale 3 --log results/runs/x.jsonl --wait-go
    (then write "go" to the game's stdin, or omit --wait-go to start the countdown at once)

Every game module exposes GAME (class) with TITLE, KEYS {key: description}, FPS, and
    g = GAME(seed=..., countdown=...);  g.step(keys_down: set[str]);  g.frame() -> HxWx3 uint8
    g.done, g.result (dict), g.events (list), g.state() (privileged dict)
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import select
import sys
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
if os.environ.get("DISPLAY") and os.environ.get("SDL_VIDEODRIVER", "") in ("", "dummy"):
    os.environ["SDL_VIDEODRIVER"] = "x11"          # the games default to headless; here we want a real window

GAMES = {"tumble": "games.tumble.window", "skyline": "games.skyline.game", "hopper": "games.hopper.game",
         "starsweep": "games.starsweep.game", "burrow": "games.burrow.game"}


def load(name: str):
    return importlib.import_module(GAMES.get(name, name)).GAME


def _jsonable(o):
    import numpy as np
    if isinstance(o, np.ndarray):
        return o.round(2).tolist()
    if isinstance(o, (np.floating,)):
        return round(float(o), 3)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float):
        return round(o, 3)
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--countdown", type=float, default=3.0)
    ap.add_argument("--log", default=None)
    ap.add_argument("--wait-go", action="store_true", help="show the title card until 'go' arrives on stdin")
    ap.add_argument("--hold-end", type=float, default=3.0)
    ap.add_argument("--opts", default="{}", help="JSON kwargs for the game constructor")
    a = ap.parse_args()

    import numpy as np
    import pygame
    from k0ntr0l.input.keys import canon

    G = load(a.game)
    game = G(seed=a.seed, countdown=a.countdown, **json.loads(a.opts))
    f0 = game.frame()
    H, W = f0.shape[:2]
    size = (int(W * a.scale), int(H * a.scale))
    os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "0,0")
    pygame.display.init()
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(G.TITLE)
    clock = pygame.time.Clock()
    log = open(a.log, "w") if a.log else None

    def write(rec):
        if log:
            log.write(json.dumps(rec, default=_jsonable) + "\n")
            log.flush()

    def show(img):
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(img.swapaxes(0, 1)))
        screen.blit(pygame.transform.scale(surf, size), (0, 0))
        pygame.display.flip()

    keymap = {}

    def keys_down():
        pressed = pygame.key.get_pressed()
        out = set()
        for code in G.KEYCODES:
            if pressed[code]:
                out.add(keymap.setdefault(code, canon(pygame.key.name(code))))
        return out

    G.KEYCODES = [pygame.key.key_code(k if len(k) == 1 else {"ctrl": "left ctrl", "shift": "left shift",
                                                              "alt": "left alt", "enter": "return"}.get(k, k))
                  for k in G.KEYS]
    write({"type": "meta", "game": a.game, "title": G.TITLE, "seed": a.seed, "keys": G.KEYS, "fps": G.FPS})
    if a.wait_go:
        print("ready", flush=True)
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return
            show(f0)
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r and sys.stdin.readline().strip() == "go":
                break
    t_wall0 = time.time()
    write({"type": "go", "wall": t_wall0})
    last_trace, n_ev, frames = -1.0, 0, 0
    while not game.done:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                game.done = True
        keys = keys_down()
        game.step(keys)
        frames += 1
        for ev in game.events[n_ev:]:
            write({"type": "event", **ev})
        n_ev = len(game.events)
        t = getattr(game, "t", frames / G.FPS)
        if t - last_trace >= 0.5:
            last_trace = t
            write({"type": "trace", "t": round(t, 2), "keys": sorted(keys), "state": game.trace()
                   if hasattr(game, "trace") else {}})
        show(game.frame())
        clock.tick(G.FPS)
    lag = (time.time() - t_wall0) - frames / G.FPS
    write({"type": "result", **(game.result or {}), "wall_s": round(time.time() - t_wall0, 2), "lag_s": round(lag, 2)})
    print("result", json.dumps(game.result, default=_jsonable), flush=True)
    end = time.time() + a.hold_end
    while time.time() < end:
        pygame.event.pump()
        show(game.frame())
        clock.tick(10)
    if log:
        log.close()


if __name__ == "__main__":
    main()

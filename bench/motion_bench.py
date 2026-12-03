"""Does action-correlated motion find "me" on games K0NTR0L has never seen? (offline, privileged ground truth)

Runs each test game with its scripted bot at 15 Hz (K0NTR0L's tick), feeds frames + held keys to Motion, and
measures the distance between Motion's "me" and the true player position over time.

    python -m bench.motion_bench
"""
from __future__ import annotations

import importlib
import json

import numpy as np

from eval.play_eval import plugin_for
from games.bots import BOTS

GAMES = {"hopper": "games.hopper.game", "starsweep": "games.starsweep.game", "skyline": "games.skyline.game",
         "tumble": "games.tumble.window"}


def truth(game, g, W, H):
    if game == "hopper":
        return ((g.px - g.cam) / W, (g.py - 8) / H)
    if game == "starsweep":
        return (g.x / W, g.y / H)
    if game == "skyline":
        return (0.5, (H - 18) / H)
    if game == "tumble":
        from games.tumble.game import ANCHOR, HUD_H
        return (ANCHOR[0] / W, (ANCHOR[1] + HUD_H) / H)


def main():
    from k0ntr0l.perception.motion import Motion
    out = {}
    for game, mod in GAMES.items():
        G = importlib.import_module(mod).GAME
        plugin = plugin_for(game)
        errs_all, found_t = [], []
        for seed in range(3):
            g = G(seed=500 + seed, countdown=0.5)
            bot = BOTS[game](np.random.default_rng(seed))
            m = Motion(plugin.direction_keys(), plugin.jump_keys())
            t, errs, first = 0.0, [], None
            keys = set()
            for i in range(30 * 60):
                if i % 2 == 0:
                    keys = bot(g)
                g.step(keys)
                if i % 2 == 0:                        # K0NTR0L ticks at 15 Hz
                    f = g.frame()
                    H, W = f.shape[:2]
                    st = m.step(f, i / 30, keys)
                    if st.me is not None and i > 30:
                        tx, ty = truth(game, g, W, H)
                        errs.append(float(np.hypot(st.me[0] - tx, st.me[1] - ty)))
                        if first is None and errs[-1] < 0.15:
                            first = i / 30
                if g.done:
                    break
            errs_all += errs[len(errs) // 3:]          # after warm-up
            found_t.append(first)
        e = np.array(errs_all) if errs_all else np.array([1.0])
        out[game] = {"median_err": round(float(np.median(e)), 3), "within_0.1": round(float((e < 0.1).mean()), 3),
                     "within_0.2": round(float((e < 0.2).mean()), 3), "bad_0.3": round(float((e > 0.3).mean()), 3),
                     "first_found_s": found_t}
        print(game, out[game], flush=True)
    json.dump(out, open("results/motion_bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()

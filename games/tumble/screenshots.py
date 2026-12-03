"""Save a few representative Turbo Tumble screenshots (headless) to screenshots/.

    python -m games.tumble.screenshots
Picks moments by the visible-fact labeller: countdown, pack racing, oil ahead, rocket in flight, shield, spin-out,
item boxes, final lap. Frames are the exact 256x256 image K0NTR0L sees, upscaled 3x (nearest) for viewing.
"""
from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from .facts import label  # noqa: E402
from .game import Style, TumbleGame  # noqa: E402

WANT = ["countdown", "pack", "box_ahead", "oil_ahead", "rocket_near", "shielded", "spinning", "boosting", "final_lap"]


def main(out: str = "screenshots", seeds=(6001, 6002, 6003)):
    os.makedirs(out, exist_ok=True)
    got: dict[str, np.ndarray] = {}
    for seed in seeds:
        g = TumbleGame(seed=seed, countdown=3.0, com_skill=(0.8, 0.93))
        rng = np.random.default_rng(seed)
        style = Style(speed=0.95, lane=0.0)
        while not g.done and len(got) < len(WANT):
            if g.tick % 90 == 0:
                style = Style(speed=float(rng.choice([0.8, 0.95, 1.0])), lane=float(rng.uniform(-0.5, 0.5)))
            g.step(player_ai=style)
            if g.tick % 3:
                continue
            f = label(g)
            for k in WANT:
                if k not in got and f.get(k) and (k != "pack" or (f["car_ahead_close"] and g.t > 5)) and \
                        (k != "final_lap" or f["car_ahead_close"] or f["box_ahead"]):
                    got[k] = g.frame()
        if len(got) == len(WANT):
            break
    for i, k in enumerate(WANT):
        if k in got:
            Image.fromarray(got[k]).resize((768, 768), Image.NEAREST).save(os.path.join(out, f"{i:02d}_{k}.png"))
    # contact sheet
    tiles = [Image.fromarray(got[k]) for k in WANT if k in got]
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 260, rows * 260), (20, 20, 20))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 260 + 2, (i // cols) * 260 + 2))
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(os.path.join(out, "contact_sheet.png"))
    print("saved", [k for k in WANT if k in got], "missing", [k for k in WANT if k not in got])


if __name__ == "__main__":
    main()

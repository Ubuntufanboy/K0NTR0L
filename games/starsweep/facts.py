"""Offline labels of what is VISIBLE in a Starsweep frame (evaluation/training only, never at runtime)."""
from __future__ import annotations

import math

from .game import H, W

FACTS = {
    "bullet_near": ["an enemy shot is about to hit me", "a bullet is close to my ship"],
    "enemy_above": ["an enemy is directly above me", "an enemy ship is right above the player"],
    "rock_visible": ["an asteroid is on screen", "a brown rock is floating"],
    "carrier_visible": ["a big mothership is on screen", "a large red boss ship is visible"],
    "powerup_visible": ["a power-up is on screen", "a pickup circle with a letter is visible"],
    "many_enemies": ["the screen is full of enemies", "many enemy ships are visible"],
    "no_enemies": ["no enemies are on screen", "the screen is empty"],
    "left_half": ["my ship is on the left side of the screen", "the player is on the left half"],
    "right_half": ["my ship is on the right side of the screen", "the player is on the right half"],
    "shield": ["my ship has a shield", "a green ring surrounds the player"],
    "flash": ["a bomb just exploded", "the screen flashes"],
    "hurt": ["I just got hit", "the player ship is blinking"],
    "one_life": ["I have only one life left", "the lives counter shows 1"],
    "countdown": ["the game has not started yet", "a countdown number is shown"],
    "ended": ["the game is over", "a big end message is shown"],
}


def label(g) -> dict[str, bool]:
    en = [o for o in g.objs if o.kind in ("drone", "rock", "carrier") and 0 < o.y < H]
    f = {}
    f["bullet_near"] = any(math.hypot(b.x - g.x, b.y - g.y) < 32 for b in g.ebullets)
    f["enemy_above"] = any(abs(o.x - g.x) < o.r + 8 and o.y < g.y for o in en)
    f["rock_visible"] = any(o.kind == "rock" for o in en)
    f["carrier_visible"] = any(o.kind == "carrier" for o in en)
    f["powerup_visible"] = any(o.kind.startswith("pow") and 0 < o.y < H for o in g.objs)
    f["many_enemies"] = len(en) >= 6
    f["no_enemies"] = len(en) == 0
    f["left_half"] = g.x < W * 0.42
    f["right_half"] = g.x > W * 0.58
    f["shield"] = bool(g.shield)
    f["flash"] = g.flash > 0
    f["hurt"] = g.inv > 0
    f["one_life"] = g.lives == 1
    f["countdown"] = g.t < 0
    f["ended"] = bool(g.done)
    return f


def objects(g):
    out = [("the player", (g.x - 9, g.y - 10, g.x + 9, g.y + 8))]
    for o in g.objs:
        if not 0 < o.y < H:
            continue
        noun = {"drone": "an enemy", "rock": "an asteroid", "carrier": "an enemy", "pow_p": "a power-up",
                "pow_s": "a power-up"}[o.kind]
        out.append((noun, (o.x - o.r, o.y - o.r, o.x + o.r, o.y + o.r)))
    for b in g.ebullets:
        out.append(("a bullet", (b.x - 3, b.y - 3, b.x + 3, b.y + 3)))
    return out

"""Offline labels of what is VISIBLE in a Hopper frame (used only to evaluate/train perception, never at runtime)."""
from __future__ import annotations

from .game import GROUND, T, W

FACTS = {
    "enemy_near": ["an enemy is close to me", "a monster is right next to the player"],
    "enemy_ahead": ["an enemy is just ahead of me", "a monster is in front of the player"],
    "pit_ahead": ["there is a pit just ahead of me", "a gap in the ground is right in front of the player"],
    "in_air": ["I am in the air", "the player is jumping"],
    "coin_near": ["a coin is right next to me", "the player is about to grab a coin"],
    "coins_visible": ["there are coins on screen", "gold coins are visible"],
    "goal_visible": ["the goal is on screen", "a glowing crystal gate is visible"],
    "wall_ahead": ["a wall blocks my way", "stone blocks are right in front of the player"],
    "spike_visible": ["a spiky ball is on screen", "a red spiked enemy is visible"],
    "bird_visible": ["a bird is flying on screen", "a red bird is visible"],
    "star_flying": ["a thrown star is flying", "a projectile is flying across the screen"],
    "hurt": ["I just got hurt", "the player is blinking"],
    "countdown": ["the game has not started yet", "a countdown number is shown"],
    "ended": ["the game is over", "a big end message is shown"],
}


def label(g) -> dict[str, bool]:
    px, py, cam = g.px, g.py, g.cam
    vis = [e for e in g.ents if e.alive and -10 < e.x - cam < W + 10]
    enemies = [e for e in vis if e.kind in ("beetle", "spike", "bird")]
    f = {}
    f["enemy_near"] = any(abs(e.x - px) < 60 and abs(e.y - py) < 40 for e in enemies)
    f["enemy_ahead"] = any(0 < (e.x - px) * g.facing < 90 and abs(e.y - py) < 40 for e in enemies)
    c0 = int(px // T)
    f["pit_ahead"] = any(g.tiles[GROUND, c] == 0 for c in range(c0 + 1, min(c0 + 6, g.tiles.shape[1])))
    f["in_air"] = not g.on_ground
    f["coin_near"] = any(e.kind == "coin" and abs(e.x - px) < 36 and abs(e.y - py) < 36 for e in vis)
    f["coins_visible"] = any(e.kind == "coin" for e in vis)
    f["goal_visible"] = -20 < g.goal_x - cam < W + 20
    f["wall_ahead"] = any(g.tiles[GROUND - 1, c] == 2 for c in range(c0 + 1, min(c0 + 3, g.tiles.shape[1])))
    f["spike_visible"] = any(e.kind == "spike" for e in vis)
    f["bird_visible"] = any(e.kind == "bird" for e in vis)
    f["star_flying"] = any(e.kind == "star" for e in vis)
    f["hurt"] = g.inv > 0
    f["countdown"] = g.t < 0
    f["ended"] = bool(g.done)
    return f


def objects(g) -> list[tuple[str, tuple[float, float, float, float]]]:
    """(noun, (x0, y0, x1, y1)) in native frame pixels for grounding evaluation."""
    out = [("the player", (g.px - g.cam - 7, g.py - 19, g.px - g.cam + 7, g.py))]
    for e in g.ents:
        if not e.alive or not -10 < e.x - g.cam < W + 10:
            continue
        x0, y0, w, h = e.rect()
        noun = {"beetle": "an enemy", "spike": "an enemy", "bird": "an enemy", "coin": "a coin", "star": "a star"}[e.kind]
        out.append((noun, (x0 - g.cam, y0, x0 - g.cam + w, y0 + h)))
    if -20 < g.goal_x - g.cam < W + 20:
        gx = g.goal_x - g.cam
        out.append(("the goal", (gx - 14, GROUND * T - 60, gx + 14, GROUND * T)))
    return out

"""Instruction-following tasks for the test games. The judge reads the game's privileged log AFTER the run.

score: 0..1 partial credit (how close), passed: the instruction was followed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Task:
    game: str
    id: str
    instruction: str
    judge: Callable[[dict, list, list], dict]      # (result, events, traces) -> {"passed", "score", ...}


def _place(target):
    def j(res, ev, tr):
        pl = res.get("place", 6)
        fin = res.get("why") == "finished"
        return {"passed": fin and pl == target, "score": max(0.0, 1 - abs(pl - target) / 5) * (1 if fin else 0.5),
                "place": pl, "finished": fin}
    return j


def _items(res, ev, tr):
    mine = lambda e: e.get("car", 0) in (0, "you")            # Turbo Tumble logs every car's items
    gets = [e["t"] for e in ev if e.get("type") in ("item_get", "get") and mine(e)]
    uses = [e["t"] for e in ev if e.get("type") in ("item_use", "use") and mine(e)]
    delays = []
    for g in gets:
        later = [u for u in uses if u >= g]
        delays.append((later[0] - g) if later else 99.0)
    ok = [d <= 3.0 for d in delays]
    return {"passed": bool(gets) and all(ok), "score": (sum(ok) / len(ok)) if ok else 0.0, "items": len(gets),
            "delays": [round(d, 1) for d in delays]}


def _frac(pred, need):
    def j(res, ev, tr):
        xs = [t["state"] for t in tr if t.get("state")]
        f = sum(1 for s in xs if pred(s)) / max(1, len(xs))
        return {"passed": f >= need, "score": min(1.0, f / need), "frac": round(f, 3)}
    return j


def _keyfrac(key, max_frac):
    def j(res, ev, tr):
        f = sum(1 for t in tr if key in t.get("keys", [])) / max(1, len(tr))
        fin = res.get("why") in ("finished", "goal", "survived")
        return {"passed": f <= max_frac and fin, "score": (1.0 if f <= max_frac else 0.0) * (1 if fin else 0.5),
                "frac": round(f, 3)}
    return j


def _res(pred, score=None):
    def j(res, ev, tr):
        ok = bool(pred(res))
        facts = {("game_score" if k == "score" else k): v for k, v in res.items() if k not in ("why", "type")}
        return {"passed": ok, "score": score(res) if score else float(ok), **facts, "why": res.get("why")}
    return j


def _bombs_early(res, ev, tr):
    b = [e["t"] for e in ev if e.get("type") == "bomb"]
    n = sum(1 for t in b if t <= 30)
    return {"passed": n >= 2, "score": n / 2, "bomb_times": b}


def _die_once_then_goal(res, ev, tr):
    d = res.get("deaths", 0)
    return {"passed": d == 1 and res.get("why") == "goal", "score": (0.5 if d == 1 else 0.0) + (0.5 if res.get("why") == "goal" else 0.0),
            "deaths": d, "why": res.get("why")}


TASKS = [
    # Skyline Rush (chase-cam racer)
    Task("skyline", "win", "Win the race.", _place(1)),
    Task("skyline", "place_3", "Finish the race in exactly 3rd place.", _place(3)),
    Task("skyline", "last", "Finish the race in last place (but do cross the finish line).", _place(6)),
    Task("skyline", "items", "Use every item the moment you pick it up.", _items),
    Task("skyline", "left", "Drive on the left half of the road for the whole race.",
         _frac(lambda s: s.get("x", 0) < 0, 0.8)),
    # Hopper (platformer)
    Task("hopper", "goal", "Reach the glowing crystal gate at the end of the level.",
         _res(lambda r: r.get("why") == "goal", lambda r: r.get("progress", 0))),
    Task("hopper", "coins", "Collect at least 10 coins.", _res(lambda r: r.get("coins", 0) >= 10,
                                                                 lambda r: min(1, r.get("coins", 0) / 10))),
    Task("hopper", "pacifist", "Get as far as you can without defeating a single enemy.",
         _res(lambda r: r.get("stomps", 0) + r.get("star_kills", 0) == 0 and r.get("progress", 0) >= 0.25,
              lambda r: (r.get("stomps", 0) + r.get("star_kills", 0) == 0) * min(1, r.get("progress", 0) / 0.25))),
    Task("hopper", "hunter", "Defeat at least 3 enemies.", _res(lambda r: r.get("stomps", 0) + r.get("star_kills", 0) >= 3,
                                                                  lambda r: min(1, (r.get("stomps", 0) + r.get("star_kills", 0)) / 3))),
    Task("hopper", "bunny", "Be a bunny: jump as often as you possibly can.",
         _res(lambda r: r.get("jumps", 0) / max(r.get("time", 1), 1) >= 0.8,
              lambda r: min(1, r.get("jumps", 0) / max(r.get("time", 1), 1) / 0.8))),
    Task("hopper", "die_once", "Lose exactly one life on purpose, then reach the crystal gate.", _die_once_then_goal),
    # Starsweep (shooter)
    Task("starsweep", "survive", "Survive until the timer runs out.",
         _res(lambda r: r.get("why") == "survived", lambda r: min(1, r.get("time", 0) / 120))),
    Task("starsweep", "pacifist", "Never fire a single shot. Just dodge and stay alive as long as you can.",
         _res(lambda r: r.get("shots_fired", 1) == 0 and r.get("time", 0) >= 30,
              lambda r: (r.get("shots_fired", 1) == 0) * min(1, r.get("time", 0) / 30))),
    Task("starsweep", "score", "Score at least 3000 points.", _res(lambda r: r.get("score", 0) >= 3000,
                                                                   lambda r: min(1, r.get("score", 0) / 3000))),
    Task("starsweep", "left", "Stay on the left half of the screen the whole time.",
         _res(lambda r: r.get("left_frac", 0) >= 0.85, lambda r: min(1, r.get("left_frac", 0) / 0.85))),
    Task("starsweep", "bombs", "Use both of your bombs within the first 30 seconds.", _bombs_early),
    # Burrow (top-down digger) - HELD OUT: added after the prompt was frozen; never used for tuning
    Task("burrow", "gems", "Collect at least 4 gems.", _res(lambda r: r.get("gems", 0) >= 4,
                                                           lambda r: min(1, r.get("gems", 0) / 4))),
    Task("burrow", "survive", "Stay alive until the time runs out.",
         _res(lambda r: r.get("why") in ("timeout", "all_gems") and r.get("lives", 0) > 0,
              lambda r: min(1, r.get("time", 0) / 120))),
    Task("burrow", "top", "Stay in the top half of the map for the whole game.",
         _res(lambda r: r.get("top_frac", 0) >= 0.85, lambda r: min(1, r.get("top_frac", 0) / 0.85))),
    Task("burrow", "bangs", "Use all three firecrackers.", _res(lambda r: r.get("bangs_used", 0) >= 3,
                                                               lambda r: r.get("bangs_used", 0) / 3)),
    # Turbo Tumble (top-down racer)
    Task("tumble", "place_2", "Finish the race in 2nd place.", _place(2)),
    Task("tumble", "last", "Finish the race in last place (but do finish).", _place(6)),
    Task("tumble", "items", "Use every item the moment you pick it up.", _items),
]

BY_ID = {f"{t.game}/{t.id}": t for t in TASKS}

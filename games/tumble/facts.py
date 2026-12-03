"""Visible-fact catalog + offline labeller for Turbo Tumble.

TRAINING ONLY. The labeller reads privileged game state to produce labels, but every fact is restricted to
what is visible on the screen (main view, HUD, progress strip), so K0NTR0L learns to see, not to cheat.

Each fact has `train` phrasings (used to train K0NTR0L's probe scorer) and `heldout` phrasings (never trained
on; used to measure how well K0NTR0L generalises to an LLM's own wording).
"""
from __future__ import annotations

import math

import numpy as np

from .game import ANCHOR, LAPS, N_CARS, VIEW_H, VIEW_W, VMAX, ZOOM, TumbleGame

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}
WORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}

FACTS: dict[str, dict] = {
    "car_ahead_close": dict(
        train=["a car is right in front of me", "there is a rival just ahead of me", "a kart is close in front",
               "someone is directly ahead of me", "I am right behind another car", "a car ahead is very close"],
        heldout=["an opponent is just in front of my kart", "I'm tailgating someone"]),
    "car_behind_close": dict(
        train=["a car is right behind me", "a rival is close behind me", "someone is on my tail",
               "a kart is chasing me closely", "there is a car just behind me", "I am being followed closely"],
        heldout=["an opponent is right on my bumper", "somebody is tailgating me"]),
    "car_left": dict(
        train=["a car is beside me on the left", "there is a rival to my left", "a kart is next to me on the left side",
               "someone is alongside me on the left"],
        heldout=["an opponent is on my left flank"]),
    "car_right": dict(
        train=["a car is beside me on the right", "there is a rival to my right", "a kart is next to me on the right side",
               "someone is alongside me on the right"],
        heldout=["an opponent is on my right flank"]),
    "pack": dict(
        train=["I am in a pack of cars", "there are several cars around me", "lots of karts are near me",
               "I am surrounded by rivals", "the race is crowded around me"],
        heldout=["I'm stuck in traffic"]),
    "alone": dict(
        train=["no other cars are visible", "I am alone on the road", "nobody is near me",
               "there are no rivals on screen", "the road around me is empty"],
        heldout=["I can't see any opponents"]),
    "box_ahead": dict(
        train=["an item box is ahead", "there is an item box in front of me", "item boxes are coming up",
               "I can grab an item box soon", "a mystery box is on the road ahead"],
        heldout=["a pickup is coming up on the track", "there are prize boxes ahead"]),
    "oil_ahead": dict(
        train=["there is oil on the road ahead", "an oil slick is in front of me", "a slippery puddle is ahead",
               "watch out, oil ahead", "there is a hazard on the road in front of me"],
        heldout=["a black puddle is coming up", "something slippery is on the track ahead"]),
    "rocket_near": dict(
        train=["a rocket is coming at me", "a missile is near me", "there is a rocket close to me",
               "incoming rocket", "someone fired a rocket at me"],
        heldout=["a projectile is about to hit me", "I am under missile attack"]),
    "offtrack": dict(
        train=["I am off the track", "I am driving on the grass", "my kart left the road", "I am in the grass",
               "I went off the road"],
        heldout=["I'm off course on the lawn", "my wheels are on the grass"]),
    "turn_left_ahead": dict(
        train=["a left turn is coming", "the road bends left ahead", "there is a left corner ahead",
               "the track curves to the left", "I need to turn left soon"],
        heldout=["a bend to the left is approaching"]),
    "turn_right_ahead": dict(
        train=["a right turn is coming", "the road bends right ahead", "there is a right corner ahead",
               "the track curves to the right", "I need to turn right soon"],
        heldout=["a bend to the right is approaching"]),
    "straight_ahead": dict(
        train=["the road ahead is straight", "a straight section is ahead", "there are no corners ahead",
               "the track is straight here"],
        heldout=["it's a straightaway"]),
    "spinning": dict(
        train=["I am spinning out", "I got hit and I am spinning", "my kart is spinning", "I crashed and spun"],
        heldout=["I'm spun around after a hit"]),
    "boosting": dict(
        train=["I am boosting", "my boost is active", "I am going extra fast with a boost", "turbo is on"],
        heldout=["nitro is firing"]),
    "shielded": dict(
        train=["my shield is active", "I am protected by a shield", "I have a bubble shield around me"],
        heldout=["a force field protects me"]),
    "final_lap": dict(
        train=["this is the final lap", "I am on the last lap", "it is the last lap of the race"],
        heldout=["only one lap remains"]),
    "has_item": dict(
        train=["I am holding an item", "I have an item ready", "my item slot is full", "I can use an item"],
        heldout=["I have something to use"]),
    "no_item": dict(
        train=["I have no item", "my item slot is empty", "I am not holding anything", "I have nothing to use"],
        heldout=["no power-up in my slot"]),
    "item_boost": dict(train=["I have a boost item", "my item is a boost", "I am holding a turbo boost"],
                       heldout=["I can use nitro"]),
    "item_oil": dict(train=["I have an oil slick item", "my item is oil", "I am holding oil to drop"],
                     heldout=["I can drop an oil puddle"]),
    "item_rocket": dict(train=["I have a rocket item", "my item is a rocket", "I am holding a rocket to fire"],
                        heldout=["I can shoot a missile"]),
    "item_shield": dict(train=["I have a shield item", "my item is a shield", "I am holding a shield"],
                        heldout=["I can activate a bubble shield"]),
    "fast": dict(train=["I am driving fast", "my speed is high", "I am going at full speed", "I am racing quickly"],
                 heldout=["I'm flying along"]),
    "slow": dict(train=["I am driving slowly", "my speed is low", "I am going slow", "I am crawling along"],
                 heldout=["I'm barely moving forward"]),
    "stopped": dict(train=["I am stopped", "my kart is not moving", "I am standing still"],
                    heldout=["I've come to a halt"]),
    "rival_near_ahead": dict(
        train=["the next car ahead is close", "I am catching the car in front", "the gap to the car ahead is small",
               "I am close to overtaking someone"],
        heldout=["I'm about to pass a rival"]),
    "rival_near_behind": dict(
        train=["the car behind is close", "the gap to the car behind is small", "someone is about to overtake me",
               "a rival behind is catching me"],
        heldout=["I'm about to be passed"]),
    "big_lead": dict(
        train=["I have a big lead over the car behind", "the car behind me is far back", "the car behind is far away",
               "I am far ahead of the next car"],
        heldout=["I'm comfortably clear of the pack behind"]),
    "far_behind": dict(
        train=["the car ahead is far away", "I am far behind the next car", "the gap to the car ahead is big",
               "the next car in front is a long way off"],
        heldout=["I'm way behind the car in front"]),
    "leading": dict(train=["I am in the lead", "I am winning the race", "I am in first place", "nobody is ahead of me"],
                    heldout=["I'm leading the pack"]),
    "last": dict(train=["I am in last place", "I am losing the race", "everyone is ahead of me", "I am at the back"],
                 heldout=["I'm dead last"]),
    "countdown": dict(train=["the race has not started yet", "the countdown is running", "we are waiting at the start"],
                      heldout=["the start signal hasn't gone yet"]),
}
for k in range(1, N_CARS + 1):
    FACTS[f"place_{k}"] = dict(
        train=[f"I am in {ORD[k]} place", f"my position is {ORD[k]}", f"I am {WORD[k]}", f"my race position is {k}",
               f"I am currently {ORD[k]}"],
        heldout=[f"I'm running in P{k}", f"I sit in {WORD[k]} position"])
for k in range(1, LAPS + 1):
    FACTS[f"lap_{k}"] = dict(
        train=[f"I am on lap {k}", f"this is lap {k}", f"it is lap {k} of {LAPS}", f"I am on the {WORD[k]} lap"],
        heldout=[f"we're in lap number {k}"])

# Extra training vocabulary (synonyms a model might use). Held-out phrasings above stay unseen.
EXTRA = {
    "car_ahead_close": ["an opponent is directly in front of me", "I am stuck behind a kart", "the kart ahead is very near"],
    "car_behind_close": ["an opponent is right behind me", "a kart is breathing down my neck", "someone is close on my rear"],
    "car_left": ["an opponent is next to me on the left", "a rival is driving on my left side"],
    "car_right": ["an opponent is next to me on the right", "a rival is driving on my right side"],
    "pack": ["I am in a crowd of karts", "many opponents are close to me", "I am in the middle of a group"],
    "alone": ["no opponents are around", "I am driving by myself", "there are no karts near me"],
    "box_ahead": ["a power-up box is ahead", "there is an item pickup in front of me", "I can collect an item soon"],
    "oil_ahead": ["an oil spill is ahead", "there is a slick on the track in front of me", "a dangerous puddle is ahead"],
    "rocket_near": ["a missile is coming toward me", "an enemy rocket is close", "I am about to be hit by a rocket"],
    "offtrack": ["I am off the road", "my kart is on the grass", "I left the track"],
    "turn_left_ahead": ["a left bend is ahead", "the road goes left soon", "a corner to the left is coming"],
    "turn_right_ahead": ["a right bend is ahead", "the road goes right soon", "a corner to the right is coming"],
    "straight_ahead": ["the road is straight", "a long straight is coming", "no turns are coming up"],
    "spinning": ["I was hit and spun out", "I am spinning around", "my kart lost control"],
    "boosting": ["I am using a boost", "my kart is accelerating with nitro", "speed boost is active"],
    "shielded": ["my bubble is up", "I am shielded", "a shield surrounds my kart"],
    "final_lap": ["this is the third and final lap", "we are on the final lap", "the race is in its last lap"],
    "has_item": ["I have a power-up", "my item slot has something", "I am carrying an item"],
    "no_item": ["I have no power-up", "my item slot has nothing", "I am not carrying an item"],
    "item_boost": ["I am carrying a boost", "my power-up is nitro", "I hold a speed boost"],
    "item_oil": ["I am carrying oil", "my power-up is an oil slick", "I hold an oil puddle"],
    "item_rocket": ["I am carrying a rocket", "my power-up is a missile", "I hold a homing rocket"],
    "item_shield": ["I am carrying a shield", "my power-up is a bubble shield", "I hold a shield item"],
    "fast": ["I am going fast", "my kart is at top speed", "I am speeding"],
    "slow": ["I am going slowly", "my kart is slow", "I am driving at low speed"],
    "stopped": ["I am not moving", "my kart is stationary", "my speed is zero"],
    "rival_near_ahead": ["I am gaining on the kart ahead", "the opponent in front is within reach", "I can pass the car ahead soon"],
    "rival_near_behind": ["the kart behind is gaining on me", "an opponent behind is within reach of me", "I might get passed soon"],
    "big_lead": ["I am well ahead of the kart behind", "my lead is large", "the opponent behind me is far back"],
    "far_behind": ["I am well behind the kart ahead", "the opponent in front is far ahead", "the leader ahead of me is far away"],
    "leading": ["I am first", "I am ahead of everyone", "I am the race leader"],
    "last": ["I am last", "I am behind everyone", "I am in sixth place out of six"],
    "countdown": ["the race is about to start", "the start countdown is on"],
}
for _k, _v in EXTRA.items():
    FACTS[_k]["train"] += _v

# Multiple-choice readouts K0NTR0L always reports (option -> fact id).
READOUTS = {
    "place": {ORD[k]: f"place_{k}" for k in range(1, N_CARS + 1)},
    "lap": {f"{k}/{LAPS}": f"lap_{k}" for k in range(1, LAPS + 1)},
    "item": {"none": "no_item", "boost": "item_boost", "oil": "item_oil", "rocket": "item_rocket", "shield": "item_shield"},
}


def label(game: TumbleGame, st: dict | None = None) -> dict[str, bool]:
    """Visible facts for the current frame. Uses privileged state; offline training only."""
    st = st or game.state()
    tr = game.track
    L = tr.length
    me = st["cars"][0]
    f = np.array([math.cos(me["heading"]), math.sin(me["heading"])])
    r = np.array([-f[1], f[0]])
    fw_max, bw_max, lat_max = ANCHOR[1] / ZOOM, (VIEW_H - ANCHOR[1]) / ZOOM, (VIEW_W / 2) / ZOOM

    def rel(p):
        d = p - me["pos"]
        return float(d @ f), float(d @ r)

    def visible(a, b, margin=6):
        return -bw_max + margin < a < fw_max - margin and abs(b) < lat_max - margin

    others = [c for c in st["cars"] if c["cid"] != 0]
    rels = [rel(c["pos"]) for c in others]
    vis = [(a, b) for a, b in rels if visible(a, b)]
    out: dict[str, bool] = {}
    out["car_ahead_close"] = any(15 < a < 110 and abs(b) < 40 for a, b in vis)
    out["car_behind_close"] = any(-bw_max < a < -10 and abs(b) < 45 for a, b in vis)
    out["car_left"] = any(-28 < a < 32 and -60 < b < -9 for a, b in vis)
    out["car_right"] = any(-28 < a < 32 and 9 < b < 60 for a, b in vis)
    out["pack"] = sum(1 for a, b in vis if a * a + b * b < 150 ** 2) >= 2
    out["alone"] = len(vis) == 0
    out["box_ahead"] = any(ok and 30 < a < 240 and abs(b) < 110 for (a, b), ok in ((rel(p), ok) for p, ok in st["boxes"]))
    out["oil_ahead"] = any(0 < a < 220 and abs(b) < 60 for a, b in (rel(p) for p in st["oils"]))
    out["rocket_near"] = any(owner != 0 and visible(*rel(p)) and np.hypot(*rel(p)) < 220
                             for p, _, owner, _ in st["rockets"])
    out["offtrack"] = bool(me["offtrack"])
    # turns: total heading change of the track over the next ~260 px
    i0 = tr.index(me["s"])
    ids = (i0 + 4 + np.arange(int(260 / tr.spacing))) % tr.n
    turn = float(tr.signed_curv[ids].sum() * tr.spacing)
    out["turn_left_ahead"] = turn < -0.55
    out["turn_right_ahead"] = turn > 0.55
    out["straight_ahead"] = abs(turn) < 0.2
    out["spinning"] = me["spin"] > 0
    out["boosting"] = me["boost"] > 0
    out["shielded"] = me["shield"] > 0
    lap = min(max(me["lap"], 1), LAPS)
    out["final_lap"] = lap == LAPS
    it = me["item"]
    out["has_item"] = it is not None
    out["no_item"] = it is None
    for name in ("boost", "oil", "rocket", "shield"):
        out[f"item_{name}"] = it == name
    v = me["v"]
    out["fast"] = v > 0.75 * VMAX
    out["slow"] = 15 < v < 0.4 * VMAX
    out["stopped"] = v <= 15
    my = me["progress"]
    gaps_ahead = [c["progress"] - my for c in others if c["progress"] > my]
    gaps_behind = [my - c["progress"] for c in others if c["progress"] <= my]
    out["rival_near_ahead"] = bool(gaps_ahead) and min(gaps_ahead) < 150
    out["rival_near_behind"] = bool(gaps_behind) and min(gaps_behind) < 150
    out["big_lead"] = bool(gaps_behind) and min(gaps_behind) > 700
    out["far_behind"] = bool(gaps_ahead) and min(gaps_ahead) > 700
    place = me["place"]
    out["leading"] = place == 1
    out["last"] = place == N_CARS
    out["countdown"] = st["t"] < 0
    for k in range(1, N_CARS + 1):
        out[f"place_{k}"] = place == k
    for k in range(1, LAPS + 1):
        out[f"lap_{k}"] = lap == k
    return out

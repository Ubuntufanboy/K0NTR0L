"""Offline labels of what is VISIBLE in a Skyline Rush frame (evaluation/training only, never at runtime).
Object boxes come from the renderer (g._drawn, filled by frame())."""
from __future__ import annotations

FACTS = {
    "car_ahead_close": ["a car is right in front of me", "another kart is just ahead of the player"],
    "cars_visible": ["other cars are visible ahead", "there are rival cars on the road"],
    "offroad": ["I am off the road", "the player car is driving on the grass"],
    "curve_left": ["the road bends left ahead", "a left turn is coming"],
    "curve_right": ["the road bends right ahead", "a right turn is coming"],
    "box_ahead": ["an item box is ahead", "a colorful question-mark box is on the road"],
    "holding_item": ["I am holding an item", "the item slot shows an item"],
    "item_missile": ["I have a missile", "the item slot says MISSILE"],
    "item_boost": ["I have a boost", "the item slot says BOOST"],
    "boosting": ["I am boosting", "flames come out of my car"],
    "spinning": ["my car is spinning out", "the player car is spinning"],
    "final_lap": ["this is the final lap", "the lap counter shows 3/3"],
    "left_side": ["I am on the left side of the road", "the player drives near the left edge"],
    "right_side": ["I am on the right side of the road", "the player drives near the right edge"],
    "first_place": ["I am in first place", "POS shows 1/6"],
    "last_place": ["I am in last place", "POS shows 6/6"],
    "countdown": ["the race has not started yet", "a countdown number is shown"],
    "oil_ahead": ["there is oil on the road ahead", "a dark puddle is on the road"],
}


def label(g) -> dict[str, bool]:
    me = g.me
    f = {}
    rivals = [c for c in g.cars if c is not me]
    dzs = [((c.z - me.z) % g.L, c.x) for c in rivals]
    f["car_ahead_close"] = any(0 < dz < 2500 and abs(x - me.x) < 0.6 for dz, x in dzs)
    f["cars_visible"] = any(0 < dz < 20000 for dz, _ in dzs)
    f["offroad"] = abs(me.x) > 1.0
    n = len(g.segs)
    i0 = int(me.z // 200)
    c = sum(g.segs[(i0 + k) % n].curve for k in range(5, 40))
    f["curve_left"] = c < -50
    f["curve_right"] = c > 50
    f["box_ahead"] = any(g.segs[(i0 + k) % n].box and any(b[1] <= 0 for b in g.segs[(i0 + k) % n].box)
                         for k in range(1, 40))
    f["holding_item"] = me.item is not None
    f["item_missile"] = me.item == "missile"
    f["item_boost"] = me.item == "boost"
    f["boosting"] = me.boost > 0
    f["spinning"] = me.spin > 0
    f["final_lap"] = me.lap == g.laps
    f["left_side"] = me.x < -0.4
    f["right_side"] = me.x > 0.4
    pl = g.places()[0]
    f["first_place"] = pl == 1
    f["last_place"] = pl == len(g.cars)
    f["countdown"] = g.t < 0
    f["oil_ahead"] = any(0 < (o[0] - me.z) % g.L < 6000 for o in g.oils)
    return f


def objects(g):
    return list(getattr(g, "_drawn", []))

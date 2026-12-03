"""Standing orders -> key presses, with a dry-run keyboard (no game, no GPU)."""
import time

from k0ntr0l.control import Controller, Percept, parse_cond, parse_plan
from k0ntr0l.input import LogKeyboard
from k0ntr0l.perception.ocr import parse_readouts
from k0ntr0l.plugin import GamePlugin

KEYS = ["up", "down", "left", "right", "space"]


def ctrl(plan):
    kb = LogKeyboard(KEYS)
    c = Controller(kb, KEYS, {"left": "left", "right": "right"})
    c.set_plan(parse_plan(plan, KEYS))
    return c, kb


def test_parse_conditions():
    assert parse_cond("pos > 3").kind == "readout"
    assert parse_cond("readout: pos >= 2").arg == "pos"
    assert parse_cond("text: GAME OVER").arg == "GAME OVER"
    assert parse_cond("every 2s").value == 2
    c = parse_cond("not I am holding an item")
    assert c.negate and c.kind == "visual"
    assert parse_cond("stuck").kind == "stuck"


def test_bad_keys_become_fixes():
    p = parse_plan({"hold": ["up", "jump"], "rules": [{"if": "always", "do": "tap enter"}], "say": "x"}, KEYS)
    assert p.hold == ["up"] and p.fixes and not p.rules


def test_goal_direction_place():
    c, kb = ctrl({"hold": ["up"], "goal": {"readout": "pos", "target": 3, "behind": "hold up",
                                           "ahead": "release up, tap down"}, "rules": [], "say": ""})
    c.tick(Percept(t=0, readouts={"pos": 1}))           # ahead of target -> up blocked, brake tapped
    assert c.goal_state == "ahead"
    down = c.actuate()
    assert "up" not in down and "down" in down
    c.tick(Percept(t=1, readouts={"pos": 5}))           # behind -> up held
    assert c.goal_state == "behind"
    time.sleep(0.15)
    assert "up" in c.actuate()


def test_goal_direction_score():
    c, _ = ctrl({"hold": [], "goal": {"readout": "score", "target": 100, "behind": "hold space", "ahead": "release space"},
                 "rules": [], "say": ""})
    c.tick(Percept(t=0, readouts={"score": 20}))
    assert c.goal_state == "behind"


def test_visual_rule_hysteresis_and_tap():
    c, kb = ctrl({"hold": [], "rules": [{"if": "I am holding an item", "do": "tap space"}], "say": ""})
    fired = c.tick(Percept(t=0, probs={"I am holding an item": 0.9}))
    assert fired and "space" in c.actuate()
    assert not c.tick(Percept(t=0.05, probs={"I am holding an item": 0.5}))     # still active (hysteresis): no refire
    c.tick(Percept(t=0.1, probs={"I am holding an item": 0.2}))
    assert c.tick(Percept(t=0.2, probs={"I am holding an item": 0.8}))


def test_release_overrides_hold():
    c, _ = ctrl({"hold": ["up"], "rules": [{"if": "I am off the road", "do": "release up"}], "say": ""})
    c.tick(Percept(t=0, probs={"I am off the road": 0.95}))
    assert "up" not in c.actuate()


def test_steer_pwm_toward_area():
    c, _ = ctrl({"hold": [], "steer": {"toward": "left"}, "rules": [], "say": ""})
    c.tick(Percept(t=0, me=(0.8, 0.5)))
    assert c.duty.get("left", 0) > 0.5 and "right" not in c.duty
    seen = set()
    for _ in range(10):
        c.next_pwm = 0
        seen |= c.actuate()
    assert "left" in seen


def test_me_x_readout_rule():
    c, _ = ctrl({"hold": [], "rules": [{"if": "me_x > 0.5", "do": "hold left"}], "say": ""})
    c.tick(Percept(t=0, me=(0.7, 0.5)))
    assert "left" in c.actuate()


def test_ocr_parse():
    r = parse_readouts([("POS 3/6", "top-left"), ("LAP 2/3", "top-left"), ("SCORE 001200", "top-left"), ("3rd", "top-left")])
    assert r["pos"] == 3 and r["pos_of"] == 6 and r["lap"] == 2 and r["score"] == 1200 and r["place"] == 3


def test_plugin_direction_keys():
    p = GamePlugin(name="x", keys={"up": "accelerate", "left": "steer left", "right": "steer right", "a": "move left",
                                   "space": "jump"})
    d = p.direction_keys()
    assert d == {"left": "left", "right": "right"}            # "up: accelerate" is not a direction
    p2 = GamePlugin(name="y", keys={"a": "move left", "d": "move right", "w": "jump"})
    assert p2.direction_keys() == {"left": "a", "right": "d"} and p2.jump_keys() == ["w"]
    p3 = GamePlugin(name="z", keys={"up": "move up", "down": "move down", "left": "move left", "right": "move right"})
    assert p3.direction_keys() == {"left": "left", "right": "right", "up": "up", "down": "down"}


def test_held_one_shot_key_becomes_pulse():
    kd = {"left": "run left", "right": "run right", "z": "jump (hold longer to jump higher)", "x": "throw a star",
          "up": "accelerate"}
    p = parse_plan({"hold": ["right", "z", "x", "up"], "rules": [], "say": ""}, list(kd), key_desc=kd)
    assert p.hold == ["right", "up"] and p.pulse == {"z": 0.5, "x": 0.5}   # a held jump = one jump
    kd2 = {"z": "fire (hold to keep firing)", "x": "bomb: destroys everything on screen (only 2)"}
    p2 = parse_plan({"hold": ["z", "x"], "rules": [], "say": ""}, list(kd2), key_desc=kd2)
    assert p2.hold == ["z"] and "x" in p2.pulse


def test_unstuck_reflex_jumps():
    kd = {"left": "run left", "right": "run right", "z": "jump"}
    kb = LogKeyboard(list(kd))
    c = Controller(kb, list(kd), {"left": "left", "right": "right"}, key_desc=kd)
    c.set_plan(parse_plan({"hold": ["right"], "rules": [], "say": ""}, list(kd), key_desc=kd))
    c.tick(Percept(t=0, stuck_s=2.0))
    assert "z" in c.actuate() and any("unstuck" in e for _, e in c.events)
    # a plan that handles "stuck" itself turns the reflex off
    c2 = Controller(kb, list(kd), {"left": "left", "right": "right"}, key_desc=kd)
    c2.set_plan(parse_plan({"hold": ["right"], "rules": [{"if": "stuck", "do": "tap left"}], "say": ""}, list(kd), key_desc=kd))
    c2.tick(Percept(t=0, stuck_s=2.0))
    assert not any("unstuck" in e for _, e in c2.events)


def test_steer_offset_shifts_aim_for_toward_and_away():
    c, _ = ctrl({"hold": [], "steer": {"away": "right", "offset": -0.3}, "rules": [], "say": ""})
    c.tick(Percept(t=0, me=None))
    assert c.duty.get("left", 0) > 0.9                      # away from the right AND further left
    c2, _ = ctrl({"hold": [], "steer": {"toward": "the road", "offset": -0.2}, "rules": [], "say": ""})
    c2.tick(Percept(t=0, where={"the road": (0.5, 0.6, 0.5)}, me=(0.5, 0.75), me_conf=10))
    assert c2.duty.get("left", 0) > 0.5                      # aim left of the road centre


def test_menu_key_tap_means_once():
    kd = {"right": "move right", "f": "jump", "enter": "start / pause"}
    p = parse_plan({"keys": {"right": "hold", "f": "pulse", "enter": "tap"}, "hold": ["right"], "rules": [], "say": ""},
                   list(kd), key_desc=kd)
    assert "enter" not in p.pulse and p.once == ["enter"] and p.pulse.get("f") == 1.0

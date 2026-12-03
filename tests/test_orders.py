import json

from games.tumble.manifest import manifest
from k0ntr0l.orders import OrderEngine, parse_plan, plan_schema

M = manifest()


def test_schema_has_regulator_first():
    s = plan_schema(M)
    assert list(s["properties"])[0] == "finish"
    assert s["properties"]["finish"]["enum"][-1] == "any"
    assert s["properties"]["say"]["maxLength"] == 48


def test_parse_valid_and_fuzzy():
    p = parse_plan('{"finish":"3rd place","speed":"FAST","lane":"item","rules":[{"if":"I have a rocket item","do":"use item"}],'
                   '"say":"hi"}', M, None)
    assert p.aims["finish"] == "3rd"
    assert p.base == {"speed": "fast", "lane": "items"}
    assert [(r.cond, r.action) for r in p.rules] == [("I have a rocket item", "use_item")]
    assert not p.fixes


def test_parse_garbage_keeps_previous_plan():
    prev = parse_plan('{"finish":"2nd","speed":"slow","lane":"left","rules":[],"say":""}', M, None)
    p = parse_plan("sorry I cannot do that", M, prev)
    assert p.aims["finish"] == "2nd" and p.base["speed"] == "slow" and p.fixes


def test_salvage_truncated():
    p = parse_plan('{"finish": "5th", "speed": "fast", "lane": "left", "rules": [{"if": "a car is right behind me", '
                   '"do": "use_item"}, {"if": "I am of', M, None)
    assert p.aims["finish"] == "5th" and p.base["lane"] == "left"
    assert [(r.cond, r.action) for r in p.rules] == [("a car is right behind me", "use_item")]


def test_regulator_owns_speed_and_rules_fire_once():
    e = OrderEngine(M)
    e.set_plan(parse_plan(json.dumps({"finish": "3rd", "speed": "fast", "lane": "items", "rules": [
        {"if": "a car is right in front of me", "do": "normal"}, {"if": "I have a rocket item", "do": "use_item"}]}),
        M, None))
    speeds = {pl: e.tick({}, {"place": pl})[0]["speed"] for pl in ["1st", "2nd", "3rd", "4th", "6th"]}
    assert speeds == {"1st": "crawl", "2nd": "slow", "3rd": "normal", "4th": "fast", "6th": "fast"}
    # a speed rule cannot override the regulator
    assert e.tick({"a car is right in front of me": 0.9}, {"place": "6th"})[0]["speed"] == "fast"
    # one-shot fires on the rising edge only, with hysteresis
    shots = [e.tick({"I have a rocket item": p}, {"place": "3rd"})[1] for p in (0.7, 0.55, 0.7, 0.3, 0.65)]
    assert shots == [["use_item"], [], [], [], ["use_item"]]


def test_any_lets_rules_drive_speed():
    e = OrderEngine(M)
    e.set_plan(parse_plan('{"finish":"any","speed":"fast","lane":"items","rules":[{"if":"a car is right behind me",'
                          '"do":"crawl"}]}', M, None))
    assert e.tick({"a car is right behind me": 0.9}, {"place": "2nd"})[0]["speed"] == "crawl"
    assert e.tick({"a car is right behind me": 0.1}, {"place": "2nd"})[0]["speed"] == "fast"


def test_regulator_extremes():
    e = OrderEngine(M)
    e.set_plan(parse_plan('{"finish":"1st","speed":"normal","lane":"items","rules":[]}', M, None))
    assert e.tick({}, {"place": "1st"})[0]["speed"] == "fast"
    e.set_plan(parse_plan('{"finish":"6th","speed":"normal","lane":"items","rules":[]}', M, None))
    assert e.tick({}, {"place": "6th"})[0]["speed"] == "slow"
    assert e.tick({}, {"place": "4th"})[0]["speed"] == "crawl"

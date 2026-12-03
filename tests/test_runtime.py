"""Runtime smoke test: one System-1 step on a real frame, the actuator, and the function-calling tools."""
import glob
import json
import os

import numpy as np
import pytest

from games.tumble.manifest import manifest

HEAD = "models/tumble_head.pt"
pytestmark = pytest.mark.skipif(not os.path.exists(HEAD), reason="trained head not available")


@pytest.fixture(scope="module")
def k():
    from k0ntr0l.system1 import K0NTR0L
    return K0NTR0L(manifest(), HEAD, None, threads=1)


@pytest.fixture(scope="module")
def frame():
    shards = sorted(glob.glob("data/tumble/val/shard_*.npz"))
    if shards:  # a recorded validation frame, when the local dataset exists
        return np.load(shards[0])["frames"][200]
    # otherwise render one: 200 ticks into a Turbo Tumble race (same 256x256x3 uint8 frame)
    from games.tumble.game import TumbleGame
    g = TumbleGame(seed=7)
    for _ in range(200):
        g.step({"accel": True})
    return g.frame()


def test_step_and_actuate(k, frame):
    m = k.m
    b = k.step(frame, now=0.0)
    b = k.step(frame, now=0.133)
    assert set(b) == set(m.buttons)
    assert set(k.ticks[-1].readouts) == set(m.readouts)
    a = k.actuate(now=0.15)
    assert set(a) >= {"left", "right", "accel", "brake"}


def test_tools(k, frame):
    from k0ntr0l.llm.tools import call_tool, tool_specs
    specs = tool_specs(k)
    assert [s["function"]["name"] for s in specs] == ["rank", "status", "set_orders"]
    out = call_tool(k, "rank", {"statements": ["I am in 1st place", "I am in 6th place", "a car is right behind me"]})
    assert out.count("\n") == 2 and "#" in out or "." in out
    assert "t=" in call_tool(k, "status", {})
    res = call_tool(k, "set_orders", {"finish": "2nd", "speed": "fast", "lane": "items",
                                      "rules": [{"if": "I have a rocket item", "do": "use_item"}]})
    assert res.startswith("ok")
    assert k.orders.plan.aims["finish"] == "2nd"
    json.dumps(specs)

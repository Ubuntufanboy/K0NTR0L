"""The statement score must not forget a state that lasts (Soku test, 2026-11-21: 'in a UI menu' ranked high mid-fight).
A fake encoder stands in for SigLIP2 so this runs without a GPU."""
import numpy as np
import pytest

import k0ntr0l.perception.vl as vl
from k0ntr0l.perception.eyes import GENERIC, Eyes, level_scores
from k0ntr0l.plugin import GamePlugin

MENU, MATCH = "the window is in a UI menu", "the game is in a match"


class FakeEncoder:
    """Frames are 1x1 images whose red channel selects 'menu' (255) or 'match' (0)."""

    def __init__(self, spec="fake", device=None, grid=None):
        self.spec, self.dim = spec, 4
        rng = np.random.default_rng(0)
        self._t = {s: v / np.linalg.norm(v) for s, v in zip(GENERIC, rng.normal(size=(len(GENERIC), 4)) * 0.1 + [0, 0, 0, 1])}
        self._t[MENU] = np.array([1.0, 0, 0, 0.3]) / np.linalg.norm([1.0, 0, 0, 0.3])
        self._t[MATCH] = np.array([0, 1.0, 0, 0.3]) / np.linalg.norm([0, 1.0, 0, 0.3])

    def text(self, statements):
        return np.stack([self._t[s] for s in statements])

    def dense(self, frame):
        v = np.array([1.0, 0.1, 0, 1.0]) if frame[0, 0, 0] > 127 else np.array([0.1, 1.0, 0, 1.0])
        v = v / np.linalg.norm(v)
        return v[None], np.tile(v, (1, 2, 2, 1))


@pytest.fixture
def eyes_factory(monkeypatch):
    monkeypatch.setattr(vl, "VLEncoder", FakeEncoder)
    plugin = GamePlugin(name="T", keys={"z": "attack"})
    return lambda score: Eyes(plugin, ocr=False, motion=False, score=score)


def _run(eyes, menu_s, match_s, hz=20):
    """Menu for menu_s seconds, then a match for match_s seconds; returns the last percept of each phase."""
    menu = np.full((1, 1, 3), 255, np.uint8)
    match = np.zeros((1, 1, 3), np.uint8)
    t, out = 0.0, []
    for frame, dur in ((menu, menu_s), (match, match_s)):
        for _ in range(int(dur * hz)):
            pc = eyes.step(frame, t, set(), statements=[MENU, MATCH])
            t += 1 / hz
        out.append(pc.probs)
    return out


def test_level_score_keeps_a_lasting_state(eyes_factory):
    in_menu, in_match = _run(eyes_factory("level"), 60, 60)
    assert in_menu[MENU] > in_menu[MATCH]
    assert in_match[MATCH] > in_match[MENU]          # a minute into the match it still says "match", not "menu"


def test_relative_score_forgets_it(eyes_factory):
    """Documents why the relative score was replaced: a few minutes into the same state everything is 'as usual'
    (a ~20 s memory; the fake encoder's menu/match contrast is far larger than real cosine gaps, so give it 200 s)."""
    in_menu, in_match = _run(eyes_factory("relative"), 60, 200)
    assert abs(in_match[MATCH] - in_match[MENU]) < 0.05


def test_level_score_ignores_other_statements():
    rng = np.random.default_rng(1)
    S, G = rng.normal(size=(5, 3)), rng.normal(size=(5, len(GENERIC)))
    full = level_scores(S, G)
    assert np.allclose(full[:, :1], level_scores(S[:, :1], G))


def test_rank_matches_step(eyes_factory):
    eyes = eyes_factory("level")
    frame = np.zeros((1, 1, 3), np.uint8)
    pc = eyes.step(frame, 0.0, set(), statements=[MENU, MATCH])
    ranked = dict(eyes.rank(frame, [MENU, MATCH]))
    assert ranked[MATCH] == pytest.approx(pc.probs[MATCH], abs=1e-6)

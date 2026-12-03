"""What a game must declare to be controlled by K0NTR0L.

K0NTR0L is game-agnostic: everything game-specific lives in a GameManifest (plus a trained head file).
Nothing here is privileged game state; it is the kind of thing a game's manual would tell a player.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Skill:
    """A continuous driving 'mode' the learned System-1 policy can execute (conditioned BC policy)."""
    name: str
    values: dict[str, list[float]]          # option -> conditioning vector, e.g. "fast": [1.0]
    default: str
    doc: str = ""


@dataclass
class Regulator:
    """A plan field that makes System 1 hold a target value of an ordered readout by steering one skill.

    e.g. aim=3rd on the 'place' readout (options ordered best -> worst): better than the target by 2+ -> far_ahead,
    by 1 -> ahead, on target -> at, worse -> behind. This closes a fast feedback loop the slow LLM cannot.
    """
    name: str
    readout: str
    skill: str
    far_ahead: str
    ahead: str
    at: str
    behind: str
    doc: str = ""


@dataclass
class GameManifest:
    name: str
    blurb: str                               # one line the LLM sees about the game
    frame_shape: tuple[int, int, int]        # H, W, C of the screen K0NTR0L receives
    buttons: list[str]                       # controller buttons K0NTR0L may press
    skills: list[Skill]                      # continuous modes for the learned policy (e.g. speed, lane)
    one_shots: dict[str, str]                # action -> button to tap once, e.g. {"use_item": "item"}
    readouts: dict[str, dict[str, str]]      # always-reported multiple-choice readouts: name -> {option: fact_id}
    facts: dict[str, list[str]]              # fact_id -> phrasings (canonical first). Any wording is allowed at runtime.
    menu: list[str] = field(default_factory=list)   # fact ids shown to the LLM as examples of things to watch
    regulators: list[Regulator] = field(default_factory=list)
    examples: list[list[str]] = field(default_factory=list)   # [instruction, orders JSON] pairs for the prompt
    events: dict[str, str] = field(default_factory=dict)      # fact_id -> "since last turn" text on its rising edge
    # The learned policy has two 3-way axes (negative / none / positive); these name the buttons for each side.
    axes: dict[str, list] = field(default_factory=lambda: {"steer": ["left", None, "right"],
                                                            "throttle": ["brake", None, "accel"]})
    tick_hz: float = 15.0

    def actions(self) -> list[str]:
        acts = list(self.one_shots)
        for s in self.skills:
            acts += list(s.values)
        return acts

    def canonical(self, fact_id: str) -> str:
        return self.facts[fact_id][0]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s: str) -> "GameManifest":
        d = json.loads(s)
        d["skills"] = [Skill(**k) for k in d["skills"]]
        d["regulators"] = [Regulator(**k) for k in d.get("regulators", [])]
        d["frame_shape"] = tuple(d["frame_shape"])
        return GameManifest(**d)

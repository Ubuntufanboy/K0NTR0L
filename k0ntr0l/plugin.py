"""K0NTR0L game plugins.

A plugin tells K0NTR0L what a player would know from the game's manual. The smallest useful plugin is a name and
the keys with a plain-English description each:

    # supertuxkart.toml
    name = "SuperTuxKart"
    [keys]
    up = "accelerate"
    down = "brake / drive backwards"
    left = "steer left"
    right = "steer right"
    space = "fire the item you are holding"

    k0ntr0l play supertuxkart.toml --instruction "finish 3rd, and fire every item as soon as you get it"

Everything else is optional and only makes K0NTR0L better at that game:

    about      one or two sentences about the game shown to the LLM
    window     window title (substring) for OBS window capture and keyboard focus
    watch      statements K0NTR0L should always report, e.g. "a kart is right behind me"
    readouts   numbers K0NTR0L reads from on-screen text (OCR), e.g.
               place = {pattern = "(\\d)\\s*/\\s*\\d", region = "top-right"}
    hints      extra advice for the LLM ("items come from the floating boxes")
    examples   [[instruction, orders-json], ...] few-shot examples of good orders for this game
    crop       [x0, y0, x1, y1] fractions of the captured frame to keep (drop OBS borders, chat overlays, ...)
    head       (v1 only, ignored by the v2 runtime) path to a trained per-game head, see docs/v1_trained_head.md

Plugins can be .toml, .json, .yaml or a .py file defining `PLUGIN = GamePlugin(...)`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import asdict, dataclass, field, fields

from .input.keys import canon

DIRECTION_WORDS = {"left": ["left"], "right": ["right"], "up": ["up", "forward", "accelerat", "jump", "climb"],
                   "down": ["down", "back", "brake", "reverse", "crouch", "duck"]}


@dataclass
class Readout:
    """A number read from on-screen text. `pattern` is a regex whose first group is the value."""
    pattern: str
    region: str = "any"            # any | top | bottom | left | right | top-left | top-right | bottom-left | bottom-right
    kind: str = "int"              # int | float | text
    doc: str = ""
    lower_is_better: bool = False  # e.g. race place: lower is better

    def regex(self):
        return re.compile(self.pattern, re.I)


@dataclass
class GamePlugin:
    name: str
    keys: dict[str, str]                                   # key -> what it does
    about: str = ""
    window: str | None = None
    watch: list[str] = field(default_factory=list)
    readouts: dict[str, Readout] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    examples: list[list[str]] = field(default_factory=list)
    crop: list[float] | None = None
    head: str | None = None
    tick_hz: float = 20.0

    def __post_init__(self):
        self.keys = {canon(k): str(v) for k, v in self.keys.items()}
        self.readouts = {n: (r if isinstance(r, Readout) else Readout(**r)) for n, r in self.readouts.items()}
        if not self.keys:
            raise ValueError("a plugin needs at least one key")

    # ---------------------------------------------------------------- derived helpers
    def key_list(self) -> list[str]:
        return list(self.keys)

    def direction_keys(self) -> dict[str, str]:
        """Which key moves/steers in which screen direction, read from the descriptions.
        Returns e.g. {"left": "left", "right": "right"} (direction -> key). A key named "up" whose description says
        "accelerate" is NOT a direction key (it changes speed, not screen position)."""
        out = {}
        move = r"(move|moves|steer|turn|go|walk|run|strafe|fly|climb|swim|drive|slide|dash|aim)"
        for d in ("left", "right", "up", "down"):
            for k, desc in self.keys.items():
                if re.search(rf"\b{move}\b[^.,;]*\b{d}\b", desc, re.I) or \
                        (k == d and re.fullmatch(rf"\s*{d}\s*", desc, re.I)):
                    out[d] = k
                    break
        return out

    def jump_keys(self) -> list[str]:
        """Keys whose description says they jump (they move the player up on screen)."""
        return [k for k, d in self.keys.items() if re.search(r"\bjump", d, re.I)]

    def describe_keys(self) -> str:
        return "\n".join(f"  {k}: {v}" for k, v in self.keys.items())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["readouts"] = {n: asdict(r) for n, r in self.readouts.items()}
        return d


def load_plugin(path_or_obj) -> GamePlugin:
    """Load a plugin from .toml/.json/.yaml/.py (or pass a GamePlugin / dict through)."""
    if isinstance(path_or_obj, GamePlugin):
        return path_or_obj
    if isinstance(path_or_obj, dict):
        return GamePlugin(**path_or_obj)
    path = str(path_or_obj)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        spec = importlib.util.spec_from_file_location("k0ntr0l_plugin", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.PLUGIN
    with open(path, "rb") as f:
        text = f.read().decode("utf-8-sig")            # tolerate a byte-order mark from Windows editors
    if ext in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
    elif ext == ".json" or (ext != ".toml" and text.lstrip().startswith("{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON ({e})") from None
    else:                                              # .toml, or any other name: TOML is the documented format
        import tomllib
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(
                f"{path}: not valid TOML ({e}).\n"
                "  Every value needs double quotes:  left = \"move left\"   (a key like ; or # needs them too: \";\" = \"...\")\n"
                "  Inside double quotes write a backslash as \\\\ (or use single quotes: 'C:\\Games').\n"
                "  Each [section] header may appear only once.") from None
    if not isinstance(data, dict) or "name" not in data or not data.get("keys"):
        raise ValueError(f"{path}: a plugin needs at least  name = \"...\"  and a [keys] section")
    unknown = set(data) - {f.name for f in fields(GamePlugin)}
    if unknown:
        raise ValueError(f"{path}: unknown field(s) {sorted(unknown)}; allowed: "
                         f"{sorted(f.name for f in fields(GamePlugin))}")
    return GamePlugin(**data)

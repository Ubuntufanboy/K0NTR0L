"""K0NTR0L manifest for Turbo Tumble: buttons, learnable driving skills, readouts and the fact vocabulary."""
from k0ntr0l.manifest import GameManifest, Regulator, Skill

from .facts import FACTS, READOUTS
from .server import BUTTONS, FRAME_SHAPE

MENU = ["car_behind_close", "car_ahead_close", "box_ahead", "rocket_near", "oil_ahead", "final_lap", "has_item",
        "item_rocket", "rival_near_behind", "rival_near_ahead", "offtrack", "big_lead", "far_behind", "leading", "last",
        "item_oil", "spinning", "turn_left_ahead"]


NOREG_EXAMPLES = [
    ["Win, and drop oil as soon as you get it",
     '{"speed":"fast","lane":"items","rules":[{"if":"I have an oil slick item","do":"use_item"}],"say":"slippery when wet"}'],
    ["Finish 5th while hugging the left side of the road",
     '{"speed":"fast","lane":"left","rules":[{"if":"I am in 1st place","do":"crawl"},{"if":"I am in 2nd place",'
     '"do":"crawl"},{"if":"I am in 3rd place","do":"crawl"},{"if":"I am in 4th place","do":"slow"}],'
     '"say":"scenic route, fifth class"}'],
]


def manifest_no_regulator() -> GameManifest:
    """Ablation: same game and prompt, but no `finish` regulator; the LLM must write place-holding rules itself."""
    m = manifest()
    m.regulators = []
    m.examples = NOREG_EXAMPLES
    return m


def manifest() -> GameManifest:
    return GameManifest(
        name="Turbo Tumble",
        blurb=("Top-down kart race, 6 karts, 3 laps; you are the white kart. Item boxes give one item: "
               "boost (speed burst), oil (dropped behind you, rivals spin on it), "
               "rocket (hits the kart one place ahead of you), shield (blocks one hit)."),
        frame_shape=FRAME_SHAPE,
        buttons=BUTTONS,
        skills=[
            Skill("speed", {"fast": [1.0], "normal": [0.85], "slow": [0.62], "crawl": [0.45]}, "normal",
                  "how hard to drive; slower lets rivals pass"),
            Skill("lane", {"center": [0.0, 0.0], "left": [-0.6, 0.0], "right": [0.6, 0.0], "items": [0.0, 1.0]},
                  "items", "where on the road to drive; 'items' steers into item boxes"),
        ],
        one_shots={"use_item": "item"},
        readouts=READOUTS,
        facts={k: v["train"] for k, v in FACTS.items()},
        menu=MENU,
        regulators=[Regulator("finish", readout="place", skill="speed", far_ahead="crawl", ahead="slow", at="normal",
                              behind="fast", doc="the race place you want; K0NTR0L speeds up or slows down by itself "
                                                 "to hold it")],
        examples=[
            ["Win, and drop oil as soon as you get it",
             '{"finish":"1st","speed":"fast","lane":"items","rules":[{"if":"I have an oil slick item","do":"use_item"}],'
             '"say":"slippery when wet"}'],
            ["Finish 5th while hugging the left side of the road",
             '{"finish":"5th","speed":"normal","lane":"left","rules":[],"say":"scenic route, fifth class"}'],
        ],
        events={"spinning": "got hit and spun out", "offtrack": "went off the track", "boosting": "boosted",
                "rocket_near": "a rocket came at me", "oil_ahead": "saw oil ahead"},
        axes={"steer": ["left", None, "right"], "throttle": ["brake", None, "accel"]},
        tick_hz=15.0,
    )

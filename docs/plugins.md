# Writing a K0NTR0L plugin

A plugin tells K0NTR0L what a player would learn from the game's manual: the keys and what they do. That is
enough to play: K0NTR0L sees the screen through OBS, reads on-screen text, works out which sprite is "you" from how
the screen reacts to its key presses, and an LLM turns your instruction into standing orders.

## The minimum (works for any keyboard game)

```toml
# supertuxkart.toml
name = "SuperTuxKart"
window = "SuperTuxKart"        # part of the window title (used for OBS window capture and keyboard focus)

[keys]
up = "accelerate"
down = "brake / drive backwards"
left = "steer left"
right = "steer right"
space = "fire the item you are holding"
n = "use nitro"
```

```
python -m k0ntr0l play supertuxkart.toml -i "finish 3rd, and fire every item the moment you get it"
```

Or let the wizard write it: `python -m k0ntr0l new mygame.toml`.

### How to describe keys (this matters)

K0NTR0L reads the descriptions, so use plain words a player would use:

| Write | Because |
|---|---|
| `left = "move left"`, `a = "steer left"` | words like move/steer/walk/run/fly + a direction make it a **direction key**; K0NTR0L's steering servo and "find myself" logic use these |
| `up = "accelerate"` (not "move forward") in a racer | speed keys are not screen directions; "accelerate" / "brake" let K0NTR0L fill in sensible defaults for place goals |
| `z = "jump"` | "jump" keys move you up on screen; K0NTR0L uses jumps to find your sprite in platformers |
| `space = "fire the item you are holding"` | the LLM reads these to decide what to press |

Key names: letters/digits (`z`, `1`), `left right up down space enter escape tab backspace ctrl shift alt`,
`f1`..`f12`, `kp0`..`kp9`. Only the keys you list are ever pressed.

## Optional extras (each makes K0NTR0L better at that game)

```toml
about = "3D kart racing against 7 AI karts, 3 laps. Item boxes give weapons."
hints = ["Gift boxes on the track give items", "Nitro cans refill the nitro bar"]
watch = ["a kart is right behind me", "I am off the track"]      # always reported to the LLM
crop = [0.0, 0.0, 1.0, 1.0]                                     # keep only part of the captured frame

[readouts.place]                                                 # numbers K0NTR0L reads with OCR
pattern = "(\\d)\\s*/\\s*\\d"                                    # first group = the value
lower_is_better = true

```

and, before any `[table]` line, few-shot examples for the LLM as `[instruction, orders-json]` pairs:

```toml
examples = [["finish 3rd", '{"hold":["up"],"steer":{"toward":"the road"},"goal":{"readout":"place","target":3},"rules":[],"say":"bronze"}']]
```

Readouts: K0NTR0L already parses common HUD text by itself ("POS 3/6" -> `pos`, "LAP 2/3" -> `lap`,
"SCORE 1200" -> `score`, "3rd" -> `place`, "1:23.4" -> `clock`, "120 km/h" -> `speed`). Add a `readouts` entry only
when the HUD uses an unusual format.

## Python plugins

```python
# mygame.py
from k0ntr0l.plugin import GamePlugin, Readout
PLUGIN = GamePlugin(name="My Game", window="My Game", keys={"left": "move left", "right": "move right", "z": "jump"},
                    readouts={"gems": Readout(pattern=r"GEMS\s*(\d+)")})
```

## What K0NTR0L does with it

* **Eyes** (every frame, GPU): SigLIP2 image-text model scores the LLM's statements ("an enemy is right in front of
  me") and makes heat maps of things to steer toward ("the road") - one forward pass, ~13 ms on a GTX 1080 Ti.
* **OCR** (3x per second, CPU): reads the HUD into numbers for goals and rules.
* **Motion**: finds the sprite that moves with K0NTR0L's own key presses ("me"), notices when it is stuck, and
  tracks moving things (bullets) that the image-text model is too coarse to see.
* **Orders**: the LLM's standing orders run ~20x per second: held keys, periodic taps, if-then reflexes, a steering
  servo (toward/away), and numeric goals ("keep pos at 3").

See `README.md` for setup (OBS, Ollama) and `RESULTS.md` for what works and what does not.

## Keyboard backends

* `--keyboard xtest` (default): X11 / Xwayland, no root; the game window is focused before each key burst.
* `--keyboard uinput` (implemented, **not yet tested** on the test box): a kernel virtual keyboard, for games that
  read raw input devices; needs write access to
  `/dev/uinput`, e.g. once:
  ```
  echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-k0ntr0l-uinput.rules
  sudo usermod -aG input $USER && sudo udevadm control --reload-rules && sudo udevadm trigger --name-match=uinput
  ```
  uinput keys go to whatever window has focus on the real seat (not to Xvfb).

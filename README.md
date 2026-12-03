<div align="center">

# K0NTR0L

**A fast System 1 that lets a slow, text-only LLM play real-time keyboard games, cold.**<br>
You give it a game's keys, a plain-English description of each, and an instruction. It does the rest at 20 Hz.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SigLIP2](https://img.shields.io/badge/vision-SigLIP2%20B%2F16-2df59a)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%C2%B7%20OpenAI--compatible-ff4f7b)
![OBS](https://img.shields.io/badge/capture-OBS%20websocket-302E31?logo=obsstudio&logoColor=white)
![Linux X11](https://img.shields.io/badge/platform-Linux%20%2F%20X11-FCC624?logo=linux&logoColor=black)

<img src="docs/media/hero.webp" width="720" alt="K0NTR0L driving a kart race while an LLM gives it standing orders">

</div>

---

## The problem

<p align="center"><img src="docs/media/still_problem.webp" width="640" alt="LLMs think in seconds. Games move in milliseconds."></p>

A language model can read a situation and decide what to do, but one decision takes seconds. A game needs an answer every few milliseconds. K0NTR0L splits the job in two:

- **System 2, the LLM**, thinks every 5 to 10 seconds. It never sees pixels. It reads a text report and writes **standing orders**: which keys to hold, what to steer toward, and rules like "if an enemy is right in front of me, tap fire".
- **System 1, K0NTR0L**, runs about 20 times a second. It watches the game through OBS, describes it to the LLM in text, and carries out the current orders until new ones arrive.

```mermaid
flowchart LR
    G[Game window] -->|OBS websocket| E
    subgraph S1 [System 1: K0NTR0L, ~20 Hz]
        E[Eyes<br/>SigLIP2 + OCR + motion] --> O[Orders engine<br/>holds, taps, rules,<br/>steering servo, goals]
    end
    E -->|text report| L[System 2: LLM<br/>text only, every ~5-10 s]
    L -->|JSON standing orders| O
    O -->|XTest / uinput keys| G
```

---

## Any game, no training

A game is just a plugin: its window title, its keys and what each key does. No game memory, no game-specific model, no fine-tuning.

```toml
# plugins/skyline.toml
name = "Skyline Rush"
window = "Skyline Rush"
about = "3D kart race seen from behind your white car: 6 cars, 3 laps. Drive through the floating item boxes to get an item. POS shows your place, LAP the lap."

[keys]
up = "accelerate"
down = "brake"
left = "steer left"
right = "steer right"
space = "use the item you are holding (boost, missile or oil)"
```

```bash
python -m k0ntr0l play plugins/skyline.toml -i "finish 3rd and fire every item as soon as you get it"
```

It was built and tested on five original games written for the job. **Burrow** was written separately and kept back: it was never used for tuning, only for the final check.

<table>
<tr>
<td align="center"><img src="docs/media/game_skyline.webp" height="180" alt="Skyline Rush"><br><sub><b>Skyline Rush</b><br>chase-cam racer</sub></td>
<td align="center"><img src="docs/media/game_tumble.webp" height="180" alt="Turbo Tumble"><br><sub><b>Turbo Tumble</b><br>top-down kart racer</sub></td>
<td align="center"><img src="docs/media/game_hopper.webp" height="180" alt="Hopper"><br><sub><b>Hopper</b><br>platformer</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/media/game_starsweep.webp" height="180" alt="Starsweep"><br><sub><b>Starsweep</b><br>shooter</sub></td>
<td align="center"><img src="docs/media/game_burrow.webp" height="180" alt="Burrow"><br><sub><b>Burrow</b><br>digging game, <b>held out</b></sub></td>
<td align="center"><sub>Play any of them yourself:<br><code>python -m games.play skyline</code></sub></td>
</tr>
</table>

---

## How System 1 sees

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/still_cards_a.webp" alt="Plain-English statements scored against the screen"><br><sub><b>Ask in plain English.</b> Statements are scored against the frame, so the LLM can ask about anything without a trained detector.</sub></td>
<td width="50%" align="center"><img src="docs/media/still_cards_b.webp" alt="A standing order in JSON"><br><sub><b>Give standing orders.</b> Rules fire on what System 1 sees, every frame, until the LLM speaks again.</sub></td>
</tr>
</table>

- **Image-text model.** A frozen SigLIP2 ViT-B/16 gives one image embedding and 16 × 16 patch embeddings in a single 12.8 ms pass. The image embedding scores the LLM's statements, and the patches give heat maps for orders like "steer toward the road".
- **OCR.** RapidOCR reads the HUD three times a second and parses it on its own: `POS 3/6` becomes `pos=3`, and the same goes for laps, scores, lives, timers and speeds.
- **Motion.** Optical flow finds the sprite that moves *with K0NTR0L's own key presses* (that's "me"), notices when it's stuck, and tracks things that move by themselves, like bullets.
- **Orders.** `hold`, `pulse`, `rules` (if text, readout, timer, stuck or a visual condition, then tap, hold, release or mash), `steer` toward or away from a thing (a PWM servo on the direction keys), and `goal`: hold a HUD number at a target. Give it "place 3" and it eases off when it's 2nd. The grammar is in [`k0ntr0l/control.py`](k0ntr0l/control.py).

---

## Results

Every run is cold: K0NTR0L gets only the plugin and the instruction. Judges read each game's own log after the run. LLM: qwen3.5:9b on Ollama, on a GTX 1080 Ti that it shares with System 1.

| Speed | |
|---|---|
| System 1 loop with the LLM sharing the GPU | **≈ 20 Hz** (tick p50 ≈ 40 ms) |
| Key press to visible change | 43 ms p50 / 54 ms p90 |
| LLM turn | 6 to 10 s |

| Instruction following | Do nothing | LLM + K0NTR0L |
|---|---|---|
| 15 tasks on 4 dev games (one run each) | 0 / 15 | **4 / 15** (6 / 15 on another seed) |
| Held-out game, Burrow (2 seeds × 4 tasks) | 4 / 8 | **5 / 8** |
| System 1 alone, fixed orders, two racers | | finished **2nd** and **3rd** |

**What works:** anything the HUD prints (places, laps, scores, timers), following a road, and key and timing styles like "finish last", "stay on the left half" or "use both bombs in the first 30 seconds".
**What doesn't, yet:** exact place targets, small sprites (coins, gems, item boxes) on games it has never seen, and platformers.

Full tables, per-task results and a third-party test on Super Mario Bros. are in [`RESULTS.md`](RESULTS.md).

---

## Quick start (Linux, X11)

You need OBS Studio 28 or newer with obs-websocket enabled (Tools ▸ WebSocket Server Settings), Ollama with a model (`ollama pull qwen3.5:9b`), Python 3.11 or newer and an NVIDIA GPU. One session uses about 5.5 GB of RAM and 8.5 GB of VRAM.

```bash
uv venv .venv && uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python open_clip_torch timm rapidocr onnxruntime opencv-python-headless pygame-ce \
    obsws-python python-xlib evdev mss numpy pillow

python -m k0ntr0l obs                       # check OBS: version, sources, capturable windows
python -m k0ntr0l new mygame.toml           # write a plugin: name, window title, keys + descriptions
python -m k0ntr0l look mygame.toml "a car is right in front of me"   # what it sees and reads right now
python -m k0ntr0l play mygame.toml -i "finish 3rd and fire every item as soon as you get it"
```

- `play` creates an OBS window capture for the plugin's window, presses keys with XTest (or `--keyboard uinput`), and serves a live dashboard on port 8765 with a **STOP** button that releases every key. Ctrl+C releases every key too.
- `--wait` loads everything, makes the first orders, prints `READY` and presses nothing until you press Enter, so you can get the game to where it should take over.
- Any LLM: `--llm ollama:<model>@host:port`, or any OpenAI-compatible server. Replies are JSON-schema constrained, and a tolerant parser reports problems back to the LLM.
- **No monitor?** [`scripts/headless_up.sh`](scripts/headless_up.sh) starts a virtual display for the game, another for OBS, OBS itself and a user-space Ollama as systemd user units. Then run `play` with `--display :99`.
- Writing a plugin: [`docs/plugins.md`](docs/plugins.md). Template: [`plugins/TEMPLATE.toml`](plugins/TEMPLATE.toml).

---

## How it got here

This repo started as a very different design: collect hundreds of hours of gameplay, have another model write an instruction for each clip, and train a vision policy from scratch. That needed far more data than existed and a slow model in the loop. The current design throws out the training entirely.

<p align="center"><img src="docs/media/then_now.webp" width="640" alt="First try versus what worked"></p>

<details>
<summary><b>v1: a trained head on a laptop CPU</b></summary>

The first working version ran on a 2014 laptop CPU: a frozen Meta PE-Core-T vision encoder plus a 0.5M-parameter head trained in minutes, at about 14 Hz, with Qwen3.5-0.8B as System 2.

<p align="center"><img src="docs/media/still_arch.webp" width="640" alt="v1 architecture: game, K0NTR0L at 14 Hz, LLM every ~18 s"></p>

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/ranking.webp" alt="v1 live view during a race"><br><sub>A live v1 race on an unseen track: what K0NTR0L sees, and the LLM's orders in force.</sub></td>
<td width="50%" align="center"><img src="docs/media/still_results.webp" alt="v1 results"><br><sub>Mean place error against the instruction, lower is better: 1.50 with no orders, 0.81 with Qwen3.5-0.8B + K0NTR0L.</sub></td>
</tr>
</table>

v2 swapped the trained head for zero-shot SigLIP2, added OCR, motion and OBS capture, and moved from one game to any game. The v1 write-ups are in [`docs/v1_results.md`](docs/v1_results.md) and [`docs/v1_trained_head.md`](docs/v1_trained_head.md).

</details>

---

## Repository map

| Path | What it does |
|---|---|
| [`k0ntr0l/app.py`](k0ntr0l/app.py) | The CLI (`obs`, `new`, `look`, `play`) and the live dashboard |
| [`k0ntr0l/runtime.py`](k0ntr0l/runtime.py) | The System 1 loop and event log |
| [`k0ntr0l/control.py`](k0ntr0l/control.py) | Standing-orders language, parser, schema, 60 Hz actuator |
| [`k0ntr0l/perception/`](k0ntr0l/perception) | `eyes.py` (fusion), `vl.py` (SigLIP2 dense), `ocr.py`, `motion.py` |
| [`k0ntr0l/capture/`](k0ntr0l/capture), [`k0ntr0l/input/`](k0ntr0l/input) | OBS and X11 capture; XTest, uinput and dry-run keyboards, which release every key on exit or crash |
| [`k0ntr0l/llm/`](k0ntr0l/llm) | Ollama and OpenAI-compatible backends, and the strategist |
| [`k0ntr0l/plugin.py`](k0ntr0l/plugin.py) | The plugin format |
| [`games/`](games) | Five original test games, bots and offline labellers |
| [`plugins/`](plugins) | Plugins for the test games, plus `TEMPLATE.toml` |
| [`eval/`](eval) | Instruction tasks and judges, end-to-end runner, task matrix, prompt lab |
| [`bench/`](bench) | Encoder, grounding, motion, calibration and latency benchmarks |
| [`tests/`](tests) | Unit tests: `python -m pytest tests` |

# K0NTR0L v1: trained-head mode (Turbo Tumble, Qwen3.5-0.8B on a 2-core CPU)

> Archived from the v1 README. v1 needs a per-game trained head + labelled data; v2 (the main README) plays games cold.

A fast **System 1** that lets a slow, small, text-only LLM (**System 2**) play real-time games.
The LLM never sees pixels and never presses buttons. It asks K0NTR0L questions in plain English, gets ranked,
calibrated answers back as text, and gives K0NTR0L **standing orders** that K0NTR0L executes every frame.

```
              every frame (~10-15 Hz)                                   every few seconds
 game ──pixels──▶ frozen vision encoder ──tokens──▶ K0NTR0L heads ──text report──▶  LLM (any, text-only)
 game ◀─buttons── learned skill policy ◀── order engine (regulators + if-then rules) ◀──JSON orders──┘
```

* **LLM-agnostic**: any chat model via Ollama or an OpenAI-compatible server. One append-only conversation per game,
  JSON-schema-constrained replies, and a lenient parser that repairs or salvages bad output. Bigger models can use
  K0NTR0L through function-calling tools instead (`k0ntr0l/llm/tools.py`: `rank`, `status`, `set_orders`).
* **Game-agnostic**: everything game-specific is in a `GameManifest` (buttons, skills, readouts, fact vocabulary,
  regulators, event detectors, prompt examples) plus a small trained head. The runtime contract is **pixels in,
  buttons out** (`k0ntr0l/io.py`). No game state, RAM or API is read at runtime. Limitation: the learned policy
  has two 3-way axes (named in `manifest.axes`, e.g. steer left/none/right, throttle brake/coast/accel), which fits
  driving games. Other control layouts need a different policy output head.
* **Pretrained, lightly trained**: a frozen pretrained vision encoder (Meta **PE-Core-T16**, CLIP-aligned, 6M
  params) and a frozen sentence encoder (**bge-small-en-v1.5**). Only a 0.5M-parameter head is trained, in minutes
  on CPU, from auto-labelled gameplay.

## How K0NTR0L "tells the LLM what it needs"

1. **Statement scorer (a mini VL-JEPA-style head).** Any sentence ("a rocket is coming at me", "I am in 3rd place")
   is embedded by the frozen text encoder. That embedding becomes a query which cross-attends over the frozen
   patch tokens of the current frame and the one ~133 ms earlier (for motion), and the head outputs a calibrated
   P(true). Unfamiliar wording is flagged with the nearest phrasing K0NTR0L knows.
2. **Ranking.** The LLM can `ask` up to three statements per turn, and K0NTR0L ranks them and the LLM's rule
   conditions by probability with a bar, e.g. `"a car is right behind me" ####. 0.81 | "an item box is ahead" ..... 0.08`.
3. **Readouts and events.** K0NTR0L always reads the game's multiple-choice readouts (place, lap, item) from pixels.
   It also turns its own detections into a "since your last turn" log (place 4th -> 3rd, got hit and spun out,
   rule fired x2). The LLM is blind between turns, so it gets events, not just a snapshot.

## Standing orders (System 1 executes these every frame)

```json
{"finish":"3rd","speed":"fast","lane":"items","rules":[{"if":"I have a rocket item","do":"use_item"}],"ask":["a rocket is coming at me"],"say":"third is the new first"}
```

* **skills** (`speed`, `lane`): conditioning values for a learned driving policy, behaviour-cloned from pixels
  against the game's built-in AI. It is trained on duty-cycle targets (the expert's mean button use over the next
  ~250 ms). A 30 Hz sigma-delta actuator thread turns its probabilities into button pulses, so a slow perception
  tick (5–15 Hz) never means holding a stale button.
* **regulators** (`finish`): a declared feedback loop. K0NTR0L holds a target value of a readout by steering a skill
  (ahead of the target -> slow or crawl, behind -> fast; holding 1st keeps pushing, holding last stays back).
  Closing fast loops is System 1's job, not the LLM's. While a target is set, the regulator owns that skill.
* **rules**: `if <any sentence> do <action>`, checked every frame with hysteresis. One-shot actions fire on the
  rising edge; skill actions apply while the sentence is true.

## Layout

| path | what |
|---|---|
| `k0ntr0l/` | the controller: `system1.py` (loop), `orders.py`, `manifest.py`, `io.py`, `perception/`, `llm/`, `train/` |
| `games/tumble/` | **Turbo Tumble**, an original top-down kart racer: game, real-time server, labeller, data collector, manifest |
| `eval/` | instruction tasks and judges, single-race runner, eval suite, offline prompt lab |
| `bench/` | LLM / encoder / text-encoder / prompt-cache benchmarks |

## Running on a small CPU

* The vision encoder runs on ONNX Runtime when it is installed (`.venv`: `python -m venv --system-site-packages
  .venv && .venv/bin/pip install onnxruntime onnx`). That is about 25% faster than PyTorch under load.
* Give the LLM server a lower priority than System 1. For the systemd Ollama service:
  `printf '[Service]\nNice=10\n' | sudo tee /etc/systemd/system/ollama.service.d/k0ntr0l.conf`.
* Use 2 LLM threads on a 2-core CPU; hyperthreads make 4 threads slower.

## Run

```bash
# one race, watch it (window), Qwen3.5-0.8B via Ollama
.venv/bin/python -m eval.run_race --task place_3 --seed 6001 --mode llm --display
# full eval suite (default = no orders, oracle = hand-written orders, llm) + RESULTS.md
bash eval/run_all.sh
# System-1 driving sweep without wall clock (rate / latency tolerance)
python -m eval.drive_sweep --every 2 4 6 --delay 0 3 --plans fast crawl --act pwm
# offline prompt iteration on canned reports
python -m eval.prompt_lab
# retrain K0NTR0L for the game
python -m games.tumble.collect --out data/tumble/train --seeds 100 140
python -m games.tumble.collect --out data/tumble/val --seeds 5000 5006
python -m k0ntr0l.train.train_heads --train data/tumble/train --val data/tumble/val --out models/tumble_head_hard.pt
python -m k0ntr0l.train.train_heads --train data/tumble/train --val data/tumble/val --init models/tumble_head_hard.pt \
    --policy-only --soft --epochs 4 --out models/tumble_head.pt
```

## Results

See `RESULTS.md`.

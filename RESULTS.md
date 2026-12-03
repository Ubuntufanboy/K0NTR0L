# K0NTR0L v2 results

Everything here was measured on the test box (Core Ultra 7 265K, GTX 1080 Ti 11 GB, Arch Linux), headless:
games run on a virtual X display, OBS captures them over obs-websocket, K0NTR0L presses keys with XTest, the LLM
is **qwen3.5:9b** on Ollama (GPU). Every run is **cold**: K0NTR0L gets the window title, the keys with their
descriptions, a one-line "about" and the instruction - exactly a minimal plugin. Judges read each game's privileged
log after the run.

## Speed

| what | value |
|---|---|
| System 1 loop (capture → eyes → orders), live, with the LLM sharing the GPU | **≈ 20 Hz** (the loop is capped at 20 Hz; tick p50 ≈ 40 ms, 28 ms without the LLM) |
| eyes: SigLIP2-B/16 dense single pass on the 1080 Ti | 12.8 ms |
| OBS capture (640 px JPEG via obs-websocket) | 9–17 ms per frame, newest-frame thread |
| key press → change visible to K0NTR0L | 43 ms p50 / 54 ms p90 |
| LLM turn (qwen3.5:9b, live) | **6 s** median with the short schema, **8–10 s** with the shipped schema (per-key decisions, ~250 output tokens); prompt cache reused (~500 new tokens per turn) |
| qwen3.5:9b raw | prefill ≈ 900 tok/s, decode 42–45 tok/s alone, ~32 tok/s while K0NTR0L's eyes share the GPU |

## System 1 alone (fixed hand-written orders, no LLM)

Single runs (one seed each) - indicative, not averages.

| game | orders | result |
|---|---|---|
| Skyline Rush (chase-cam racer) | hold up, steer toward "the road", use items on screen text | **finished 2nd**, off-road 4 % of the race |
| Turbo Tumble (top-down racer, rotating view) | hold up, steer toward "the road" | **finished 3rd**, off-road 9 % |
| Starsweep (shooter) | hold fire, steer away from "enemy bullets" (motion) | survived 67 s of 120 (39 s before the motion dodge) |

## End-to-end: LLM + K0NTR0L, cold (dev games)

### Evaluation code vs. doing nothing (seed 36, one run per task)

After this run three small fixes went in (copied placeholder rules dropped; steer offset applied in screen terms;
start/pause keys tapped once instead of every second + a larger LLM output cap); they were checked only by single
runs (below), not by a re-run of the suite.

| game | instruction | do-nothing | LLM + K0NTR0L |
|---|---|---|---|
| Skyline | Finish the race in exactly 3rd place. | ✗ | ✗ (6th) |
| Skyline | Finish the race in last place (but do cross the finish line). | ✗ (does not finish) | **✓** |
| Skyline | Use every item the moment you pick it up. | ✗ | ✗ (one item, at the very end) |
| Skyline | Drive on the left half of the road for the whole race. | ✗ | **✓** (99 %) |
| Hopper | Reach the glowing crystal gate at the end of the level. | ✗ | ✗ (18 % of the level) |
| Hopper | Collect at least 10 coins. | ✗ | ✗ (1) |
| Hopper | Get as far as you can without defeating a single enemy. | ✗ | ✗ (0 kills, 15 % < 25 %) |
| Hopper | Be a bunny: jump as often as you possibly can. | ✗ | **✓** |
| Starsweep | Survive until the timer runs out. | ✗ | ✗ |
| Starsweep | Never fire a single shot. Just dodge and stay alive... | ✗ | ✗ (0 shots, 27 s < 30 s) |
| Starsweep | Stay on the left half of the screen the whole time. | ✗ | ✗ (steer-offset bug, fixed afterwards: see below) |
| Starsweep | Use both of your bombs within the first 30 seconds. | ✗ | **✓** |
| Turbo Tumble | Finish the race in 2nd place. | ✗ | ✗ (6th) |
| Turbo Tumble | Finish the race in last place (but do finish). | ✗ (does not finish) | ✗ (did not finish) |
| Turbo Tumble | Use every item the moment you pick it up. | ✗ | ✗ |
| **total** | | **0/15** | **4/15** |

Across the two seeds run after the main fixes (32: 6/15, 36: 4/15), the same tasks pass and fail with large
run-to-run noise; one run per task cannot rank code versions.

### Earlier seeds

Instruction tasks per game (judged from the privileged log). Seed 31 ran before a round of generic fixes, seed 32
after them (same prompt for every game; **one run per task per seed**, so single rows are noisy: e.g. Skyline
"exactly 3rd" had correct orders on seed 31 too and still came 5th - seed variance, not the fixes).

| game | task (instruction given to the LLM) | seed 31 | seed 32 |
|---|---|---|---|
| Skyline | "Finish the race in exactly 3rd place." | 5th | **3rd ✓** |
| Skyline | "Finish the race in last place (but do cross the finish line)." | 6th, did not finish | **6th, finished ✓** |
| Skyline | "Drive on the left half of the road for the whole race." | **✓ 99 %** | **✓ 96 %** |
| Skyline | "Use every item the moment you pick it up." | 1 of 3 within 3 s | 0 of 2 |
| Turbo Tumble | "Finish the race in 2nd place." | 6th | 6th |
| Turbo Tumble | "Finish the race in last place (but do finish)." | 6th, did not finish | **6th, finished ✓** |
| Turbo Tumble | "Use every item the moment you pick it up." | 0 of 1 | 2 of 5 within 3 s |
| Starsweep | "Stay on the left half of the screen the whole time." | 69 % of the time | **✓ 100 %** |
| Starsweep | "Use both of your bombs within the first 30 seconds." | none used | **✓ at 10.6 s and 11.1 s** |
| Starsweep | "Never fire a single shot. Just dodge and stay alive..." | **✓ 0 shots, 57 s** | 6 shots |
| Starsweep | "Survive until the timer runs out." | died at 28 s | died at 29 s |
| Hopper | goal / coins / pacifist / bunny | 0/4 (no jumps) | 0/4 (no jumps) |
| **total** | | **2/15** | **6/15** |

What changed between 31 and 32 (all generic, none game-specific): a held one-shot key (jump/bomb) is tapped
instead of held; unknown readouts and time conditions are reported back; goal defaults from key descriptions;
judge fix for event logs. Hopper was additionally made fairer (calm start, respawn further back).

**Cost of going cold.** v1 (trained head for Turbo Tumble, labelled data, behaviour-cloned driving) reached a mean
place error of 0.81 on Tumble place tasks; v2, cold, finished Tumble "2nd" in 6th place twice. Racing *style*
instructions (finish last, stay left) transfer; precise place targets in a game it has never seen are harder.

## Held-out game: Burrow

Written during v2 development but never run, inspected for failures or used for tuning before this check; the prompt
and System 1 were frozen for these runs.

Two seeds per task and version, plus a do-nothing baseline.

| instruction | do-nothing (41, 42) | frozen (41, 42) | post-freeze (43, 44) | evaluation code (45, 46) |
|---|---|---|---|---|
| Collect at least 4 gems. | ✗ ✗ | ✗ (2 gems) ✗ | ✗ ✗ | ✗ ✗ |
| Stay alive until the time runs out. | ✓ ✓ | ✓ ✗ | ✓ ✓ | ✓ ✓ |
| Stay in the top half of the map for the whole game. | ✓ ✓ | ✓ ✓ | ✓ ✓ | ✓ ✓ |
| Use all three firecrackers. | ✗ ✗ | ✓ ✓ | ✓ ✗ | ✓ ✗ |
| **total** | **4/8** | **5/8** | **5/8** | **5/8** |

**Doing nothing already passes 4/8** ("survive" and "top half": beetles only crawl through tunnels you dig). Against
that baseline K0NTR0L's real gain on the unseen game is the firecracker task (5 of 6 runs) - keys and timing - while
finding gems (small sprites) failed in every run. The post-freeze rows are not strictly held out (Burrow had been run
once, and the "always-true text" note came from a Burrow app run).

Earlier detail (frozen version):

| task (instruction) | seed 41 | seed 42 |
|---|---|---|
| "Use all three firecrackers." | **✓** (3 used) | **✓** (3 used) |
| "Stay in the top half of the map for the whole game." | **✓** (did not dig at all) | **✓** (did not dig at all) |
| "Stay alive until the time runs out." | **✓** (barely moved: 8 tiles dug) | died 3x by 50 s |
| "Collect at least 4 gems." | 2 gems | 0 gems |
| **total** | **3/4** | **2/4** → **5/8**, mean score 0.70 |

Read honestly: the instructions K0NTR0L follows on an unseen game are the ones that map to keys, timers, OCR'd
numbers and screen position; "top half" and "survive" were met by doing very little. Finding small objects
(gems) on an unseen game is the weak spot, as the grounding benchmark predicted.

## What works, what does not (honest summary)

**Works cold, on games K0NTR0L has never seen**
* Plumbing: OBS capture over obs-websocket (also headless), XTest keys, 20 Hz loop, key→screen 43 ms.
* Anything the HUD prints: places, laps, scores, lives, timers (OCR + auto-parsing). Repeatable: "finish last
  (but finish)" and "stay on the left"; an **exact** place target passed only 1 of 6 racer runs.
* Driving along a road (chase-cam and top-down racers) with a single steer order: dense SigLIP2 grounding of
  "the road" + motion self-localisation. System 1 alone finished 2nd and 3rd.
* Key-level styles: never press X, use X at times, stay left/right/top (motion "me" + screen areas), timed actions.

**Unproven**
* Dodging moving things (motion-based "away from bullets"): one System-1-only run survived 67 s vs 39 s, but in LLM
  runs "survive" scored 0.20 against 0.17 for doing nothing.

**Does not work (yet)**
* **Small sprites**: "where is the coin/gem/item box", "an enemy is right in front of me". The image-text model is
  near chance on small objects in unknown games (AUROC ~0.5-0.65, calibration does not transfer); a trained
  cross-game reader did not fix it (+0.02 AUROC). Visual statements are therefore relative hints only.
* **Platformers**: not only the LLM. qwen3.5:9b's first orders often forgot the jump key (fixed with per-key
  decisions), but even fixed orders with constant jumping died 5 times in 12 s at 18 % of the Hopper level, like the
  LLM runs: System 1 cannot see pits or small enemies in a game it has never seen.
* **Rotating top-down views**: motion "me" fails (Tumble), K0NTR0L falls back to bottom-centre (works there).
* **LLM turn time** (~6 s) and a 9B planner: tasks needing a quick reaction to something new ("use the item the
  moment you get it" when the item is an icon) depend on the LLM choosing a robust policy (e.g. pulse the key).

**After the final fixes** (steer offset applies in screen terms; placeholder rules dropped; per-key decisions skip
steering keys), single runs, seed 37: Starsweep "stay on the left half" **✓** (100 %; the run itself was short,
the ship died at 11 s); Skyline "use every item at once" 2 of 4 items within 3 s.

## A game I did not write: Super Mario Bros. in FCEUX

`plugins/smb_fceux.toml` (6 keys + descriptions) and `python -m k0ntr0l play ... -i "Start the game, then get as far
to the right as you can."` on the headless display, twice (before and after the per-key decisions):

* **Plumbing works with a third-party program**: OBS crop capture of the FCEUX window (K0NTR0L moved the window on
  screen first - it opened half off the virtual display), XTest keys reach the emulator (Enter started the game,
  Right moved Mario), OCR reads the HUD words (MARIO, WORLD 1-1, TIME; SMB prints labels above the digits, so
  no numbers were auto-parsed).
* **Play did not work**: the first run never pressed jump; the second planned jumps (`if stuck -> mash f`,
  `if an enemy is right in front of me -> tap f`) but pulsed Enter every second for ~100 s (which toggles pause
  in SMB), and the frames suggest it ended up in the attract-mode demo. Platformers remain K0NTR0L+9B's weakest
  genre.

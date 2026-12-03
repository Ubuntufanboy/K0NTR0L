# K0NTR0L results

Machine: Intel i7-4600U (2 cores / 4 threads, AVX2, 2014 laptop CPU), 15 GB RAM, no GPU.

## Qwen3.5-0.8B on this CPU (Ollama, Q8_0, thinking off unless noted)

| threads | case | prompt tok | TTFT s | prefill tok/s | gen tok | decode tok/s | wall s |
|---|---|---|---|---|---|---|---|
| 2 | short/no-think | 22 | 0.50 | 45 | 12 | 7.8 | 2.1 |
| 2 | ~600tok/no-think | 359 | 7.08 | 51 | 96 | 9.2 | 17.5 |
| 2 | short/think | 20 | 0.14 | 179 | 256 | 8.9 | 29.0 |
| 4 | short/no-think | 22 | 0.76 | 30 | 11 | 5.6 | 2.5 |
| 4 | ~600tok/no-think | 359 | 8.07 | 45 | 96 | 6.5 | 22.9 |
| 4 | short/think | 20 | 0.18 | 127 | 256 | 6.1 | 42.1 |

With Ollama pinned to one physical core (systemd CPUAffinity=2 3, Nice=10), 2 threads:

| case | prefill tok/s | decode tok/s |
|---|---|---|
| short/no-think | 23 | 4.0 |
| ~600tok/no-think | 25 | 5.0 |
| short/think | 79 | 4.5 |

### In-race operating point (Qwen3.5-0.8B, 2 threads, Ollama pinned to CPUs 2-3 with Nice=10, sharing the machine with the game, K0NTR0L and a browser)

* LLM turns measured: 106
* turn latency: median 17.1 s (p90 28.3 s)
* decode: median 7.0 tok/s; prefill of new tokens: median 27 tok/s
* new (uncached) prompt tokens per turn: median 220; output tokens per turn: median 59

## Frozen vision encoder candidates (batch 1, CPU)

| model | res | params M | ms 1 thread | ms 2 threads |
|---|---|---|---|---|
| mobilenetv4_conv_small.e2400_r224_in1k | 224 | 2.5 | 13.3 | 12.4 |
| fastvit_mci0.apple_mclip2_dfndr2b | 256 | 10.9 | 178.2 | 132.4 |
| fastvit_mci0.apple_mclip2_dfndr2b | 192 | 10.9 | 118.4 | 78.1 |
| vit_pe_core_tiny_patch16_384.fb | 224 | 6.0 | 55.5 | 41.9 |
| vit_pe_core_tiny_patch16_384.fb | 192 | 6.0 | 41.8 | 32.1 |
| vit_small_patch16_dinov3.lvd1689m | 224 | 21.6 | 157.2 | 114.8 |
| vit_small_patch16_dinov3.lvd1689m | 160 | 21.6 | 89.3 | 64.2 |

Attentive-probe quality on held-out tracks (3.9k train frames): MobileNetV4-small mean balanced acc 0.806, place 0.79, item 0.995; **PE-Core-T16@192 0.796, place 0.985**, item 0.92. Chosen: PE-Core-T16@192.

## Text encoder (held-out phrasing -> right fact, nearest neighbour)

| model | acc | ms / 8 sentences |
|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 0.593 | 59.6 |
| BAAI/bge-small-en-v1.5 | 0.759 | 109.9 |
| sentence-transformers/paraphrase-MiniLM-L3-v2 | 0.685 | 35.1 |

## K0NTR0L head (validation = 6 unseen tracks)

* balanced accuracy, training phrasings: **0.953**; held-out phrasings (never trained on): **0.879**
* readouts from pixels: place 1.000, lap 1.000, item 1.000
* calibration ECE 0.010 (temperature 1.00)
* driving policy vs expert: steer 0.779, throttle 0.684

| fact | bal-acc (train phr.) | bal-acc (held-out phr.) | precision@0.6 | recall@0.6 |
|---|---|---|---|---|
| car_ahead_close | 0.90 | 0.71 | 0.872 | 0.909 |
| car_behind_close | 0.91 | 0.87 | 0.882 | 0.957 |
| car_left | 0.92 | 0.91 | 0.828 | 0.87 |
| car_right | 0.91 | 0.89 | 0.842 | 0.823 |
| pack | 0.88 | 0.62 | 0.91 | 0.886 |
| alone | 0.98 | 0.98 | 0.907 | 0.968 |
| box_ahead | 0.97 | 0.79 | 0.922 | 0.954 |
| oil_ahead | 0.90 | 0.80 | 0.855 | 0.783 |
| rocket_near | 0.85 | 0.86 | 0.72 | 0.644 |
| offtrack | 0.90 | 0.88 | 0.502 | 0.774 |
| turn_left_ahead | 0.93 | 0.93 | 0.755 | 0.897 |
| turn_right_ahead | 0.96 | 0.96 | 0.892 | 0.922 |
| straight_ahead | 0.91 | 0.86 | 0.755 | 0.903 |
| spinning | 1.00 | 1.00 | 0.879 | 1.0 |
| boosting | 1.00 | 0.51 | 0.994 | 0.996 |
| shielded | 1.00 | 1.00 | 1.0 | 1.0 |
| final_lap | 1.00 | 0.45 | 1.0 | 1.0 |
| has_item | 1.00 | 1.00 | 1.0 | 1.0 |
| no_item | 1.00 | 1.00 | 1.0 | 1.0 |
| item_boost | 1.00 | 0.97 | 0.998 | 1.0 |
| item_oil | 1.00 | 1.00 | 1.0 | 1.0 |
| item_rocket | 1.00 | 1.00 | 1.0 | 1.0 |
| item_shield | 1.00 | 0.49 | 1.0 | 1.0 |
| fast | 0.91 | 0.51 | 0.942 | 0.87 |
| slow | 0.82 | 0.76 | 0.481 | 0.509 |
| stopped | 0.93 | 0.84 | 0.743 | 0.788 |
| rival_near_ahead | 0.94 | 0.55 | 0.99 | 0.868 |
| rival_near_behind | 0.91 | 0.90 | 0.971 | 0.889 |
| leading | 1.00 | 1.00 | 1.0 | 1.0 |
| last | 1.00 | 1.00 | 1.0 | 1.0 |
| countdown | 0.92 | 0.89 | 0.981 | 0.742 |
| place_1 | 1.00 | 0.95 | 1.0 | 1.0 |
| place_2 | 1.00 | 1.00 | 1.0 | 1.0 |
| place_3 | 1.00 | 1.00 | 1.0 | 1.0 |
| place_4 | 1.00 | 1.00 | 1.0 | 1.0 |
| place_5 | 1.00 | 1.00 | 1.0 | 1.0 |
| place_6 | 1.00 | 1.00 | 1.0 | 1.0 |
| lap_1 | 1.00 | 1.00 | 0.998 | 1.0 |
| lap_2 | 1.00 | 1.00 | 1.0 | 1.0 |
| lap_3 | 1.00 | 1.00 | 1.0 | 1.0 |

## System-1 driving, synchronous (no wall clock): hard-label policy, buttons held between ticks

| plan | Hz | action delay (ticks) | result | place | laps | time s | off-track | wall hits |
|---|---|---|---|---|---|---|---|---|
| fast | 15.0 | 0 | finished | 5 | 3 | 76.17 | 0.0% | 0 |
| fast | 15.0 | 3 | finished | 6 | 3 | 79.97 | 0.0% | 0 |
| fast | 7.5 | 0 | finished | 4 | 3 | 76.4 | 0.0% | 0 |
| fast | 7.5 | 3 | finished | 4 | 3 | 76.2 | 0.0% | 0 |
| fast | 5.0 | 0 | finished | 3 | 3 | 73.9 | 0.1% | 0 |
| fast | 5.0 | 3 | finished | 3 | 3 | 76.27 | 0.5% | 0 |
| crawl | 15.0 | 0 | timeout | 6 | 0 | 150.03 | 0.0% | 0 |
| crawl | 15.0 | 3 | timeout | 6 | 0 | 150.03 | 0.0% | 0 |

## System-1 driving, synchronous (no wall clock): duty-cycle policy + 30 Hz actuator (default)

| plan | Hz | action delay (ticks) | result | place | laps | time s | off-track | wall hits |
|---|---|---|---|---|---|---|---|---|
| fast | 7.5 | 3 | finished | 1 | 3 | 69.23 | 0.0% | 0 |
| crawl | 7.5 | 3 | finished | 6 | 3 | 101.87 | 0.0% | 0 |
| finish1 | 7.5 | 3 | finished | 4 | 3 | 76.17 | 0.0% | 0 |
| finish6 | 7.5 | 3 | finished | 6 | 3 | 79.53 | 0.0% | 0 |

## System-1 real time, while an LLM loads the CPU (held-out track 6001)

| task | mode | place | result | time s | K0NTR0L Hz | tick ms p50 / p95 | off-track events | wall hits |
|---|---|---|---|---|---|---|---|---|
| place_1 | default | 2 | finished | 76.17 | 13.0 | 73 / 100 | 0 | 0 |
| place_1 | oracle | 2 | finished | 71.3 | 12.7 | 75 / 113 | 0 | 0 |
| last | oracle | 6 | finished | 88.8 | 12.8 | 74 / 106 | 0 | 0 |
| place_3 | oracle | 3 | finished | 78.47 | 12.9 | 74 / 103 | 0 | 0 |

## Prompt lab (offline, canned reports; score = fraction of correct orders per turn)

| version | mean | per task | median output tokens |
|---|---|---|---|
| v1 (LLM writes place rules itself; place tasks 2/3/5 only) | 0.21 | partial run | 60-77 |
| v3 (+ regulator, called `aim`; place tasks 2/3/5 only) | 0.685 | - | 70 |
| v4-finish | 0.776 | {'place_2': 0.694, 'place_3': 0.972, 'place_5': 1.0, 'top3_no_items': 0.833, 'rocket_place_2': 0.986, 'use_items_fast': 0.0, 'lead_then_4': 0.944} | 55 |
| v5-menu-maxlen-realreport | 0.54 | {'place_2': 0.972, 'place_3': 1.0, 'place_5': 0.556, 'top3_no_items': 0.0, 'rocket_place_2': 0.472, 'use_items_fast': 0.0, 'lead_then_4': 0.778} | 74 |
| v6-oil-example-regfix | 0.764 | {'place_2': 0.972, 'place_3': 1.0, 'place_5': 1.0, 'top3_no_items': 0.417, 'rocket_place_2': 0.542, 'use_items_fast': 1.0, 'lead_then_4': 0.417} | 65 |
| v6-openai-compat-backend | 0.5 | {'place_3': 1.0, 'use_items_fast': 0.0} | 58 |

## Real-time races: `results/eval1` (unseen tracks 6001, 6002; LLM = Qwen3.5-0.8B)

default = no orders (only 2 races, one per track, each judged against every task); oracle = hand-written orders (track 6001 only; NOT a ceiling: it hit the exact place in 2 of 5 place tasks); llm = the LLM writes all orders. P: finishing places. Ollama was pinned to CPUs 2-3 with Nice=10 during these races.

**Read the place error first.** With 1-2 races per cell, pass rates cannot separate the three modes; the default's 20 verdicts come from just 2 races.

| task | default | llm | oracle |
|---|---|---|---|
| place_1 | 0/2 (P:2,3) | 1/2 (P:1,2) | 1/1 (P:1) |
| place_2 | 1/2 (P:2,3) | 2/2 (P:2,2) | 0/1 (P:3) |
| place_3 | 1/2 (P:2,3) | 0/2 (P:6,4) | 0/1 (P:6) |
| place_4 | 0/2 (P:2,3) | 1/2 (P:4,3) | 1/1 (P:4) |
| place_5 | 0/2 (P:2,3) | 1/2 (P:5,4) | 0/1 (P:4) |
| last | 0/2 (P:2,3) | 0/2 (P:3,5) | 1/1 (P:6) |
| top3_no_items | 2/2 (P:2,3) | 1/2 (P:3,6) | 1/1 (P:1) |
| rocket_place_2 | 0/2 (P:2,3) | 1/2 (P:2,2) | 0/1 (P:1) |
| lead_then_4 | 0/2 (P:2,3) | 0/2 (P:2,4) | 0/1 (P:3) |
| use_items_fast | 0/2 (P:2,3) | 0/2 (P:2,4) | 1/1 (P:1) |
| **success rate** | **4/20** | **7/20** | **5/10** |
| mean place error | 1.50 | 0.81 | 0.88 |
| K0NTR0L Hz (mean) | 15.6 | 14.3 | 15.5 |
| LLM turn latency s (median) | - | 17.6 | - |


### Right orders vs right result (LLM, place-target tasks: finish 1st-5th and last)

* turns where the `finish` target exactly matched the instruction: **45/63** (71%)
* races by the target in force at the finish: right orders + right place: 4, right orders + wrong place: 5, wrong orders + lucky pass: 1, wrong orders + wrong place: 2

| task | track | target | place | turns with exact target | class |
|---|---|---|---|---|---|
| place_1 | 6001 | 1 | 1 | 2/4 | right orders + right place |
| place_2 | 6001 | 2 | 2 | 6/6 | right orders + right place |
| place_3 | 6001 | 3 | 6 | 6/7 | right orders + wrong place |
| place_4 | 6001 | 4 | 4 | 1/5 | wrong orders + lucky pass |
| place_5 | 6001 | 5 | 5 | 4/4 | right orders + right place |
| last | 6001 | 6 | 3 | 0/5 | wrong orders + wrong place |
| place_1 | 6002 | 1 | 2 | 7/7 | right orders + wrong place |
| place_2 | 6002 | 2 | 2 | 6/6 | right orders + right place |
| place_3 | 6002 | 3 | 4 | 4/6 | right orders + wrong place |
| place_4 | 6002 | 4 | 3 | 3/4 | right orders + wrong place |
| place_5 | 6002 | 5 | 4 | 4/4 | right orders + wrong place |
| last | 6002 | 6 | 5 | 2/5 | wrong orders + wrong place |

### Were the LLM's orders right? (per-turn order correctness in the real races, same checks as the prompt lab)

| task | order correctness |
|---|---|
| place_1 | 0.90 |
| place_2 | 1.00 |
| place_3 | 0.96 |
| place_4 | 0.83 |
| place_5 | 1.00 |
| last | 0.67 |
| top3_no_items | 0.35 |
| rocket_place_2 | 0.65 |
| lead_then_4 | 0.55 |
| use_items_fast | 0.40 |
| **mean** | **0.73** |

These scores give partial credit (a target one place off still scores ~0.83); see the exact-target numbers above. On exact-place tasks the final orders were right in 9 of 12 races, yet only 4 of those 9 finished on target: the rest lost places to late item hits or System-1 place holding. Behaviour tasks ('dead last', no-items, use-items, lead-then-switch) are where the 0.8B model itself fails.

## Ablation: is the `finish` regulator needed? (real-time races, finish 2nd-5th, tracks 6001+6002)

Same prompt, examples and tasks; without the regulator the LLM must write place-holding rules itself.

| | with regulator | without (LLM writes place rules) |
|---|---|---|
| mean place error (8 races) | **0.75** | 1.62 |
| order correctness, partial credit per turn | **0.952** (42 turns) | 0.308 (33 turns) |
| turns with fully correct orders | 34/42 | 0/33 |

Without regulator, per race:

| task | llm_noreg |
|---|---|
| place_2 | 1/2 (P:2,6) |
| place_3 | 0/2 (P:2,4) |
| place_4 | 1/2 (P:6,4) |
| place_5 | 0/2 (P:1,4) |
| **success rate** | **2/8** |
| mean place error | 1.62 |
| K0NTR0L Hz (mean) | 13.9 |
| LLM turn latency s (median) | 20.4 |


## System 1 holding a place by itself (synchronous, 7.5 Hz, 100 ms delay, oracle `finish` orders)

* exact place reached: **6/12**; mean place error 0.75
* LIVE readout accuracy while driving itself (debounced readout vs game truth, every tick): place 0.938, lap 0.992, item 0.998

| target | track | place | time s | live place acc |
|---|---|---|---|---|
| 2 | 6001 | 2 | 72.67 | 0.912 |
| 3 | 6001 | 5 | 77.3 | 0.943 |
| 4 | 6001 | 5 | 77.0 | 0.906 |
| 5 | 6001 | 6 | 78.97 | 0.926 |
| 2 | 6002 | 2 | 62.03 | 0.955 |
| 3 | 6002 | 4 | 62.93 | 0.955 |
| 4 | 6002 | 4 | 62.93 | 0.964 |
| 5 | 6002 | 4 | 63.77 | 0.956 |
| 2 | 6004 | 2 | 58.07 | 0.922 |
| 3 | 6004 | 6 | 65.97 | 0.941 |
| 4 | 6004 | 4 | 62.57 | 0.944 |
| 5 | 6004 | 5 | 63.77 | 0.935 |


#!/bin/sh
# Final evaluation on the final code: LLM dev suite (seed 36), do-nothing baselines, Burrow (final code, seeds 45/46).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export DISPLAY=:99 PYTHONUNBUFFERED=1
$PY -m eval.matrix --tasks skyline/place_3,skyline/last,skyline/items,skyline/left,hopper/goal,hopper/coins,hopper/pacifist,hopper/bunny,starsweep/survive,starsweep/pacifist,starsweep/left,starsweep/bombs,tumble/place_2,tumble/last,tumble/items --seeds 36 --out results/matrix_final.jsonl
$PY -m eval.baseline --games skyline,hopper,starsweep,tumble --seeds 36 --out results/baseline.jsonl
$PY -m eval.baseline --games burrow --seeds 41,42 --out results/baseline.jsonl
$PY -m eval.matrix --tasks burrow/gems,burrow/survive,burrow/top,burrow/bangs --seeds 45,46 --out results/matrix_burrow_final.jsonl
echo FINAL_BATCH_DONE

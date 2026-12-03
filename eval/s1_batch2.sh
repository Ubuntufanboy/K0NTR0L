#!/bin/sh
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export DISPLAY=:99 PYTHONUNBUFFERED=1
$PY -m eval.play_eval --mode orders --task skyline/place_3 --seed 22 --out results/s1 --orders '{"hold":["up"],"steer":{"toward":"the road"},"rules":[{"if":"text: MISSILE","do":"tap space"},{"if":"text: BOOST","do":"tap space"},{"if":"text: OIL","do":"tap space"}],"say":""}'
$PY -m eval.play_eval --mode orders --task tumble/place_2 --seed 22 --out results/s1 --orders '{"hold":["up"],"steer":{"toward":"the road"},"rules":[],"say":""}'
$PY -m eval.play_eval --mode orders --task hopper/goal --seed 22 --out results/s1 --orders '{"hold":["right"],"pulse":{"z":0.7},"rules":[{"if":"stuck","do":"hold z for 0.4s"}],"say":""}'
echo S1_BATCH_DONE

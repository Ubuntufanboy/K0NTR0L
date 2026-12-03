#!/bin/sh
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export DISPLAY=:99 PYTHONUNBUFFERED=1
$PY -m eval.play_eval --mode orders --task skyline/place_3 --seed 23 --out results/s1 --orders '{"hold":["up"],"steer":{"toward":"the road"},"rules":[{"if":"text: MISSILE","do":"tap space"},{"if":"text: BOOST","do":"tap space"},{"if":"text: OIL","do":"tap space"}],"say":""}'
$PY -m eval.play_eval --mode orders --task tumble/place_2 --seed 23 --out results/s1 --orders '{"hold":["up"],"steer":{"toward":"the road"},"rules":[],"say":""}'
echo S1_BATCH_DONE

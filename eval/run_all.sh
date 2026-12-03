#!/usr/bin/env bash
# Full real-time instruction-following eval (held-out tracks), then compile RESULTS.md.
# default = no orders (chance baseline, judged for every task), oracle = hand-written orders (System-1 ceiling),
# llm = Qwen3.5-0.8B writes the orders.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/eval1}
$PY -m eval.run_eval --modes default oracle llm --seeds 6001 --out "$OUT"
$PY -m eval.run_eval --modes default llm --seeds 6002 --out "$OUT"
$PY -m eval.run_eval --summary-only --out "$OUT"
$PY -m eval.report "$OUT"
echo ALL_DONE

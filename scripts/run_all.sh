#!/usr/bin/env bash
# One-command end-to-end routine (used by `make run` inside Docker and by `make run-local`).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
INPUT=${INPUT:-data/sample}
OUT=${OUT:-out}
OOS_SEED=${OOS_SEED:-20261206}
BENCH_BONDS=${BENCH_BONDS:-10000}
start=$(date +%s)

echo "== [1/4] test suite (unit, edge-case, property-based invariants, integration)"
$PY -m pytest -q

echo "== [2/4] end-to-end pricing run on ${INPUT}"
$PY -m bondengine run --input "$INPUT" --out "$OUT/run"

echo "== [3/4] fresh out-of-sample market (seed=${OOS_SEED}) -> generate, price, self-score"
$PY -m bondengine generate --out "$OUT/oos_input" --seed "$OOS_SEED" --bonds 60
$PY -m bondengine run --input "$OUT/oos_input" --out "$OUT/oos_run"

echo "== [4/4] throughput benchmark (${BENCH_BONDS} bonds)"
$PY -m bondengine bench --bonds "$BENCH_BONDS" --ticks 30 --out "$OUT/bench.json"

echo "== done in $(( $(date +%s) - start ))s. Reports: $OUT/run/, $OUT/oos_run/, $OUT/bench.json"

#!/bin/sh
# Runs all benchmarks, then renders bench/results via report.py. Needs build/plasma-tok, demo/dist/plasma_tok.wasm, data/ (scripts/setup.sh), bench/node deps (pnpm install).
# Usage: bench/run.sh [--quick] [--publish]    (--publish writes bench/results/report.md + report.json; otherwise results stay under data/bench-runs/)
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-data/venv/bin/python}
echo "load average before start: $(uptime | sed 's/.*load averages*: //')"
PUBLISH=0; ARGS=""
for a in "$@"; do case "$a" in --publish) PUBLISH=1 ;; *) ARGS="$ARGS $a" ;; esac; done
OUT=data/bench-runs/$(date +%Y%m%d-%H%M%S)
"$PY" bench/harness.py --out "$OUT" $ARGS
if [ "$PUBLISH" = 1 ]; then "$PY" bench/report.py "$OUT/runs.json" --out bench/results; else "$PY" bench/report.py "$OUT/runs.json" --out "$OUT"; fi

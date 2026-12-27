#!/bin/sh
# Step 2 correctness proof. Prints one summary line, exits non-zero on failure.
# Needs: npm ci in bench/step2, the shared GGUF. Options are passed to run.mjs.
set -eu
cd "$(dirname "$0")/../../.."
[ -d bench/step2/node_modules/playwright-core ] || { echo "correctness=FAIL equivalence=FAIL error=run-npm-ci-in-bench/step2"; exit 1; }
sh bench/step2/build-wasm.sh || { echo "correctness=FAIL equivalence=FAIL error=pulse.wasm-build-failed"; exit 1; }
. bench/step2/heavy-lock.sh
heavy_lock
node tests/locked/step2/run.mjs "$@"

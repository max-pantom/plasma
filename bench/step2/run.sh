#!/bin/sh
# Step 2 benchmark. Prints "metric=... equivalence=PASS|FAIL|NA", exits non-zero on any failure.
#   bench/step2/run.sh                                   rivals + llama.cpp baselines
#   bench/step2/run.sh --tools plasma,webllm,llama       the engine against WebLLM; correctness runs first
# Reports go to build/step2/results/ (gitignored): runs never touch the locked folders.
#   bench/step2/run.sh --tools mock                      harness self-test
# Notes: same page clock for all tools; numbers on a shared machine are provisional; load from loopback
# (no network); WebLLM and Transformers.js run on the main thread; llama.cpp's clock starts after tokenizing.
set -eu
cd "$(dirname "$0")/../.."
[ -d bench/step2/node_modules ] || (cd bench/step2 && npm ci --no-audit --no-fund)
python3 bench/step2/fetch_models.py --check
. bench/step2/heavy-lock.sh
. scripts/env.sh
mkdir -p build/d
sh bench/step2/build-wasm.sh
clang -O2 -Wno-deprecated-declarations -I/opt/homebrew/include tests/locked/step2/ref_llama.c -o build/d/ref_llama \
    -L/opt/homebrew/lib -lllama -lggml -lggml-base
equivalence=NA
# correctness runs whenever "plasma" is one of the --tools (not merely somewhere in a path)
prev=""; tools=""
for a in "$@"; do [ "$prev" = "--tools" ] && tools=$a; prev=$a; done
case ",$tools," in *,plasma,*) if tests/locked/step2/run.sh; then equivalence=PASS; else equivalence=FAIL; fi ;; esac
heavy_lock
status=0
node bench/step2/bench.mjs "$@" > build/d/bench.out || status=1
cat build/d/bench.out
echo "$(grep '^metric=' build/d/bench.out | tail -1) equivalence=$equivalence"
[ "$equivalence" != FAIL ] && [ "$status" = 0 ]

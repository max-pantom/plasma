#!/bin/sh
# Proof for the pulse-kv wish: repeat prompts and ongoing chats start almost instantly.
#   bench/pulse-kv/run.sh [--final] [--engine /repo/path/to/engine.js]
# Prints one "metric=... equivalence=... features=x/N" line. Non-zero exit on an equivalence failure, a violation
# (reusedTokens too high, storage written with saving off) or an incomplete run; --final also needs every feature.
# Report: build/pulse-kv/report.json (median, min, max of 5 runs after one warm-up).
# Measurement notes:
#  - TTFT is wall time around generate() until the first onToken, not the engine's own stats.
#  - A saved 2000-token cache is 49 MB (24,576 bytes per token, f32): about 27 ms to read, 76 ms to write.
#  - New prompts do not get faster. new_vs_off compares them with reuseKv: false in the same session.
#  - bench/step2 repeats prompts with a shared chat prefix in one engine: compare it with WebLLM using reuseKv: false.
set -eu
cd "$(dirname "$0")/../.."
if [ ! -d bench/step2/node_modules/playwright-core ]; then
    main=/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core
    if [ -d "$main" ]; then mkdir -p bench/step2/node_modules && ln -sfn "$main" bench/step2/node_modules/playwright-core
    else (cd bench/step2 && npm ci --no-audit --no-fund); fi
fi
. bench/step2/heavy-lock.sh
heavy_lock
sh bench/step2/build-wasm.sh >&2 || { echo "metric=NA equivalence=FAIL error=incomplete (pulse.wasm build failed)"; exit 1; }
node bench/pulse-kv/run.mjs "$@"

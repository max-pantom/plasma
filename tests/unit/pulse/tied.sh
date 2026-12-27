#!/bin/sh
# Tests of the tied output layer. Rebuilds the engine, so a run never uses a stale demo-pulse/dist.
#   tests/unit/pulse/tied.sh --reference   CPU fixtures (needs llama-server for tokenization), a few minutes
#   tests/unit/pulse/tied.sh               loader, cache and integration checks in Chromium
# Needs `npm ci` in bench/step2 (playwright-core).
set -eu
cd "$(dirname "$0")/../../.."
. scripts/env.sh
. bench/step2/heavy-lock.sh
model=${PULSE_MODEL:-${PULSE_DATA:-$HOME/Desktop/code/plasma/data}/models/qwen2.5-0.5b-instruct-q4_0.gguf}
mkdir -p build
if [ "${1:-}" = --reference ]; then
    blood build pulse.main --opt 3 -o build/pulse
    heavy_lock
    python3 tests/unit/pulse/reference.py "$model" --tied-output
    exit
fi
[ -f build/pulse-reference-tied/cases.json ] || { echo "tied.sh: run tests/unit/pulse/tied.sh --reference first" >&2; exit 2; }
sh scripts/deploy-pulse-demo.sh --build-only
python3 -I pulse/scripts/tie_gguf.py "$model" build/qwen2.5-0.5b-instruct-q4_0-tied.gguf
heavy_lock
node tests/unit/pulse/tied.mjs

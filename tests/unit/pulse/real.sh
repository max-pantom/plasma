#!/bin/sh
# Run from the repository root with an approved local GGUF. Pass --tied
# for the 0.5B and 1.5B models. No network model access.
set -eu
model=${1:?usage: tests/unit/pulse/real.sh MODEL.gguf [--tied]}
test -f "$model"
. bench/step2/heavy-lock.sh
heavy_lock
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"; heavy_unlock' EXIT
llama=$(brew --prefix llama.cpp)
c++ -std=c++17 -I"$llama/include" -I"$(brew --prefix ggml)/include" -L"$llama/lib" \
  tests/unit/pulse/llama-reference.cpp -lllama -o "$tmp/ref"
sh scripts/deploy-pulse-demo.sh --build-only
ref=$model
if [ "${2:-}" = --tied ]; then
    ref="$tmp/tied.gguf"
    python3 -I pulse/scripts/tie_gguf.py "$model" "$ref"
fi
"$tmp/ref" "$ref" "$tmp/logits"
node tests/unit/pulse/real.mjs "$model" "$tmp/logits" "${2:-}"

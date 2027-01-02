#!/bin/sh
# Regenerates golden/ (not needed to run the proof; a human only, since golden/ is locked). Needs Homebrew llama.cpp, clang,
# and a Python with numpy, jinja2 and tokenizers==0.22.1 (PYTHON=...), plus SmolLM2's tokenizer.json (TOKENIZER=...).
set -eu
cd "$(dirname "$0")/../../.."
. scripts/env.sh
. bench/step2/heavy-lock.sh
PYTHON=${PYTHON:-python3}
: "${TOKENIZER:?path to HuggingFaceTB/SmolLM2-135M-Instruct tokenizer.json}"
MODELS=${PLASMA_MODELS:-/Users/mac/Desktop/code/plasma/data/models}
W=build/pulse-llama/key
mkdir -p "$W"
clang -O2 -Wno-deprecated-declarations -I/opt/homebrew/include tests/locked/pulse-llama/ref_llama.c -o "$W/ref_llama" \
    -L/opt/homebrew/lib -lllama -lggml -lggml-base
heavy_lock
for size in 135M 360M; do
    "$PYTHON" -B tests/locked/pulse-llama/make_key.py "$TOKENIZER" "$PWD/$W/ref_llama" "$W/$size" "$size" \
        "$MODELS/smollm2/SmolLM2-$size-Instruct-Q4_0.gguf"
done

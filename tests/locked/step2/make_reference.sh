#!/bin/sh
# Regenerate the goldens (not needed to run the tests). Needs Homebrew llama.cpp and a venv with
# torch==2.9.1 transformers==4.57.3 gguf==0.17.1 tokenizers==0.22.1 (PYTHON=... to point at it).
set -eu
cd "$(dirname "$0")/../../.."
. bench/step2/heavy-lock.sh
. scripts/env.sh # SDKROOT: the default SDK does not link with this clang
PYTHON=${PYTHON:-build/d/venv/bin/python}
mkdir -p build/d
python3 bench/step2/fetch_models.py --check
clang -O2 -Wno-deprecated-declarations -I/opt/homebrew/include tests/locked/step2/ref_llama.c -o build/d/ref_llama \
    -L/opt/homebrew/lib -lllama -lggml -lggml-base
heavy_lock
"$PYTHON" -I tests/locked/step2/make_reference.py

#!/bin/sh
# Wish pulse-llama, tokenizer part. LOCKED: never edit (see AGENTS.md).
# Cell must give the same ids as Hugging Face `tokenizers` with the vocabulary inside each SmolLM2 GGUF, on a varied text set
# with a held-out part. Needs: Blood, python3 (no packages), the two model files (only their headers are read).
set -eu
cd "$(dirname "$0")/../../.."
. scripts/env.sh
MODELS=${PLASMA_MODELS:-/Users/mac/Desktop/code/plasma/data/models}
mkdir -p build/pulse-llama
rm -f build/pulse-llama/plasma-tok
blood build plasma_tok_cli.main -o build/pulse-llama/plasma-tok >build/pulse-llama/cli.log 2>&1 || { cat build/pulse-llama/cli.log; echo "tokenizer=FAIL error=build"; exit 1; }
exec python3 -I tests/locked/pulse-llama/tokenizer.py "$PWD/build/pulse-llama/plasma-tok" \
    "$MODELS/smollm2/SmolLM2-135M-Instruct-Q4_0.gguf" "$MODELS/smollm2/SmolLM2-360M-Instruct-Q4_0.gguf"

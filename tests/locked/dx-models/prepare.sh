#!/bin/sh
# Local-only fixture builder. Run before run.sh. No files in data/ are modified.
set -eu
cd "$(dirname "$0")/../../.."
. scripts/env.sh
P=tests/locked/dx-models
T=${DX_DIR:-/tmp/wish-dx-models}/fixtures
A=${PULSE_DATA:-/Users/mac/Desktop/code/plasma/data}/models/quality-qwen-fp16/A.gguf
mkdir -p "$T"
echo "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc  $A" | shasum -a 256 -c -
clang -O2 -I/opt/homebrew/include "$P/reference.c" -o "$T/expand" -L/opt/homebrew/lib -lggml-base
clang -O2 -Wno-deprecated-declarations -I/opt/homebrew/include tests/locked/step2/ref_llama.c -o "$T/ref" -L/opt/homebrew/lib -lllama -lggml -lggml-base
node -e 'for(const c of require("./tests/locked/step2/golden/reference.json").cases) console.log(c.name,c.maxTokens,+c.ignoreEos,...c.promptIds)' >"$T/requests"
quant() {
    src=$A
    if [ "$1" = tied ]; then
        python3 pulse/scripts/tie_gguf.py "$A" "$T/source.gguf"
        src=$T/source.gguf
    fi
    /opt/homebrew/bin/llama-quantize "$src" "$T/$1.gguf" Q4_K_M 4 >"$T/quant.log" 2>&1
    if [ "$1" = tied ]; then rm "$T/source.gguf"; fi
    echo "$2  $T/$1.gguf" | shasum -a 256 -c -
}
separate=eeac84f264d9a9a3836dbc1baaa1436d3c82d8bdb8b8dc5208f68745ddc532e4
tied=4663fb154cb8d4f7fe6739c19106b93ddce4619d3d99da62ea22e81b7abe9b7d
for variant in separate tied default; do
    mkdir -p "$T/$variant"
    if [ "$variant" = default ]; then
        quant separate "$separate"
        python3 -B -c 'import sys;sys.path.insert(0,"pulse/scripts");import tie_gguf as t;t.TYPES.update({6:(22,32),12:(144,256)});t.tie(*sys.argv[1:])' "$T/separate.gguf" "$T/default.gguf"
        rm "$T/separate.gguf"
    elif [ "$variant" = separate ]; then quant separate "$separate"
    else quant tied "$tied"; fi
    "$T/expand" "$T/$variant.gguf"
    "$T/ref" "$T/$variant.gguf" f32 "$T/requests" "$T/$variant" >"$T/$variant/ref.jsonl"
    rm "$T/$variant.gguf"
done
quant tied "$tied"
quant separate "$separate"

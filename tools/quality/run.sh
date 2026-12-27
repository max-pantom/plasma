#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
work=${QUALITY_WORK:-build/quality}
models=${MODELS:-/Users/mac/Desktop/code/plasma/data/models}
python=${QUALITY_PYTHON:-$work/venv/bin/python}
backend=${QUALITY_BACKEND:-metal}
a=$models/quality-qwen-fp16/A.gguf
b=$models/qwen2.5-0.5b-instruct-q4_0.gguf
mkdir -p "$work"

prepare_models() {
    tools/quality/fetch.sh
    . scripts/env.sh
    prefix=${LLAMA_PREFIX:-/opt/homebrew}
    clang -O3 -Wall -Wextra -Wno-deprecated-declarations -I"$prefix/include" tools/quality/eval.c \
        -L"$prefix/lib" -lllama -lggml -lggml-base -o "$work/eval"
    if [ ! -s "$work/C-q4.gguf" ]; then
        tools/quality/heavy.sh "$python" -I tools/quality/models.py drop "$b" "$work/C-q4.gguf"
    fi
    for model in B C; do
        source=$b
        if [ "$model" = C ]; then source=$work/C-q4.gguf; fi
        destination=$work/$model-f32
        if [ ! -s "$destination.gguf" ]; then
            tools/quality/heavy.sh llama-quantize --allow-requantize "$source" "$destination.part" F32 4 \
                > "$destination.log" 2>&1
            mv "$destination.part" "$destination.gguf"
        fi
    done
    tools/quality/heavy.sh "$python" -I tools/quality/models.py verify \
        "$a" "$b" "$work/C-q4.gguf" "$work/B-f32.gguf" "$work/C-f32.gguf" > "$work/models.tmp"
    mv "$work/models.tmp" "$work/models.txt"
    tools/quality/heavy.sh "$python" -I tools/quality/prepare.py "$work" "$work/eval" "$a" "$b"
}

run_chunk() {
    model=$1
    chunk=$2
    case "$model" in
        A) weights=$a ;;
        B|C) weights=$work/$model-f32.gguf ;;
        *) return 1 ;;
    esac
    mkdir -p "$work/$backend"
    output=$work/$backend/$model-$chunk
    if [ ! -f "$output.done" ]; then
        tools/quality/heavy.sh "$work/eval" "$weights" "$backend" "$work/$chunk.req" "$output.f32.tmp" \
            > "$output.txt.tmp" 2> "$output.log"
        mv "$output.txt.tmp" "$output.txt"
        mv "$output.f32.tmp" "$output.f32"
        touch "$output.done"
        printf '%s %s complete\n' "$model" "$chunk"
    fi
}

case "${1:-all}" in
    prepare) prepare_models ;;
    run)
        test -s "$work/inputs.json" && test -s "$work/models.txt"
        for chunk in "$work"/*.req; do
            name=${chunk##*/}
            for model in A B C; do run_chunk "$model" "${name%.req}"; done
            # Other builders poll every few seconds for the shared GPU.
            sleep 5
        done
        ;;
    chunk) run_chunk "$2" "$3" ;;
    all) "$0" prepare && "$0" run ;;
    *) echo "usage: $0 [prepare|run|chunk MODEL NAME|all]" >&2; exit 2 ;;
esac

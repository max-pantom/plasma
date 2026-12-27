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

run_group() {
    model=$1
    shift
    case "$model" in
        A) weights=$a ;;
        B|C) weights=$work/$model-f32.gguf ;;
        *) return 1 ;;
    esac
    mkdir -p "$work/$backend"
    names="$*"
    set --
    for chunk in $names; do
        output=$work/$backend/$model-$chunk
        if [ ! -f "$output.done" ]; then
            set -- "$@" "$work/$chunk.req" "$output.f32.tmp" "$output.txt.tmp"
        fi
    done
    if [ "$#" -eq 0 ]; then return; fi
    tools/quality/heavy.sh "$work/eval" "$weights" "$backend" "$@" 2> "$output.log"
    for chunk in $names; do
        output=$work/$backend/$model-$chunk
        if [ ! -f "$output.done" ]; then
            mv "$output.txt.tmp" "$output.txt"
            mv "$output.f32.tmp" "$output.f32"
            touch "$output.done"
            printf '%s %s complete\n' "$model" "$chunk"
        fi
    done
    # Give other builders that poll for the lock a chance to acquire it.
    sleep 5
}

case "${1:-all}" in
    prepare) prepare_models ;;
    run)
        test -s "$work/inputs.json" && test -s "$work/models.txt"
        for group in "arc-0 arc-1 arc-2 arc-3 arc-4 arc-5" "chat-0 chat-1" "chat-2 chat-3" \
            "chinese-0 chinese-1 spanish-0 spanish-1 python-0 python-1" \
            "wiki-0 wiki-1 wiki-2 wiki-3" "wiki-4 wiki-5 wiki-6 wiki-7"; do
            for model in A B C; do run_group "$model" $group; done
        done
        ;;
    chunk) run_group "$2" "$3" ;;
    all) "$0" prepare && "$0" run ;;
    *) echo "usage: $0 [prepare|run|chunk MODEL NAME|all]" >&2; exit 2 ;;
esac

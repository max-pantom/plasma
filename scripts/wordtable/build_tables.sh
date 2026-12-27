#!/bin/sh
# Builds data/tables/<sha256 of vocabulary file>.wwt for every benchmark vocabulary from the piece counts of the open corpus
# then data/tables/<sha>.pcv, the compiled image (see docs/wordtable.md), then `check-image` on each. Pieces come from (data/table-corpus/pieces-<family>.bin, made by count_pieces.py). The ids come from the engine's own merge path (plasma-tok mktable).
# Usage: build_tables.sh [TOP] [BINARY]      (default TOP 500000, BINARY build/plasma-tok)
set -eu
cd "$(dirname "$0")/../.."
TOP=${1:-500000}; BIN=${2:-build/plasma-tok}
mkdir -p data/tables
for pair in gpt2.tokenizer.json:gpt2 gpt2.tiktoken:gpt2 cl100k_base.tiktoken:cl100k o200k_base.tiktoken:o200k llama3.tokenizer.json:llama3 qwen2.5.tokenizer.json:qwen; do
  v=${pair%%:*}; fam=${pair##*:}
  sha=$(shasum -a 256 data/vocab/$v | cut -d' ' -f1)
  printf "%-28s " $v
  "$BIN" mktable --vocab data/vocab/$v --pieces data/table-corpus/pieces-$fam.bin --out data/tables/$sha.wwt --top "$TOP"
done
# compiled images: the packed flat arrays of each vocabulary (incl. the whole-word table), so loading needs no parsing (plasma-tok compile)
for v in gpt2.tokenizer.json gpt2.tiktoken cl100k_base.tiktoken o200k_base.tiktoken llama3.tokenizer.json qwen2.5.tokenizer.json; do
  sha=$(shasum -a 256 data/vocab/$v | cut -d' ' -f1)
  printf "%-28s " $v
  "$BIN" compile --vocab data/vocab/$v --out data/tables/$sha.pcv
done
# the build step that makes a stale image impossible to ship: rebuild every image from its vocabulary + table with the current engine and compare every byte
for v in gpt2.tokenizer.json gpt2.tiktoken cl100k_base.tiktoken o200k_base.tiktoken llama3.tokenizer.json qwen2.5.tokenizer.json; do
  printf "%-28s check-image " $v
  "$BIN" check-image --vocab data/vocab/$v
done

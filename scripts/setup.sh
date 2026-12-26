#!/bin/sh
# Installs/checks everything Plasma step 1 needs and fetches vocabularies + corpus into the gitignored data/ folder.
# Read before running: it installs Blood (official installer, SHA-256 verified) pinned to 0.0.23, `brew install lld` (for wasm-ld), a Python venv with
# pinned tokenizers/tiktoken, and downloads vocabularies and the wikitext-103 zip. Nothing is uploaded anywhere.
set -eu
cd "$(dirname "$0")/.."
BLOOD_VERSION=0.0.23
if ! command -v blood >/dev/null 2>&1 && [ ! -x "$HOME/.blood/bin/blood" ]; then
  tmp=$(mktemp -d); curl -fsSL -o "$tmp/install.sh" https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh
  sh "$tmp/install.sh" --version "$BLOOD_VERSION"
fi
. scripts/env.sh
[ -n "${BLOOD_WASM_LD:-}" ] || { brew install lld; . scripts/env.sh; }
blood --version
mkdir -p data/vocab data/downloads data/corpus
if [ ! -x data/venv/bin/python ]; then uv venv --python 3.12 data/venv; fi
uv pip install --python data/venv/bin/python -r bench/reference/requirements.txt regex==2026.12.25
# Vocabularies. Licences: gpt2 = MIT (openai-community/gpt2); Qwen2.5 = Apache-2.0 (Qwen/Qwen2.5-0.5B); tiktoken encodings = OpenAI tiktoken blobs (MIT-licensed project);
# Llama 3 = Meta Llama 3 Community License (NousResearch/Meta-Llama-3-8B, an ungated re-upload that carries Meta's licence file). Used for local tests/benchmarks only,
# never committed and never hosted on the demo site.
fetch() { [ -s "data/vocab/$1" ] || curl -fsSL -o "data/vocab/$1" "$2"; }
fetch gpt2.tokenizer.json https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json
fetch qwen2.5.tokenizer.json https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json
fetch llama3.tokenizer.json https://huggingface.co/NousResearch/Meta-Llama-3-8B/resolve/main/tokenizer.json
[ -s data/vocab/o200k_base.tiktoken ] || data/venv/bin/python bench/reference/dump_tiktoken.py
(cd data/vocab && shasum -a 256 -c ../../bench/corpus/VOCAB_MANIFEST.sha256)
# Corpus
[ -s data/downloads/wikitext-103-raw-v1.zip ] || curl -fsSL -o data/downloads/wikitext-103-raw-v1.zip https://wikitext.smerity.com/wikitext-103-raw-v1.zip
python3 -I bench/corpus/fetch_large.py
echo "setup ok"

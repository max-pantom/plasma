#!/bin/sh
# Installs/checks everything Plasma step 1 needs and fetches vocabularies + corpus into the gitignored data/ folder.
# Read before running: it installs Blood 0.0.23 with the official installer, `brew install lld` (for wasm-ld), a Python venv with
# pinned tokenizers/tiktoken, and downloads vocabularies and the wikitext-103 zip. Nothing is uploaded anywhere.
# Blood installer trust chain: the installer script is fetched from the commit the v0.0.23 tag points to (not from HEAD) and its
# SHA-256 must equal the value recorded below before it runs. The installer in turn verifies the release archive against the
# release's SHA256SUMS.txt before extracting (that file comes from the same GitHub release, so this catches corruption and a
# tampered archive, not a compromised release). To bump Blood, update BLOOD_VERSION, BLOOD_INSTALL_COMMIT and BLOOD_INSTALL_SHA256 together.
set -eu
cd "$(dirname "$0")/.."
BLOOD_VERSION=0.0.23
BLOOD_INSTALL_COMMIT=f3fc22cb0beab5bef698feaf274a7d472deb61af   # commit of tag v0.0.23 in anomalyco/blood
BLOOD_INSTALL_SHA256=efcfc001edd1fe2ca77705a0efbed7b780ce7efc7516ed6d64ec13699e1c6fc3   # tools/install/install.sh at that commit
sha256_of() { if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi; }
if ! command -v blood >/dev/null 2>&1 && [ ! -x "$HOME/.blood/bin/blood" ]; then
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/install.sh" "https://github.com/anomalyco/blood/raw/$BLOOD_INSTALL_COMMIT/tools/install/install.sh"
  got=$(sha256_of "$tmp/install.sh")
  [ "$got" = "$BLOOD_INSTALL_SHA256" ] || { echo "setup: Blood installer hash mismatch (expected $BLOOD_INSTALL_SHA256, got $got); not running it" >&2; exit 3; }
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
echo "note: the headline speeds also need the whole-word tables and compiled images; they are NOT built by this script (about a 645 MB download): run scripts/setup-tables.sh when you want them (README: Speed without the tables)"

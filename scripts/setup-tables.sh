#!/bin/sh
# OPT-IN second setup step: builds the whole-word tables (data/tables/<sha256 of vocabulary>.wwt) and the compiled vocabulary images (.pcv) that the
# headline speeds depend on. Without them every id is still exact, only slower (see README "Speed without the tables").
#
# DOWNLOADS about 645 MB of open text (allenai/c4 English and 16 mC4 languages, ODC-By 1.0, and 12 permissively licensed source archives from GitHub;
# URLs, licences and SHA-256 of what was fetched are written to data/table-corpus/SOURCES.json; see docs/wordtable-sources.md) and needs about 1.5 GB of disk
# (data/table-corpus/raw, then the pieces and the tables) and several minutes of CPU. Nothing is uploaded anywhere.
#
# Usage: scripts/setup-tables.sh [--yes] [--status]
#   --yes     do not ask for confirmation (required when stdin is not a terminal)
#   --status  only report which of the six vocabularies have a table and a current image
# Run scripts/setup.sh first (it installs Blood, the Python venv and the six vocabularies); this script builds build/plasma-tok when it is missing.
# Every step is skipped when its output already exists, so an interrupted run can simply be started again.
set -eu
cd "$(dirname "$0")/.."
. scripts/env.sh
VOCABS="gpt2.tokenizer.json gpt2.tiktoken cl100k_base.tiktoken o200k_base.tiktoken llama3.tokenizer.json qwen2.5.tokenizer.json"
PY=data/venv/bin/python
yes=0; status=0
for a in "$@"; do case "$a" in --yes) yes=1;; --status) status=1;; *) echo "usage: $0 [--yes] [--status]" >&2; exit 2;; esac; done
sha_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

report() {
  for v in $VOCABS; do
    [ -s data/vocab/$v ] || { printf "%-28s vocabulary missing (run scripts/setup.sh)\n" $v; continue; }
    sha=$(sha_of data/vocab/$v)
    t=no; i=no
    [ -s data/tables/$sha.wwt ] && t=yes
    if [ -s data/tables/$sha.pcv ]; then
      if [ -x build/plasma-tok ] && build/plasma-tok check-image --vocab data/vocab/$v >/dev/null 2>&1; then i=current; else i=PRESENT-BUT-NOT-VERIFIED; fi
    fi
    printf "%-28s table: %-3s  compiled image: %s\n" $v $t $i
  done
}
if [ $status = 1 ]; then report; exit 0; fi

[ -x "$PY" ] || { echo "setup-tables: $PY not found; run scripts/setup.sh first" >&2; exit 1; }
for v in $VOCABS; do [ -s data/vocab/$v ] || { echo "setup-tables: data/vocab/$v is missing; run scripts/setup.sh first" >&2; exit 1; }; done
if [ $yes = 0 ]; then
  if [ -t 0 ]; then
    printf "This downloads about 645 MB of open text and builds six tables (about 1.5 GB of disk, several minutes). Continue? [y/N] "
    read ans; case "$ans" in y|Y|yes|YES) ;; *) echo "aborted"; exit 1;; esac
  else
    echo "setup-tables: this downloads about 645 MB; pass --yes to confirm (stdin is not a terminal)" >&2; exit 1
  fi
fi

[ -x build/plasma-tok ] || { mkdir -p build; blood build plasma_tok_cli.main -o build/plasma-tok; }
echo "== 1/4 corpus (skips what is already downloaded)"
python3 -I scripts/wordtable/fetch_corpus.py
echo "== 2/4 piece counts"
for fam in gpt2 cl100k o200k llama3 qwen; do
  [ -s data/table-corpus/pieces-$fam.bin ] || { echo "counting $fam"; "$PY" scripts/wordtable/count_pieces.py $fam; }
done
"$PY" scripts/wordtable/count_pieces.py heldout     # held-out text for the tests; skips files that exist
# the three held-out files the unit tests read: English, 16 languages, code (concatenations of the held-out sources, in name order)
[ -s data/table-corpus/heldout-en.txt ] || cp data/table-corpus/heldout/c4-en-00200.txt data/table-corpus/heldout-en.txt
[ -s data/table-corpus/heldout-multilingual.txt ] || cat data/table-corpus/heldout/mc4-*.txt > data/table-corpus/heldout-multilingual.txt
[ -s data/table-corpus/heldout-code.txt ] || cat data/table-corpus/heldout/code-*.txt > data/table-corpus/heldout-code.txt
echo "== 3/4 tables and compiled images"
sh scripts/wordtable/build_tables.sh 500000 build/plasma-tok
echo "== 4/4 status"
report
echo "setup-tables ok"

#!/bin/sh
# One wish try: lock check, build, correctness (locked goldens + differential subset), then single-thread throughput on a 30 MB prefix.
. "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
LOCK=$(cat .wish/plasma-tok-speed-2/lock-sha)
# Lock check: no existing locked file may be modified, deleted, renamed or have its mode changed. Pure additions (A) are allowed
# (the only new files this wish adds are bench/results/profile.md, report-fair.md and report-fair.json); anything else fails.
BAD=$(git diff --name-status --no-renames "$LOCK" -- bench tests/locked | grep -v '^A' || true)
BADW=$(git status --porcelain -- bench tests/locked | grep -v '^??' || true)
[ -z "$BAD$BADW" ] || { echo "LOCK CHANGED:"; echo "$BAD$BADW"; exit 3; }
sh scripts/wish-lock-check.sh --base "$LOCK" || { echo "LOCK CHECK FAILED"; exit 3; }
blood build plasma_tok_cli.main -o build/plasma-tok 2>&1 | grep -v "^ok" ; 
PY=data/venv/bin/python
$PY tests/locked/test_golden.py 2>&1 | tail -1
PLASMA_DIFF_N=${DIFF_N:-2000} $PY tests/locked/test_differential.py 2>&1 | tail -1
echo "load: $(uptime | sed 's/.*load averages*: //')"
for v in gpt2.tokenizer.json cl100k_base.tiktoken o200k_base.tiktoken llama3.tokenizer.json qwen2.5.tokenizer.json; do
  printf "%-24s" $v
  build/plasma-tok bench --vocab data/vocab/$v --input data/corpus/wikitext103-train-120MB.txt --mode throughput --threads 1 --limit-bytes 30000000 --repeat 5 --warmup 1 --json | sed 's/.*"seconds": \([0-9.]*\).*"mb_per_s": \([0-9.]*\).*/\1 s  \2 MB\/s/'
done

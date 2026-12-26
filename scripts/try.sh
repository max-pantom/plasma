#!/bin/sh
# One wish try: lock check, build, correctness (locked goldens + differential subset), then single-thread throughput on a 30 MB prefix.
. "$(dirname "$0")/env.sh"
cd "$(dirname "$0")/.."
LOCK=$(cat .wish/plasma-tok-speed-2/lock-sha)
git diff --exit-code "$LOCK" -- bench tests/locked >/dev/null || { echo "LOCK CHANGED"; exit 3; }
blood build plasma_tok.main -o build/plasma-tok 2>&1 | grep -v "^ok" ; 
PY=data/venv/bin/python
$PY tests/locked/test_golden.py 2>&1 | tail -1
PLASMA_DIFF_N=${DIFF_N:-2000} $PY tests/locked/test_differential.py 2>&1 | tail -1
echo "load: $(uptime | sed 's/.*load averages*: //')"
for v in gpt2.tokenizer.json cl100k_base.tiktoken o200k_base.tiktoken llama3.tokenizer.json qwen2.5.tokenizer.json; do
  printf "%-24s" $v
  build/plasma-tok bench --vocab data/vocab/$v --input data/corpus/wikitext103-train-120MB.txt --mode throughput --threads 1 --limit-bytes 30000000 --repeat 5 --warmup 1 --json | sed 's/.*"seconds": \([0-9.]*\).*"mb_per_s": \([0-9.]*\).*/\1 s  \2 MB\/s/'
done

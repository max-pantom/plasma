#!/usr/bin/env python3
"""Block pre-tokenizer tests (not locked; run: data/venv/bin/python tests/unit/test_splitter.py). Needs build/plasma-tok.
Per pattern family: (1) `splitcheck` compares the SIMD block splitter piece boundaries with the reference splitter on a corpus slice and on random
and adversarial strings (contractions, whitespace kinds, digit runs, scripts, emoji, combining marks) and must report 0 mismatching documents;
(2) encoding with the block path and with PLASMA_NO_BLOCK=1 gives identical ids."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
VOCABS = ["gpt2.tokenizer.json", "cl100k_base.tiktoken", "o200k_base.tiktoken", "llama3.tokenizer.json", "qwen2.5.tokenizer.json"]
N = os.environ.get("SPLIT_RANDOM", "100000")
fails = total = 0
def check(l, ok, d=""):
    global fails, total
    total += 1; fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + l + ("" if ok else "  -> " + d), flush=True)
src = os.path.join(ROOT, "data/corpus/wikitext103-train-120MB.txt")
for v in VOCABS:
    vp = os.path.join("data/vocab", v)
    r = subprocess.run([PLASMA, "splitcheck", "--vocab", vp, "--input", src, "--random", N, "--seed", "7"], capture_output=True, cwd=ROOT, timeout=3000)
    check(v + ": splitcheck (corpus + %s random/adversarial strings) has 0 mismatching documents" % N, r.returncode == 0 and b'"mismatching_documents": 0,' in r.stdout, r.stdout[-300:].decode(errors="replace"))
    data = open(src, "rb").read(4_000_000)
    data = data[:data.rfind(b"\n") + 1]
    a = subprocess.run([PLASMA, "encode", "--vocab", vp, "--special", "text", "--json", "-"], input=data, capture_output=True, cwd=ROOT, timeout=600)
    e = dict(os.environ, PLASMA_NO_BLOCK="1")
    b = subprocess.run([PLASMA, "encode", "--vocab", vp, "--special", "text", "--json", "-"], input=data, capture_output=True, cwd=ROOT, timeout=600, env=e)
    check(v + ": ids identical with and without the block path", a.returncode == 0 and a.stdout == b.stdout)
print("%d checks, %d failures" % (total, fails)); sys.exit(1 if fails else 0)

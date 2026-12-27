#!/usr/bin/env python3
"""Batch encoder tests beyond the locked parity test (run: data/venv/bin/python tests/unit/test_batch.py). Needs build/plasma-tok.
The chunked, dynamically scheduled encoder must return, for any thread count (1, 2, 3, 0 = all cores, and 1000, which is capped at the
hardware thread count), the same ids per document as the single-thread run, on: no documents, one empty document, tiny inputs below the
serial threshold, a document far larger than a chunk next to many small ones, documents of mixed sizes, and a long batch of 64 KB documents."""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "locked"))
from lib import *
from refs import vocab_path
from cases import LARGE
VOCABS = ["gpt2-json", "cl100k", "o200k", "llama3", "qwen2.5"]
fails = total = 0
def check(l, ok, d=""):
    global fails, total
    total += 1; fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + l + ("" if ok else "  -> " + d), flush=True)
wiki = open(os.path.join(LARGE, "wikitext103-train-120MB.txt"), "rb").read()[30_000_000:36_000_000]
wiki = wiki[wiki.find(b"\n") + 1: wiki.rfind(b"\n")]
rnd = random.Random(5)
def pieces(sizes):
    docs, at = [], 0
    for s in sizes:
        docs.append(wiki[at:at + s]); at = (at + s + 7919) % (len(wiki) - 4_000_000)
    return docs
cases = {
    "no documents": [],
    "one empty document": [b""],
    "three tiny documents": [b"hello world", b"", b"caf\xc3\xa9 1234 <|endoftext|>"],
    "one 3 MB document and 300 small ones": pieces([3_000_000] + [rnd.randint(1, 400) for _ in range(300)]),
    "mixed sizes 0..300 KB": pieces([rnd.choice([0, 5, 90, 2000, 70000, 300000]) for _ in range(120)]),
    "96 documents of 64 KB": pieces([65536] * 96),
}
for vid in VOCABS:
    vp = vocab_path(vid)
    for name, docs in cases.items():
        ref = batch_encode(vp, docs, "allow", True, threads=1)
        for t in (2, 3, 0, 1000):
            got = batch_encode(vp, docs, "allow", True, threads=t)
            check("%s: %s, threads=%d identical to threads=1" % (vid, name, t), got == ref and len(got) == len(docs))
print("%d checks, %d failures" % (total, fails)); sys.exit(1 if fails else 0)

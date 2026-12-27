#!/usr/bin/env python3
"""Acceptance 5: multi-thread batch encoding == single-thread, on the whole corpus plus the wikitext throughput file."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from refs import VOCABS, vocab_path
from cases import iter_cases, LARGE, chunk_docs

def main():
    docs = [d for _, ds in iter_cases() for d in ds]
    docs += chunk_docs(open(os.path.join(LARGE, "wikitext103-train-120MB.txt"), "rb").read()[:20_000_000], 65536)
    fails = 0
    for vid in VOCABS:
        vp = vocab_path(vid)
        one = batch_encode(vp, docs, "allow", True, threads=1)
        for t in (2, 4, 8):
            many = batch_encode(vp, docs, "allow", True, threads=t)
            bad = [i for i in range(len(docs)) if many[i] != one[i]]
            fails += len(bad)
            print("%-10s threads=%d docs=%d mismatches=%d" % (vid, t, len(docs), len(bad)), flush=True)
    print("batch parity: %d mismatches" % fails)
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())

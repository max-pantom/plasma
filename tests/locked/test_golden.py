#!/usr/bin/env python3
"""Acceptance 1 (byte-identical ids), 2 (round trip), and large-file hashes, against tests/locked/golden."""
import gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from refs import VOCABS, vocab_path
from cases import iter_cases, large_files, LARGE, chunk_docs

def main(only):
    cases = list(iter_cases())
    total = fails = skipped = 0
    rt_ref_fail = []
    for vid in (only or VOCABS):
        g = json.load(gzip.open(os.path.join(HERE, "golden", vid + ".json.gz"), "rt"))
        vp = vocab_path(vid); kind = VOCABS[vid][0]
        docs, index = [], []
        for cid, ds in cases:
            for i, d in enumerate(ds): docs.append(d); index.append((cid, i))
        gold = [g["cases"][c][i] for c, i in index]
        # allow special tokens (HF default add_special_tokens=True)
        got = batch_encode(vp, docs, "allow", True)
        for (c, i), a, e in zip(index, got, gold):
            total += 1
            if a != e["a"]:
                fails += 1; print(vid, "allow", show_mismatch(c, i, a, e["a"]))
        # special tokens as plain text
        got = batch_encode(vp, docs, "text", True)
        for (c, i), a, e in zip(index, got, gold):
            total += 1
            w = e.get("t", e["a"])
            if a != w:
                fails += 1; print(vid, "text", show_mismatch(c, i, a, w))
        if kind == "hf":
            got = batch_encode(vp, docs, "allow", False)
            for (c, i), a, e in zip(index, got, gold):
                total += 1
                w = e.get("n", e["a"])
                if a != w:
                    fails += 1; print(vid, "no-add-special", show_mismatch(c, i, a, w))
        # tiktoken default: docs with special-token text must be an error, others identical to allow
        if kind == "tt":
            for (c, i), d, e in zip(index, docs, gold):
                if e.get("e"):
                    total += 1
                    r = run(["encode", "--vocab", vp, "-"], d, check=False)
                    if r.returncode == 0 or b"special" not in r.stderr.lower():
                        fails += 1; print(vid, "default-deny", "case=%s doc=%d expected an error mentioning 'special', got exit %d" % (c, i, r.returncode))
        # round trip: decode(encode(x)) == x wherever the reference round-trips
        enc = batch_encode(vp, docs, "text", False)
        dec = batch_decode(vp, enc)
        for (c, i), d, x, e in zip(index, docs, dec, gold):
            if e["rt"] is None: continue
            if e["rt"] is False:
                rt_ref_fail.append((vid, c, i)); continue
            total += 1
            if x != d:
                fails += 1; print(vid, "roundtrip", "MISMATCH case=%s doc=%d got %d bytes want %d bytes" % (c, i, len(x), len(d)))
        # large files (hash of ids)
        for name, want in g["large"].items():
            data = open(os.path.join(LARGE, name), "rb").read()
            ds = chunk_docs(data) if name.startswith("wikitext") else [data]
            got = [i for r in batch_encode(vp, ds, "allow", True, threads=4) for i in r]
            if "reference_error" in want:
                skipped += 1
                back = b"".join(batch_decode(vp, [got]))
                print(vid, name, "REFERENCE ERROR (%s): not compared; Plasma ids decode back to input: %s" % (want["reference_error"][:60], back == data))
                continue
            total += 1
            if len(got) != want["n"] or ids_sha(got) != want["sha256"]:
                fails += 1; print(vid, name, "LARGE MISMATCH n got=%d want=%d" % (len(got), want["n"]))
        print("%-10s done" % vid, flush=True)
    print("reference does not round-trip (not asserted): %d docs %s" % (len(rt_ref_fail), sorted({c for _, c, _ in rt_ref_fail})))
    print("golden: %d checks, %d mismatches, %d large cases skipped (reference error)" % (total, fails, skipped))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

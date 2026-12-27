#!/usr/bin/env python3
"""Writes tests/locked/golden/<vocab>.json.gz (small cases: full id lists; large cases: count + sha256 of u32-LE ids).
Per document: a = ids (allow special tokens; HF add_special_tokens=True), t = ids with special tokens as text (null if same),
n = ids with add_special_tokens=False (HF only, null if same), e = true if the tiktoken default encode() raises on it,
rt = reference decode(encode(x)) == x (null when input is invalid UTF-8).
Usage: gen_golden.py [vocab ...] [--no-large]"""
import gzip, hashlib, json, os, struct, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import Ref, VOCABS, versions, ROOT
from cases import iter_cases, large_files, LARGE, chunk_docs

OUT = os.path.join(ROOT, "tests", "locked", "golden")

def valid(b):
    try: b.decode("utf-8"); return True
    except UnicodeDecodeError: return False

def doc_entry(ref, b):
    a = ref.encode_bytes(b, "allow", True)
    t = ref.encode_bytes(b, "text", True)
    if ref.kind == "hf":
        n = ref.encode_bytes(b, "allow", False)
    else:
        n = a
    e = False
    if ref.kind == "tt":
        e = valid(b) and ref.has_special(b.decode("utf-8"))
    rt = None
    if valid(b):
        rt = ref.decode(ref.encode_bytes(b, "text", False)) == b if ref.kind == "hf" else ref.decode(ref.encode_bytes(b, "text", False)) == b
    d = {"a": a}
    if t != a: d["t"] = t
    if ref.kind == "hf" and n != a: d["n"] = n
    if e: d["e"] = True
    d["rt"] = rt
    return d

def ids_hash(ids):
    return {"n": len(ids), "sha256": hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()}

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_large = "--no-large" not in sys.argv
    os.makedirs(OUT, exist_ok=True)
    for vid in (args or VOCABS):
        t0 = time.time()
        ref = Ref(vid)
        small = {cid: [doc_entry(ref, b) for b in docs] for cid, docs in iter_cases()}
        large = {}
        if do_large:
            for name in large_files():
                data = open(os.path.join(LARGE, name), "rb").read()
                docs = chunk_docs(data) if name.startswith("wikitext") else [data]
                try:
                    if ref.kind == "hf":
                        ids = [i for e in ref.tok.encode_batch([d.decode("utf-8") for d in docs], add_special_tokens=True, encode_special_tokens=False) for i in e.ids]
                    else:
                        ids = [i for r in ref.enc.encode_batch([d.decode("utf-8") for d in docs], allowed_special="all") for i in r]
                except Exception as ex:  # the reference itself fails (e.g. tiktoken regex backtracking limit)
                    large[name] = {"reference_error": str(ex)[:200]}
                    print(vid, name, "REFERENCE ERROR", str(ex)[:80], flush=True)
                    continue
                large[name] = ids_hash(ids)
                print(vid, name, large[name]["n"], f"{time.time()-t0:.0f}s", flush=True)
        meta = {"vocab": vid, "file": VOCABS[vid][1], "versions": versions(), "chunk_bytes": 65536}
        with gzip.open(os.path.join(OUT, vid + ".json.gz"), "wt", compresslevel=9) as f:
            json.dump({"meta": meta, "cases": small, "large": large}, f, separators=(",", ":"))
        print(vid, "done", len(small), "cases", f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

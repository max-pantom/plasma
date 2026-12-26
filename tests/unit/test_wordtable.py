#!/usr/bin/env python3
"""Whole-word table tests (not part of the locked suite; run: data/venv/bin/python tests/unit/test_wordtable.py).
Needs build/plasma-tok, data/vocab/*, data/tables/*.wwt (scripts/wordtable/build_tables.sh).  Checks, for every vocabulary:
  1. `plasma-tok verify-table`: every table entry equals the merge path's ids, round-trips to its key bytes, and is found by its own lookup.
  2. Encoding the same text WITH the table and WITHOUT it (PLASMA_TABLES=<empty dir>) gives identical ids, on: (a) text built from the table's own keys
     and from near-miss keys (one byte changed, one byte appended, truncated, key + space, upper-cased, key glued to a digit) - near misses can land on any slot of
     the perfect hash, so this is what proves the full-key compare; (b) 3 MB slices of the benchmark corpus and of the held-out corpus when present."""
import os, struct, subprocess, sys, hashlib, random, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
VOCABS = ["gpt2.tokenizer.json", "gpt2.tiktoken", "cl100k_base.tiktoken", "o200k_base.tiktoken", "llama3.tokenizer.json", "qwen2.5.tokenizer.json"]
EMPTY = tempfile.mkdtemp(prefix="plasma-no-tables-")
fails = total = 0

def check(label, ok, detail=""):
    global fails, total
    total += 1; fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + label + ("" if ok else "   -> " + detail), flush=True)

def run(args, data=None, env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run([PLASMA] + args, input=data, capture_output=True, env=e, cwd=ROOT, timeout=600)

def table_keys(path):
    d = open(path, "rb").read()
    n, m, nb = struct.unpack_from("<QQQ", d, 40)
    base = 64 + 4 * nb
    keys = []
    for s in range(m):
        w0, w1 = struct.unpack_from("<QQ", d, base + 32 * s)
        if w1 == 0: continue
        ln = (w1 >> 56) & 15
        raw = (w0.to_bytes(8, "little") + (w1 & ((1 << 56) - 1)).to_bytes(7, "little"))[:ln]
        keys.append(raw)
    return keys

def encode(v, data, tables):
    r = run(["encode", "--vocab", os.path.join("data/vocab", v), "--special", "text", "--json", "-"], data, {"PLASMA_TABLES": tables} if tables else None)
    return r.returncode, r.stdout

import shutil
RTDIR = tempfile.mkdtemp(prefix="plasma-runtime-tables-")      # only the .wwt files: the runtime-loaded path (vocabulary parsed, table attached)
for v in VOCABS:
    p0 = os.path.join(ROOT, "data/vocab", v)
    if os.path.exists(p0):
        h0 = hashlib.sha256(open(p0, "rb").read()).hexdigest()
        if os.path.exists(os.path.join(ROOT, "data/tables", h0 + ".wwt")): shutil.copy(os.path.join(ROOT, "data/tables", h0 + ".wwt"), RTDIR)
for v in VOCABS:
    vp = os.path.join(ROOT, "data/vocab", v)
    if not os.path.exists(vp): print("SKIP", v); continue
    sha = hashlib.sha256(open(vp, "rb").read()).hexdigest()
    tp = os.path.join(ROOT, "data/tables", sha + ".wwt")
    if not os.path.exists(tp): check(v + ": table present", False, tp); continue
    if os.path.exists(os.path.join(ROOT, "data/tables", sha + ".pcv")):
        probe = open(os.path.join(ROOT, "data/table-corpus/heldout-en.txt"), "rb").read(1_500_000) if os.path.exists(os.path.join(ROOT, "data/table-corpus/heldout-en.txt")) else b"Hello, world! 12345"
        probe = probe[:probe.rfind(b"\n") + 1] or probe
        c = encode(v, probe, os.path.join(ROOT, "data/tables")); r2 = encode(v, probe, RTDIR); n = encode(v, probe, EMPTY)
        check(v + ": compiled image == runtime-loaded path == no table (%d bytes)" % len(probe), c[0] == 0 and c == r2 == n)
        bad = tempfile.mkdtemp(prefix="plasma-bad-image-")
        other = [x for x in VOCABS if x != v][0]; po = os.path.join(ROOT, "data/vocab", other)
        if os.path.exists(po):
            shutil.copy(os.path.join(ROOT, "data/tables", sha + ".pcv"), os.path.join(bad, hashlib.sha256(open(po, "rb").read()).hexdigest() + ".pcv"))
            rr = run(["count", "--vocab", po, "-"], b"hello", {"PLASMA_TABLES": bad})
            check(v + ": image built for another vocabulary file is refused", rr.returncode != 0 and b"different vocabulary" in rr.stderr, rr.stderr.decode()[:200])
    r = run(["verify-table", "--vocab", os.path.join("data/vocab", v)])
    check(v + ": every entry equals the merge path (" + r.stdout.decode().strip() + ")", r.returncode == 0)
    keys = table_keys(tp)
    rnd = random.Random(1234)
    sample = rnd.sample(keys, min(len(keys), 20000))
    pieces = []
    for k in sample:
        pieces.append(k)
        if len(k) > 1: pieces.append(k[:-1])                              # truncated
        pieces.append(k + bytes([rnd.choice(b"abcxyz019 .")]))             # one byte appended
        b = bytearray(k); i = rnd.randrange(len(b)); b[i] = rnd.choice(b"abcdefghij0123456789 ,."); pieces.append(bytes(b))   # one byte changed
        pieces.append(k.upper()); pieces.append(k + b"7")
    txt = b"\n".join(p for p in pieces if p)
    try: txt.decode("utf-8")
    except UnicodeDecodeError: txt = txt.decode("utf-8", errors="ignore").encode()
    a = encode(v, txt, None); b = encode(v, txt, EMPTY)
    a2 = encode(v, txt, RTDIR)
    check(v + ": runtime-loaded table path encodes near-miss text identically", a2 == b)
    check(v + ": table keys and near-miss keys encode identically with and without the table (%d bytes)" % len(txt), a[0] == 0 and a == b)
    for name, path in (("wikitext", "data/corpus/wikitext103-train-120MB.txt"), ("heldout-multilingual", "data/table-corpus/heldout-multilingual.txt"),
                       ("heldout-code", "data/table-corpus/heldout-code.txt"), ("heldout-en", "data/table-corpus/heldout-en.txt")):
        p = os.path.join(ROOT, path)
        if not os.path.exists(p): continue
        with open(p, "rb") as f: f.seek(40_000_000 if name == "wikitext" else 5_000_000); chunk = f.read(3_000_000)
        chunk = chunk[chunk.find(b"\n") + 1: chunk.rfind(b"\n") + 1]
        a = encode(v, chunk, None); b = encode(v, chunk, EMPTY)
        check(v + ": %s slice encodes identically with and without the table" % name, a[0] == 0 and a == b)
print("%d checks, %d failures" % (total, fails))
sys.exit(1 if fails else 0)

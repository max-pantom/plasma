#!/usr/bin/env python3
"""NFC differential test for Qwen 2.5 (the NFC-normalizing vocabulary), aimed at the places where normalization could cross a cut: strings dense in
combining marks (all ccc classes), precomposed and decomposed Latin/Greek/Cyrillic, Hangul syllables and jamo, Indic two-part vowel signs, singletons
(angstrom, ohm), compatibility look-alikes, each mixed with ASCII at different densities and glued to ASCII letters/digits/punctuation/whitespace on both
sides of a non-ASCII run. Compared with the live Hugging Face reference (data/venv/bin/python tests/unit/test_nfc_spans.py [N])."""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "locked"))
from lib import *
from refs import vocab_path, Ref
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
MARKS = [chr(c) for c in list(range(0x300, 0x370)) + [0x483, 0x591, 0x5b0, 0x64b, 0x654, 0x93c, 0xe48, 0x1ab0, 0x1dc0, 0x20d0, 0x3099, 0x309a, 0xfe20]]
BASES = [chr(c) for c in list(range(0x41, 0x5b)) + list(range(0x61, 0x7b))] + ["ä", "é", "ñ", "ø", "ß", "Å", "Å", "Ω", "Ω", "а", "и", "ι", "α", "ǆ", "ﬁ", "Ⅳ", "①", "ｱ", "㎏", "ḍ", "ạ"]
PRECOMP = ["é", "e\u0301", "ǭ", "o\u0328\u0304", "ế", "e\u0302\u0301", "ệ", "e\u0323\u0302", "ᾳ", "α\u0345", "ὒ", "\u1f50\u0300", "가", "\u1100\u1161", "각", "\u1100\u1161\u11a8", "한", "\u1112\u1161\u11ab",
           "ො", "\u0dd9\u0dcf\u0dca", "ୋ", "\u0b47\u0b3e", "ൊ", "\u0d46\u0d3e", "ऩ", "\u0928\u093c", "ﬃ", "ｶﾞ", "ガ", "\u30ab\u3099", "Å", "\u212b", "Ω", "\u2126", "K", "\u212a"]
ASCII = list("abcdefghijklmnopqrstuvwxyzABCXYZ0123456789 \t\n.,;:!?'\"()-_/") + ["  ", "\r\n", "'s", "it's", "123", "hello world"]
def gen(r):
    n = r.randint(1, r.choice([3, 6, 12, 30, 80]))
    ascii_p = r.choice([0.0, 0.1, 0.3, 0.6, 0.9])
    out = []
    for _ in range(n):
        k = r.random()
        if k < ascii_p: out.append(r.choice(ASCII))
        elif k < ascii_p + (1 - ascii_p) * 0.35: out.append(r.choice(BASES) + "".join(r.choice(MARKS) for _ in range(r.randint(0, 4))))
        elif k < ascii_p + (1 - ascii_p) * 0.65: out.append(r.choice(PRECOMP))
        elif k < ascii_p + (1 - ascii_p) * 0.8: out.append("".join(r.choice(MARKS) for _ in range(r.randint(1, 5))))
        else: out.append(chr(r.choice([r.randint(0x100, 0x24f), r.randint(0x3040, 0x30ff), r.randint(0x4e00, 0x9fff), r.randint(0xac00, 0xd7a3), r.randint(0x1f300, 0x1f6ff)])))
    return "".join(out)
vid = "qwen2.5"
ref = Ref(vid); vp = vocab_path(vid)
r = random.Random(20261227)
strs = [gen(r) for _ in range(N)]
docs = [s.encode("utf-8") for s in strs]
fails = 0
for special in ("allow", "text"):
    want = ref.encode_texts(strs, special, True)
    got = batch_encode(vp, docs, special, True, threads=4)
    bad = [i for i in range(N) if got[i] != want[i]]
    fails += len(bad)
    print("qwen2.5 special=%-5s strings=%d mismatches=%d" % (special, N, len(bad)), flush=True)
    for i in bad[:5]: print("   ", ascii(strs[i])[:200]); print(show_mismatch("nfc#%d" % i, 0, got[i], want[i]))
print("nfc spans: %d checks, %d failures" % (2 * N, fails)); sys.exit(1 if fails else 0)

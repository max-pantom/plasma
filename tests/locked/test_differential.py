#!/usr/bin/env python3
"""Acceptance 3: >= 100,000 random mixed-script/whitespace/special-token strings per vocabulary vs the live reference."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from refs import VOCABS, vocab_path, Ref

N = int(os.environ.get("PLASMA_DIFF_N", "100000"))
SPECIAL_FRAGS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|begin_of_text|>", "<|eot_id|>", "<|reserved_special_token_7|>", "<tool_call>",
                 "<|endofprompt|>", "<|", "|>", "<|endoftext", "<|endoftext|>>", "<tool_call"]
WS = [" ", "  ", "   ", "\t", "\n", "\r\n", "\n\n", " \n", "\u00a0", "\u3000", "\u2003", "\u0085", "\u2028", "\r", "    ", "\x0b", "\x0c"]
PUNCT = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL", "...", "--", "//"]
RANGES = [(0x20, 0x7e), (0xa1, 0x24f), (0x370, 0x3ff), (0x400, 0x4ff), (0x590, 0x5ff), (0x600, 0x6ff), (0x900, 0x97f), (0xe00, 0xe7f), (0x1100, 0x11ff),
          (0x2000, 0x206f), (0x2190, 0x23ff), (0x2460, 0x27bf), (0x3000, 0x30ff), (0x3400, 0x4dbf), (0x4e00, 0x9fff), (0xac00, 0xd7a3), (0xfe00, 0xfe0f),
          (0xff00, 0xffef), (0x1f300, 0x1faff), (0x20000, 0x2a6df), (0xe0000, 0xe007f), (0x300, 0x36f), (0x0, 0x1f), (0x10000, 0x1007f), (0x1d400, 0x1d7ff)]

def rand_char(r):
    k = r.random()
    if k < 0.30: return chr(r.randint(0x61, 0x7a))
    if k < 0.36: return chr(r.randint(0x30, 0x39))
    if k < 0.46: return r.choice(WS)
    if k < 0.56: return r.choice(PUNCT)
    if k < 0.60: return r.choice(SPECIAL_FRAGS)
    lo, hi = r.choice(RANGES)
    c = r.randint(lo, hi)
    return chr(c) if not 0xD800 <= c < 0xE000 else "?"

def gen(r):
    n = r.choice([1, 2, 3, 5, 8, 13, 21, 40, 80, 160, 400])
    n = r.randint(1, n)
    s = "".join(rand_char(r) for _ in range(n))
    if r.random() < 0.05: s = s.upper() if r.random() < 0.5 else s.title()
    return s

def main(only):
    fails = total = 0
    for vid in (only or VOCABS):
        ref = Ref(vid); vp = vocab_path(vid)
        r = random.Random(0x91A53A + hash(vid) % 1000 * 0 + 17)
        strs = [gen(r) for _ in range(N)]
        docs = [s.encode("utf-8") for s in strs]
        for special in ("allow", "text"):
            want = ref.encode_texts(strs, special, True)
            got = batch_encode(vp, docs, special, True, threads=4)
            bad = [i for i in range(N) if got[i] != want[i]]
            total += N
            fails += len(bad)
            print("%-10s special=%-5s strings=%d mismatches=%d" % (vid, special, N, len(bad)), flush=True)
            for i in bad[:5]:
                print("   ", ascii(strs[i])[:200]); print(show_mismatch("random#%d" % i, 0, got[i], want[i]))
    print("differential: %d comparisons, %d mismatches" % (total, fails))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

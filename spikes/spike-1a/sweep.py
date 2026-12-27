#!/usr/bin/env python3
"""Spike 1a, part 2: classify every Unicode scalar through the Blood regex splitter and compare with the
reference libraries. For every scalar value X (surrogates excluded) and 4 contexts, the string is split by
Blood; the check is: concat(reference ids of each Blood piece) == reference ids of the whole string."""
import os, sys, json, tempfile, subprocess
from tokenizers import Tokenizer
import tiktoken
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare
from compare import ROOT, blood_splits

CTX = ["a{}b", " {}", "1{}1", "{}\n"]
def strings():
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000: continue
        for c in CTX:
            yield c.format(chr(cp))

def main(which):
    strs = list(strings())
    fams = {
        "gpt2 (HF)": (compare.GPT2_HF, "hf", "gpt2"),
        "llama3 (HF)": (compare.hf_split_pattern("llama3"), "hf", "llama3"),
        "cl100k_base (tiktoken)": (tiktoken.get_encoding("cl100k_base")._pat_str, "tt", "cl100k_base"),
        "o200k_base (tiktoken)": (tiktoken.get_encoding("o200k_base")._pat_str, "tt", "o200k_base"),
    }
    out = {}
    for label, (pat, kind, name) in fams.items():
        if which and name not in which: continue
        got = []
        B = 400000
        for i in range(0, len(strs), B):
            got += blood_splits(pat, strs[i:i+B])
        if kind == "hf":
            tok = Tokenizer.from_file(f"{ROOT}/data/vocab/{name}.tokenizer.json").compile()
            whole = [e.ids for e in tok.encode_batch(strs, add_special_tokens=False, encode_special_tokens=True)]
            flat = [p for ps in got for p in ps]
            enc_p = [e.ids for e in tok.encode_batch(flat, add_special_tokens=False, encode_special_tokens=True)]
        else:
            te = tiktoken.get_encoding(name)
            whole = te.encode_ordinary_batch(strs)
            flat = [p for ps in got for p in ps]
            enc_p = te.encode_ordinary_batch(flat)
        k = 0; bad = []
        for s, ps, w in zip(strs, got, whole):
            ids = []
            for _ in ps:
                ids += enc_p[k]; k += 1
            if ids != w:
                bad.append((s, ps))
        cps = sorted({ord(s[1] if s[0] != "{" and s[0] != chr(0) else s[0]) for s, _ in bad}) if bad else []
        out[label] = {"strings": len(strs), "mismatches": len(bad), "first": [ascii(s) + " -> " + ascii(ps) for s, ps in bad[:10]]}
        print(f"{label:26s} strings={len(strs)} mismatches={len(bad)}", flush=True)
        for s, ps in bad[:10]: print("   ", ascii(s), [ascii(p) for p in ps])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep-results.json"), "w"), indent=2)

if __name__ == "__main__":
    main(set(sys.argv[1:]))

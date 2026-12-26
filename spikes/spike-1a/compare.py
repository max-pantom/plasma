#!/usr/bin/env python3
"""Spike 1a: compare the Blood `regex` package splitter with the references.

For each pattern family and each tricky string it checks three things:
  1. Blood pieces == pieces from Python's `regex` module with the same pattern (direct split oracle).
  2. For HF vocabularies: concatenating HF ids of each Blood piece == HF ids of the whole string
     (the real tokenizers library says the split gives the same tokens).
  3. For tiktoken vocabularies: the same check with tiktoken.encode_ordinary.
Usage: compare.py  (run from the repo root, after scripts/setup.sh)
"""
import json, os, random, subprocess, sys, tempfile
import regex as pyre
from tokenizers import Tokenizer
import tiktoken

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(ROOT, "data", "tiktoken_cache"))
SPIKE = os.path.join(ROOT, "spikes", "spike-1a")

GPT2_HF = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

def hf_split_pattern(name):
    j = json.load(open(f"{ROOT}/data/vocab/{name}.tokenizer.json"))
    pt = j["pre_tokenizer"]
    if pt["type"] == "ByteLevel":
        return GPT2_HF
    return pt["pretokenizers"][0]["pattern"]["Regex"]

def cases():
    fixed = [
        "", "a", " ", "  ", "\n", "\r\n", "\n\n\n", " \n", "\n ", "a\n", "a \n b", "hello world", "Hello, World!",
        "don't can't I'm you're we've they'll she'd it's IT'S It'S", "it\u2019s", "it'\u017f", "it's\u212a",
        "x = 42 + 1337 * 3.14159", "12345678901234567890", "1,000,000.00", "\u0663\u0664\u0665 \u0966\u0967\u0968",
        "caf\u00e9 na\u00efve r\u00e9sum\u00e9", "cafe\u0301 e\u0301", "\u00dcber Gr\u00f6\u00dfe \u00c4pfel", "\u0130stanbul \u0131\u0131",
        "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!", "\u0393\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5 \u03ba\u03cc\u03c3\u03bc\u03b5",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01",
        "\u4f60\u597d\uff0c\u4e16\u754c\uff01", "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4",
        "\U0001F600", "\U0001F600\U0001F601\U0001F602", "\U0001F468\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466", "\U0001F44D\U0001F3FD", "\U0001F1EF\U0001F1F5 \U0001F1FA\U0001F1F8",
        "e\u0301\u0302\u0303", "\u1e9e", "\ufb01ne", "A\u030a \u00c5",
        "a\u00a0b", "a\u3000b", "a\u2003\u2003b", "a\u0085b", "a\u2028b\u2029c", "\u00a0", "\u3000\u3000", "a\u200bb", "a\ufeffb", "\ufeff",
        "\t\ttab\t", "a\tb", "a\x0bb\x0cc", " \t \n \r ", "trailing   ", "   leading", "  \n  ", "a  b   c    d",
        "line1\r\nline2\r\n\r\nline4", "x\r", "\r", "\r\r\n", "a\n\n b", "a \n\n b",
        "https://example.com/path?x=1&y=2#frag", "user@example.com", "#hashtag @mention", "C:\\Users\\max\\file.txt",
        "def f(x):\n    return x * 2\n", "fn main() {\n    println!(\"hi\");\n}\n", "<div class=\"a\">text</div>", "{\"a\": [1, 2, {\"b\": null}]}",
        "# Title\n\n* item\n* item2\n\n```py\nprint(1)\n```\n", "a/b/c///d", "x--y---z", "!!!???...", "a.b.c", "a_b_c", "snake_case camelCase PascalCase UPPER_CASE",
        "HTTPServer XMLHttpRequest getHTTPResponseCode ABCdef", "ABC DEF", "iPhone eBay McDonald", "\u01c5 \u01c8", "\u02b0 \u02bc",
        "<|endoftext|>", "a<|endoftext|>b", "<|im_start|>user\nhi<|im_end|>", "<|fim_prefix|>", "<s> </s>",
        "\u0300", "a\u0300", "\u0e01\u0e34", "\u093f", "\u2160\u2161", "\u00bd \u00b2 \u2460", "\u0f20\u0f21", "\u1d7d8", "\U0001D7D8\U0001D7D9",
        "\u00ad", "a\u00adb", "\u200d", "\u2060", "\x00", "a\x00b", "\x7f", "\x1b[31mred\x1b[0m",
        "\ud7ff\ue000", "\U0010ffff", "\U0001F000", "\u3400\u4dbf", "\U00020000", "\U0002ebe0",
    ]
    rnd = random.Random(1234)
    pool = list("abcXYZ 0123456789.,;:!?'\"-_/\\()[]{}<>@#$%^&*+=~`|\t\n\r") + [
        "\u00e9", "\u00df", "\u0131", "\u0130", "\u03a3", "\u0434", "\u05d0", "\u0627", "\u0915", "\u0e01", "\u4e2d", "\u3042", "\u30ab", "\uac00",
        "\U0001F600", "\u200d", "\u0301", "\u00a0", "\u3000", "\u2003", "\u0085", "\u2028", "\u0663", "\u00b2", "\u2160", "\u01c5", "\u02b0", "\u2019", "\u017f", "\u212a",
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'LL", "\r\n", "\n\n", "  ", "   ", "<|endoftext|>", "<|im_start|>",
    ]
    out = list(fixed)
    for _ in range(260):
        n = rnd.randint(1, 24)
        out.append("".join(rnd.choice(pool) for _ in range(n)))
    return out

def blood_splits(pattern, strings):
    with tempfile.TemporaryDirectory() as td:
        pf = os.path.join(td, "pattern.txt")
        open(pf, "w", encoding="utf-8").write(pattern)
        inp = "".join(s.encode("utf-8").hex() + "\n" for s in strings)
        exe = os.path.join(ROOT, "data", "spike-1a")
        r = subprocess.run([exe, pf], input=inp.encode(), capture_output=True)
        if r.returncode != 0:
            sys.exit("spike-1a failed: " + r.stderr.decode())
    res = []
    for line in r.stdout.decode().split("\n")[:len(strings)]:
        res.append([bytes.fromhex(x).decode("utf-8") for x in line.split(",")] if line else [])
    return res

def main():
    strings = cases()
    report = {"cases": len(strings), "families": {}}
    fams = [
        ("gpt2 (HF)", GPT2_HF, "hf", "gpt2"),
        ("gpt2 (tiktoken)", tiktoken.get_encoding("gpt2")._pat_str, "tt", "gpt2"),
        ("cl100k_base (tiktoken)", tiktoken.get_encoding("cl100k_base")._pat_str, "tt", "cl100k_base"),
        ("o200k_base (tiktoken)", tiktoken.get_encoding("o200k_base")._pat_str, "tt", "o200k_base"),
        ("llama3 (HF)", hf_split_pattern("llama3"), "hf", "llama3"),
        ("qwen2.5 (HF)", hf_split_pattern("qwen2.5"), "hf", "qwen2.5"),
    ]
    total_bad = 0
    for label, pat, kind, name in fams:
        got = blood_splits(pat, strings)
        cre = pyre.compile(pat)
        if kind == "hf":
            tok = Tokenizer.from_file(f"{ROOT}/data/vocab/{name}.tokenizer.json").compile()
            enc = lambda s: tok.encode(s, add_special_tokens=False, encode_special_tokens=True).ids
        else:
            te = tiktoken.get_encoding(name)
            enc = lambda s: te.encode_ordinary(s)
        split_mismatch, id_mismatch = [], []
        for s, pieces in zip(strings, got):
            want = [m.group(0) for m in cre.finditer(s)]
            if "".join(pieces) != s:
                split_mismatch.append((s, pieces, ["<pieces do not cover input>"]))
            elif pieces != want:
                split_mismatch.append((s, pieces, want))
            ids_whole = enc(s) if s else []
            ids_pieces = [i for p in pieces for i in enc(p)]
            if ids_whole != ids_pieces:
                id_mismatch.append((s, pieces, ids_whole, ids_pieces))
        report["families"][label] = {"split_mismatches_vs_python_regex": len(split_mismatch), "id_mismatches_vs_reference_library": len(id_mismatch)}
        total_bad += len(id_mismatch)
        print(f"{label:28s} cases={len(strings)} split-vs-python-regex mismatches={len(split_mismatch)} id-vs-reference mismatches={len(id_mismatch)}")
        for s, a, b in split_mismatch[:6]:
            print("   SPLIT", ascii(s), "blood=", [ascii(x) for x in a], "pyregex=", [ascii(x) for x in b])
        for s, a, b, c in id_mismatch[:6]:
            print("   IDS  ", ascii(s), "blood pieces=", [ascii(x) for x in a], b[:12], c[:12])
    json.dump(report, open(os.path.join(SPIKE, "results.json"), "w"), indent=2)
    return 1 if total_bad else 0

if __name__ == "__main__":
    sys.exit(main())

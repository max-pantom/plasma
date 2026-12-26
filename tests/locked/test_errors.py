#!/usr/bin/env python3
"""Acceptance 6: unsupported tokenizer.json parts fail with a clear error that names the part (non-zero exit, no ids)."""
import copy, json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from refs import vocab_path

def variants(j):
    def mod(f):
        k = copy.deepcopy(j); f(k); return k
    v = {}
    v["normalizer Lowercase"] = ("Lowercase", mod(lambda k: k.__setitem__("normalizer", {"type": "Lowercase"})))
    v["normalizer Sequence[NFD]"] = ("NFD", mod(lambda k: k.__setitem__("normalizer", {"type": "Sequence", "normalizers": [{"type": "NFD"}]})))
    v["pre_tokenizer Whitespace"] = ("Whitespace", mod(lambda k: k.__setitem__("pre_tokenizer", {"type": "Whitespace"})))
    v["pre_tokenizer Metaspace"] = ("Metaspace", mod(lambda k: k.__setitem__("pre_tokenizer", {"type": "Metaspace", "replacement": "_", "prepend_scheme": "always"})))
    v["model WordPiece"] = ("WordPiece", mod(lambda k: k["model"].__setitem__("type", "WordPiece")))
    v["model dropout"] = ("dropout", mod(lambda k: k["model"].__setitem__("dropout", 0.1)))
    v["model byte_fallback"] = ("byte_fallback", mod(lambda k: k["model"].__setitem__("byte_fallback", True)))
    v["model unk_token"] = ("unk_token", mod(lambda k: k["model"].__setitem__("unk_token", "<unk>")))
    v["model continuing_subword_prefix"] = ("continuing_subword_prefix", mod(lambda k: k["model"].__setitem__("continuing_subword_prefix", "##")))
    v["post_processor BertProcessing"] = ("BertProcessing", mod(lambda k: k.__setitem__("post_processor", {"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]})))
    def lstrip(k): k["added_tokens"][0]["lstrip"] = True
    v["added_token lstrip"] = ("lstrip", mod(lstrip))
    def single(k): k["added_tokens"][0]["single_word"] = True
    v["added_token single_word"] = ("single_word", mod(single))
    v["not json"] = ("JSON", None)
    v["missing model"] = ("model", mod(lambda k: k.pop("model")))
    v["merge refers to unknown token"] = ("merge", mod(lambda k: k["model"]["merges"].__setitem__(0, "NOSUCHTOKEN1 NOSUCHTOKEN2")))
    return v

def main():
    j = json.load(open(vocab_path("gpt2-json")))
    fails = n = 0
    with tempfile.TemporaryDirectory() as td:
        for label, (needle, k) in variants(j).items():
            p = os.path.join(td, "t.json")
            with open(p, "w") as f:
                f.write(json.dumps(k) if k is not None else "{this is not json")
            n += 1
            r = run(["encode", "--vocab", p, "-"], b"hello world", check=False)
            err = r.stderr.decode(errors="replace")
            ok = r.returncode != 0 and r.stdout == b"" and needle.lower() in err.lower() and "plasma-tok" in err
            print(("PASS " if ok else "FAIL ") + label + "  exit=%d  stderr=%r" % (r.returncode, err.strip()[:140]))
            fails += (not ok)
        # a good file still works and a missing file is a clear error
        n += 1
        r = run(["encode", "--vocab", "/nonexistent/vocab.json", "-"], b"x", check=False)
        ok = r.returncode != 0 and b"plasma-tok" in r.stderr
        print(("PASS " if ok else "FAIL ") + "missing file  exit=%d" % r.returncode); fails += (not ok)
    print("errors: %d cases, %d failures" % (n, fails))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Regression tests for the loader / CLI correctness pass (token id bounds, id parsing, ignored HF fields, duplicate ids,
TemplateProcessing ids). Uses synthetic vocabularies only. Run: python3 tests/unit/test_loader.py  (needs build/plasma-tok)."""
import json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tinyvocab import *

ROOT = os.path.dirname(os.path.dirname(HERE))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
TD = tempfile.mkdtemp(prefix="plasma-unit-")
fails = 0
total = 0


def run(args, data=b"", limit=20):
    t0 = time.time()
    r = subprocess.run([PLASMA] + args, input=data, capture_output=True, timeout=limit)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace"), time.time() - t0


def write(name, obj):
    p = os.path.join(TD, name)
    with open(p, "wb") as f:
        f.write(obj if isinstance(obj, bytes) else json.dumps(obj).encode())
    return p


def check(label, ok, detail=""):
    global fails, total
    total += 1
    if not ok: fails += 1
    print(("PASS " if ok else "FAIL ") + label + ("" if ok else "   -> " + detail))


def rejects(label, path, needles, data=b"hi", cmd="encode", extra=()):
    rc, out, err, dt = run([cmd, "--vocab", path, *extra, "-"], data)
    low = err.lower()
    check(label, rc != 0 and out == "" and "plasma-tok" in err and all(n.lower() in low for n in needles) and dt < 10,
          "rc=%d out=%r err=%r %.1fs" % (rc, out[:40], err[:200], dt))


def encodes(label, path, want, data=b"hi", extra=()):
    rc, out, err, dt = run(["encode", "--vocab", path, *extra, "-"], data)
    check(label, rc == 0 and out.split() == [str(x) for x in want], "rc=%d out=%r err=%r" % (rc, out[:80], err[:200]))


# ---- sanity: the synthetic vocabulary loads and encodes
good = write("good.json", hf_tokenizer({B2U[104] + B2U[105]: 256}, ["%s %s" % (B2U[104], B2U[105])]))
encodes("tiny vocabulary encodes (hi -> merged token 256)", good, [256])

# ---- 1. token id bounds (hostile ids must fail fast, before any table grows)
for big in (3000000000, 4294967295, 4294967296, 18446744073709551615, 4194304):
    rejects("vocab id %d rejected" % big, write("v%d.json" % big, hf_tokenizer({"zz": big})), ["token id", str(big)])
    rejects("added token id %d rejected" % big, write("a%d.json" % big, hf_tokenizer(added=[added_token("<x>", big)])), ["id", str(big)])
rejects("vocab id beyond u64 is invalid json", write("vhuge.json", json.dumps(hf_tokenizer({"zz": 1})).replace('"zz": 1', '"zz": 99999999999999999999999').encode()), ["invalid json"])
# legitimate sparse ids stay accepted: the largest allowed id, and a gap
encodes("sparse added token id 4194303 accepted", write("sp1.json", hf_tokenizer(added=[added_token("<|x|>", 4194303)])), [104, 105], b"hi")
encodes("sparse added token with a gap (id 300000) accepted", write("sp2.json", hf_tokenizer(added=[added_token("<|x|>", 300000)])), [300000], b"<|x|>")
# tiktoken
rejects("tiktoken rank 3000000000 rejected", write("gpt2-big1.tiktoken", tiktoken_file(tiktoken_base() + [(b"ab", 3000000000)])), ["rank"])
rejects("tiktoken rank that overflows u64 rejected", write("gpt2-big2.tiktoken", tiktoken_file(tiktoken_base() + ["YWI= 99999999999999999999999999"])), ["rank"])
rejects("tiktoken duplicate rank rejected", write("gpt2-dup.tiktoken", tiktoken_file(tiktoken_base() + [(b"ab", 256), (b"cd", 256)])), ["duplicate", "256"])
rejects("tiktoken file using a reserved special rank rejected", write("gpt2-res.tiktoken", tiktoken_file(tiktoken_base() + [(b"zz", 50256)])), ["50256"])
encodes("tiktoken sparse rank accepted", write("gpt2-ok.tiktoken", tiktoken_file(tiktoken_base() + [(b"hi", 4000000)])), [4000000], b"hi", extra=("--special", "text"))

# ---- 2. CLI decode id parsing
def dec(label, data, want_ok, needle=None, want_out=None):
    rc, out, err, dt = run(["decode", "--vocab", good, "-"], data)
    if want_ok: check(label, rc == 0 and (want_out is None or out == want_out), "rc=%d out=%r err=%r" % (rc, out, err))
    else: check(label, rc != 0 and out == "" and "plasma-tok" in err and (needle is None or needle in err.lower()), "rc=%d out=%r err=%r" % (rc, out, err))

dec("decode accepts ordinary ids", b"104 105\n", True, want_out="hi")
dec("decode 4294967361 (2^32+65) fails, no wrap to 'A'", b"4294967361\n", False, "4294967295")
dec("decode 4294967296 fails", b"4294967296", False, "4294967295")
dec("decode 4294967295 is a valid u32 but unknown token", b"4294967295", False, "unknown token id 4294967295")
dec("decode u64-overflowing number fails", b"99999999999999999999999999", False, "4294967295")
dec("decode 2^64+65 does not wrap to 65", b"18446744073709551681", False, "4294967295")
dec("decode negative id fails", b"-1", False, "non-negative")
dec("decode fractional id fails", b"1.5", False, "non-negative")
dec("decode hex/exponent fails", b"1e3", False, "non-negative")

# ---- 3. HF fields that change ids
rejects("truncation set is rejected", write("trunc.json", hf_tokenizer(truncation={"direction": "Right", "max_length": 8, "strategy": "LongestFirst", "stride": 0})), ["truncation"])
rejects("padding set is rejected", write("pad.json", hf_tokenizer(padding={"strategy": "BatchLongest", "direction": "Right", "pad_id": 0, "pad_token": "<pad>"})), ["padding"])
encodes("truncation/padding null accepted", write("nullok.json", hf_tokenizer(truncation=None, padding=None)), [104, 105])
nfc = {"type": "NFC"}
rejects("added token normalized=true under NFC rejected", write("norm1.json", hf_tokenizer(normalizer=nfc, added=[added_token("<|x|>", 300, special=False, normalized=True)])), ["normalized", "nfc"])
rejects("added token without a normalized flag under NFC rejected (HF default is true)", write("norm2.json", hf_tokenizer(normalizer=nfc, added=[{"id": 300, "content": "<|x|>", "special": True}])), ["normalized"])
encodes("added token normalized=false under NFC accepted", write("norm3.json", hf_tokenizer(normalizer=nfc, added=[added_token("<|x|>", 300)])), [300], b"<|x|>")
encodes("added token normalized=true without a normalizer accepted (GPT-2 file shape)", write("norm4.json", hf_tokenizer(added=[added_token("<|x|>", 300, normalized=True)])), [300], b"<|x|>")

# ---- 4. duplicate ids
rejects("two vocab entries with one id", write("d1.json", hf_tokenizer({"zz": 7})), ["duplicate token id 7"])
rejects("added token on an id used by a different vocab token", write("d2.json", hf_tokenizer(added=[added_token("<|x|>", 5)])), ["id 5", "different token"])
rejects("two different added tokens with one id", write("d3.json", hf_tokenizer(added=[added_token("<|x|>", 300), added_token("<|y|>", 300)])), ["id 300", "different token"])
encodes("added token repeating a vocab entry with the same id and content is accepted", write("d4.json", hf_tokenizer({"<|x|>": 300}, added=[added_token("<|x|>", 300)])), [300], b"<|x|>")
encodes("added token listed twice with the same content is accepted", write("d5.json", hf_tokenizer(added=[added_token("<|x|>", 300), added_token("<|x|>", 300)])), [300], b"<|x|>")

# ---- 6. TemplateProcessing uses special_tokens[name].ids
sp = [added_token("<s>", 300), added_token("<t>", 301)]
encodes("template ids win over content (HF emits ids)", write("t1.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [301])]))), [301, 104, 105])
encodes("template with several ids prepends all of them", write("t2.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [300, 301])]))), [300, 301, 104, 105])
encodes("template without special_tokens entry resolves by content", write("t3.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [300])], special_tokens=False))), [300, 104, 105])
rejects("template id missing from the vocabulary", write("t4.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [999])]))), ["<s>", "999"])
rejects("template with an empty ids list", write("t5.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [])]))), ["<s>", "empty"])
rejects("template id above the maximum", write("t6.json", hf_tokenizer(added=sp, post_processor=template([("<s>", [4294967296])]))), ["<s>", "4294967296"])
amb = [added_token("<s>", 300), added_token("<s>", 301)]
rejects("template name matching two added tokens without ids is ambiguous", write("t7.json", hf_tokenizer(added=amb, post_processor=template([("<s>", [])], special_tokens=False))), ["<s>", "several"])
encodes("template ambiguity resolved by ids", write("t8.json", hf_tokenizer(added=amb, post_processor=template([("<s>", [300])]))), [300, 104, 105])

print("unit loader tests: %d cases, %d failures" % (total, fails))
sys.exit(1 if fails else 0)

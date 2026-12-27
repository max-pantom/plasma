#!/usr/bin/env python3
"""Proves (or disproves) that a Hugging Face tokenizer.json rival produces the same ids as tiktoken for the same vocabulary, BEFORE it is timed as a rival.
Usage: rival_parity.py [--vocab cl100k-hf,o200k-hf] [--json OUT] [--skip-large] [--show N]
For each rival in rivals.NEEDS_PARITY (HF file) against its tiktoken counterpart it compares ids on
  1. every valid-UTF-8 document of the test corpus (bench/corpus/cases, incl. each line of the *.jsonl files); invalid-UTF-8 cases are counted and skipped
     (neither library accepts invalid UTF-8; Plasma's byte rule is a separate matter),
  2. every 64 KiB chunk of the 120 MB throughput file, using the exact calls that are timed (tiktoken encode_ordinary_batch vs HF encode_batch defaults).
Three comparisons on the corpus, so special-token text is treated equivalently:
  ordinary : special-token text is plain text on both sides (tiktoken encode_ordinary vs HF encode(add_special_tokens=False, encode_special_tokens=True))
  default  : the HF call as timed (encode(s), defaults) vs tiktoken encode_ordinary  -> differs only on documents that contain HF special-token text
  allow    : special-token text becomes the special id on both sides (tiktoken encode(allowed_special="all") vs HF encode(add_special_tokens=False))
Every mismatch is listed in the JSON; the first --show are printed. Exit code 1 if any 'ordinary' or large-file mismatch exists."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rivals import RIVAL_VOCABS, NEEDS_PARITY, rival_path
from refs import vocab_path, ROOT
from cases import iter_cases, chunk_docs

def first_diff(a, b):
    n = min(len(a), len(b)); return next((i for i in range(n) if a[i] != b[i]), n)

def load(rid):
    import tiktoken
    from tokenizers import Tokenizer
    tt_id = NEEDS_PARITY[rid]
    return tiktoken.get_encoding(RIVAL_VOCABS[tt_id][2]), Tokenizer.from_file(rival_path(rid)).compile()

def specials(tt, hf):
    t = set(tt.special_tokens_set)
    h = {a.content for a in hf.added_tokens.values()}
    return {"tiktoken": sorted(t), "hf": sorted(h), "only_tiktoken": sorted(t - h), "only_hf": sorted(h - t)}

def corpus(rid, show):
    tt, hf = load(rid)
    res = {"valid_docs": 0, "invalid_utf8_docs_skipped": 0, "cases": 0, "modes": {}}
    modes = {
        "ordinary": (lambda s: tt.encode_ordinary(s), lambda s: hf.encode(s, add_special_tokens=False, encode_special_tokens=True).ids),
        "default": (lambda s: tt.encode_ordinary(s), lambda s: hf.encode(s).ids),
        "allow": (lambda s: tt.encode(s, allowed_special="all"), lambda s: hf.encode(s, add_special_tokens=False).ids),
    }
    for m in modes: res["modes"][m] = {"compared": 0, "mismatches": []}
    for cid, docs in iter_cases():
        res["cases"] += 1
        for di, d in enumerate(docs):
            try: s = d.decode("utf-8")
            except UnicodeDecodeError: res["invalid_utf8_docs_skipped"] += 1; continue
            res["valid_docs"] += 1
            for m, (f_tt, f_hf) in modes.items():
                a, b = f_tt(s), f_hf(s); R = res["modes"][m]; R["compared"] += 1
                if a != b:
                    p = first_diff(a, b)
                    R["mismatches"].append({"case": cid, "doc": di, "bytes": len(d), "tiktoken_tokens": len(a), "hf_tokens": len(b), "first_diff_at": p,
                                            "tiktoken_ids": a[max(0, p - 3):p + 6], "hf_ids": b[max(0, p - 3):p + 6], "has_special_text": any(x in s for x in specials(tt, hf)["hf"] + specials(tt, hf)["tiktoken"]),
                                            "tiktoken_piece": tt.decode(a[max(0, p - 1):p + 2]) if p < len(a) else None, "hf_piece": hf.decode(b[max(0, p - 1):p + 2]) if p < len(b) else None})
    for m, R in res["modes"].items():
        R["mismatch_count"] = len(R["mismatches"])
        print("  corpus %-8s compared=%d mismatches=%d" % (m, R["compared"], R["mismatch_count"]), flush=True)
        for x in R["mismatches"][:show]: print("     ", json.dumps(x, ensure_ascii=True))
    return res

def large(rid, path, show):
    import itertools
    tt, hf = load(rid)
    data = open(path, "rb").read(); docs = [d.decode("utf-8") for d in chunk_docs(data)]
    sp = specials(tt, hf); spall = sp["hf"] + sp["tiktoken"]
    res = {"bytes": len(data), "chunks": len(docs), "chunks_with_special_text": sum(any(x in d for x in spall) for d in docs), "tokens_tiktoken": 0, "tokens_hf": 0, "mismatching_chunks": []}
    t0 = time.time()
    for i in range(0, len(docs), 1024):
        b = docs[i:i + 1024]
        A = tt.encode_ordinary_batch(b, num_threads=os.cpu_count() or 8)
        B = [e.ids for e in hf.encode_batch(b)]
        for j, (x, y) in enumerate(zip(A, B)):
            res["tokens_tiktoken"] += len(x); res["tokens_hf"] += len(y)
            if x != y:
                p = first_diff(x, y)
                res["mismatching_chunks"].append({"chunk": i + j, "tiktoken_tokens": len(x), "hf_tokens": len(y), "first_diff_at": p, "tiktoken_ids": x[max(0, p - 3):p + 6], "hf_ids": y[max(0, p - 3):p + 6],
                                                  "tiktoken_piece": tt.decode(x[max(0, p - 1):p + 2]) if p < len(x) else None, "hf_piece": hf.decode(y[max(0, p - 1):p + 2]) if p < len(y) else None})
    res["mismatch_count"] = len(res["mismatching_chunks"]); res["seconds"] = round(time.time() - t0, 1)
    print("  large  %d chunks, %d tokens (tiktoken) / %d (hf), chunks containing special-token text: %d, mismatching chunks: %d" % (res["chunks"], res["tokens_tiktoken"], res["tokens_hf"], res["chunks_with_special_text"], res["mismatch_count"]), flush=True)
    for x in res["mismatching_chunks"][:show]: print("     ", json.dumps(x, ensure_ascii=True))
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--vocab", default=",".join(NEEDS_PARITY)); ap.add_argument("--json"); ap.add_argument("--skip-large", action="store_true"); ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--large-input", default=os.path.join(ROOT, "data", "corpus", "wikitext103-train-120MB.txt"))
    a = ap.parse_args(); out = {}; bad = False
    import tiktoken, tokenizers
    for rid in a.vocab.split(","):
        print(rid, "vs", NEEDS_PARITY[rid], "(tiktoken %s, tokenizers %s)" % (tiktoken.__version__, tokenizers.__version__), flush=True)
        tt, hf = load(rid)
        e = out[rid] = {"vs": NEEDS_PARITY[rid], "special_tokens": specials(tt, hf), "hf_post_processor_adds_ids": hf.encode("", add_special_tokens=True).ids,
                        "vocab_sizes": {"tiktoken_n_vocab": tt.n_vocab, "hf": hf.get_vocab_size()}}
        print("  special tokens only in tiktoken:", e["special_tokens"]["only_tiktoken"], "only in HF:", e["special_tokens"]["only_hf"], "| HF post-processor adds:", e["hf_post_processor_adds_ids"])
        e["corpus"] = corpus(rid, a.show)
        if not a.skip_large: e["large"] = large(rid, a.large_input, a.show)
        mine = e["corpus"]["modes"]["ordinary"]["mismatch_count"] > 0 or (not a.skip_large and e["large"]["mismatch_count"] > 0); bad |= mine
        for m, R in e["corpus"]["modes"].items(): R["all_mismatches_contain_special_token_text"] = all(x["has_special_text"] for x in R["mismatches"])
        e["verdict"] = "ids identical to tiktoken (like-for-like)" if not mine else "NOT identical: do not call a like-for-like rival"
        print("  =>", e["verdict"])
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)

main()

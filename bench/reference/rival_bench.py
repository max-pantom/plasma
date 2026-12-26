#!/usr/bin/env python3
"""Rival measurements (HF tokenizers / tiktoken). Prints one JSON object.
  rival_bench.py --vocab V --mode throughput|latency|load [--threads 1|default] [--repeat N] [--warmup N] [--input F] [--limit-bytes N]
Throughput: the input (truncated to --limit-bytes, cut back to the last newline) is chunked like every tool (cases.chunk_docs) and encoded
in batches of 1024 docs; only the encode calls are timed; token counts are summed, ids are discarded per batch.
HF uses its default special-token handling; tiktoken uses encode_ordinary_batch (its fastest path)."""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import VOCABS, vocab_path, versions, ROOT
from cases import chunk_docs
BATCH = 1024

def prefix(data, limit):
    if limit and len(data) > limit:
        data = data[:limit]; data = data[: data.rindex(b"\n") + 1]
    return data

def read_prompts(p):
    import struct
    b = open(p, "rb").read(); (n,) = struct.unpack_from("<I", b, 0); pos = 4; out = []
    for _ in range(n):
        (k,) = struct.unpack_from("<I", b, pos); pos += 4; out.append(b[pos:pos + k].decode("utf-8")); pos += k
    return out

def make(vid, threads):
    kind = VOCABS[vid][0]
    if kind == "hf":
        import tokenizers
        from tokenizers import Tokenizer
        if threads == "1": tokenizers.set_max_threads(1)
        tok = Tokenizer.from_file(vocab_path(vid)).compile()
        return kind, tok
    import tiktoken
    return kind, tiktoken.get_encoding(VOCABS[vid][2])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True); ap.add_argument("--mode", required=True)
    ap.add_argument("--threads", default="1"); ap.add_argument("--repeat", type=int, default=5); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "corpus", "wikitext103-train-120MB.txt")); ap.add_argument("--limit-bytes", type=int, default=0)
    a = ap.parse_args()
    vid = a.vocab; kind = VOCABS[vid][0]
    out = {"tool": "hf-tokenizers" if kind == "hf" else "tiktoken", "versions": versions(), "vocab": vid, "mode": a.mode, "threads": a.threads}
    if a.mode == "load":
        import time as t
        if kind == "hf":
            from tokenizers import Tokenizer
            f = lambda: Tokenizer.from_file(vocab_path(vid)).compile()
        else:
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
            enc0 = tiktoken.get_encoding(VOCABS[vid][2])
            def f():
                r = load_tiktoken_bpe(vocab_path(vid))
                return tiktoken.Encoding(name="x", pat_str=enc0._pat_str, mergeable_ranks=r, special_tokens=enc0._special_tokens)
        runs = []
        for i in range(a.repeat + a.warmup):
            t0 = t.perf_counter(); f(); dt = t.perf_counter() - t0
            if i >= a.warmup: runs.append(dt)
        out.update(seconds=statistics.median(runs), runs=runs)
    elif a.mode == "latency":
        _, tok = make(vid, "1")
        prompts = read_prompts(os.path.join(ROOT, "data", "corpus", "prompts_1kb.bin"))
        if kind == "hf": call = lambda s: tok.encode(s).ids
        else: call = lambda s: tok.encode_ordinary(s)
        for s in prompts: call(s)
        lat = []
        for _ in range(a.repeat):
            for s in prompts:
                t0 = time.perf_counter_ns(); call(s); lat.append(time.perf_counter_ns() - t0)
        lat.sort(); n = len(lat)
        out.update(calls=n, p50_us=lat[n // 2] / 1000, p99_us=lat[int(n * 0.99)] / 1000, mean_us=sum(lat) / n / 1000, prompt_bytes=sum(len(s.encode()) for s in prompts) / len(prompts))
    else:
        _, tok = make(vid, a.threads)
        data = prefix(open(a.input, "rb").read(), a.limit_bytes)
        docs = [d.decode("utf-8") for d in chunk_docs(data)]
        batches = [docs[i:i + BATCH] for i in range(0, len(docs), BATCH)]
        if kind == "hf": enc = lambda b: sum(len(e.ids) for e in tok.encode_batch(b))
        else:
            nt = 1 if a.threads == "1" else (os.cpu_count() or 8)
            enc = lambda b: sum(len(x) for x in tok.encode_ordinary_batch(b, num_threads=nt))
        runs = []; tokens = 0
        for i in range(a.repeat + a.warmup):
            tokens = 0; t0 = time.perf_counter()
            for b in batches: tokens += enc(b)
            dt = time.perf_counter() - t0
            if i >= a.warmup: runs.append(dt)
        sec = statistics.median(runs)
        out.update(tokens=tokens, bytes=len(data), docs=len(docs), seconds=sec, runs=runs, mb_per_s=len(data) / 1e6 / sec, tokens_per_s=tokens / sec,
                   threads_used=(1 if a.threads == "1" else (os.cpu_count() if kind == "tt" else __import__("tokenizers").get_max_threads())))
    print(json.dumps(out))

main()

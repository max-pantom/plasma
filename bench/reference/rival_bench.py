#!/usr/bin/env python3
"""Rival measurements (HF tokenizers / tiktoken). Prints one JSON object.
  rival_bench.py --vocab RIVAL_ID --mode throughput|latency|load|crosscheck [--threads N] [--repeat N] [--warmup N] [--input F] [--limit-bytes N]
RIVAL_ID is a key of rivals.RIVAL_VOCABS (a rival id, e.g. cl100k = tiktoken, cl100k-hf = Hugging Face tokenizer.json of the same vocabulary).
Throughput: the input (truncated to --limit-bytes, cut back to the last newline) is chunked like every tool (cases.chunk_docs) and encoded
in batches of 1024 docs; only the encode calls are timed; token counts are summed, ids are discarded per batch.
HF uses its default special-token handling (encode_batch); tiktoken uses encode_ordinary_batch (its fastest path).
Threads: --threads is always an explicit count (1 = one-core rows; N = all-core rows, the same N Plasma runs with). It is applied before the library is imported:
  RAYON_NUM_THREADS=N in os.environ (also set by the harness in the child environment), tokenizers.set_max_threads(N), tiktoken num_threads=N.
HF has two variants: "ids" (default; builds the Python list Encoding.ids, what a Python caller gets) and "count_only" (--count-only; reads len(Encoding), no list is built).
Every throughput/crosscheck result records threads_requested, the count each library reports (threads_reported) and the measured process CPU time over wall time around the
encode section (cpu_over_wall; ~1.0 means one core busy, ~N means N cores busy); effective_cores is its rounded median.
crosscheck (single thread, same chunks): independent ways of timing the same encode, to test the batch figure:
  batch (encode_ordinary_batch / encode_batch, 1 thread), loop (encode_ordinary / encode per chunk), numpy (tiktoken encode_to_numpy: no Python list of ints is built),
  loop_nolist (loop that only reads the token count where the API allows)."""
import argparse, json, os, statistics, sys, time
_ap = argparse.ArgumentParser(add_help=False); _ap.add_argument("--threads", default="1"); _known, _ = _ap.parse_known_args()
if _known.threads in ("default", "all"): _known.threads = str(os.cpu_count() or 8)
os.environ["RAYON_NUM_THREADS"] = _known.threads          # must happen before tokenizers is imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rivals import RIVAL_VOCABS, rival_path
from refs import versions, ROOT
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

def make(rid, nthreads):
    kind = RIVAL_VOCABS[rid][0]
    if kind == "hf":
        import tokenizers
        from tokenizers import Tokenizer
        tokenizers.set_max_threads(nthreads)
        return kind, Tokenizer.from_file(rival_path(rid)).compile(), tokenizers.get_max_threads()
    import tiktoken
    return kind, tiktoken.get_encoding(RIVAL_VOCABS[rid][2]), nthreads

def timed(fn, repeat, warmup):
    """Runs fn() repeat+warmup times; returns (median wall s, runs, median cpu/wall, last return value). CPU = process user+sys time of ALL threads."""
    walls, ratios, val = [], [], None
    for i in range(repeat + warmup):
        c0 = time.process_time(); t0 = time.perf_counter(); val = fn(); dt = time.perf_counter() - t0; dc = time.process_time() - c0
        if i >= warmup: walls.append(dt); ratios.append(dc / dt)
    return statistics.median(walls), walls, statistics.median(ratios), val

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True); ap.add_argument("--mode", required=True)
    ap.add_argument("--threads", default="1"); ap.add_argument("--repeat", type=int, default=5); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "corpus", "wikitext103-train-120MB.txt")); ap.add_argument("--limit-bytes", type=int, default=0)
    ap.add_argument("--count-only", action="store_true", help="HF only: read len(Encoding) instead of building the Python list Encoding.ids, i.e. time the Rust engine without the serial list conversion")
    a = ap.parse_args()
    rid = a.vocab; kind = RIVAL_VOCABS[rid][0]; nthreads = int(a.threads)
    out = {"tool": "hf-tokenizers" if kind == "hf" else "tiktoken", "versions": versions(), "vocab": rid, "mode": a.mode, "threads": a.threads, "threads_requested": nthreads, "variant": "count_only" if a.count_only else "ids",
           "env_RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS")}
    if a.mode == "load":
        if kind == "hf":
            from tokenizers import Tokenizer
            f = lambda: Tokenizer.from_file(rival_path(rid)).compile()
        else:
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
            enc0 = tiktoken.get_encoding(RIVAL_VOCABS[rid][2])
            def f():
                r = load_tiktoken_bpe(rival_path(rid))
                return tiktoken.Encoding(name="x", pat_str=enc0._pat_str, mergeable_ranks=r, special_tokens=enc0._special_tokens)
        runs = []; ratios = []
        for i in range(a.repeat + a.warmup):
            c0 = time.process_time(); t0 = time.perf_counter(); f(); dt = time.perf_counter() - t0; dc = time.process_time() - c0
            if i >= a.warmup: runs.append(dt); ratios.append(dc / dt)
        out.update(seconds=statistics.median(runs), runs=runs, cpu_over_wall=statistics.median(ratios))
    elif a.mode == "latency":
        _, tok, _ = make(rid, 1)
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
        _, tok, reported = make(rid, nthreads)
        data = prefix(open(a.input, "rb").read(), a.limit_bytes)
        docs = [d.decode("utf-8") for d in chunk_docs(data)]
        batches = [docs[i:i + BATCH] for i in range(0, len(docs), BATCH)]
        if a.mode == "crosscheck":
            if nthreads != 1: raise SystemExit("crosscheck is single-thread only")
            if kind == "hf":
                variants = {"batch": lambda: sum(len(e.ids) for b in batches for e in tok.encode_batch(b)),
                            "batch_count_only": lambda: sum(len(e) for b in batches for e in tok.encode_batch(b)),
                            "loop": lambda: sum(len(tok.encode(d).ids) for d in docs)}
            else:
                import numpy as np
                variants = {"batch": lambda: sum(len(x) for b in batches for x in tok.encode_ordinary_batch(b, num_threads=1)),
                            "loop": lambda: sum(len(tok.encode_ordinary(d)) for d in docs),
                            "numpy": lambda: sum(int(tok.encode_to_numpy(d, disallowed_special=()).shape[0]) for d in docs)}
            res = {}
            for name, fn in variants.items():
                sec, runs, ratio, tokens = timed(fn, a.repeat, a.warmup)
                res[name] = {"seconds": sec, "runs": runs, "mb_per_s": len(data) / 1e6 / sec, "tokens": tokens, "tokens_per_s": tokens / sec, "cpu_over_wall": ratio}
            out.update(bytes=len(data), docs=len(docs), variants=res)
        else:
            if a.count_only and kind != "hf": raise SystemExit("--count-only is for HF rivals (tiktoken's list share is measured by crosscheck: numpy variant)")
            if kind == "hf": enc = (lambda b: sum(len(e) for e in tok.encode_batch(b))) if a.count_only else (lambda b: sum(len(e.ids) for e in tok.encode_batch(b)))
            else: enc = lambda b: sum(len(x) for x in tok.encode_ordinary_batch(b, num_threads=nthreads))
            def run_all():
                n = 0
                for b in batches: n += enc(b)
                return n
            sec, runs, ratio, tokens = timed(run_all, a.repeat, a.warmup)
            out.update(tokens=tokens, bytes=len(data), docs=len(docs), seconds=sec, runs=runs, mb_per_s=len(data) / 1e6 / sec, tokens_per_s=tokens / sec,
                       threads_used=nthreads, threads_reported=reported, cpu_over_wall=ratio, effective_cores=max(1, round(ratio)), cpu_seconds=ratio * sec)
    print(json.dumps(out))

main()

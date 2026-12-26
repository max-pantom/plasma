#!/usr/bin/env python3
"""Runs every benchmark and writes runs.json into OUT (default data/bench-runs/<timestamp>/). bench/report.py turns it into report.md/json.
Usage: bench/harness.py [--out DIR] [--quick] [--only throughput,latency,load,memory,allocs,wasm]
Fairness rules: same input bytes and chunking for every tool (cases.chunk_docs, 64 KiB chunks cut at a newline), same vocabulary files, only the encode
call timed (process start and file reading excluded), medians of >= 5 runs after warm-up, rivals at their default settings (HF: default special-token
handling; tiktoken: encode_ordinary, its fastest path). End-to-end CLI time (process start + load + encode of the 120 MB file) is reported separately."""
import argparse, datetime, json, os, platform, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "reference"))
from refs import VOCABS, vocab_path, versions
PY = os.environ.get("PY", os.path.join(ROOT, "data", "venv", "bin", "python"))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
WASM = os.environ.get("PLASMA_WASM", os.path.join(ROOT, "demo", "dist", "plasma_tok.wasm"))
LARGE = os.path.join(ROOT, "data", "corpus", "wikitext103-train-120MB.txt")
PROMPTS = os.path.join(ROOT, "data", "corpus", "prompts_1kb.bin")
RIVALS = {"gpt2-json": ["gpt2-json", "gpt2-tt"], "gpt2-tt": ["gpt2-json", "gpt2-tt"], "cl100k": ["cl100k"], "o200k": ["o200k"], "llama3": ["llama3"], "qwen2.5": ["qwen2.5"]}
WASM_VOCABS = {"gpt2-json": ["plasma-wasm", "hf-js", "js-tiktoken", "tiktoken-wasm"], "o200k": ["plasma-wasm", "js-tiktoken", "tiktoken-wasm"], "cl100k": ["plasma-wasm", "js-tiktoken", "tiktoken-wasm"], "qwen2.5": ["plasma-wasm", "hf-js"]}

def load_avg():
    return [float(x) for x in os.getloadavg()]

def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError("%s failed: %s" % (" ".join(cmd), r.stderr[-800:]))
    return r

def jrun(cmd):
    return json.loads(sh(cmd).stdout.strip().splitlines()[-1])

def time_l(cmd):
    """Run under /usr/bin/time -l; returns (peak RSS bytes, wall seconds, stdout json)."""
    t0 = time.perf_counter()
    r = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if r.returncode != 0: raise RuntimeError("%s failed: %s" % (" ".join(cmd), r.stderr[-800:]))
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    return int(m.group(1)), wall, json.loads(r.stdout.strip().splitlines()[-1])

def plasma(vid, mode, extra, rep, warm, inp=LARGE, limit=0):
    c = [PLASMA, "bench", "--vocab", vocab_path(vid), "--input", inp, "--mode", mode, "--repeat", str(rep), "--warmup", str(warm), "--json"] + extra
    if limit: c += ["--limit-bytes", str(limit)]
    return c

def rival(vid, mode, threads, rep, warm, limit=0, inp=None):
    c = [PY, os.path.join(HERE, "reference", "rival_bench.py"), "--vocab", vid, "--mode", mode, "--threads", threads, "--repeat", str(rep), "--warmup", str(warm)]
    if limit: c += ["--limit-bytes", str(limit)]
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--only", default="throughput,latency,load,memory,allocs,wasm")
    ap.add_argument("--vocabs", default=",".join(VOCABS))
    a = ap.parse_args()
    out_dir = a.out or os.path.join(ROOT, "data", "bench-runs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    only = set(a.only.split(",")); vocabs = a.vocabs.split(",")
    rep = 5 if not a.quick else 3
    limit = 0 if not a.quick else 20_000_000
    wasm_limit = 8_000_000
    res = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "timezone": "WAT=UTC+1 (report converts)",
           "machine": {"model": sh(["sysctl", "-n", "hw.model"]).stdout.strip(), "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip(),
                       "ncpu": os.cpu_count(), "mem_bytes": int(sh(["sysctl", "-n", "hw.memsize"]).stdout), "os": platform.platform(), "macos": sh(["sw_vers", "-productVersion"]).stdout.strip()},
           "load_avg_start": load_avg(), "versions": versions(), "plasma_version": sh([PLASMA, "--version"]).stdout.strip(), "blood": sh(["blood", "--version"]).stdout.strip() if os.system("which blood >/dev/null 2>&1") == 0 else None,
           "quick": a.quick, "limit_bytes": limit, "sections": {}}
    S = res["sections"]
    def save():
        json.dump(res, open(os.path.join(out_dir, "runs.json"), "w"), indent=1)
    if "throughput" in only:
        T = S["throughput"] = {}
        for v in vocabs:
            e = T[v] = {"load_avg": load_avg()}
            e["plasma_1t"] = jrun(plasma(v, "throughput", ["--threads", "1"], rep, 1, limit=limit))
            e["plasma_all"] = jrun(plasma(v, "throughput", ["--threads", "0"], rep, 1, limit=limit))
            e["rivals"] = {}
            for rv in RIVALS[v]:
                k = VOCABS[rv][0]
                e["rivals"][rv + ":1t"] = jrun(rival(rv, "throughput", "1", rep, 1, limit))
                e["rivals"][rv + ":default"] = jrun(rival(rv, "throughput", "default", rep, 1, limit))
            # end-to-end CLI: process start + load + encode of the whole file, once
            t0 = time.perf_counter(); sh([PLASMA, "count", "--vocab", vocab_path(v), LARGE]); e["plasma_cli_count_seconds"] = time.perf_counter() - t0
            print("throughput", v, round(e["plasma_1t"]["mb_per_s"], 1), "MB/s 1t", round(e["plasma_all"]["mb_per_s"], 1), "MB/s all", {k: round(x["mb_per_s"], 1) for k, x in e["rivals"].items()}, flush=True)
            save()
    if "latency" in only:
        L = S["latency"] = {}
        for v in vocabs:
            L[v] = {"load_avg": load_avg(), "plasma": jrun(plasma(v, "latency", [], rep, 1, inp=PROMPTS)), "rivals": {rv: jrun(rival(rv, "latency", "1", rep, 1)) for rv in RIVALS[v]}}
            print("latency", v, L[v]["plasma"]["p50_us"], L[v]["plasma"]["p99_us"], {k: (x["p50_us"], x["p99_us"]) for k, x in L[v]["rivals"].items()}, flush=True); save()
    if "load" in only:
        Lo = S["load"] = {}
        for v in vocabs:
            Lo[v] = {"plasma": jrun(plasma(v, "load", [], 7, 1)), "rivals": {rv: jrun(rival(rv, "load", "1", 7, 1)) for rv in RIVALS[v]}}
            print("load", v, round(Lo[v]["plasma"]["seconds"], 4), {k: round(x["seconds"], 4) for k, x in Lo[v]["rivals"].items()}, flush=True); save()
    if "memory" in only:
        M = S["memory"] = {}
        for v in vocabs:
            e = M[v] = {"rivals": {}}
            e["plasma_1t"] = time_l(plasma(v, "throughput", ["--threads", "1"], 1, 0, limit=limit))[:2]
            e["plasma_all"] = time_l(plasma(v, "throughput", ["--threads", "0"], 1, 0, limit=limit))[:2]
            for rv in RIVALS[v]:
                e["rivals"][rv + ":1t"] = time_l(rival(rv, "throughput", "1", 1, 0, limit))[:2]
                e["rivals"][rv + ":default"] = time_l(rival(rv, "throughput", "default", 1, 0, limit))[:2]
            print("memory MB", v, round(e["plasma_1t"][0] / 1e6), {k: round(x[0] / 1e6) for k, x in e["rivals"].items()}, flush=True); save()
    if "allocs" in only:
        Al = S["allocs"] = {}
        for v in vocabs:
            Al[v] = jrun(plasma(v, "allocs", [], 3, 1, inp=PROMPTS)); print("allocs", v, Al[v], flush=True); save()
    if "wasm" in only:
        W = S["wasm"] = {"limit_bytes": wasm_limit}
        raw = os.path.getsize(WASM); gz = len(subprocess.run(["gzip", "-9", "-c", WASM], capture_output=True).stdout)
        W["size"] = {"raw_bytes": raw, "gzip9_bytes": gz, "vocab_bytes": {v: os.path.getsize(vocab_path(v)) for v in vocabs}}
        W["throughput"] = {}
        for v, tools in WASM_VOCABS.items():
            if v not in vocabs: continue
            e = W["throughput"][v] = {"plasma_native_1t_same_input": jrun(plasma(v, "throughput", ["--threads", "1"], rep, 1, limit=wasm_limit))}
            for t in tools:
                e[t] = jrun(["node", os.path.join(HERE, "node", "bench_node.mjs"), "--tool", t, "--vocab", v, "--limit-bytes", str(wasm_limit), "--repeat", str(rep), "--warmup", "1", "--wasm", WASM])
            print("wasm", v, {k: round(x["mb_per_s"], 1) for k, x in e.items()}, flush=True); save()
    res["load_avg_end"] = load_avg(); save()
    print("wrote", os.path.join(out_dir, "runs.json"))

main()

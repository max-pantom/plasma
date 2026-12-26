#!/usr/bin/env python3
"""Runs every benchmark and writes runs.json into OUT (default data/bench-runs/<timestamp>/). bench/report.py turns it into report.md/json.
Usage: bench/harness.py [--out DIR] [--quick] [--only throughput,latency,load,memory,crosscheck,allocs,wasm] [--skip-parity] [--verify-wheels]
Fairness rules: same input bytes and chunking for every tool (cases.chunk_docs, 64 KiB chunks cut at a newline), same vocabulary files, only the encode
call timed (process start and file reading excluded), medians of >= 5 runs after warm-up, rivals at their default settings (HF: default special-token
handling; tiktoken: encode_ordinary, its fastest path). End-to-end CLI time (process start + load + encode of the 120 MB file) is reported separately.
Threads: one-core rows run every rival with ONE thread (tiktoken num_threads=1; HF RAYON_NUM_THREADS=1 in the child environment before import + set_max_threads(1)),
and the measured process CPU time / wall time around the encode section is recorded to prove it. All-core rows give every rival the same explicit thread count Plasma
actually used (plasma_all.threads_used). Rivals whose ids are not proven identical to tiktoken (bench/reference/rival_parity.py, run first) are excluded and the exclusion recorded."""
import argparse, datetime, json, os, platform, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "reference"))
from refs import VOCABS, vocab_path, versions
from rivals import RIVAL_VOCABS, RIVALS as RIVALS_ALL, NEEDS_PARITY, WASM_VOCABS
PY = os.environ.get("PY", os.path.join(ROOT, "data", "venv", "bin", "python"))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
WASM = os.environ.get("PLASMA_WASM", os.path.join(ROOT, "demo", "dist", "plasma_tok.wasm"))
LARGE = os.path.join(ROOT, "data", "corpus", "wikitext103-train-120MB.txt")
PROMPTS = os.path.join(ROOT, "data", "corpus", "prompts_1kb.bin")
RIVALS = {k: list(v) for k, v in RIVALS_ALL.items()}      # pruned in main() if a rival fails the parity gate
WASM_HF_VOCAB = {"gpt2-json": "gpt2-json", "qwen2.5": "qwen2.5", "cl100k": "cl100k-hf", "o200k": "o200k-hf"}   # vocab id hf-js is given for each benchmark vocab
WASM_VOCABS = {k: list(v) for k, v in WASM_VOCABS.items()}
for _v in ("cl100k", "o200k"): WASM_VOCABS[_v] = ["plasma-wasm", "hf-js", "js-tiktoken", "tiktoken-wasm"]
TOOLCHAIN_PATH = os.pathsep.join([os.path.join(os.path.expanduser("~"), ".blood", "bin"), os.environ.get("PATH", "")])   # as scripts/env.sh does

def load_avg():
    return [float(x) for x in os.getloadavg()]

def blood_version():
    """Blood toolchain version, found the way scripts/env.sh does (~/.blood/bin is put on PATH); also asks the Plasma binary, which prints the Blood it was built with."""
    exe = shutil.which("blood", path=TOOLCHAIN_PATH)
    if exe:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip(): return r.stdout.strip()
    m = re.search(r"Blood ([0-9][^)\s]*)", subprocess.run([PLASMA, "--version"], capture_output=True, text=True).stdout)
    return "Blood %s (from the plasma-tok binary; no blood executable found)" % m.group(1) if m else None

def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError("%s failed: %s" % (" ".join(cmd), r.stderr[-800:]))
    return r

def jrun(cmd, env=None):
    return json.loads(sh(cmd, env=env).stdout.strip().splitlines()[-1])

def time_l(cmd, env=None):
    """Run under /usr/bin/time -l; returns (peak RSS bytes, wall seconds, stdout json)."""
    t0 = time.perf_counter()
    r = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0
    if r.returncode != 0: raise RuntimeError("%s failed: %s" % (" ".join(cmd), r.stderr[-800:]))
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    return int(m.group(1)), wall, json.loads(r.stdout.strip().splitlines()[-1])

def plasma(vid, mode, extra, rep, warm, inp=LARGE, limit=0):
    c = [PLASMA, "bench", "--vocab", vocab_path(vid), "--input", inp, "--mode", mode, "--repeat", str(rep), "--warmup", str(warm), "--json"] + extra
    if limit: c += ["--limit-bytes", str(limit)]
    return c

def rival(vid, mode, threads, rep, warm, limit=0, inp=None):
    """Command for one rival measurement; threads is an explicit count. Pair it with rival_env(threads)."""
    c = [PY, os.path.join(HERE, "reference", "rival_bench.py"), "--vocab", vid, "--mode", mode, "--threads", str(threads), "--repeat", str(rep), "--warmup", str(warm)]
    if limit: c += ["--limit-bytes", str(limit)]
    return c

def rival_env(threads):
    """Child environment for a rival: RAYON_NUM_THREADS (HF's thread pool) is set before the library is imported; rival_bench.py also sets it itself."""
    e = dict(os.environ); e["RAYON_NUM_THREADS"] = str(threads); return e

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--only", default="throughput,latency,load,memory,crosscheck,allocs,wasm")
    ap.add_argument("--vocabs", default=",".join(VOCABS))
    ap.add_argument("--skip-parity", action="store_true", help="do not run bench/reference/rival_parity.py first (HF cl100k/o200k rivals are then excluded)")
    ap.add_argument("--verify-wheels", action="store_true", help="also run bench/reference/verify_wheels.py (needs network) and store its result")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(ROOT, "data", "bench-runs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    only = set(a.only.split(",")); vocabs = a.vocabs.split(","); ncpu = os.cpu_count() or 8
    rep = 5 if not a.quick else 3
    limit = 0 if not a.quick else 20_000_000
    wasm_limit = 8_000_000
    res = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "timezone": "WAT=UTC+1 (report converts)",
           "machine": {"model": sh(["sysctl", "-n", "hw.model"]).stdout.strip(), "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip(),
                       "ncpu": os.cpu_count(), "mem_bytes": int(sh(["sysctl", "-n", "hw.memsize"]).stdout), "os": platform.platform(), "macos": sh(["sw_vers", "-productVersion"]).stdout.strip()},
           "load_avg_start": load_avg(), "versions": versions(), "plasma_version": sh([PLASMA, "--version"]).stdout.strip(), "blood": blood_version(),
           "quick": a.quick, "limit_bytes": limit, "sections": {},
           "thread_policy": {"one_core_rows": "every rival 1 thread (tiktoken num_threads=1; HF RAYON_NUM_THREADS=1 + set_max_threads(1)); Plasma --threads 1",
                             "all_core_rows": "every rival gets the thread count Plasma reports using with --threads 0 (explicit: tiktoken num_threads=N, HF RAYON_NUM_THREADS=N + set_max_threads(N))", "ncpu": ncpu},
           "rival_vocab_files": {r: {"kind": v[0], "file": v[1]} for r, v in RIVAL_VOCABS.items()}}
    S = res["sections"]
    def save():
        json.dump(res, open(os.path.join(out_dir, "runs.json"), "w"), indent=1)
    # --- rival gate: Hugging Face cl100k/o200k files are only timed if their ids equal tiktoken's (corpus + the 120 MB file)
    res["rival_parity"] = {}
    if not a.skip_parity:
        pj = os.path.join(out_dir, "rival_parity.json")
        r = subprocess.run([PY, os.path.join(HERE, "reference", "rival_parity.py"), "--json", pj], capture_output=True, text=True)
        print(r.stdout[-1500:], flush=True)
        if os.path.exists(pj): res["rival_parity"] = json.load(open(pj))
    for rid in NEEDS_PARITY:
        ok = rid in res["rival_parity"] and res["rival_parity"][rid].get("verdict", "").startswith("ids identical") and res["rival_parity"][rid]["large"]["mismatch_count"] == 0
        if not ok:
            print("EXCLUDING rival %s: parity with tiktoken not demonstrated" % rid, flush=True)
            res["rival_parity"].setdefault("_excluded", []).append(rid)
            for k in RIVALS: RIVALS[k] = [x for x in RIVALS[k] if x != rid]
            for k in WASM_VOCABS:
                if k in WASM_HF_VOCAB and WASM_HF_VOCAB[k] == rid and "hf-js" in WASM_VOCABS[k]: WASM_VOCABS[k].remove("hf-js")
    if a.verify_wheels:
        r = subprocess.run([PY, os.path.join(HERE, "reference", "verify_wheels.py"), "--json", os.path.join(out_dir, "wheels.json")], capture_output=True, text=True)
        res["wheels"] = json.load(open(os.path.join(out_dir, "wheels.json"))) if os.path.exists(os.path.join(out_dir, "wheels.json")) else {"error": r.stderr[-500:]}
    if "throughput" in only:
        T = S["throughput"] = {}
        for v in vocabs:
            e = T[v] = {"load_avg": load_avg()}
            e["plasma_1t"] = jrun(plasma(v, "throughput", ["--threads", "1"], rep, 1, limit=limit))
            e["plasma_all"] = jrun(plasma(v, "throughput", ["--threads", "0"], rep, 1, limit=limit))
            nt = e["plasma_all"].get("threads_used") or ncpu     # every rival gets the thread count Plasma really used
            e["all_core_threads"] = nt
            e["rivals"] = {}
            for rv in RIVALS[v]:
                e["rivals"][rv + ":1t"] = jrun(rival(rv, "throughput", 1, rep, 1, limit), rival_env(1))
                e["rivals"][rv + ":all"] = jrun(rival(rv, "throughput", nt, rep, 1, limit), rival_env(nt))
                if RIVAL_VOCABS[rv][0] == "hf":    # same engine, no serial Python list conversion: the rival at its engine speed (report.py compares Plasma with the faster of the two)
                    e["rivals"][rv + ":1t:count"] = jrun(rival(rv, "throughput", 1, rep, 1, limit) + ["--count-only"], rival_env(1))
                    e["rivals"][rv + ":all:count"] = jrun(rival(rv, "throughput", nt, rep, 1, limit) + ["--count-only"], rival_env(nt))
            # end-to-end CLI: process start + load + encode of the whole file, once
            t0 = time.perf_counter(); sh([PLASMA, "count", "--vocab", vocab_path(v), LARGE]); e["plasma_cli_count_seconds"] = time.perf_counter() - t0
            print("throughput", v, round(e["plasma_1t"]["mb_per_s"], 1), "MB/s 1t", round(e["plasma_all"]["mb_per_s"], 1), "MB/s all", {k: round(x["mb_per_s"], 1) for k, x in e["rivals"].items()}, flush=True)
            save()
    if "latency" in only:
        L = S["latency"] = {}
        for v in vocabs:
            L[v] = {"load_avg": load_avg(), "plasma": jrun(plasma(v, "latency", [], rep, 1, inp=PROMPTS)), "rivals": {rv: jrun(rival(rv, "latency", 1, rep, 1), rival_env(1)) for rv in RIVALS[v]}}
            print("latency", v, L[v]["plasma"]["p50_us"], L[v]["plasma"]["p99_us"], {k: (x["p50_us"], x["p99_us"]) for k, x in L[v]["rivals"].items()}, flush=True); save()
    if "load" in only:
        Lo = S["load"] = {}
        for v in vocabs:
            Lo[v] = {"plasma": jrun(plasma(v, "load", [], 7, 1)), "rivals": {rv: jrun(rival(rv, "load", 1, 7, 1), rival_env(1)) for rv in RIVALS[v]}}
            print("load", v, round(Lo[v]["plasma"]["seconds"], 4), {k: round(x["seconds"], 4) for k, x in Lo[v]["rivals"].items()}, flush=True); save()
    if "memory" in only:
        M = S["memory"] = {}
        for v in vocabs:
            e = M[v] = {"rivals": {}}
            e["plasma_1t"] = time_l(plasma(v, "throughput", ["--threads", "1"], 1, 0, limit=limit))[:2]
            e["plasma_all"] = time_l(plasma(v, "throughput", ["--threads", "0"], 1, 0, limit=limit))[:2]
            nt = S.get("throughput", {}).get(v, {}).get("all_core_threads", ncpu)
            for rv in RIVALS[v]:
                e["rivals"][rv + ":1t"] = time_l(rival(rv, "throughput", 1, 1, 0, limit), rival_env(1))[:2]
                e["rivals"][rv + ":all"] = time_l(rival(rv, "throughput", nt, 1, 0, limit), rival_env(nt))[:2]
            print("memory MB", v, round(e["plasma_1t"][0] / 1e6), {k: round(x[0] / 1e6) for k, x in e["rivals"].items()}, flush=True); save()
    if "crosscheck" in only:
        # tiktoken timed a second and third way (and HF as a loop), single thread, same chunks: is the batch figure the tool's real speed, or is it harness overhead?
        X = S["crosscheck"] = {}
        for rv in sorted({r for v in vocabs for r in RIVALS[v]}):
            X[rv] = jrun(rival(rv, "crosscheck", 1, rep, 1, limit), rival_env(1))
            print("crosscheck", rv, {k: round(x["mb_per_s"], 1) for k, x in X[rv]["variants"].items()}, flush=True); save()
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
                nv = WASM_HF_VOCAB[v] if t == "hf-js" else v
                e[t] = jrun(["node", os.path.join(HERE, "node", "bench_node.mjs"), "--tool", t, "--vocab", nv, "--limit-bytes", str(wasm_limit), "--repeat", str(rep), "--warmup", "1", "--wasm", WASM])
            if "hf-js" in e and "js-tiktoken" in e: e["hf-js"]["tokens_match_js_tiktoken"] = e["hf-js"]["tokens"] == e["js-tiktoken"]["tokens"]
            print("wasm", v, {k: round(x["mb_per_s"], 1) for k, x in e.items()}, flush=True); save()
    res["load_avg_end"] = load_avg(); save()
    print("wrote", os.path.join(out_dir, "runs.json"))

main()

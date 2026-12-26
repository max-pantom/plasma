#!/usr/bin/env python3
"""Renders runs.json (from harness.py) into report.md and report.json with a verdict for every SPEC.md section 6 target.
Usage: report.py RUNS_JSON [--out DIR]"""
import datetime, json, os, sys

def fmt(x, d=1):
    return ("%." + str(d) + "f") % x

def main():
    runs = json.load(open(sys.argv[1]))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.dirname(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    S = runs["sections"]
    dt = datetime.datetime.fromisoformat(runs["date"]).astimezone(datetime.timezone(datetime.timedelta(hours=1)))
    verdicts = []
    def verdict(name, vocab, value, op, target, unit, note=""):
        ok = (value >= target) if op == ">=" else (value <= target)
        verdicts.append({"target": name, "vocab": vocab, "measured": value, "op": op, "threshold": target, "unit": unit, "met": bool(ok), "note": note})
        return ok
    md = []
    md.append("# Plasma step 1 - benchmark report\n")
    m = runs["machine"]
    md.append("| | |\n|---|---|")
    md.append("| Date/time (WAT, UTC+1) | %s |" % dt.strftime("%Y-%m-%d %H:%M:%S"))
    md.append("| Machine | %s, %s, %d cores, %.0f GB, macOS %s |" % (m["model"], m["cpu"], m["ncpu"], m["mem_bytes"] / 2**30, m["macos"]))
    md.append("| Blood | %s |" % runs.get("blood")); md.append("| Plasma | %s |" % runs.get("plasma_version"))
    md.append("| Rivals | Hugging Face tokenizers %s, tiktoken %s |" % (runs["versions"]["tokenizers"], runs["versions"]["tiktoken"]))
    md.append("| Load average at start / end | %s / %s (1, 5, 15 min) |" % (runs["load_avg_start"], runs.get("load_avg_end")))
    md.append("| Input | wikitext-103 train, first ~120 MB cut at a newline%s, 64 KiB chunks cut at a newline, batches of 1024 chunks |" % (" (QUICK RUN: %d bytes)" % runs["limit_bytes"] if runs.get("quick") else ""))
    md.append("")
    T = S.get("throughput")
    if T:
        md.append("## Encode throughput (median of runs after 1 warm-up; spread = min..max)\n")
        md.append("| vocab | tool | threads | MB/s | Mtokens/s | spread (s) |\n|---|---|---|---|---|---|")
        for v, e in T.items():
            def row(name, r, th):
                runs_ = r["runs"]; md.append("| %s | %s | %s | %s | %s | %s..%s |" % (v, name, th, fmt(r["mb_per_s"]), fmt(r["tokens_per_s"] / 1e6, 2), fmt(min(runs_), 3), fmt(max(runs_), 3)))
            row("Plasma", e["plasma_1t"], 1); row("Plasma", e["plasma_all"], e["plasma_all"].get("threads_used", "all"))
            for k, r in e["rivals"].items():
                rv, mode = k.split(":"); row(("HF tokenizers" if r["tool"].startswith("hf") else "tiktoken") + " (" + rv + ")", r, 1 if mode == "1t" else r.get("threads_used"))
        md.append("")
        md.append("## Throughput ratios vs the best rival of the same vocabulary family\n")
        md.append("| vocab | Plasma 1T / best rival 1T (target 1.5x, stretch 2x) | Plasma all cores / best rival default threads (target 1.5x, stretch 2x) |\n|---|---|---|")
        for v, e in T.items():
            r1 = max(r["mb_per_s"] for k, r in e["rivals"].items() if k.endswith(":1t"))
            hf_def = [r["mb_per_s"] for k, r in e["rivals"].items() if k.endswith(":default") and r["tool"].startswith("hf")]
            rd = max(hf_def) if hf_def else max(r["mb_per_s"] for k, r in e["rivals"].items() if k.endswith(":default"))
            a = e["plasma_1t"]["mb_per_s"] / r1; b = e["plasma_all"]["mb_per_s"] / rd
            ok1 = verdict("native single-thread throughput", v, a, ">=", 1.5, "x"); ok2 = verdict("native multi-thread throughput", v, b, ">=", 1.5, "x", "vs HF default threads" if hf_def else "vs tiktoken batch (no HF cl100k/o200k json)")
            md.append("| %s | %sx %s %s | %sx %s %s |" % (v, fmt(a, 2), "MET" if ok1 else "MISS", "(stretch met)" if a >= 2 else "", fmt(b, 2), "MET" if ok2 else "MISS", "(stretch met)" if b >= 2 else ""))
            e["_ratios"] = {"single": a, "multi": b}
        md.append("")
        md.append("End-to-end `plasma-tok count` (process start + load + encode of the whole file, single run): " + ", ".join("%s %s s" % (v, fmt(e["plasma_cli_count_seconds"], 2)) for v, e in T.items()) + "\n")
    L = S.get("latency")
    if L:
        md.append("## Short-input latency (~1 KB prompts, 4000 distinct prompts x runs; Python-call overhead is inside the rival numbers)\n")
        md.append("| vocab | tool | p50 us | p99 us | ratio p50 | ratio p99 | target <= 0.67 |\n|---|---|---|---|---|---|---|")
        for v, e in L.items():
            bp50 = min(r["p50_us"] for r in e["rivals"].values()); bp99 = min(r["p99_us"] for r in e["rivals"].values()); p = e["plasma"]
            o1 = verdict("latency p50", v, p["p50_us"] / bp50, "<=", 0.67, "x"); o2 = verdict("latency p99", v, p["p99_us"] / bp99, "<=", 0.67, "x")
            md.append("| %s | Plasma | %s | %s | %s | %s | %s |" % (v, fmt(p["p50_us"]), fmt(p["p99_us"]), fmt(p["p50_us"] / bp50, 2), fmt(p["p99_us"] / bp99, 2), "MET" if o1 and o2 else "MISS"))
            for k, r in e["rivals"].items(): md.append("| %s | %s (%s) | %s | %s | | | |" % (v, "HF" if r["tool"].startswith("hf") else "tiktoken", k, fmt(r["p50_us"]), fmt(r["p99_us"])))
        md.append("")
    Lo = S.get("load")
    if Lo:
        md.append("## Vocabulary load time (median of 7)\n")
        md.append("| vocab | Plasma s | rival s | ratio | target <= 0.67 |\n|---|---|---|---|---|")
        for v, e in Lo.items():
            hf = [r["seconds"] for r in e["rivals"].values() if r["tool"].startswith("hf")]
            ref = min(hf) if hf else min(r["seconds"] for r in e["rivals"].values())
            ok = verdict("vocabulary load time", v, e["plasma"]["seconds"] / ref, "<=", 0.67, "x", "vs HF" if hf else "vs tiktoken")
            md.append("| %s | %s | %s (%s) | %s | %s |" % (v, fmt(e["plasma"]["seconds"], 4), fmt(ref, 4), "HF" if hf else "tiktoken", fmt(e["plasma"]["seconds"] / ref, 2), "MET" if ok else "MISS"))
        md.append("")
    M = S.get("memory")
    if M:
        md.append("## Peak resident memory encoding the file (`/usr/bin/time -l`, single run, 1 thread)\n")
        md.append("| vocab | Plasma MB | Plasma all-cores MB | rivals MB | ratio vs HF (or tiktoken) | target <= 0.8 |\n|---|---|---|---|---|---|")
        for v, e in M.items():
            hf = {k: x[0] for k, x in e["rivals"].items() if k.endswith(":1t") and k.split(":")[0] in ("gpt2-json", "llama3", "qwen2.5")}
            ref = min(hf.values()) if hf else min(x[0] for k, x in e["rivals"].items() if k.endswith(":1t"))
            ok = verdict("peak memory", v, e["plasma_1t"][0] / ref, "<=", 0.8, "x", "vs HF" if hf else "vs tiktoken")
            md.append("| %s | %d | %d | %s | %s | %s |" % (v, e["plasma_1t"][0] / 1e6, e["plasma_all"][0] / 1e6, ", ".join("%s %d" % (k, x[0] / 1e6) for k, x in e["rivals"].items()), fmt(e["plasma_1t"][0] / ref, 2), "MET" if ok else "MISS"))
        md.append("")
    Al = S.get("allocs")
    if Al:
        md.append("## Hot-path allocations (after warm-up, reused output buffer, ~1 KB prompts)\n")
        md.append("| vocab | heap allocs / call | buffer copies / call | target 0 |\n|---|---|---|---|")
        for v, e in Al.items():
            ok = verdict("hot-path allocations", v, e["allocs_per_call"], "<=", 0, "allocs/call")
            md.append("| %s | %s | %s | %s |" % (v, e["allocs_per_call"], e.get("buffer_copies_per_call"), "MET" if ok else "MISS"))
        md.append("")
    W = S.get("wasm")
    if W:
        sz = W["size"]
        ok = verdict("WASM size gzip", "-", sz["gzip9_bytes"] / 1024, "<=", 300, "KB")
        md.append("## WASM\n")
        md.append("Module (without vocabulary): %d bytes raw, %d bytes `gzip -9` (%s KB, target <= 300 KB: %s). Vocabulary files (separate): %s.\n" % (sz["raw_bytes"], sz["gzip9_bytes"], fmt(sz["gzip9_bytes"] / 1024), "MET" if ok else "MISS", ", ".join("%s %.1f MB" % (k, x / 1e6) for k, x in sz["vocab_bytes"].items())))
        md.append("| vocab | tool (Node %s) | MB/s | vs Plasma native 1T | vs best JS/WASM rival |\n|---|---|---|---|---|" % next(iter(W["throughput"].values()))["plasma-wasm"]["node"])
        for v, e in W["throughput"].items():
            nat = e["plasma_native_1t_same_input"]["mb_per_s"]; pw = e["plasma-wasm"]["mb_per_s"]
            rivals = {k: x["mb_per_s"] for k, x in e.items() if k not in ("plasma-wasm", "plasma_native_1t_same_input")}
            best = max(rivals.values())
            o1 = verdict("WASM throughput vs native", v, pw / nat, ">=", 0.8, "x"); o2 = verdict("WASM throughput vs best in-browser rival", v, pw / best, ">=", 2.0, "x", "Node, not a browser")
            md.append("| %s | Plasma WASM | %s | %sx %s | %sx %s |" % (v, fmt(pw), fmt(pw / nat, 2), "MET" if o1 else "MISS", fmt(pw / best, 2), "MET" if o2 else "MISS"))
            md.append("| %s | Plasma native 1T (same %d-byte input) | %s | | |" % (v, e["plasma-wasm"]["bytes"], fmt(nat)))
            for k, x in rivals.items(): md.append("| %s | %s | %s | | |" % (v, k, fmt(x)))
        md.append("\nBrowser (Chrome/Safari) numbers were not collected by this script; use the demo page's own timing readout. The Node numbers above run the same V8/JavaScriptCore-class WASM engine used by Chrome (V8) only.\n")
    md.append("## Target scoreboard\n")
    md.append("| target | vocab | measured | threshold | verdict |\n|---|---|---|---|---|")
    for x in verdicts:
        md.append("| %s | %s | %s %s | %s %s | %s |" % (x["target"], x["vocab"], fmt(x["measured"], 2), x["unit"], x["op"], x["threshold"], "MET" if x["met"] else "MISS"))
    met = sum(x["met"] for x in verdicts)
    md.append("\n%d of %d target checks met.\n" % (met, len(verdicts)))
    open(os.path.join(out, "report.md"), "w").write("\n".join(md) + "\n")
    json.dump({"runs": runs, "verdicts": verdicts, "targets_met": met, "targets_total": len(verdicts)}, open(os.path.join(out, "report.json"), "w"), indent=1)
    print("wrote", os.path.join(out, "report.md"), "- %d/%d targets met" % (met, len(verdicts)))

main()

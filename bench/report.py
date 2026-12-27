#!/usr/bin/env python3
"""Renders runs.json (from harness.py) into report.md and report.json with a verdict for every SPEC.md section 6 target.
Usage: report.py RUNS_JSON [--out DIR] [--old OLD_REPORT_JSON]
Every ratio compares Plasma with the FASTER rival of that vocabulary (all rivals and variants that were measured: tiktoken, HF tokenizers with Python ids, HF tokenizers
engine-only count). --old (default bench/results/report.json when it exists) adds an old-versus-new table for all six vocabulary rows (one core, all cores, latency),
also written to old_vs_new.md; the old numbers are recomputed from the committed report's raw runs with the old method (rivals: tiktoken on cl100k/o200k only)."""
import datetime, json, os, sys

def fmt(x, d=1):
    return ("%." + str(d) + "f") % x

def rlabel(k, r):
    """Human label for a rival result key such as 'cl100k-hf:1t:count' (rival id : threads : variant)."""
    rid = k.split(":")[0]; tool = "HF tokenizers" if r["tool"].startswith("hf") else "tiktoken"
    var = ", engine-only (no Python id list)" if r.get("variant") == "count_only" else ""
    return "%s (%s%s)" % (tool, rid, var)

def best_of(rivals, pred, key="mb_per_s", pick=max):
    """(key, result) of the best rival among those whose key satisfies pred."""
    c = [(k, r) for k, r in rivals.items() if pred(k)]
    return pick(c, key=lambda kr: kr[1][key]) if c else (None, None)

def is1(k): return k.split(":")[1] == "1t" if ":" in k else False
def isall(k): return k.split(":")[1] in ("all", "default") if ":" in k else False

def old_vs_new(new, old_path):
    """Old-versus-new table for all six vocabulary rows. Old numbers come from the committed report's raw runs (old method), new from this run."""
    old = json.load(open(old_path))["runs"]; OT, NT = old["sections"]["throughput"], new["sections"]["throughput"]
    OL, NL = old["sections"]["latency"], new["sections"]["latency"]
    def old1(e):
        k, r = best_of(e["rivals"], lambda k: k.endswith(":1t")); return e["plasma_1t"]["mb_per_s"], k, r["mb_per_s"]
    def oldall(e):
        hf = [(k, r) for k, r in e["rivals"].items() if k.endswith(":default") and r["tool"].startswith("hf")]
        k, r = max(hf or [(k, r) for k, r in e["rivals"].items() if k.endswith(":default")], key=lambda kr: kr[1]["mb_per_s"]); return e["plasma_all"]["mb_per_s"], k, r["mb_per_s"]
    def new1(e):
        k, r = best_of(e["rivals"], is1); return e["plasma_1t"]["mb_per_s"], k, r["mb_per_s"], r
    def newall(e):
        k, r = best_of(e["rivals"], isall); return e["plasma_all"]["mb_per_s"], k, r["mb_per_s"], r
    md = ["## Old versus new (old = committed bench/results/report.json run of %s, new = this run of %s)\n" % (old["date"][:16], new["date"][:16]),
          "Old method: rivals tiktoken-only on cl100k/o200k; all-core rows used each library's default thread count. New method: HF tokenizers also on cl100k/o200k (ids proven equal to tiktoken), identical explicit thread counts, "
          "and the faster of each rival's measured variants. Plasma's own numbers differ between the two runs because the tokenizer build and the machine load differ; the old Plasma figure is shown so that change is visible.\n",
          "| vocab | metric | old: Plasma | old: best rival | old ratio | new: Plasma | new: best rival | new ratio | verdict old -> new (target 1.5x / latency 0.67x) |", "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for v in NT:
        if v not in OT: continue
        for name, fo, fn in (("one core MB/s", old1, new1), ("all cores MB/s", oldall, newall)):
            op, ok_, orv = fo(OT[v])[:3]; np_, nk, nrv, nr = fn(NT[v])
            o, n = op / orv, np_ / nrv
            md.append("| %s | %s | %s | %s %s (%s) | %sx | %s | %s %s (%s) | %sx | %s -> %s |" % (v, name, fmt(op), rlabel(ok_, OT[v]["rivals"][ok_]), fmt(orv), ok_.split(":")[1], fmt(o, 2), fmt(np_), rlabel(nk, nr), fmt(nrv), nk.split(":", 1)[1], fmt(n, 2), "MET" if o >= 1.5 else "MISS", "MET" if n >= 1.5 else "MISS"))
            rows.append({"vocab": v, "metric": name, "old_plasma": op, "old_rival": ok_, "old_rival_value": orv, "old_ratio": o, "new_plasma": np_, "new_rival": nk, "new_rival_value": nrv, "new_ratio": n})
        for q in ("p50_us", "p99_us"):
            ol, nl = OL[v], NL[v]; ob = min(ol["rivals"].items(), key=lambda kr: kr[1][q]); nb = min(nl["rivals"].items(), key=lambda kr: kr[1][q])
            o, n = ol["plasma"][q] / ob[1][q], nl["plasma"][q] / nb[1][q]
            md.append("| %s | latency %s (us, lower is better) | %s | %s %s | %sx | %s | %s %s | %sx | %s -> %s |" % (v, q[:3], fmt(ol["plasma"][q]), rlabel(ob[0], ob[1]), fmt(ob[1][q]), fmt(o, 2), fmt(nl["plasma"][q]), rlabel(nb[0], nb[1]), fmt(nb[1][q]), fmt(n, 2), "MET" if o <= 0.67 else "MISS", "MET" if n <= 0.67 else "MISS"))
            rows.append({"vocab": v, "metric": "latency " + q, "old_plasma": ol["plasma"][q], "old_rival": ob[0], "old_rival_value": ob[1][q], "old_ratio": o, "new_plasma": nl["plasma"][q], "new_rival": nb[0], "new_rival_value": nb[1][q], "new_ratio": n})
    return md, rows

def main():
    runs = json.load(open(sys.argv[1]))
    oldp = sys.argv[sys.argv.index("--old") + 1] if "--old" in sys.argv else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "results", "report.json")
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
    if runs.get("quick"): md.append("| **PROVISIONAL** | quick smoke run (limited input, 3 repeats, possibly a busy machine): numbers are not the final measurement |")
    if runs.get("thread_policy"): md.append("| Threads | one-core rows: %s. All-core rows: %s |" % (runs["thread_policy"]["one_core_rows"], runs["thread_policy"]["all_core_rows"]))
    md.append("| Load average at start / end | %s / %s (1, 5, 15 min) |" % (runs["load_avg_start"], runs.get("load_avg_end")))
    md.append("| Input | wikitext-103 train, first ~120 MB cut at a newline%s, 64 KiB chunks cut at a newline, batches of 1024 chunks |" % (" (QUICK RUN: %d bytes)" % runs["limit_bytes"] if runs.get("quick") else ""))
    md.append("")
    T = S.get("throughput")
    if T:
        md.append("## Encode throughput (median of runs after 1 warm-up; spread = min..max)\n")
        md.append("`cores busy` = process CPU time / wall time around the encode section: ~1.0 proves a one-core row really used one core.\n")
        md.append("| vocab | tool | threads (requested / reported) | cores busy | MB/s | Mtokens/s | spread (s) |\n|---|---|---|---|---|---|---|")
        for v, e in T.items():
            def row(name, r, th, cores="n/a"):
                runs_ = r["runs"]; md.append("| %s | %s | %s | %s | %s | %s | %s..%s |" % (v, name, th, cores, fmt(r["mb_per_s"]), fmt(r["tokens_per_s"] / 1e6, 2), fmt(min(runs_), 3), fmt(max(runs_), 3)))
            row("Plasma", e["plasma_1t"], 1); row("Plasma", e["plasma_all"], e["plasma_all"].get("threads_used", "all"))
            for k, r in e["rivals"].items():
                row(rlabel(k, r), r, "%s / %s" % (r.get("threads_requested", "?"), r.get("threads_reported", "?")) if "threads_requested" in r else r.get("threads_used"), fmt(r["cpu_over_wall"], 2) if "cpu_over_wall" in r else "n/a")
        bad = [(v, k, r["cpu_over_wall"]) for v, e in T.items() for k, r in e["rivals"].items() if is1(k) and r.get("cpu_over_wall", 1) > 1.25]
        md.append("")
        md.append("One-core thread check: %s\n" % ("every one-core rival row used %s (cpu/wall %s..%s)." % ("about one core", fmt(min(r["cpu_over_wall"] for e in T.values() for k, r in e["rivals"].items() if is1(k) and "cpu_over_wall" in r), 2), fmt(max(r["cpu_over_wall"] for e in T.values() for k, r in e["rivals"].items() if is1(k) and "cpu_over_wall" in r), 2)) if not bad and any("cpu_over_wall" in r for e in T.values() for r in e["rivals"].values()) else ("NOT SINGLE-CORE: %s" % bad if bad else "no cpu/wall data in this run.")))
        md.append("## Throughput ratios vs the FASTER rival of the same vocabulary (all measured rivals and variants)\n")
        md.append("| vocab | Plasma 1T / best rival 1T (target 1.5x, stretch 2x) | best rival (1T) | Plasma all cores / best rival same threads (target 1.5x, stretch 2x) | best rival (all cores) |\n|---|---|---|---|---|")
        for v, e in T.items():
            k1, r1 = best_of(e["rivals"], is1); k2, r2 = best_of(e["rivals"], isall)
            a = e["plasma_1t"]["mb_per_s"] / r1["mb_per_s"]; b = e["plasma_all"]["mb_per_s"] / r2["mb_per_s"]
            ok1 = verdict("native single-thread throughput", v, a, ">=", 1.5, "x", "vs " + rlabel(k1, r1)); ok2 = verdict("native multi-thread throughput", v, b, ">=", 1.5, "x", "vs " + rlabel(k2, r2))
            md.append("| %s | %sx %s %s | %s %s MB/s | %sx %s %s | %s %s MB/s |" % (v, fmt(a, 2), "MET" if ok1 else "MISS", "(stretch met)" if a >= 2 else "", rlabel(k1, r1), fmt(r1["mb_per_s"]), fmt(b, 2), "MET" if ok2 else "MISS", "(stretch met)" if b >= 2 else "", rlabel(k2, r2), fmt(r2["mb_per_s"])))
            e["_ratios"] = {"single": a, "multi": b, "single_rival": k1, "multi_rival": k2}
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
            for k, r in e["rivals"].items(): md.append("| %s | %s | %s | %s | | | |" % (v, rlabel(k, r), fmt(r["p50_us"]), fmt(r["p99_us"])))
        md.append("")
    Lo = S.get("load")
    if Lo:
        md.append("## Vocabulary load time (median of 7)\n")
        md.append("| vocab | Plasma s | rival s | ratio | target <= 0.67 |\n|---|---|---|---|---|")
        for v, e in Lo.items():
            bk, br = min(e["rivals"].items(), key=lambda kr: kr[1]["seconds"]); ref = br["seconds"]
            ok = verdict("vocabulary load time", v, e["plasma"]["seconds"] / ref, "<=", 0.67, "x", "vs " + rlabel(bk, br))
            md.append("| %s | %s | %s (%s) | %s | %s |" % (v, fmt(e["plasma"]["seconds"], 4), fmt(ref, 4), rlabel(bk, br), fmt(e["plasma"]["seconds"] / ref, 2), "MET" if ok else "MISS"))
            if len(e["rivals"]) > 1: md.append("| %s | | %s | | |" % (v, "; ".join("%s %s s" % (rlabel(k, r), fmt(r["seconds"], 4)) for k, r in e["rivals"].items())))
        md.append("")
    M = S.get("memory")
    if M:
        md.append("## Peak resident memory encoding the file (`/usr/bin/time -l`, single run, 1 thread)\n")
        md.append("| vocab | Plasma MB | Plasma all-cores MB | rivals MB | ratio vs the lowest-memory rival (1 thread) | target <= 0.8 |\n|---|---|---|---|---|---|")
        for v, e in M.items():
            mk, mx = min(((k, x) for k, x in e["rivals"].items() if is1(k)), key=lambda kx: kx[1][0]); ref = mx[0]
            ok = verdict("peak memory", v, e["plasma_1t"][0] / ref, "<=", 0.8, "x", "vs the lowest-memory one-core rival: " + mk.split(":")[0])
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
    X = S.get("crosscheck")
    if X:
        md.append("## Rival timing cross-check (one thread, same 64 KiB chunks; is the batch figure the tool's real speed?)\n")
        md.append("| rival | variant | MB/s | cores busy | note |\n|---|---|---|---|---|")
        notes = {"batch": "the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread", "loop": "one call per chunk, warm encoder, Python ids", "numpy": "tiktoken encode_to_numpy: no Python list of ids is built",
                 "batch_count_only": "HF engine only: len(Encoding), no Python list of ids is built"}
        for rid, x in X.items():
            b = x["variants"]["batch"]["mb_per_s"]
            for name, r in x["variants"].items(): md.append("| %s | %s | %s | %s | %s (%s of batch) |" % (rid, name, fmt(r["mb_per_s"]), fmt(r["cpu_over_wall"], 2), notes.get(name, ""), "%sx" % fmt(r["mb_per_s"] / b, 2)))
        md.append("")
    P = runs.get("rival_parity")
    if P:
        md.append("## Rival id parity (Hugging Face tokenizer.json vs tiktoken, same vocabulary; checked before the HF files were timed)\n")
        md.append("| HF file vs tiktoken | valid-UTF-8 corpus docs | mismatches (special-token text as plain text) | mismatches (HF default call, as timed) | mismatches (special tokens recognised) | 120 MB file: chunks / tokens | 120 MB mismatching chunks | verdict |\n|---|---|---|---|---|---|---|---|")
        for rid, e in P.items():
            if rid.startswith("_"): continue
            c = e["corpus"]["modes"]; L = e.get("large", {})
            md.append("| %s vs %s | %d (+%d invalid-UTF-8 skipped) | %d | %d | %d | %s / %s | %s | %s |" % (rid, e["vs"], e["corpus"]["valid_docs"], e["corpus"]["invalid_utf8_docs_skipped"], c["ordinary"]["mismatch_count"], c["default"]["mismatch_count"], c["allow"]["mismatch_count"],
                                                                                      L.get("chunks", "n/a"), L.get("tokens_hf", "n/a"), L.get("mismatch_count", "n/a"), e["verdict"]))
        md.append("\nThe non-zero default/allow counts are documents containing special-token text (all of them: see rival_parity.json); special tokens only in the HF file: %s. Excluded rivals: %s.\n" % (
            {rid: e["special_tokens"]["only_hf"] for rid, e in P.items() if not rid.startswith("_")}, P.get("_excluded", "none")))
    Wh = runs.get("wheels")
    if Wh and isinstance(Wh, list):
        md.append("## Rival wheels (official PyPI release builds?)\n")
        md.append("| package | version | wheel tag | installer | sha256 matches PyPI | installed files equal wheel | verdict |\n|---|---|---|---|---|---|---|")
        for w in Wh: md.append("| %s | %s | %s | %s | %s | %s of %s | %s |" % (w["name"], w["version"], ", ".join(w["wheel_tags"]), w["installer"], w.get("download_matches_pypi_digest"), w.get("files_checked", 0) - w.get("installed_differ", 0) - w.get("installed_missing", 0), w.get("files_checked"), w["verdict"]))
        md.append("")
    md.append("## Target scoreboard\n")
    md.append("| target | vocab | measured | threshold | verdict |\n|---|---|---|---|---|")
    for x in verdicts:
        md.append("| %s | %s | %s %s | %s %s | %s |" % (x["target"], x["vocab"], fmt(x["measured"], 2), x["unit"], x["op"], x["threshold"], "MET" if x["met"] else "MISS"))
    met = sum(x["met"] for x in verdicts)
    md.append("\n%d of %d target checks met.\n" % (met, len(verdicts)))
    ovn = None
    if os.path.exists(oldp) and T and runs["sections"].get("latency") and os.path.abspath(oldp) != os.path.abspath(os.path.join(out, "report.json")):
        ov, ovn = old_vs_new(runs, oldp); md += ["\n"] + ov
        open(os.path.join(out, "old_vs_new.md"), "w").write("\n".join(ov) + "\n")
    open(os.path.join(out, "report.md"), "w").write("\n".join(md) + "\n")
    json.dump({"runs": runs, "verdicts": verdicts, "targets_met": met, "targets_total": len(verdicts), "old_vs_new": ovn}, open(os.path.join(out, "report.json"), "w"), indent=1)
    print("wrote", os.path.join(out, "report.md"), "- %d/%d targets met" % (met, len(verdicts)))

main()

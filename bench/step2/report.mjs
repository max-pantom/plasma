#!/usr/bin/env node
// report.json -> report.md next to it. Prints one machine-readable line.
import fs from "node:fs";

const file = process.argv[2];
const rep = JSON.parse(fs.readFileSync(file));
const ok = rep.results.filter((r) => !r.error);
const f = (s, d = 1) => (s ? `${s.median.toFixed(d)} (${s.min.toFixed(d)}..${s.max.toFixed(d)})` : "-");
const mb = (b) => (b / 1e6).toFixed(1);
const stats = (v) => { v = v.slice().sort((a, b) => a - b); const m = v.length >> 1;
  return { median: v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2, min: v[0], max: v.at(-1) }; };
const isMock = (r) => r.tool === "mock" || /\/mock\//.test(r.info?.engineUrl || "");
const label = (r) => (isMock(r) ? "MOCK (not an engine)" : r.tool);
let md = `# Plasma step 2 - benchmark report\n\n`;
md += `${rep.provisional ? "**PROVISIONAL**: the machine was shared or busy. " : ""}${rep.date}, ${rep.machine.chip}, ${rep.machine.memoryGB} GB, ${rep.machine.os}, commit ${rep.commit}, ${rep.runs} timed runs after a warm-up. Cells are median (min..max).\n\n`;
md += `| tool | browser | library / model | load average start -> end |\n|---|---|---|---|\n`;
for (const r of ok) md += `| ${label(r)} | ${r.browser || "native"} | ${r.info?.library || ""} ${r.info?.model || r.info?.build || ""} | ${r.loadAverage.start.map((x) => x.toFixed(1)).join(" ")} -> ${r.loadAverage.end.map((x) => x.toFixed(1)).join(" ")} |\n`;
for (const r of rep.results.filter((r) => r.error)) md += `\n**${r.tool} failed:** ${r.error}\n`;
md += `\n## Speed (harness clock, same definitions for every tool)\n\n| workload | tool | decode tok/s | TTFT ms | prefill tok/s | tool's own decode tok/s | tool's own TTFT ms | tool's own prefill tok/s |\n|---|---|---|---|---|---|---|---|\n`;
for (const w of Object.keys(ok[0]?.workloads || {}))
  for (const r of ok) { const x = r.workloads[w];
    md += `| ${w} (${x.promptTokens}+${x.newTokens}) | ${label(r)} | ${f(x.decodeTps)} | ${f(x.ttftMs, 0)} | ${f(x.prefillTps, 0)} | ${f(x.selfDecodeTps)} | ${f(x.selfTtftMs, 0)} | ${f(x.selfPrefillTps, 0)} |\n`; }
md += `\n## Load, memory, download\n\n| tool | load ms | ready ms (first token) | peak footprint MB | same minus blank page | weights MB | tokenizer + config MB | engine MB raw (as served) | engine MB minified + gzip -9 |\n|---|---|---|---|---|---|---|---|---|\n`;
for (const r of ok.filter((r) => r.download)) md += `| ${label(r)} | ${f(r.loadMs, 0)} | ${f(r.readyMs, 0)} | ${r.memory?.peakMB ?? "-"} | ${r.memory ? (r.memory.peakMB - r.memory.blankPageMB).toFixed(1) : "-"} | ${mb(r.download.weightsBytes)} | ${mb(r.download.tokenizerAndConfigBytes)} | ${mb(r.download.engineBytes)} | ${mb(r.download.engineGzipBytes)} |\n`;
for (const r of ok.filter((r) => r.llamaBench)) md += `\nllama-bench (its own definitions): ${r.llamaBench.map((b) => `${b.nPrompt ? "pp " + b.nPrompt : "tg " + b.nGen} ${b.avgTps.toFixed(1)} +- ${b.stddevTps.toFixed(1)} tok/s`).join(", ")}\n`;

// ---- every target of BUILD-PROMPT-STEP-2.md ----
const p = ok.find((r) => r.tool === "plasma" && !isMock(r)), w = ok.find((r) => r.tool === "webllm"), t = ok.find((r) => r.tool === "transformersjs");
let line = `metric=baseline webllm_p128_decode_tps=${w ? w.workloads.p128.decodeTps.median.toFixed(1) : "-"}`;
if (p && w) {
  const med = (r, wl, k) => r.workloads[wl][k].median;
  const perRound = (wl, k) => stats(p.samples.filter((s) => s.workload === wl).map((s) =>
    s[k] / w.samples.find((o) => o.workload === wl && o.round === s.round)[k]));
  const verdict = (v, op, x) => ((op === ">=" ? v >= x : v <= x) ? "MET" : "MISS");
  md += `\n## Target scoreboard (Chromium)\n\nRatios are Plasma / rival, medians; the range is per round (samples alternate, so both saw the same load).\n\n| target | needed | Plasma | WebLLM | ratio (per-round range) | verdict |\n|---|---|---|---|---|---|\n`;
  const speed = (name, wl, k, op, x, d) => {
    const v = med(p, wl, k) / med(w, wl, k), r = perRound(wl, k);
    md += `| ${name} | ${op} ${x}x | ${med(p, wl, k).toFixed(d)} | ${med(w, wl, k).toFixed(d)} | ${v.toFixed(2)}x (${r.min.toFixed(2)}..${r.max.toFixed(2)}) | ${verdict(v, op, x)} |\n`;
    return v;
  };
  const decode = speed("decode tok/s, p128", "p128", "decodeTps", ">=", 1.2, 1);
  speed("decode tok/s, p128 (stretch)", "p128", "decodeTps", ">=", 1.5, 1);
  for (const wl of ["p512", "code", "french"]) speed(`decode tok/s, ${wl}`, wl, "decodeTps", ">=", 1.2, 1);
  speed("TTFT ms, 128-token prompt", "p128", "ttftMs", "<=", 0.8, 0);
  speed("prefill tok/s, 128-token prompt", "p128", "prefillTps", ">=", 1.2, 0);
  speed("prefill tok/s, 512-token prompt", "p512", "prefillTps", ">=", 1.2, 0);
  const row = (name, need, a, b, v, ver) => (md += `| ${name} | ${need} | ${a} | ${b} | ${v} | ${ver} |\n`);
  const size = (name, need, a, b, limit) => row(name, need, a.toFixed(0), b.toFixed(0), (a / b).toFixed(2) + "x", verdict(a / b, "<=", limit));
  size("peak memory MB (all browser processes)", "<= 0.8x", p.memory.peakMB, w.memory.peakMB, 0.8);
  size("peak memory MB above a blank page", "<= 0.8x", p.memory.peakMB - p.memory.blankPageMB, w.memory.peakMB - w.memory.blankPageMB, 0.8);
  const gz = p.download.engineGzipBytes;
  row("engine WASM + JS (+ kernels), gzip", "<= 1 MB", mb(gz) + " MB", mb(w.download.engineGzipBytes) + " MB", "-", gz <= 1e6 ? "MET" : "MISS");
  row("weights download", "<= rival, same quantization", mb(p.download.weightsBytes) + " MB", mb(w.download.weightsBytes) + " MB",
    (p.download.weightsBytes / w.download.weightsBytes).toFixed(2) + "x", verdict(p.download.weightsBytes / w.download.weightsBytes, "<=", 1) + " (formats differ: see docs/step-2-bench.md)");
  row("native macOS path vs llama.cpp Metal and MLX", "no win required", "not built", "-", "-", "N/A");
  row("Safari, reported separately", "report", "not measured", "see docs/step-2-baseline.md", "-", "OPEN");
  row("Transformers.js (WebGPU), reported as a rival", "report", t ? f(t.workloads.p128.decodeTps) + " tok/s" : "not in this run", "see docs/step-2-baseline.md", "-", t ? "see tables" : "separate run");
  line = `metric=decode_ratio_vs_webllm:${decode.toFixed(2)}x`;
}
for (const r of ok.filter((r) => r.flags).slice(0, 1)) md += `\nChromium flags (${r.tool}): \`${r.flags.join(" ")}\`\n`;
fs.writeFileSync(file.replace(/\.json$/, ".md"), md);
console.log(line);

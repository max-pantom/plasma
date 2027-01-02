#!/usr/bin/env node
// node run.mjs [--mock FAULT|none] [--fault qwen-logits] [--skip-qwen]
// --mock replays the key instead of Pulse (it proves the checks, not the engine, and never prints a passing metric).
import fs from "node:fs";
import path from "node:path";
import { startServer, REPO } from "../../../bench/step2/lib/server.mjs";
import { launch, adapterInfo } from "../../../bench/step2/lib/browser.mjs";

const opt = (name) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : null; };
const mock = opt("--mock"), fault = opt("--fault"), skipQwen = process.argv.includes("--skip-qwen");
const SIZES = ["135M", "360M"];
const engine = { engineUrl: "/repo/pulse-wasm/js/pulse.js", wasmUrl: "/repo/build/step2/pulse.wasm", kernelsUrl: "/repo/vein/kernels/manifest.json" };
const baseEngine = { engineUrl: "/repo/build/pulse-llama/base/pulse-wasm/js/pulse.js", wasmUrl: "/repo/build/pulse-llama/base.wasm",
  kernelsUrl: "/repo/build/pulse-llama/base/vein/kernels/manifest.json" };
const load = (size) => ({ wasmUrl: engine.wasmUrl, kernelsUrl: engine.kernelsUrl, modelUrl: `/models/smollm2/SmolLM2-${size}-Instruct-Q4_0.gguf` });

const server = await startServer();
const browser = await launch();
const out = { smol: {}, speed: {} };
try {
  await browser.page.goto(server.origin + "/repo/bench/step2/web/blank.html");
  out.adapter = await adapterInfo(browser.page);
  const call = (name, args) => browser.page.evaluate(async ([name, args]) =>
    (await import("/repo/tests/locked/pulse-llama/page.js"))[name](args), [name, args]);
  for (const size of SIZES) out.smol[size] = await call("smol", { size, loadArgs: load(size), mock: mock === "none" ? "" : mock });
  if (!skipQwen) {
    try {
      out.qwen = await call("qwen", { modelUrl: "/models/qwen2.5-0.5b-instruct-q4_0.gguf", base: baseEngine, current: engine, fault });
    } catch (e) {
      out.qwen = { error: String(e.message || e) };
    }
  }
  if (!mock) {
    for (const size of SIZES) if (out.smol[size].loaded) out.speed[size] = await call("speed", { loadArgs: load(size) });
  }
} catch (e) {
  console.error(e);
  await browser.close(); server.close();
  console.log("metric=0/2 equivalence=FAIL error=harness-crashed");
  process.exit(1);
}
await browser.close();
server.close();
fs.mkdirSync(path.join(REPO, "build/pulse-llama"), { recursive: true });
fs.writeFileSync(path.join(REPO, "build/pulse-llama/report.json"), JSON.stringify(out, null, 1));

// Held-out prompts and texts: totals only.
let passed = 0;
const parts = [];
for (const size of SIZES) {
  const s = out.smol[size];
  if (!s.loaded) {
    console.log(`FAIL ${size} does not load: ${s.error}`);
    parts.push(`${size}=does-not-load`);
    continue;
  }
  const dev = s.results.filter((r) => r.split === "dev"), held = s.results.filter((r) => r.split === "heldout");
  const good = (r) => r.ok && r.logits?.ok;
  const count = (l) => `${l.filter(good).length}/${l.length}`;
  for (const r of [...dev, ...s.portable]) {
    if (!r.ok) console.log(`FAIL ${size} ${r.name}: ${r.failures.join("; ")}`);
    if (r.logits && !r.logits.ok) console.log(`FAIL ${size} logits ${r.name}: ${JSON.stringify(r.logits)}`);
  }
  for (const t of s.tokens.dev.first) console.log(`FAIL ${size} tokens ${JSON.stringify(t)}`);
  const worst = s.results.filter((r) => r.logits).reduce((w, r) => ({ top50: Math.max(w.top50, r.logits.top50MaxAbs),
    rmse: Math.max(w.rmse, r.logits.rmse), pearson: Math.min(w.pearson, r.logits.pearson) }), { top50: 0, rmse: 0, pearson: 1 });
  console.log(`${size} worst logits: top50MaxAbs=${worst.top50.toFixed(4)} rmse=${worst.rmse.toFixed(4)} pearson=${worst.pearson.toFixed(6)}`);
  const ties = s.results.reduce((n, r) => n + r.ties, 0);
  const tok = ["dev", "heldout"].every((k) => s.tokens[k].ok === s.tokens[k].total);
  const ok = dev.length === 13 && held.length === 7 && s.results.every(good) && s.portable.every(good) && ties <= s.maxTiesTotal && tok;
  if (ok) passed++;
  parts.push(`${size}:dev=${count(dev)},heldout=${count(held)},ties=${ties},portable=${count(s.portable)},` +
    `tokens=${s.tokens.dev.ok}/${s.tokens.dev.total}+${s.tokens.heldout.ok}/${s.tokens.heldout.total}`);
}
const q = out.qwen;
const identical = !!q && !q.error && q.differ.length === 0;
const fast = !!q && !q.error && q.ratio <= 1.05;
if (q?.error) console.log(`FAIL qwen: ${q.error}`);
else if (q) {
  if (q.differ.length) console.log(`FAIL qwen differs from unmodified main: ${q.differ.join(", ")}`);
  console.log(`qwen: ${q.checked} checks; paired median time ratio current/main ${q.ratio.toFixed(3)} (prefill ${q.prefillRatio.toFixed(3)}, ` +
    `decode ${q.decodeRatio.toFixed(3)}); ${q.baseMs.toFixed(0)} ms -> ${q.currentMs.toFixed(0)} ms`);
}
for (const [size, s] of Object.entries(out.speed)) {
  console.log(`${size} speed: load ${s.loadMs.toFixed(0)} ms, first token ${s.ttftMs.toFixed(0)} ms (${s.promptTokens} prompt tokens), ` +
    `${s.tokensPerSec.toFixed(1)} tokens/s, GPU ${(s.gpuBytes / 1e6).toFixed(0)} MB`);
}
const equivalence = identical && fast;
console.log(`${mock ? "MOCK(proves the checks only) " : ""}metric=${passed}/2 ${parts.join(" ")} ` +
  `qwen_identical=${identical ? "yes" : "no"} qwen_time_ratio=${q && !q.error ? q.ratio.toFixed(3) : "-"} equivalence=${equivalence ? "PASS" : "FAIL"}`);
process.exit(!mock && passed === 2 && equivalence ? 0 : 1);

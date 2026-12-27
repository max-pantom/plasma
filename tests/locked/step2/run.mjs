#!/usr/bin/env node
// node run.mjs [--engine /repo/pulse-wasm/js/pulse.js] [--wasm URL] [--model URL] [--tokenizer URL] [--kernels URL] [--report FILE]
import fs from "node:fs";
import path from "node:path";
import { startServer, REPO } from "../../../bench/step2/lib/server.mjs";
import { launch, adapterInfo } from "../../../bench/step2/lib/browser.mjs";

const opt = (name, dflt) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : dflt; };
const engineUrl = opt("--engine", "/repo/pulse-wasm/js/pulse.js");
const isMock = engineUrl.includes("/mock/");
const loadArgs = {
  wasmUrl: opt("--wasm", "/repo/build/step2/pulse.wasm"),
  modelUrl: opt("--model", "/models/qwen2.5-0.5b-instruct-q4_0.gguf"),
  tokenizerUrl: opt("--tokenizer", "/vocab/qwen2.5.tokenizer.json"),
  kernelsUrl: opt("--kernels", "/repo/vein/kernels/manifest.json"),
};
const report = opt("--report", path.join(REPO, "build/d/correctness.json"));

function summary(line, code) {
  console.log(line);
  process.exit(code);
}

const enginePath = engineUrl.split("?")[0];
if (enginePath.startsWith("/repo/") && !fs.existsSync(path.join(REPO, enginePath.slice(6))))
  summary(`correctness=FAIL equivalence=FAIL engine=missing (${enginePath})`, 1);

let out;
const server = await startServer();
const browser = await launch();
try {
  const logs = [];
  browser.page.on("console", (m) => logs.push(m.text()));
  await browser.page.goto(server.origin + "/repo/bench/step2/web/blank.html");
  const adapter = await adapterInfo(browser.page);
  out = await browser.page.evaluate(async (a) => (await import("/repo/tests/locked/step2/page.js")).run(a), { engineUrl, loadArgs });
  out.adapter = adapter;
  out.browser = browser.version;
} catch (e) {
  console.error(e);
  await browser.close(); server.close();
  summary("correctness=FAIL equivalence=FAIL error=harness-or-engine-crashed", 1);
}
await browser.close();
server.close();
fs.mkdirSync(path.dirname(report), { recursive: true });
fs.writeFileSync(report, JSON.stringify(out, null, 1));

const dev = out.results.filter((r) => r.split === "dev"), held = out.results.filter((r) => r.split === "heldout");
const logits = out.results.filter((r) => r.logits);
const count = (l) => `${l.filter((r) => r.ok).length}/${l.length}`;
// Held-out prompts: totals only. Don't open them in the report while tuning.
for (const r of dev) {
  if (!r.ok) console.log(`FAIL ${r.name}: ${r.failures.join("; ")}`);
  if (r.ties.length) console.log(`near-tie ${r.name}: ${JSON.stringify(r.ties)}`);
  if (r.logits && !r.logits.ok) console.log(`FAIL logits ${r.name}: ${JSON.stringify(r.logits)}`);
}
for (const x of out.extra) if (!x.ok) console.log(`FAIL ${x.name} ${x.error || ""}`);
const ok = out.results.every((r) => r.ok && (!r.logits || r.logits.ok)) && out.extra.every((x) => x.ok) &&
  out.tiesTotal <= out.maxTiesTotal && dev.length >= 10 && held.length > 0;
summary(`correctness=${ok ? "PASS" : "FAIL"} dev=${count(dev)} heldout=${count(held)} logits=${logits.filter((r) => r.logits.ok).length}/${logits.length} ` +
  `behaviour=${count(out.extra)} near_ties=${out.tiesTotal}/${out.maxTiesTotal} engine=${isMock ? "MOCK(proves the checks only)" : engineUrl} equivalence=${ok ? "PASS" : "FAIL"}`, ok ? 0 : 1);

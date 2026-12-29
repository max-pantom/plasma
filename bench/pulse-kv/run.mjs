#!/usr/bin/env node
// Proof runner for the pulse-kv wish. Use run.sh (it builds and takes the machine lock).
//   --engine URL  --wasm URL  --model URL  --tokenizer URL  --kernels URL  --report FILE
//   --final                also require every feature and new-prompt TTFT <= 1.10x the reuse-off engine
//   --quick                1 measured round (selftest only, not a result)
//   --only equivalence|features   partial run (selftest only, not a result)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { startServer, REPO } from "../step2/lib/server.mjs";
import { launch, adapterInfo } from "../step2/lib/browser.mjs";

const opt = (name, dflt) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : dflt; };
const has = (name) => process.argv.includes(name);
const engineUrl = opt("--engine", "/repo/pulse-wasm/js/pulse.js");
const only = opt("--only");
const rounds = has("--quick") ? 1 : 5;
const report = opt("--report", path.join(REPO, "build/pulse-kv/report.json"));
const loadArgs = {
  wasmUrl: opt("--wasm", "/repo/build/step2/pulse.wasm"),
  modelUrl: opt("--model", "/models/qwen2.5-0.5b-instruct-q4_0.gguf"),
  tokenizerUrl: opt("--tokenizer", "/vocab/qwen2.5.tokenizer.json"),
  kernelsUrl: opt("--kernels", "/repo/vein/kernels/manifest.json"),
};
const die = (why) => { console.log(`metric=NA equivalence=FAIL error=incomplete (${why})`); process.exit(1); };
setTimeout(() => die("timed out after 15 minutes"), 15 * 60e3).unref();

const started = Date.now();
const load1 = os.loadavg()[0];
const server = await startServer();
const browser = await launch();
const logs = [];
let out, adapter;
const DISK = ["save-reload", "save-reload-extension", "saved-bytes-and-clear", "max-bytes-eviction", "corrupt-entry-ignored",
  "truncated-entry-ignored", "other-model-not-used", "other-tied-not-used", "two-pages"];
const disk = { timing: null, loadMs: null, reused: [], features: {}, errors: [] };

const open = async () => {
  const page = await browser.context.newPage();
  page.on("console", (m) => logs.push(m.text()));
  await page.goto(server.origin + "/repo/bench/step2/web/blank.html");
  return page;
};
const call = async (page, fn, arg) => page.evaluate(async ([fn, arg]) => (await import("/repo/bench/pulse-kv/page.js"))[fn](arg), [fn, arg]);
const inPage = async (fn, arg) => {
  const page = await open();
  try { return await call(page, fn, arg); } finally { await page.close(); }
};

try {
  const page = await open();
  adapter = await adapterInfo(page);
  out = await call(page, "main", { engineUrl, loadArgs, rounds, only });
  await page.close();
  if (only !== "equivalence") await savingChecks(out.disk);
} catch (e) {
  console.error(e);
  console.error(logs.slice(-20).join("\n"));
  await browser.close(); server.close();
  die("harness or engine crashed");
}
await browser.close();
server.close();

async function savingChecks(p) {
  const modelUrl = loadArgs.modelUrl, copy = modelUrl + "?copy=2";
  const modelUrls = [modelUrl, copy];
  const ses = async (calls, { saveKv = true, clear = false, args = {}, where = "disk" } = {}) => {
    const r = await inPage("session", { engineUrl, loadArgs: { ...loadArgs, ...args }, opts: { saveKv }, calls, modelUrls, clear });
    if (r.error) disk.errors.push(`${where}: ${r.error}`);
    if (r.results.some((x) => !x.ok)) out.violations.push(`${where}: wrong output with saving on`);
    return r;
  };
  const saved = await inPage("session", { engineUrl, loadArgs, opts: {}, calls: [], modelUrls });
  const haveApi = await (async () => {
    const page = await open();
    try { return await page.evaluate(async (u) => { const m = await import(u); return !!(m.clearSavedKv && m.savedKvBytes); }, engineUrl); }
    finally { await page.close(); }
  })();
  if (saved.error) disk.errors.push(saved.error);

  if (!only) { // (c) same prompt in a fresh page after saving
    await ses([p.big], { clear: true, where: "disk-timing" });
    const ttft = [], loads = [];
    for (let i = 0; i <= rounds; i++) {
      const r = await ses([p.big], { where: "disk-timing" });
      if (!r.results[0]) die("disk scenario did not finish: " + r.error);
      if (r.results[0].reused > p.big.ids.length - 1) out.violations.push("disk-timing: reusedTokens not below prompt length");
      if (i) { ttft.push(r.results[0].ttft); loads.push(r.loadMs); disk.reused.push(r.results[0].reused ?? null); }
    }
    const s = (l) => { const a = [...l].sort((x, y) => x - y); return { median: +a[a.length >> 1].toFixed(1), min: +a[0].toFixed(1), max: +a.at(-1).toFixed(1), n: a.length }; };
    disk.timing = s(ttft);
    disk.loadMs = s(loads);
  }

  for (const f of DISK) disk.features[f] = false;
  if (!haveApi) return;
  const F = disk.features;
  const got = (r, i = 0) => r.results[i];
  const len = (q) => q.ids.length;
  const reuses = (r, common) => !!r && r.ok && r.reused >= common - 128 && r.reused > 0;
  const nothing = (r) => !!r && r.ok && r.reused === 0;
  const honest = (where, r, bound) => { if (r && r.reused > bound) out.violations.push(`${where}: reusedTokens ${r.reused}, allowed ${bound}`); };
  const save = (q = p.p, o = {}) => ses([q], { clear: true, ...o });
  const feature = async (name, fn) => {
    try { F[name] = Boolean(await fn()); } catch (e) { disk.errors.push(`${name}: ${e.message}`); }
  };

  await feature("save-reload", async () => {
    await save();
    const r = got(await ses([p.p], { where: "save-reload" }));
    honest("save-reload", r, len(p.p) - 1);
    return reuses(r, len(p.p) - 1);
  });
  await feature("save-reload-extension", async () => {
    await save();
    const r = got(await ses([p.ext], { where: "save-reload-extension" }));
    honest("save-reload-extension", r, len(p.p) + 1);
    return reuses(r, len(p.p));
  });
  await feature("saved-bytes-and-clear", async () => {
    const a = got(await save());
    const cleared = await inPage("clearSaved", { engineUrl, modelUrls });
    const r = got(await ses([p.p], { where: "after-clear" }));
    honest("after-clear", r, 0);
    return a.bytes > 0 && a.stored > 0 && cleared.bytes === 0 && cleared.stored < 4096 && nothing(r);
  });
  await feature("max-bytes-eviction", async () => {
    const maxBytes = 12e6, o = { saveKv: { maxBytes }, where: "max-bytes" };
    const fill = await ses([p.a, p.b, p.d, p.e], { ...o, clear: true });
    const within = fill.results.length === 4 && fill.results.every((x) => x.bytes <= maxBytes && x.stored <= maxBytes * 1.05);
    const newest = got(await ses([p.e], o)), oldest = got(await ses([p.a], o));
    honest("max-bytes oldest", oldest, 0);
    return within && fill.results.at(-1).bytes > 0 && reuses(newest, len(p.e) - 1) && nothing(oldest);
  });
  for (const [name, how] of [["corrupt-entry-ignored", "flip"], ["truncated-entry-ignored", "truncate"]])
    await feature(name, async () => {
      await save();
      const touched = await inPage("tamper", { how, modelUrls });
      const r = await ses([p.p], { where: name });
      honest(name, got(r), 0);
      return touched > 0 && !r.error && nothing(got(r));
    });
  await feature("other-model-not-used", async () => {
    const a = got(await save());
    const r = got(await ses([p.p], { args: { modelUrl: copy }, where: "other-model" }));
    honest("other-model", r, 0);
    return a.bytes > 0 && nothing(r);
  });
  await feature("other-tied-not-used", async () => {
    const a = got(await save());
    // expect -1: the untied output layer has its own tokens, so check against this engine's fresh logits
    const r = got(await ses([{ ids: p.p.ids, expect: -1 }], { args: { tiedOutput: false }, where: "other-tied" }));
    honest("other-tied", r, 0);
    return a.bytes > 0 && nothing(r);
  });
  await feature("two-pages", async () => {
    await inPage("clearSaved", { engineUrl, modelUrls });
    const [x, y] = await Promise.all([ses([p.q, p.p], { where: "two-pages A" }), ses([p.ext, p.p], { where: "two-pages B" })]);
    const z = await ses([p.q, p.ext], { where: "two-pages after" });
    return !x.error && !y.error && !z.error && x.results.length === 2 && y.results.length === 2 &&
      reuses(got(z, 0), len(p.q) - 1) && reuses(got(z, 1), len(p.ext) - 1);
  });
}

const features = { ...out.features, ...disk.features };
const passed = Object.values(features).filter(Boolean).length;
const dev = out.results.filter((r) => r.split === "dev"), held = out.results.filter((r) => r.split === "heldout");
const count = (l) => `${l.filter((r) => !r.failures.length).length}/${l.length}`;
for (const r of dev) if (r.failures.length) console.log(`FAIL ${r.name}: ${r.failures.join("; ")}`);
for (const v of [...new Set(out.violations)].slice(0, 8)) console.log(`VIOLATION ${v}`);
for (const e of disk.errors.slice(0, 5)) console.log(`error ${e}`);
if (!only) for (const [n, ok] of Object.entries(features)) console.log(`feature ${ok ? "ok  " : "miss"} ${n}`);
else if (only === "features") console.log("missed: " + Object.keys(features).filter((n) => !features[n]).join(","));

const equivalence = only === "features" ? "NA" : out.results.every((r) => !r.failures.length) && dev.length >= 20 && held.length >= 7 ? "PASS" : "FAIL";
const t = out.timing;
const ms = (x) => x ? Math.round(x.median) : "NA";
const ratio = t.new2000 ? t.new2000.median / t.new2000_off.median : null;
let ok = equivalence !== "FAIL" && out.violations.length === 0;
if (has("--final")) ok &&= !only && !has("--quick") && passed === Object.keys(features).length && ratio <= 1.10;

fs.mkdirSync(path.dirname(report), { recursive: true });
fs.writeFileSync(report, JSON.stringify({ engineUrl, rounds, only: only ?? null, loadavg1: load1, seconds: (Date.now() - started) / 1000,
  adapter, browser: browser.version, timing: { ...t, disk2000: disk.timing, disk_load: disk.loadMs }, diskReused: disk.reused,
  newVsOff: ratio, equivalence, cases: out.results, nearTies: out.tiesTotal, features, violations: out.violations, errors: disk.errors, info: out.info }, null, 1));
console.log(`metric=repeat2000_ttft_ms:${ms(t.repeat2000)} disk2000_ttft_ms:${ms(disk.timing)} chat_ttft_ms:${ms(t.chat)} new2000_ttft_ms:${ms(t.new2000)} ` +
  `repeat512_ttft_ms:${ms(t.repeat512)} repeat3900_ttft_ms:${ms(t.repeat3900)} interleaved2000_ttft_ms:${ms(t.repeat2000_interleaved)} ` +
  `new_vs_off:${ratio ? ratio.toFixed(2) : "NA"} equivalence=${equivalence} features=${passed}/${Object.keys(features).length} ` +
  `violations=${out.violations.length} cases=${count(dev)} heldout=${count(held)}${has("--quick") ? " quick=1" : ""}${only ? ` partial=${only}` : ""}`);
process.exit(ok ? 0 : 1);

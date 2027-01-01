// Alternating same-session benchmark for all four (f16Activations, subgroupMatrix) prefill modes
// at 128 and 512 tokens (using bench/step2/workloads.json p128 and p512), reporting medians and min/max spread.
// Usage: node tools/bench-prefill-modes.mjs [--rounds 7] [--unsafe-webgpu]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { chromium } from "../bench/step2/node_modules/playwright-core/index.mjs";
import { CHROME } from "../bench/step2/lib/browser.mjs";
import { startServer } from "../bench/step2/lib/server.mjs";

const opt = (n, d) => { const i = process.argv.indexOf(n); return i > 0 ? process.argv[i + 1] : d; };
const rounds = Number(opt("--rounds", "7"));
const unsafeWebgpu = process.argv.includes("--unsafe-webgpu");
const modeFilter = opt("--modes", "ff,tf,ft,tt").split(",");

const ALL_MODES = [
  { key: "ff", label: "(false, false)", opts: { f16Activations: false, subgroupMatrix: false } },
  { key: "tf", label: "(true, false)", opts: { f16Activations: true, subgroupMatrix: false } },
  { key: "ft", label: "(false, true)", opts: { f16Activations: false, subgroupMatrix: true } },
  { key: "tt", label: "(true, true)", opts: { f16Activations: true, subgroupMatrix: true } },
];
const MODES = ALL_MODES.filter((m) => modeFilter.includes(m.key));

function summarize(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  const median = s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  return { median, min: s[0], max: s[s.length - 1], n: s.length };
}

console.log("=== Power state (pmset -g / -g batt) ===");
try {
  console.log(execFileSync("pmset", ["-g", "batt"], { encoding: "utf8" }).trim());
  const pm = execFileSync("pmset", ["-g"], { encoding: "utf8" });
  console.log(pm.split("\n").filter((l) => /lowpowermode|powermode|Battery|AC Power/i.test(l) || l.startsWith("System-wide")).join("\n"));
} catch {}
console.log(`=== Alternating benchmark: ${rounds} rounds, modes=${MODES.map((m) => m.key).join(",")}, unsafeWebgpu=${unsafeWebgpu} ===`);

const server = await startServer();
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-prefill-bench-"));
let context;
try {
  context = await chromium.launchPersistentContext(profile, {
    executablePath: CHROME,
    headless: true,
    channel: "chromium",
    args: [
      "--enable-gpu",
      "--use-angle=metal",
      ...(unsafeWebgpu ? ["--enable-unsafe-webgpu"] : []),
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
    ],
  });

  // Load each mode in its own page within the same browser session so we alternate
  // round-robin across modes in every round.
  const pages = {};
  const infos = {};
  let workloads;
  for (const m of MODES) {
    const page = await context.newPage();
    await page.goto(server.origin + "/repo/bench/step2/web/blank.html");
    const init = await page.evaluate(async (opts) => {
      const pulse = await import("/repo/pulse-wasm/js/pulse.js");
      const wl = (await (await fetch("/repo/bench/step2/workloads.json")).json())
        .filter((w) => w.name === "p128" || w.name === "p512");
      window.__engine = await pulse.load({
        wasmUrl: "/repo/build/step2/pulse.wasm",
        modelUrl: "/models/qwen2.5-0.5b-instruct-q4_0.gguf",
        tokenizerUrl: "/vocab/qwen2.5.tokenizer.json",
        kernelsUrl: "/repo/vein/kernels/manifest.json",
        cacheWeights: false,
        reuseKv: false,
        ...opts,
      });
      window.__wl = Object.fromEntries(wl.map((w) => [w.name, w]));
      return { info: window.__engine.info(), workloads: wl.map((w) => ({ name: w.name, len: w.promptIds.length })) };
    }, m.opts);
    pages[m.key] = page;
    infos[m.key] = init.info;
    workloads = init.workloads;
    console.log(`Loaded ${m.label}: prefillPath=${init.info.prefillPath}, f16Act=${init.info.f16Activations}, sm=${init.info.subgroupMatrix}`);
  }

  const measureOne = async (key, wName) => {
    await pages[key].bringToFront();
    return pages[key].evaluate(async (wName) => {
      const w = window.__wl[wName];
      const t0 = performance.now();
      let firstAt = 0;
      const out = await window.__engine.generate({
        messages: w.messages,
        maxTokens: 1,
        temperature: 0,
        ignoreEos: true,
        onToken: () => { if (!firstAt) firstAt = performance.now(); },
      });
      const ttftMs = (firstAt || performance.now()) - t0;
      return {
        promptTokens: out.stats.promptTokens,
        ttftMs,
        prefillTps: (out.stats.promptTokens * 1000) / ttftMs,
        selfPrefillMs: out.stats.prefillMs,
        selfTtftMs: out.stats.ttftMs,
      };
    }, wName);
  };

  // Post-load warm-up across all tabs (matches bench/step2 pairedSpeeds protocol)
  for (const w of workloads) {
    for (const m of MODES) await measureOne(m.key, w.name);
  }

  const samples = {};
  for (const m of MODES) samples[m.key] = { p128: [], p512: [] };

  // Alternate order across rounds (forward on even rounds, reverse on odd rounds) to cancel thermal drift.
  for (let r = 0; r < rounds; r++) {
    const order = r % 2 === 0 ? MODES : [...MODES].reverse();
    for (const w of workloads) {
      const line = [];
      for (const m of order) {
        const res = await measureOne(m.key, w.name);
        samples[m.key][w.name].push(res);
        line.push(`${m.key}=${res.ttftMs.toFixed(1)}ms`);
      }
      console.log(`  round ${r + 1}/${rounds} ${w.name}: ${line.join("  ")}`);
    }
  }

  for (const m of MODES) {
    await pages[m.key].evaluate(() => window.__engine.unload());
  }

  const base128 = summarize(samples.ff.p128.map((s) => s.prefillTps));
  const base512 = summarize(samples.ff.p512.map((s) => s.prefillTps));
  const baseT128 = summarize(samples.ff.p128.map((s) => s.ttftMs));
  const baseT512 = summarize(samples.ff.p512.map((s) => s.ttftMs));

  console.log("\n=== Results (median [min..max] across " + rounds + " alternating rounds) ===");
  for (const wName of ["p128", "p512"]) {
    const bTps = wName === "p128" ? base128 : base512;
    const bTtft = wName === "p128" ? baseT128 : baseT512;
    console.log(`\nWorkload: ${wName}`);
    for (const m of MODES) {
      const tps = summarize(samples[m.key][wName].map((s) => s.prefillTps));
      const ttft = summarize(samples[m.key][wName].map((s) => s.ttftMs));
      const pMs = summarize(samples[m.key][wName].map((s) => s.selfPrefillMs));
      const speedup = tps.median / bTps.median;
      const ttftRatio = ttft.median / bTtft.median;
      console.log(
        `  ${m.label.padEnd(15)} (${infos[m.key].prefillPath.padEnd(26)}) | ` +
        `prefill ${tps.median.toFixed(1).padStart(7)} [${tps.min.toFixed(1)}..${tps.max.toFixed(1)}] tok/s (${speedup.toFixed(3)}x) | ` +
        `TTFT ${ttft.median.toFixed(1).padStart(5)} [${ttft.min.toFixed(1)}..${ttft.max.toFixed(1)}] ms (${ttftRatio.toFixed(3)}x) | ` +
        `selfPrefill ${pMs.median.toFixed(1)} ms`
      );
    }
  }
} finally {
  await context?.close().catch(() => {});
  fs.rmSync(profile, { recursive: true, force: true });
  server.close();
}

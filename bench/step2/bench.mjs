#!/usr/bin/env node
// Drives the benchmark. node bench.mjs [--tools mock,webllm,transformersjs,llama,plasma] [--runs 5] [--safari] [--engine URL] [--out DIR]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";
import { transformSync } from "esbuild";
import { startServer, REPO, MODELS } from "./lib/server.mjs";
import { launch, adapterInfo } from "./lib/browser.mjs";
import { browserPid, sampleMemory } from "./lib/memory.mjs";

const opt = (n, d) => { const i = process.argv.indexOf(n); return i > 0 ? process.argv[i + 1] : d; };
const tools = opt("--tools", "webllm,transformersjs,llama").split(",");
const runs = Number(opt("--runs", "5"));
const engine = opt("--engine", "");
// Outputs stay out of the locked folders: every run writes new numbers.
const outDir = opt("--out", path.join(REPO, "build/step2/results"));
const safari = process.argv.includes("--safari");
if (runs < 5) console.log("note: fewer than 5 runs; do not report these numbers");

export function stats(values) {
  const v = values.filter((x) => x != null && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const mid = v.length >> 1;
  return { median: v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2, min: v[0], max: v.at(-1), n: v.length };
}

function download(log) {
  // Bytes served: a file read in ranges counts what was sent; one sent again counts once.
  const files = new Map();
  for (const e of log) files.set(e.path, { file: e.file, served: (files.get(e.path)?.served || 0) + e.bytes });
  const sum = { weightsBytes: 0, tokenizerAndConfigBytes: 0, engineBytes: 0, engineGzipBytes: 0, engineFiles: [] };
  for (const [url, { file, served }] of files) {
    if (/^\/repo\/bench\/step2\/(web|lib|workloads)/.test(url) || url === "/repo/bench/step2/bench.js") continue; // the harness itself
    const size = Math.min(served, fs.statSync(file).size);
    if (/\.(bin|onnx|gguf)$/.test(url)) sum.weightsBytes += size;
    else if (/^\/(models|vocab)\//.test(url) && !url.endsWith(".wasm")) sum.tokenizerAndConfigBytes += size;
    else {
      sum.engineBytes += size;
      // every tool's JavaScript is minified the same way first: libraries ship builds of differing tightness
      let body = fs.readFileSync(file);
      if (/\.m?js$/.test(url)) body = Buffer.from(transformSync(body.toString("utf8"), { minify: true, legalComments: "none", format: "esm" }).code);
      sum.engineGzipBytes += zlib.gzipSync(body, { level: 9 }).length;
      sum.engineFiles.push(url);
    }
  }
  return sum;
}

function summarise(samples) {
  const by = {};
  for (const s of samples) (by[s.workload] ||= []).push(s);
  const out = {};
  for (const [w, l] of Object.entries(by))
    out[w] = { promptTokens: l[0].promptTokens, newTokens: l[0].newTokens,
      decodeTps: stats(l.map((s) => s.decodeTps)), ttftMs: stats(l.map((s) => s.ttftMs)), prefillTps: stats(l.map((s) => s.prefillTps)),
      selfDecodeTps: stats(l.map((s) => s.self?.decodeTps)), selfTtftMs: stats(l.map((s) => s.self?.ttftMs)), selfPrefillTps: stats(l.map((s) => s.self?.prefillTps)),
      textSample: l[0].text };
  return out;
}

const BROWSER = (v) => `Chromium ${v} (Playwright chromium-1254, headless, full build)`;

// The flags the running browser really has, so a report cannot hide an unsafe one.
function chromiumFlags(pid) {
  const cmd = execFileSync("ps", ["-ww", "-o", "command=", "-p", String(pid)], { encoding: "utf8" });
  return cmd.split(/ (?=--)/).slice(1).map((x) => x.trim()).filter((x) => !x.startsWith("--user-data-dir"));
}

const openSession = (page, tool) => page.evaluate(async ({ tool, engine }) => {
  window.s = await (await import("/repo/bench/step2/web/bench.js")).session(tool, { engine });
  return { loadMs: s.loadMs, readyMs: s.readyMs, sanity: s.sanity, info: s.info, names: s.workloads.map((w) => w.name) };
}, { tool, engine });

// Each tool alone, a new browser and empty profile per load, tools taking turns. The last session of each tool
// also runs the workloads alone while memory is sampled.
async function soloSessions(list) {
  const out = Object.fromEntries(list.map((t) => [t, { loads: [], ready: [] }]));
  for (let i = 0; i < runs; i++)
    for (const tool of i % 2 ? [...list].reverse() : list) {
      const o = out[tool];
      if (o.error) continue;
      const server = await startServer();
      let b;
      try {
        b = await launch();
        await b.page.goto(server.origin + "/repo/bench/step2/web/bench.html");
        const adapter = await adapterInfo(b.page);
        const pid = browserPid(b.profile);
        const last = i === runs - 1;
        let base, mem;
        if (last) { const m = sampleMemory(pid); await new Promise((r) => setTimeout(r, 1000)); base = await m.stop(); mem = sampleMemory(pid); }
        const l = await openSession(b.page, tool);
        o.loads.push(l.loadMs); o.ready.push(l.readyMs);
        console.log(`${tool} cold load ${i + 1}/${runs}: ${l.loadMs.toFixed(0)} ms, ready ${l.readyMs.toFixed(0)} ms`);
        if (!last) continue;
        const samples = await b.page.evaluate(async (runs) => (await import("/repo/bench/step2/web/bench.js")).speeds(window.s, { runs }), runs);
        const memory = await mem.stop();
        await b.page.evaluate(() => window.s.unload());
        Object.assign(o, { browser: BROWSER(b.version), flags: chromiumFlags(pid), adapter, info: l.info, sanity: l.sanity,
          memory: { ...memory, blankPageMB: base.peakMB }, download: download(server.log), soloWorkloads: summarise(samples), soloSamples: samples });
      } catch (e) {
        o.error = String(e?.message || e);
      } finally {
        await b?.close();
        server.close();
      }
    }
  return out;
}

// Speed: one browser, one tab per tool, every tool loaded; samples alternate between the tools.
async function pairedSpeeds(list) {
  const server = await startServer();
  const b = await launch();
  try {
    const pages = {}, samples = {};
    let names;
    for (const tool of list) {
      pages[tool] = await b.context.newPage();
      await pages[tool].goto(server.origin + "/repo/bench/step2/web/bench.html");
      await adapterInfo(pages[tool]);
      ({ names } = await openSession(pages[tool], tool));
      samples[tool] = [];
    }
    const measure = async (tool, w) => {
      await pages[tool].bringToFront();
      return pages[tool].evaluate((w) => window.s.measure(window.s.workloads[w]), w);
    };
    const loadStart = os.loadavg();
    for (let w = 0; w < names.length; w++) for (const tool of list) await measure(tool, w); // warm-up
    for (let i = 0; i < runs; i++)
      for (let w = 0; w < names.length; w++)
        for (const tool of (i + w) % 2 ? [...list].reverse() : list) {
          const r = await measure(tool, w);
          samples[tool].push({ ...r, round: i });
          console.log(`round ${i + 1}/${runs} ${names[w]} ${tool}: ${r.decodeTps.toFixed(1)} tok/s, ttft ${r.ttftMs.toFixed(0)} ms`);
        }
    for (const tool of list) await pages[tool].evaluate(() => window.s.unload());
    return { samples, loadAverage: { start: loadStart, end: os.loadavg() } };
  } finally {
    await b.close();
    server.close();
  }
}

async function browserTools(list) {
  const loadStart = os.loadavg();
  const solo = await soloSessions(list);
  const good = list.filter((t) => !solo[t].error);
  const paired = await pairedSpeeds(good);
  return list.map((tool) => {
    const { loads, ready, ...rest } = solo[tool];
    if (rest.error) return { tool, error: rest.error };
    return { tool, ...rest, loadMs: stats(loads), readyMs: stats(ready), workloads: summarise(paired.samples[tool]), samples: paired.samples[tool],
      loadAverage: paired.loadAverage, soloLoadAverage: { start: loadStart } };
  });
}

async function safariTool(tool) {
  let done;
  const got = new Promise((ok) => (done = ok));
  const server = await startServer({ onResult: done });
  const url = `${server.origin}/repo/bench/step2/web/bench.html?tool=${tool}&runs=${runs}&auto=1&post=1${engine ? "&engine=" + encodeURIComponent(engine) : ""}`;
  execFileSync("open", ["-a", "Safari", url]);
  console.log(`Safari: waiting for ${tool} (keep the window in front)`);
  const out = await Promise.race([got, new Promise((_, no) => setTimeout(() => no(new Error("Safari did not report in 9 minutes")), 540000).unref())]);
  const dl = download(server.log);
  server.close();
  if (out.error) throw new Error(out.error);
  const version = execFileSync("defaults", ["read", "/Applications/Safari.app/Contents/Info", "CFBundleShortVersionString"], { encoding: "utf8" }).trim();
  return { tool, browser: `Safari ${version}`, info: out.info, download: dl, memory: null, loadMs: stats([out.loadMs]), readyMs: stats([out.readyMs]),
    workloads: summarise(out.samples), samples: out.samples };
}

function llamaNative() {
  const bin = path.join(REPO, "build/d/ref_llama");
  const gguf = path.join(MODELS, "qwen2.5-0.5b-instruct-q4_0.gguf");
  const work = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-d-llama-"));
  const workloads = JSON.parse(fs.readFileSync(path.join(REPO, "bench/step2/workloads.json")));
  const lines = [];
  for (let i = 0; i <= runs; i++) // round 0 is the warm-up
    for (const w of workloads) lines.push([`${w.name}-${i}`, w.maxTokens, 1, ...w.promptIds].join(" "));
  const req = path.join(work, "req.txt");
  fs.writeFileSync(req, lines.join("\n") + "\n");
  const out = execFileSync(bin, [gguf, "metal", req, work], { encoding: "utf8", maxBuffer: 1 << 26 });
  const samples = out.trim().split("\n").map(JSON.parse).filter((r) => !r.name.endsWith("-0")).map((r) => {
    const ttftMs = r.t[0];
    return { workload: r.name.replace(/-\d+$/, ""), promptTokens: r.promptTokens, newTokens: r.ids.length, ttftMs,
      decodeTps: ((r.t.length - 1) * 1000) / (r.t.at(-1) - r.t[0]), prefillTps: (r.promptTokens * 1000) / ttftMs };
  });
  const bench = JSON.parse(execFileSync("llama-bench", ["-m", gguf, "-p", "128,512", "-n", "128", "-r", String(runs), "-o", "json"],
    { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }));
  fs.rmSync(work, { recursive: true, force: true });
  return { tool: "llama.cpp Metal (native, same GGUF)", browser: null, info: { build: bench[0]?.build_number, commit: bench[0]?.build_commit },
    workloads: summarise(samples), samples, llamaBench: bench.map((b) => ({ nPrompt: b.n_prompt, nGen: b.n_gen, avgTps: b.avg_ts, stddevTps: b.stddev_ts })) };
}

const sh = (c, a) => execFileSync(c, a, { encoding: "utf8" }).trim();
const report = { date: new Date().toISOString(), runs, provisional: os.loadavg()[0] > 2,
  machine: { chip: sh("sysctl", ["-n", "machdep.cpu.brand_string"]), memoryGB: os.totalmem() / 2 ** 30, os: "macOS " + sh("sw_vers", ["-productVersion"]) },
  commit: sh("git", ["-C", REPO, "rev-parse", "--short", "HEAD"]), results: [] };
let failed = 0;
const add = (r) => {
  report.results.push(r);
  if (r.error) { failed++; console.error(`${r.tool} FAILED: ${r.error}`); }
  else console.log(`${r.tool}: p128 decode ${r.workloads.p128.decodeTps.median.toFixed(1)} tok/s`);
};
const inBrowser = safari ? [] : tools.filter((t) => t !== "llama");
if (inBrowser.length) for (const r of await browserTools(inBrowser)) add(r);
for (const tool of tools.filter((t) => !inBrowser.includes(t))) {
  const loadStart = os.loadavg();
  try {
    const r = tool === "llama" ? llamaNative() : await safariTool(tool);
    add({ ...r, loadAverage: { start: loadStart, end: os.loadavg() } });
  } catch (e) {
    add({ tool, error: String(e?.message || e) });
  }
}
fs.mkdirSync(outDir, { recursive: true });
const name = safari ? "report-safari" : "report";
fs.writeFileSync(path.join(outDir, name + ".json"), JSON.stringify(report, null, 1) + "\n");
execFileSync("node", [path.join(REPO, "bench/step2/report.mjs"), path.join(outDir, name + ".json")], { stdio: "inherit" });
process.exit(failed ? 1 : 0);

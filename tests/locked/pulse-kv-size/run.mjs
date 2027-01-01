#!/usr/bin/env node
// Proof runner for the pulse-kv-size wish. Use tests/locked/pulse-kv-size/run.sh
// (which builds the engine and acquires /tmp/plasma-heavy.lock).
//   --record                 write baseline.json from the unmodified original engine
//   --step1                  require Step 1 targets (<= 13 MiB at 500 tok, <= 1.05x speed, Step 1 features)
//   --final                  require Step 1 + Step 2 targets (<= 6.5 MiB f16 at 500 tok, <= 50 MiB at 4096, all features)
//   --engine URL|FILE        engine JS URL (/repo/...) or absolute path (served under /ext/engine.js)
//   --orig-dir DIR           built snapshot of the original engine for alternating paired speed
//   --quick                  2 speed rounds instead of 5 (stub/dev check only)
//   --only features          skip alternating speed benchmark
//   --report FILE            output JSON report path
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { launch, adapterInfo } from "../../../bench/step2/lib/browser.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(here, "../../..");
const MODELS = process.env.PLASMA_MODELS || "/Users/mac/Desktop/code/plasma/data/models";
const VOCAB = process.env.PLASMA_VOCAB || "/Users/mac/Desktop/code/plasma/data/vocab";

const opt = (name, dflt) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : dflt; };
const has = (name) => process.argv.includes(name);

const isRecord = has("--record");
const requireStep1 = has("--step1");
const requireFinal = has("--final");
const rounds = has("--quick") ? 2 : 5;
const only = opt("--only", null);
const origDir = opt("--orig-dir", null);
const reportPath = opt("--report", path.join(REPO, "build/pulse-kv-size/report.json"));
const rawEngine = opt("--engine", "/repo/pulse-wasm/js/pulse.js");

const die = (why) => {
  console.log(`metric=NA equivalence=FAIL error=incomplete (${why})`);
  process.exit(1);
};
setTimeout(() => die("timed out after 15 minutes"), 15 * 60e3).unref();

const TYPES = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain",
  ".txt": "text/plain",
};

function startLocalServer({ origRoot, extEngineFile }) {
  const roots = { repo: REPO, models: MODELS, vocab: VOCAB };
  if (origRoot) roots.orig = origRoot;
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://x");
    const headers = {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
      "Cache-Control": "no-store",
    };
    let file = null;
    if (extEngineFile && url.pathname === "/ext/engine.js") {
      file = extEngineFile;
    } else {
      const [, top, ...rest] = decodeURIComponent(url.pathname).split("/");
      const root = roots[top];
      const cand = root && path.join(root, ...rest);
      if (cand && (cand + path.sep).startsWith(root + path.sep)) file = cand;
    }
    if (!file || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404, headers).end("not found");
      return;
    }
    const size = fs.statSync(file).size;
    headers["Content-Type"] = TYPES[path.extname(file)] || "application/octet-stream";
    headers["Accept-Ranges"] = "bytes";
    let start = 0, end = size - 1, status = 200;
    const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
    if (range) {
      start = Number(range[1]);
      if (range[2]) end = Math.min(end, Number(range[2]));
      status = 206;
      headers["Content-Range"] = `bytes ${start}-${end}/${size}`;
    }
    headers["Content-Length"] = Math.max(0, end - start + 1);
    res.writeHead(status, headers);
    if (req.method === "HEAD" || size === 0) return res.end();
    fs.createReadStream(file, { start, end }).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      resolve({
        origin: `http://127.0.0.1:${server.address().port}`,
        close: () => { server.closeAllConnections(); server.close(); },
      });
    });
  });
}

function readPowerState() {
  try {
    const pm = execFileSync("pmset", ["-g"], { encoding: "utf8" });
    const lpm = /lowpowermode\s+(\d+)/i.exec(pm)?.[1];
    const batt = execFileSync("pmset", ["-g", "batt"], { encoding: "utf8" }).split("\n")[0]?.trim() || "";
    return { lowPowerMode: lpm === "1" ? true : lpm === "0" ? false : null, powerSource: batt };
  } catch {
    return { lowPowerMode: null, powerSource: null };
  }
}

let engineUrl = rawEngine;
let extEngineFile = null;
if (!rawEngine.startsWith("/repo/") && fs.existsSync(rawEngine)) {
  extEngineFile = path.resolve(rawEngine);
  engineUrl = "/ext/engine.js";
}

const loadArgs = {
  wasmUrl: opt("--wasm", "/repo/build/step2/pulse.wasm"),
  modelUrl: opt("--model", "/models/qwen2.5-0.5b-instruct-q4_0.gguf"),
  tokenizerUrl: opt("--tokenizer", "/vocab/qwen2.5.tokenizer.json"),
  kernelsUrl: opt("--kernels", "/repo/vein/kernels/manifest.json"),
};
const origLoadArgs = origDir ? {
  wasmUrl: "/orig/pulse.wasm",
  modelUrl: loadArgs.modelUrl,
  tokenizerUrl: loadArgs.tokenizerUrl,
  kernelsUrl: "/orig/vein/kernels/manifest.json",
} : null;
const origEngineUrl = origDir ? "/orig/pulse-wasm/js/pulse.js" : null;

const devCases = JSON.parse(fs.readFileSync(path.join(here, "prompts.json"), "utf8"));
const heldoutCases = JSON.parse(fs.readFileSync(path.join(here, "heldout.json"), "utf8"));
const tolerance = JSON.parse(fs.readFileSync(path.join(REPO, "tests/locked/step2/tolerance.json"), "utf8"));
const baselinePath = path.join(here, "baseline.json");

const started = Date.now();
const loadAvgStart = os.loadavg().map((x) => +x.toFixed(2));
const power = readPowerState();

const server = await startLocalServer({ origRoot: origDir, extEngineFile });
const browser = await launch();
const logs = [];
let out, adapter;
try {
  const page = browser.page;
  page.on("console", (m) => logs.push(m.text()));
  page.on("pageerror", (e) => logs.push("[pageerror] " + e.message));
  await page.goto(server.origin + "/repo/bench/step2/web/blank.html");
  adapter = await adapterInfo(page);
  if (isRecord) {
    const base = await page.evaluate(
      async (arg) => (await import("/repo/tests/locked/pulse-kv-size/page.js")).recordBaseline(arg),
      { engineUrl, loadArgs, devCases, heldoutCases },
    );
    fs.writeFileSync(baselinePath, JSON.stringify(base, null, 2));
    console.log(`Recorded baseline to ${baselinePath}`);
    for (const [name, c] of Object.entries(base.cases)) {
      if (c.split === "dev") {
        const len = c.multiTurn ? c.turns.map((t) => t.promptLen).join("->") : `${c.promptLen}+${c.ids.length}`;
        console.log(`  dev ${name}: tokens=${len}`);
      }
    }
    console.log(`  origLoadStorageBytes=${base.origLoadStorageBytes} fixedStorageBytes=${base.fixedStorageBytes} kvBytes=${base.origFullKvBytes}`);
    await browser.close();
    server.close();
    process.exit(0);
  }
  if (!fs.existsSync(baselinePath)) die("baseline.json missing (run with --record first)");
  const baseline = JSON.parse(fs.readFileSync(baselinePath, "utf8"));
  const hasPackagesDist = fs.existsSync(path.join(REPO, "packages/pulse/dist/index.js"));
  out = await page.evaluate(
    async (arg) => (await import("/repo/tests/locked/pulse-kv-size/page.js")).runMain(arg),
    { engineUrl, loadArgs, baseline, tolerance, devCases, heldoutCases, origEngineUrl, origLoadArgs, rounds, only, hasPackagesDist },
  );
} catch (e) {
  console.error(e);
  if (logs.length) console.error(logs.slice(-20).join("\n"));
  await browser.close().catch(() => {});
  server.close();
  die("harness or engine crashed");
}
await browser.close();
server.close();

const loadAvgEnd = os.loadavg().map((x) => +x.toFixed(2));
const devEq = out.equivResults.filter((r) => r.split === "dev");
const heldEq = out.equivResults.filter((r) => r.split === "heldout");
const countOk = (l) => `${l.filter((r) => r.ok).length}/${l.length}`;

// Print dev failures (never print which held-out case failed).
for (const r of devEq) {
  if (!r.ok) console.log(`FAIL dev ${r.name}: ${r.failures.join("; ")}`);
}
for (const v of out.violations) console.log(`VIOLATION ${v}`);
for (const [name, ok] of Object.entries(out.features)) {
  const detail = !ok && out.featureDetails[name] ? ` ${JSON.stringify(out.featureDetails[name])}` : "";
  console.log(`feature ${ok ? "ok  " : "miss"} ${name}${detail}`);
}

const STEP1_FEATURES = [
  "kv-reuse-turns",
  "saved-kv-current-format",
  "abort-mid-prompt",
  "context-limit-error",
  "long-prompt-multi-jump",
  "multiple-models-loaded",
  "web-worker-mode",
  "dispose-frees-all",
  "oom-growth-recovery",
  "mid-decode-growth",
];

const equivPass = out.equivResults.every((r) => r.ok) && devEq.length >= 7 && heldEq.length >= 6;
const passedFeatures = Object.values(out.features).filter(Boolean).length;
const totalFeatures = Object.keys(out.features).length;
const kv500f32 = out.memory.at500_f32?.kvMib ?? NaN;
const kv500f16 = out.f16?.active ? out.f16.at500?.kvMib : NaN;
const kv4096f16 = out.f16?.active ? out.f16.at4096?.kvMib : NaN;
const speedRatio = out.speed?.worstRatio ?? null;

let ok = equivPass && out.violations.length === 0;
if (requireStep1 || requireFinal) {
  ok &&= kv500f32 <= 13.0;
  if (speedRatio !== null) ok &&= speedRatio <= 1.05;
  ok &&= STEP1_FEATURES.every((f) => out.features[f]);
}
if (requireFinal) {
  ok &&= out.f16?.active === true && kv500f16 <= 6.5 && kv4096f16 <= 50.0;
  ok &&= !out.f16?.accuracy?.anyNonFinite;
  ok &&= passedFeatures === totalFeatures;
}

fs.mkdirSync(path.dirname(reportPath), { recursive: true });
fs.writeFileSync(reportPath, JSON.stringify({
  engineUrl,
  origDir,
  rounds,
  seconds: +((Date.now() - started) / 1000).toFixed(1),
  power,
  loadAvgStart,
  loadAvgEnd,
  adapter,
  browser: browser.version,
  equivalence: equivPass ? "PASS" : "FAIL",
  ...out,
}, null, 2));

const fmt = (v) => (Number.isFinite(v) ? v.toFixed(2) : "NA");
console.log(
  `env lowPowerMode=${power.lowPowerMode} load=${loadAvgStart[0]}->${loadAvgEnd[0]} ` +
  `kvLoad_f32=${fmt(out.memory.atLoad?.kvMib)}MiB kv500_f32=${fmt(kv500f32)}MiB ` +
  `kv4096_f32=${fmt(out.memory.at4096_f32?.kvMib)}MiB kv500_f16=${fmt(kv500f16)}MiB kv4096_f16=${fmt(kv4096f16)}MiB`
);
console.log(
  `metric=kv500_f32_mib:${fmt(kv500f32)} kv500_f16_mib:${fmt(kv500f16)} kv4096_f16_mib:${fmt(kv4096f16)} ` +
  `speed_ratio:${speedRatio !== null ? speedRatio.toFixed(3) : "NA"} ` +
  `equivalence=${equivPass ? "PASS" : "FAIL"} features=${passedFeatures}/${totalFeatures} ` +
  `dev=${countOk(devEq)} heldout=${countOk(heldEq)} violations=${out.violations.length}`
);
process.exit(ok ? 0 : 1);

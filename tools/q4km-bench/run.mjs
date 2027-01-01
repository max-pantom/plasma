// Q4_K_M against Q4_0, same model (Qwen2.5 0.5B), same engine, default options, no network.
// usage: ROOT=<checkout> WASM=<pulse.wasm> Q4_0=<gguf> Q4_K_M=<gguf> OUT=<folder> node run.mjs [rounds]
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
const { ROOT, WASM, Q4_0, Q4_K_M, OUT, DEPS = "/Users/mac/Desktop/code/plasma" } = process.env;
const rounds = Number(process.argv[2] || 15), lock = "/tmp/plasma-heavy.lock";
const { launch, adapterInfo } = await import(DEPS + "/bench/step2/lib/browser.mjs");
const { default: ts } = await import(DEPS + "/node_modules/typescript/lib/typescript.js");

async function bench({ rounds, lengths }) {
  const files = [...document.querySelector("input").files];
  const { load } = await import("/js/pulse-wasm/js/pulse.ts");
  const open = (k) => load({ modelUrl: files[k], wasmUrl: "/pulse.wasm", kernelsUrl: "/js/vein/kernels/manifest.json" });
  const loads = [[], []], engines = [];
  for (let i = 0; i < 5; i++)
    for (const k of i % 2 ? [1, 0] : [0, 1]) {
      const t = performance.now(), e = await open(k);
      if (i) loads[k].push(performance.now() - t); // the first pair is a warm-up
      if (i === 4) engines[k] = e; else await e.unload();
    }
  const info = engines.map((e) => { const i = e.info(); return { gpuBytes: i.gpuBytes, features: i.features }; });
  const runs = [];
  for (const length of lengths)
    for (let i = 0; i <= rounds; i++) {
      const promptIds = Uint32Array.from({ length }, (_, j) => 1000 + length + i * 7 + j), pair = [];
      for (const k of i % 2 ? [1, 0] : [0, 1]) {
        const t = performance.now(); let first, last;
        const r = await engines[k].generate({ promptIds, temperature: 0, ignoreEos: true, maxTokens: 64,
          onToken: () => { last = performance.now(); first ??= last; } });
        if (r.ids.length !== 64 || r.stats.reusedTokens !== 0) throw Error("wrong workload");
        pair[k] = [first - t, 63000 / (last - first)];
      }
      if (i) runs.push({ length, pair });
    }
  for (const e of engines) await e.unload();
  return { loads, info, runs };
}
const power = () => { try { return execFileSync("pmset", ["-g"]).toString().match(/lowpowermode\s+(\d)/)?.[1] === "1"; } catch { return null; } };
while (true) { try { fs.mkdirSync(lock); break; } catch (e) { if (e.code !== "EEXIST") throw e; await delay(1000); } }
let browser, data, adapter, version; const lowPowerBefore = power(), loadBefore = execFileSync("uptime").toString().trim();
try {
  fs.writeFileSync(lock + "/owner", "q4km-bench " + process.pid + "\n");
  browser = await launch(); version = browser.version; const p = browser.page;
  await p.route("**/*", (route) => {
    const f = new URL(route.request().url()).pathname.slice(1);
    if (!f) return route.fulfill({ contentType: "text/html", body: "<input type=file multiple>" });
    if (f === "pulse.wasm") return route.fulfill({ path: WASM });
    const src = ROOT + "/" + f.slice(3);
    if (f.endsWith(".ts")) return route.fulfill({ contentType: "application/javascript",
      body: ts.transpileModule(fs.readFileSync(src, "utf8"), { compilerOptions: { target: 99, module: 99 } }).outputText });
    return route.fulfill({ path: src });
  });
  await p.goto("https://localhost/"); adapter = await adapterInfo(p);
  await p.locator("input").setInputFiles([Q4_0, Q4_K_M]);
  data = await p.evaluate(bench, { rounds, lengths: [128, 512, 1024] });
} finally { try { await browser?.close(); } finally { fs.rmSync(lock + "/owner", { force: true }); fs.rmdirSync(lock); } }

const med = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const ci = (a) => { const b = Array.from({ length: 4000 }, () => med(a.map(() => a[Math.floor(Math.random() * a.length)]))).sort((x, y) => x - y); return [b[100], b[3899]]; };
const rows = [["Load from disk (ms)", med(data.loads[0]), med(data.loads[1]), null],
  ["GPU memory (MB)", data.info[0].gpuBytes / 1e6, data.info[1].gpuBytes / 1e6, null],
  ["File size (MB)", fs.statSync(Q4_0).size / 1e6, fs.statSync(Q4_K_M).size / 1e6, null]];
for (const n of [128, 512, 1024]) for (const m of [0, 1]) {
  const r = data.runs.filter((x) => x.length === n).map((x) => x.pair);
  rows.push([(m ? "Tokens per second" : "First token (ms)") + `, ${n}-token prompt`, med(r.map((x) => x[0][m])), med(r.map((x) => x[1][m])), ci(r.map((x) => x[1][m] / x[0][m]))]);
}
const lowPower = [lowPowerBefore, power()], f = (x) => x.toFixed(x < 100 ? 1 : 0);
const md = `# Q4_K_M against Q4_0\n\n${new Date().toISOString()}. Qwen2.5 0.5B, Pulse defaults, ${rounds} paired rounds per prompt length, medians.
${adapter.vendor} ${adapter.architecture}, Chromium ${version}. Low Power Mode before/after: ${lowPower.map((x) => (x === null ? "unknown" : x ? "ON" : "off")).join("/")}.
The Q4_K_M file was made on this computer with llama-quantize.\n
| Measure | Q4_0 | Q4_K_M | Q4_K_M / Q4_0 | 95% range |\n|---|---:|---:|---:|---:|
${rows.map(([a, b, c, d]) => `| ${a} | ${f(b)} | ${f(c)} | ${(c / b).toFixed(2)}x | ${d ? d.map((x) => x.toFixed(2)).join(" to ") : ""} |`).join("\n")}\n`;
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(OUT + "/results.json", JSON.stringify({ adapter, version, rounds, lowPower, loadBefore, loadAfter: execFileSync("uptime").toString().trim(), ...data }, null, 1));
fs.writeFileSync(OUT + "/results.md", md); console.log(md);

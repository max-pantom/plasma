import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createReadStream } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";
import { extname, join, resolve, sep } from "node:path";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const build = join(root, "build");
const data = process.env.PULSE_DATA ?? join(homedir(), "Desktop/code/plasma/data");
const model = process.env.PULSE_MODEL ?? join(data, "models/qwen2.5-0.5b-instruct-q4_0.gguf");
const dist = join(root, "demo-pulse/dist");
const chrome = process.env.PULSE_CHROMIUM ?? join(homedir(),
  "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64",
  "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");

async function verifyDist() {
  let distKernels;
  try {
    distKernels = (await readdir(join(dist, "vein/kernels"))).sort();
  } catch {
    throw Error("demo-pulse/dist is missing or incomplete; run tests/unit/pulse/run.sh or scripts/deploy-pulse-demo.sh --build-only");
  }
  const srcWgsl = (await readdir(join(root, "vein/kernels"))).filter(name => name.endsWith(".wgsl")).sort();
  assert(srcWgsl.length > 0, "No .wgsl files found in vein/kernels");
  const expectedKernels = ["manifest.json", ...srcWgsl].sort();
  const missing = expectedKernels.filter(name => !distKernels.includes(name));
  const extra = distKernels.filter(name => !expectedKernels.includes(name));
  if (missing.length || extra.length) {
    throw Error(
      "demo-pulse/dist/vein/kernels does not match sources" +
      (missing.length ? ` (missing: ${missing.join(", ")})` : "") +
      (extra.length ? ` (extra: ${extra.join(", ")})` : ""),
    );
  }
  for (const rel of ["pulse-wasm/js/pulse.js", "vein/js/capillary.js", ...expectedKernels.map(name => join("vein/kernels", name))]) {
    const src = await readFile(join(root, rel));
    let built;
    try { built = await readFile(join(dist, rel)); }
    catch { throw Error(`Missing built file demo-pulse/dist/${rel}; run scripts/deploy-pulse-demo.sh --build-only`); }
    assert(src.equals(built), `Served demo-pulse/dist/${rel} differs from source ${rel}; rebuild with scripts/deploy-pulse-demo.sh --build-only`);
  }
  let wasm;
  try { wasm = await stat(join(dist, "pulse.wasm")); }
  catch { throw Error("Missing built file demo-pulse/dist/pulse.wasm; run scripts/deploy-pulse-demo.sh --build-only"); }
  assert(wasm.size > 0, "demo-pulse/dist/pulse.wasm is empty");
}

// CPU fixtures: 8-bit output in pulse-reference, tied in pulse-reference-tied.
const fixtures = ["pulse-reference", "pulse-reference-tied"];
if (process.argv.includes("--full")) {
  for (const name of fixtures) {
    try { await stat(join(build, name, "cases.json")); }
    catch {
      throw Error(
        `Missing build/${name}/cases.json for --full. ` +
        "Generate it by running: tests/unit/pulse/run.sh --reference",
      );
    }
  }
}
await verifyDist();
await mkdir(build, { recursive: true });
const profile = await mkdtemp(join(build, "pulse-chromium-"));
const csp = /Content-Security-Policy: (.+)/.exec(await readFile(join(dist, "_headers"), "utf8"))?.[1];
assert(csp, "demo-pulse/dist/_headers has no Content-Security-Policy");
let modelRequests = 0;
const server = createServer(async (request, response) => {
  const path = new URL(request.url, "http://localhost").pathname;
  const fixture = path.startsWith("/reference/") ? fixtures[0]
    : path.startsWith("/reference-tied/") ? fixtures[1] : undefined;
  const base = fixture ? join(build, fixture) : dist;
  if (path === "/model.gguf") modelRequests++;
  const file = path === "/model.gguf" ? model : resolve(base, "." + path.replace(/^\/reference(-tied)?/, ""));
  if (file !== model && !file.startsWith(base + sep)) {
    response.writeHead(403).end();
    return;
  }
  try {
    const size = (await stat(file)).size;
    const types = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2" };
    const headers = { "Content-Type": types[extname(file)] ?? "application/octet-stream" };
    // Serve the page under the policy it is deployed with.
    if (extname(file) === ".html" && csp) headers["Content-Security-Policy"] = csp;
    // The default (tied) load asks for byte ranges of the model.
    const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.range ?? "");
    const start = range ? Number(range[1]) : 0, end = range ? Math.min(size - 1, Number(range[2])) : size - 1;
    if (range) headers["Content-Range"] = `bytes ${start}-${end}/${size}`;
    headers["Content-Length"] = end - start + 1;
    response.writeHead(range ? 206 : 200, headers);
    createReadStream(file, { start, end }).pipe(response);
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const child = spawn(chrome, ["--headless", "--enable-gpu", "--disable-software-rasterizer",
  "--remote-debugging-port=0", "--window-size=1280,1000", `--user-data-dir=${profile}`, "about:blank"],
{ stdio: ["ignore", "ignore", "pipe"] });
let log = "";
child.stderr.on("data", chunk => { log = (log + chunk).slice(-5000); });
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
let socket;
const deadline = setTimeout(() => child.kill("SIGKILL"), 480_000); // two variants
try {
  let target;
  for (let i = 0; i < 200 && !target; i++) {
    if (child.exitCode !== null) throw Error(log);
    try {
      const port = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0];
      target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === "page");
    } catch {}
    if (!target) await wait(100);
  }
  assert(target, log);
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let id = 0;
  const pending = new Map();
  socket.onclose = () => {
    for (const { reject } of pending.values()) reject(Error(`Chromium disconnected\n${log}`));
  };
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) reject(Error(m.error.message));
      else resolve(m.result);
    } else if (m.method === "Runtime.consoleAPICalled") {
      console.log(...m.params.args.map(a => a.value ?? a.description));
    }
  };
  function call(method, params = {}) {
    return new Promise((resolve, reject) => {
      pending.set(++id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const result = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  }
  console.log((await call("Browser.getVersion")).product, "unsafe WebGPU flag omitted");
  await call("Runtime.enable");
  await call("Page.enable");
  const demo = process.argv.includes("--demo");
  if (demo || !process.argv.includes("--full")) console.log("No CPU comparison was run.");
  if (demo) {
    // Exercise the staged page with the verified local copy of the same GGUF.
    await call("Page.addScriptToEvaluateOnNewDocument", { source: `
      const originalFetch = window.fetch;
      window.fetch = (url, options) => {
        if (!String(url).startsWith("https://huggingface.co/Qwen/")) return originalFetch(url, options);
        if (sessionStorage.getItem("pulse-test-offline")) return Promise.reject(Error("Model network access disabled"));
        return originalFetch(location.origin + "/model.gguf", options);
      };
    ` });
  }
  await call("Page.navigate", { url: origin + "/index.html" + (demo ? "" : "?mock=1") });
  for (let i = 0; i < 200; i++) {
    if (await evaluate(`location.origin === "${origin}" && !!document.getElementById("send")`)) break;
    await wait(100);
  }
  if (demo) {
    // Nothing may be downloaded without a click.
    for (let i = 0; i < 300; i++) {
      if (await evaluate('!!document.getElementById("load-btn") && !document.getElementById("load-btn").hidden')) break;
      await wait(100);
    }
    await wait(1500);
    assert.equal(modelRequests, 0, "The page requested the model before anyone asked for it");
    assert.equal(await evaluate('document.getElementById("send").disabled'), true);
    assert.match(await evaluate('document.getElementById("load-btn").textContent'), /Download 284 MB/);
    await evaluate('document.getElementById("load-btn").click()');
    for (let i = 0; i < 900; i++) {
      if (await evaluate('!document.getElementById("send").disabled')) break;
      const error = await evaluate('document.getElementById("error").textContent');
      if (error) throw Error(error);
      await wait(100);
    }
    await evaluate(`document.getElementById("prompt").value = "What is the capital of France? Answer in one sentence.";
      document.getElementById("p-temp").value = 0;
      document.getElementById("p-max").value = 40;
      document.getElementById("send").click()`);
    for (let i = 0; i < 600; i++) {
      if (await evaluate('!document.getElementById("send").disabled')) break;
      await wait(100);
    }
    const cache = await evaluate(`(async () => (await import("/pulse-wasm/js/pulse.js")).isWeightsCached(
      (await import("/cache.js")).DEFAULT_MODEL_URL
    ))()`);
    // The fetch interception preserves the model's cache key.
    assert.equal(cache, true, "The staged page did not cache the streamed weights");
    const text = await evaluate('document.getElementById("transcript").innerText');
    assert.match(text, /Paris/i);
    console.log(text);
    // The default load is the tied one: the page must report its smaller download.
    assert.equal(await evaluate('document.getElementById("s-size").textContent'), "284.2 MB");
    const { data } = await call("Page.captureScreenshot", { format: "png" });
    await writeFile(join(build, "pulse-real-output.png"), Buffer.from(data, "base64"));
    await evaluate('sessionStorage.setItem("pulse-test-offline", "1")');
    await call("Page.reload");
    let cached;
    for (let i = 0; i < 300; i++) {
      cached = await evaluate('document.getElementById("load-detail")?.textContent === "cached in browser"');
      if (cached) break;
      const error = await evaluate('document.getElementById("error")?.textContent');
      if (error) throw Error(error);
      await wait(100);
    }
    assert(cached, "The demo could not reopen cached weights without model network access");
    console.log("Cached reload passed with model network access disabled");
  } else {
    const script = await readFile(new URL("./browser.js", import.meta.url), "utf8");
    for (const tied of [false, true]) {
      const options = JSON.stringify({ full: process.argv.includes("--full"), subgroup: process.argv.includes("--subgroups"), f16: !process.argv.includes("--no-f16"), split: process.argv.includes("--split"), tied });
      console.log(`integration suite, tiedOutput: ${tied}`);
      console.log(await evaluate(`(async () => { ${script}\n return run(${options}); })()`));
      console.log(`integration suite passed, tiedOutput: ${tied}`);
    }
  }
} finally {
  clearTimeout(deadline);
  socket?.close();
  if (child.exitCode === null && child.signalCode === null) {
    child.kill();
    await new Promise(resolve => child.once("exit", resolve));
  }
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
  await rm(profile, { force: true, recursive: true, maxRetries: 3, retryDelay: 100 });
}

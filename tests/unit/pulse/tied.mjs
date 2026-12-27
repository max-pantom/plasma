// Tied output layer: loader checks (tied.js), then the integration suite of browser.js with tiedOutput against CPU fixtures.
import fs from "node:fs";
import http from "node:http";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { launch } from "../../../bench/step2/lib/browser.mjs";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const dist = path.join(root, "demo-pulse/dist");
const reference = path.join(root, "build/pulse-reference-tied");
const data = process.env.PULSE_DATA ?? path.join(homedir(), "Desktop/code/plasma/data");
const model = process.env.PULSE_MODEL ?? path.join(data, "models/qwen2.5-0.5b-instruct-q4_0.gguf");
const standalone = path.join(root, "build/qwen2.5-0.5b-instruct-q4_0-tied.gguf");
const fileBytes = fs.statSync(model).size;
let log = [], offline = false, version = 1, pendingHead;

const server = http.createServer((request, response) => {
  const url = new URL(request.url, "http://localhost");
  if (url.pathname === "/log") return void (response.end(JSON.stringify(log)), log = []);
  if (url.pathname === "/offline") return void (offline = url.searchParams.get("on") === "1", response.end());
  if (url.pathname === "/replace") return void (version++, response.end());
  if (url.pathname === "/release-head") {
    response.end(String(Boolean(pendingHead && !pendingHead.destroyed)));
    pendingHead?.end();
    pendingHead = undefined;
    return;
  }
  const models = { "/model.gguf": model, "/norange.gguf": model, "/badrange.gguf": model, "/forgetful.gguf": model,
    "/version.gguf": model, "/changed.gguf": model, "/standalone.gguf": standalone };
  const isModel = url.pathname in models;
  const base = url.pathname.startsWith("/reference-tied/") ? reference : dist;
  const file = models[url.pathname] ?? path.resolve(base, "." + url.pathname.replace(/^\/reference-tied/, ""));
  if (!isModel && !file.startsWith(base + path.sep)) return void response.writeHead(403).end();
  if (isModel && offline) return void response.writeHead(503).end();
  if (!fs.existsSync(file)) return void response.writeHead(404).end();
  const size = fs.statSync(file).size;
  const types = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".wasm": "application/wasm" };
  const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.range ?? "");
  if (isModel) log.push({ path: url.pathname, range: request.headers.range ?? null });
  let start = 0, end = size - 1, status = 200;
  const headers = { "Content-Type": types[path.extname(file)] ?? "application/octet-stream", "Cache-Control": "no-store" };
  const honour = url.pathname !== "/norange.gguf" && !(url.pathname === "/forgetful.gguf" && Number(range?.[1]) > 1 << 27);
  if (url.pathname === "/version.gguf") headers.ETag = `"v${version}"`;
  const changed = url.pathname === "/changed.gguf" && Number(range?.[1]) > 1 << 27;
  if (changed) headers.ETag = '"different"';
  if (range && honour && !changed) {
    start = Number(range[1]);
    end = Math.min(end, Number(range[2]));
    status = 206;
    const shift = url.pathname === "/badrange.gguf" ? 1 : 0;
    headers["Content-Range"] = `bytes ${start + shift}-${end + shift}/${size}`;
  }
  headers["Content-Length"] = end - start + 1;
  response.writeHead(status, headers);
  if (request.method === "HEAD") {
    if (url.pathname === "/version.gguf" && version === 2) pendingHead = response;
    else response.end();
    return;
  }
  fs.createReadStream(file, { start, end }).pipe(response);
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await launch();
try {
  const { page } = browser;
  page.on("console", message => console.log(message.text()));
  console.log("Chromium", browser.version);
  await page.goto(origin + "/index.html?mock=1");
  const source = name => fs.readFileSync(new URL(name, import.meta.url), "utf8");
  await page.evaluate(`(async () => { ${source("./tied.js")}\n await checkTied(${JSON.stringify(
    { fileBytes, standaloneBytes: fs.statSync(standalone).size })}); })()`);
  for (const variant of [{}, { split: true }, { subgroup: true }, { subgroup: true, split: true }, { f16: false }]) {
    const options = { full: true, subgroup: false, f16: true, split: false, tied: true, ...variant };
    console.log("integration suite, tied:", JSON.stringify(variant));
    const result = await page.evaluate(`(async () => { ${source("./browser.js")}\n return run(${JSON.stringify(options)}); })()`);
    console.log(JSON.stringify({ decodeTokensPerSec: result.decodeTokensPerSec, gpuBytes: result.gpuBytes }));
  }
  console.log("tied output: all checks passed");
} finally {
  await browser.close();
  server.closeAllConnections();
  server.close();
}

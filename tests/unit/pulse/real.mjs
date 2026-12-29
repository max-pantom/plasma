import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { launch } from "../../../bench/step2/lib/browser.mjs";

const [, , model, fixture, mode] = process.argv;
const root = path.resolve("demo-pulse/dist");
const server = http.createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  if (url.pathname === "/empty") return res.writeHead(200, { "Content-Type": "text/html" }).end("<!doctype html>");
  const asset = path.resolve(root, "." + url.pathname);
  const file = url.pathname === "/model" ? model : url.pathname === "/ref" ? fixture : asset;
  if (!asset.startsWith(root + "/") || !fs.existsSync(file) || !fs.statSync(file).isFile())
    return res.writeHead(404).end();
  const size = fs.statSync(file).size;
  const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? "");
  const start = match ? Number(match[1]) : 0;
  const end = match ? Math.min(size - 1, Number(match[2])) : size - 1;
  if (match) res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
  res.writeHead(match ? 206 : 200, {
    "Cache-Control": "no-store", "Content-Length": end - start + 1,
    "Content-Type": file.endsWith(".js") ? "text/javascript" : "application/octet-stream",
  });
  const stream = fs.createReadStream(file, { start, end });
  res.on("close", () => stream.destroy());
  stream.pipe(res);
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
let browser;
try {
  browser = await launch();
  await browser.page.goto(`http://127.0.0.1:${server.address().port}/empty`);
  const result = await browser.page.evaluate(async tiedOutput => {
    const { load } = await import("/pulse-wasm/js/pulse.js");
    const reference = await (await fetch("/ref")).arrayBuffer();
    const [count] = new Uint32Array(reference, 0, 1);
    const expected = new Float32Array(reference, 4, count);
    const greedy = new Uint32Array(reference, 4 + count * 4);
    const engine = await load({ modelUrl: "/model", wasmUrl: "/pulse.wasm", tiedOutput,
      tokenizerUrl: "/vocab/qwen2.5.tokenizer.json", cacheWeights: false, contextLength: 512 });
    try {
      const promptIds = Uint32Array.of(785, 6722, 315, 9625, 374);
      const logits = await engine.logits(promptIds);
      const { ids } = await engine.generate({ promptIds, temperature: 0, maxTokens: 32 });
      const peak = expected.reduce((m, x, i) => Math.max(m, Math.abs(x - logits[i])), 0);
      return { peak, count, actual: logits.length, ids: [...ids], greedy: [...greedy] };
    } finally { engine.unload(); }
  }, mode === "--tied");
  console.log(result);
  assert.equal(result.actual, result.count);
  assert.deepEqual(result.ids, result.greedy);
  assert(result.peak < 0.04);
} finally {
  await browser?.close();
  server.close();
}

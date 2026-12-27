// Loopback static server for the step 2 harness and correctness runner. No dependencies.
//   /repo/...    the checkout        /models/...  shared model folder
//   /nm/...      bench node_modules  /vocab/...   Cell's vocabularies
// Every response is logged (path, bytes) so download size is counted the same way for every tool.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
export const REPO = path.resolve(here, "../../..");
export const MODELS = process.env.PLASMA_MODELS || "/Users/mac/Desktop/code/plasma/data/models";
const VOCAB = process.env.PLASMA_VOCAB || "/Users/mac/Desktop/code/plasma/data/vocab";
const ROOTS = { repo: REPO, models: MODELS, nm: path.join(REPO, "bench/step2/node_modules"), vocab: VOCAB };
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".wgsl": "text/plain", ".txt": "text/plain" };

export async function startServer({ port = 0, onResult } = {}) {
  const log = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://x");
    const headers = {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
      "Cache-Control": "no-store",
    };
    if (req.method === "POST" && url.pathname === "/result" && onResult) {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        res.writeHead(204, headers).end();
        onResult(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      });
      return;
    }
    const [, top, ...rest] = decodeURIComponent(url.pathname).split("/");
    const root = ROOTS[top];
    const file = root && path.join(root, ...rest);
    if (!file || !(file + path.sep).startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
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
    log.push({ path: url.pathname, bytes: end - start + 1, file });
    fs.createReadStream(file, { start, end }).pipe(res);
  });
  await new Promise((ok) => server.listen(port, "127.0.0.1", ok));
  return { origin: `http://127.0.0.1:${server.address().port}`, log, close: () => { server.closeAllConnections(); server.close(); } };
}

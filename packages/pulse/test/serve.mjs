// A tiny static server for the browser checks: serves a directory, and one model file at /model.gguf with
// Range and CORS support (Pulse downloads weights with HTTP Range requests).
// node serve.mjs ROOT_DIR [MODEL_FILE] [PORT]   prints the base URL
import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const [root, model, port = "0"] = process.argv.slice(2);
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".wgsl": "text/plain" };
const csp = process.env.CSP ? { "Content-Security-Policy": process.env.CSP } : {};
const cors = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Range, Cache-Control", "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges, ETag" };

function sendFile(req, res, file, type) {
  const size = fs.statSync(file).size;
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
  let start = 0, end = size - 1, status = 200;
  const headers = { ...cors, ...csp, "Content-Type": type, "Accept-Ranges": "bytes", ETag: `"${size}"` };
  if (range) {
    start = range[1] === "" ? size - Number(range[2]) : Number(range[1]);
    end = range[1] === "" || range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    if (start > end || start >= size) { res.writeHead(416, { ...headers, "Content-Range": `bytes */${size}` }); return res.end(); }
    status = 206;
    headers["Content-Range"] = `bytes ${start}-${end}/${size}`;
  }
  headers["Content-Length"] = end - start + 1;
  res.writeHead(status, headers);
  if (req.method === "HEAD") return res.end();
  fs.createReadStream(file, { start, end }).pipe(res);
}

http.createServer((req, res) => {
  if (req.method === "OPTIONS") { res.writeHead(204, cors); return res.end(); }
  const url = new URL(req.url, "http://x");
  if (model && url.pathname === "/model.gguf") return sendFile(req, res, model, "application/octet-stream");
  const file = path.join(root, path.normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, ""));
  const target = fs.existsSync(file) && fs.statSync(file).isDirectory() ? path.join(file, "index.html") : file;
  if (!target.startsWith(path.resolve(root)) || !fs.existsSync(target)) { res.writeHead(404); return res.end("not found"); }
  sendFile(req, res, target, types[path.extname(target)] ?? "application/octet-stream");
}).listen(Number(port), "127.0.0.1", function () { console.log(`http://127.0.0.1:${this.address().port}`); });

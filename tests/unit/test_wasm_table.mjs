// Unit tests for the WASM whole-word table (separate .wwt file), result views and lazy pre-tokenizer compile. Run: node tests/unit/test_wasm_table.mjs
// Needs demo/dist/plasma_tok.wasm, data/vocab/*, data/tables/*.wwt and data/table-corpus/heldout-*.txt (scripts/setup.sh).
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
const root = path.dirname(path.dirname(path.dirname(fileURLToPath(import.meta.url))));
const { load } = await import(path.join(root, "plasma-tok-wasm", "js", "plasma-tok.js"));
const wasm = fs.readFileSync(path.join(root, "demo", "dist", "plasma_tok.wasm"));
let total = 0, fails = 0;
const check = (l, ok, d = "") => { total++; if (!ok) fails++; console.log((ok ? "PASS " : "FAIL ") + l + (ok ? "" : "  -> " + d)); };
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const VOCABS = { cl100k: "cl100k_base.tiktoken", "gpt2-json": "gpt2.tokenizer.json", qwen2: "qwen2.5.tokenizer.json" };
const wiki = fs.readFileSync(path.join(root, "data", "corpus", "wikitext103-train-120MB.txt")).subarray(40_000_000, 40_300_000);
const texts = [wiki, ...["heldout-en", "heldout-multilingual", "heldout-code"].map((n) => fs.readFileSync(path.join(root, "data", "table-corpus", n + ".txt")).subarray(0, 300_000)),
  new TextEncoder().encode("hello world, it's 2026. A short ASCII prompt!"), new TextEncoder().encode("café naïve 日本語 😀 mixed"), new Uint8Array(0)];
for (const [id, file] of Object.entries(VOCABS)) {
  const vb = fs.readFileSync(path.join(root, "data", "vocab", file));
  const sha = crypto.createHash("sha256").update(vb).digest("hex");
  const table = fs.readFileSync(path.join(root, "data", "tables", sha + ".wwt"));
  const plain = await load(wasm), tabled = await load(wasm);
  plain.loadVocab(vb, { name: file }); tabled.loadVocab(vb, { name: file, table });
  let ok = true, bad = "";
  texts.forEach((t, i) => { const a = plain.encodeBytes(t, { copy: true }), b = tabled.encodeBytes(t, { copy: true }); if (!same(a, b)) { ok = false; bad = "text " + i; } });
  check(`${id}: encodes identically with and without the table (${texts.length} texts, incl. held-out en/multilingual/code)`, ok, bad);
  // wrong table for this vocabulary is refused
  const otherSha = Object.values(VOCABS).filter((f) => f !== file)[0];
  const ob = fs.readFileSync(path.join(root, "data", "vocab", otherSha));
  const osha = crypto.createHash("sha256").update(ob).digest("hex");
  const otable = fs.readFileSync(path.join(root, "data", "tables", osha + ".wwt"));
  let msg = ""; try { (await load(wasm)).loadVocab(vb, { name: file, table: otable }); } catch (e) { msg = String(e.message); }
  check(`${id}: a table built for another vocabulary is refused`, /different vocabulary/.test(msg), msg);
  const trunc = table.subarray(0, 1000); msg = ""; try { (await load(wasm)).loadVocab(vb, { name: file, table: trunc }); } catch (e) { msg = String(e.message); }
  check(`${id}: a truncated table is refused`, msg !== "", msg);
  // views: no copy, valid until the next call
  const t1 = texts[4], t2 = texts[5];
  const v1 = tabled.encodeBytes(t1); const snap = v1.slice();
  check(`${id}: result is a Uint32Array view of linear memory`, v1 instanceof Uint32Array && v1.buffer.byteLength > v1.byteLength);
  const v2 = tabled.encodeBytes(t2);
  check(`${id}: successive results share the same output buffer (the first view is only valid until the next call)`, v2.byteOffset === v1.byteOffset && v2.buffer === v1.buffer);
  const c1 = tabled.encodeBytes(t1, { copy: true }); tabled.encodeBytes(t2);
  check(`${id}: { copy: true } survives the next call`, same(c1, snap));
  check(`${id}: encode(string) equals encodeBytes(utf8)`, same(tabled.encode("café naïve 日本語 😀 mixed", { copy: true }), tabled.encodeBytes(t2, { copy: true })));
  plain.free(); tabled.free();
}
console.log(`wasm table tests: ${total} checks, ${fails} failures`); process.exit(fails ? 1 : 0);

// Unit tests for the WASM whole-word table (separate .wwt file), result views and lazy pre-tokenizer compile. Run: node tests/unit/test_wasm_table.mjs
// Needs demo/dist/plasma_tok.wasm, data/vocab/* (scripts/setup.sh) and data/tables/*.wwt + data/table-corpus/heldout-*.txt, which scripts/setup.sh does NOT make:
// they come from the opt-in `scripts/setup-tables.sh` (about a 645 MB download; see README "Speed without the tables").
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
  // malformed table entries are refused when the table is loaded (an id outside the vocabulary, a bad id count, a bad key length, a wrong entry count)
  {
    const dv = new DataView(table.buffer, table.byteOffset, table.byteLength);
    const n = Number(dv.getBigUint64(40, true)), m = Number(dv.getBigUint64(48, true)), nb = Number(dv.getBigUint64(56, true)), base = 64 + 4 * nb;
    let slot = 0; while (dv.getBigUint64(base + 32 * slot + 8, true) === 0n) slot++;
    const e = base + 32 * slot;
    const edits = [
      ["an id outside the vocabulary", (d) => d.setUint32(e + 16, 0x7fffffff, true), /not in the vocabulary/],
      ["an id count of 0", (d) => d.setBigUint64(e + 8, d.getBigUint64(e + 8, true) & ~(7n << 60n), true), /id count/],
      ["a key length of 0", (d) => d.setBigUint64(e + 8, d.getBigUint64(e + 8, true) & ~(15n << 56n), true), /key length/],
      ["a wrong entry count in the header", (d) => d.setBigUint64(40, BigInt(n + 1), true), /entries/],
    ];
    for (const [what, edit, re] of edits) {
      const bad = Uint8Array.from(table); edit(new DataView(bad.buffer, bad.byteOffset, bad.byteLength));  // a real copy (Buffer.slice would share memory)
      let msg = ""; try { (await load(wasm)).loadVocab(vb, { name: file, table: bad }); } catch (err) { msg = String(err.message); }
      check(`${id}: a table with ${what} is refused with a clear message`, /corrupt whole-word table/.test(msg) && re.test(msg), msg);
    }
  }
  // views ({ view: true }): no copy, valid until the next call
  const t1 = texts[4], t2 = texts[5];
  const v1 = tabled.encodeBytes(t1, { view: true }); const snap = v1.slice();
  check(`${id}: result is a Uint32Array view of linear memory`, v1 instanceof Uint32Array && v1.buffer.byteLength > v1.byteLength);
  const v2 = tabled.encodeBytes(t2, { view: true });
  check(`${id}: successive results share the same output buffer (the first view is only valid until the next call)`, v2.byteOffset === v1.byteOffset && v2.buffer === v1.buffer);
  const c1 = tabled.encodeBytes(t1); tabled.encodeBytes(t2);
  check(`${id}: the default result is a copy that survives the next call`, same(c1, snap) && c1.buffer.byteLength === c1.byteLength);
  check(`${id}: encode(string) equals encodeBytes(utf8)`, same(tabled.encode("café naïve 日本語 😀 mixed", { copy: true }), tabled.encodeBytes(t2, { copy: true })));
  // the reported failure: a view of a big encoding passed straight to decode (decode allocates, memory grows, the view detached and the text came back empty)
  if (id === "gpt2-json") {
    const big = "a b c d ".repeat(1000000);
    const vw = tabled.encode(big, { view: true });
    check(`${id}: decode(encode(8 MB text, { view: true })) round-trips`, tabled.decode(vw) === big);
    check(`${id}: decode(encode(8 MB text)) round-trips`, tabled.decode(tabled.encode(big)) === big);
  }
  plain.free(); tabled.free();
}
console.log(`wasm table tests: ${total} checks, ${fails} failures`); process.exit(fails ? 1 : 0);

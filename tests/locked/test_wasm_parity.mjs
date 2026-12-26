// Acceptance 4: the WASM build (run in Node through plasma-tok-wasm/js/plasma-tok.js) gives the same ids as the native build
// on the whole corpus, for every vocabulary. API used: load(wasm), tok.loadVocab(bytes,{name,format}), tok.setOptions({special,addSpecial}), tok.encodeBytes(u8).
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..", "..");
const plasma = process.env.PLASMA_TOK ?? path.join(root, "build", "plasma-tok");
const wasmPath = process.env.PLASMA_WASM ?? path.join(root, "demo", "dist", "plasma_tok.wasm");
const { load } = await import(path.join(root, "plasma-tok-wasm", "js", "plasma-tok.js"));

const VOCABS = { "gpt2-json": "gpt2.tokenizer.json", "gpt2-tt": "gpt2.tiktoken", cl100k: "cl100k_base.tiktoken", o200k: "o200k_base.tiktoken", llama3: "llama3.tokenizer.json", "qwen2.5": "qwen2.5.tokenizer.json" };

function* cases() {
  const base = path.join(root, "bench", "corpus", "cases");
  const walk = function* (d) {
    for (const e of fs.readdirSync(d, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) yield* walk(p); else yield p;
    }
  };
  for (const p of walk(base)) {
    const id = path.relative(base, p);
    if (p.endsWith(".jsonl")) {
      const docs = fs.readFileSync(p, "utf8").split("\n").filter(Boolean).map((l) => Buffer.from(JSON.parse(l), "utf8"));
      yield [id, docs];
    } else yield [id, [fs.readFileSync(p)]];
  }
  const big = fs.readFileSync(path.join(root, "data", "corpus", "wikitext103-train-120MB.txt")).subarray(0, 3_000_000);
  const docs = []; let i = 0;
  while (i < big.length) { let j = big.indexOf(0x0a, i + 65536); j = j < 0 ? big.length : j + 1; docs.push(big.subarray(i, j)); i = j; }
  yield ["wikitext-3MB-chunked", docs];
  yield ["long_letters_1mb.txt", [fs.readFileSync(path.join(root, "data", "corpus", "long_letters_1mb.txt"))]];
}

function nativeBatch(vocab, docs, special) {
  const parts = [Buffer.alloc(4)]; parts[0].writeUInt32LE(docs.length);
  for (const d of docs) { const h = Buffer.alloc(4); h.writeUInt32LE(d.length); parts.push(h, d); }
  const r = spawnSync(plasma, ["batch", "--vocab", vocab, "--special", special, "--op", "encode"], { input: Buffer.concat(parts), maxBuffer: 1 << 30 });
  if (r.status !== 0) throw new Error("native failed: " + r.stderr);
  const o = r.stdout; let pos = 4; const out = [];
  for (let k = 0; k < docs.length; k++) { const n = o.readUInt32LE(pos); pos += 4; out.push(new Uint32Array(o.buffer.slice(o.byteOffset + pos, o.byteOffset + pos + 4 * n))); pos += 4 * n; }
  return out;
}

const all = [...cases()];
const flat = all.flatMap(([id, docs]) => docs.map((d, i) => [id, i, d]));
const tok = await load(fs.readFileSync(wasmPath));
let total = 0, bad = 0;
for (const [vid, file] of Object.entries(VOCABS)) {
  const vp = path.join(root, "data", "vocab", file);
  tok.loadVocab(fs.readFileSync(vp), { name: file });
  for (const special of ["allow", "text"]) {
    tok.setOptions({ special, addSpecial: true });
    const want = nativeBatch(vp, flat.map((x) => x[2]), special);
    let mism = 0;
    flat.forEach(([id, i, d], k) => {
      const got = tok.encodeBytes(new Uint8Array(d.buffer, d.byteOffset, d.length));
      total++;
      const w = want[k];
      const same = got.length === w.length && got.every((v, j) => v === w[j]);
      if (!same) { mism++; bad++; if (mism <= 3) { const pos = got.findIndex((v, j) => v !== w[j]); console.log(`MISMATCH ${vid} ${special} case=${id} doc=${i} pos=${pos} got=${Array.from(got.slice(Math.max(0, pos - 4), pos + 8))} want=${Array.from(w.slice(Math.max(0, pos - 4), pos + 8))}`); } }
    });
    console.log(`${vid.padEnd(10)} special=${special.padEnd(5)} docs=${flat.length} mismatches=${mism}`);
  }
}
console.log(`wasm parity: ${total} comparisons, ${bad} mismatches`);
process.exit(bad ? 1 : 0);

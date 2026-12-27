// WASM / JS benchmark in Node. Usage: node bench_node.mjs --tool plasma-wasm|js-tiktoken|tiktoken-wasm|hf-js --vocab gpt2-json|gpt2-tt|cl100k|o200k|qwen2.5|llama3
//   [--limit-bytes N] [--repeat N] [--warmup N] [--input FILE] [--wasm FILE]
// The input is truncated to --limit-bytes (cut back to the last newline) and chunked exactly like every other tool (65536, ends at next "\n").
// Prints one JSON object. Only encode calls are timed.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..", "..");
const arg = (k, d) => { const i = process.argv.indexOf("--" + k); return i < 0 ? d : process.argv[i + 1]; };
const tool = arg("tool"), vocab = arg("vocab");
const limit = Number(arg("limit-bytes", "8000000")), repeat = Number(arg("repeat", "5")), warmup = Number(arg("warmup", "1"));
const input = arg("input", path.join(root, "data", "corpus", "wikitext103-train-120MB.txt"));
const FILES = { "gpt2-json": "gpt2.tokenizer.json", "gpt2-tt": "gpt2.tiktoken", cl100k: "cl100k_base.tiktoken", o200k: "o200k_base.tiktoken", llama3: "llama3.tokenizer.json", "qwen2.5": "qwen2.5.tokenizer.json",
  "cl100k-hf": "cl100k.xenova-gpt-4.tokenizer.json", "o200k-hf": "o200k.xenova-gpt-4o.tokenizer.json" };   // rival-only Hugging Face files, see bench/fetch_rival_vocabs.py
const RANKS = { "gpt2-json": "gpt2", "gpt2-tt": "gpt2", cl100k: "cl100k_base", o200k: "o200k_base" };
// hf-js takes a Hugging Face tokenizer.json: for cl100k/o200k pass --vocab cl100k-hf / o200k-hf (plasma-wasm and the tiktoken ports take cl100k / o200k).

let data = fs.readFileSync(input);
if (limit && data.length > limit) { data = data.subarray(0, limit); data = data.subarray(0, data.lastIndexOf(0x0a) + 1); }
const bufs = []; for (let i = 0; i < data.length;) { let j = data.indexOf(0x0a, i + 65536); j = j < 0 ? data.length : j + 1; bufs.push(data.subarray(i, j)); i = j; }
const out = { tool, vocab, node: process.version, bytes: data.length, docs: bufs.length };

let encode, load_ms;
const t0 = performance.now();
if (tool === "plasma-wasm") {
  const { load } = await import(path.join(root, "plasma-tok-wasm", "js", "plasma-tok.js"));
  const wasm = fs.readFileSync(arg("wasm", path.join(root, "demo", "dist", "plasma_tok.wasm")));
  const tok = await load(wasm);
  tok.loadVocab(fs.readFileSync(path.join(root, "data", "vocab", FILES[vocab])), { name: FILES[vocab] });
  tok.setOptions({ special: "allow", addSpecial: true });
  encode = (b) => tok.encodeBytes(b).length;
  out.wasm_bytes = wasm.length;
} else {
  const texts = bufs.map((b) => b.toString("utf8"));
  if (tool === "js-tiktoken") {
    const { Tiktoken } = await import("js-tiktoken/lite");
    const ranks = (await import(`js-tiktoken/ranks/${RANKS[vocab]}`)).default;
    const e = new Tiktoken(ranks);
    let k = 0; encode = () => e.encode(texts[k++ % texts.length]).length;
  } else if (tool === "tiktoken-wasm") {
    const { get_encoding } = await import("tiktoken");
    const e = get_encoding(RANKS[vocab]);
    let k = 0; encode = () => e.encode(texts[k++ % texts.length]).length;
  } else if (tool === "hf-js") {
    const { Tokenizer } = await import("@huggingface/tokenizers");
    const e = new Tokenizer(JSON.parse(fs.readFileSync(path.join(root, "data", "vocab", FILES[vocab]), "utf8")), {});
    let k = 0; encode = () => e.encode(texts[k++ % texts.length]).ids.length;
  } else throw new Error("unknown tool " + tool);
}
out.load_ms = performance.now() - t0;
const runs = []; let tokens = 0;
for (let r = 0; r < repeat + warmup; r++) {
  tokens = 0; const s = performance.now();
  for (const b of bufs) tokens += encode(b);
  const dt = (performance.now() - s) / 1000;
  if (r >= warmup) runs.push(dt);
}
runs.sort((a, b) => a - b);
const sec = runs[Math.floor(runs.length / 2)];
Object.assign(out, { tokens, seconds: sec, runs, mb_per_s: data.length / 1e6 / sec, tokens_per_s: tokens / sec });
console.log(JSON.stringify(out));

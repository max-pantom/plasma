// @primitive8/cell: a byte-level BPE tokenizer in WebAssembly. Same token ids as Hugging Face `tokenizers`
// and `tiktoken`, in the browser and in Node. The engine (engine/plasma-tok.js and cell.wasm) is Cell's own code, unchanged.
import { load as loadEngine } from "./engine/plasma-tok.js";
import { ALIASES, VOCABULARIES } from "./vocabularies.js";

const isNode = typeof process !== "undefined" && !!process.versions?.node && typeof window === "undefined";
const isHttp = (s) => /^https?:\/\//i.test(s);

async function readFileUrl(target) {
  const fs = "node:fs/promises", url = "node:url";
  const { readFile } = await import(/* @vite-ignore */ /* webpackIgnore: true */ fs);
  if (target instanceof URL || /^file:/i.test(target)) {
    const { fileURLToPath } = await import(/* @vite-ignore */ /* webpackIgnore: true */ url);
    target = fileURLToPath(target);
  }
  return new Uint8Array(await readFile(target));
}

async function fetchBytes(target, what, signal) {
  const href = target instanceof URL ? target.href : target;
  // In Node, fetch() has no file: support, so a file URL or a plain path is read from disk.
  if (isNode && !isHttp(href)) return readFileUrl(target);
  const response = await fetch(href, { signal });
  if (!response.ok) throw new Error(`Cell: could not download ${what} (${href}): HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function sha256Hex(bytes) {
  const digest = await globalThis.crypto?.subtle?.digest("SHA-256", bytes);
  return digest && Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

const toBytes = (data) => data instanceof Uint8Array ? data : ArrayBuffer.isView(data)
  ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);

const looksLikePath = (s) => /^([a-z][a-z0-9+.-]*:|\.{0,2}\/|[A-Za-z]:[\\/])/i.test(s);

/**
 * Cell.load("gpt2" | "qwen2.5" | "gpt-4o")  a named vocabulary, downloaded and checked
 * Cell.load("https://…/tokenizer.json")     a URL (or a file path in Node)
 * Cell.load(bytes, { name: "x.tiktoken" })  the bytes of a vocabulary file
 * Cell.load(await fetch(url))               a Response
 */
export async function load(source, options = {}) {
  const { name, table = null, special, addSpecial, signal } = options;
  let bytes, fileName = name;
  if (typeof source === "string" || source instanceof URL) {
    const text = source instanceof URL ? source.href : source;
    const key = typeof source === "string" && Object.hasOwn(ALIASES, text) ? ALIASES[text] : text;
    const known = typeof source === "string" && Object.hasOwn(VOCABULARIES, key) ? VOCABULARIES[key] : null;
    if (known) {
      bytes = await fetchBytes(known.url, `the ${text} vocabulary`, signal);
      const actual = await sha256Hex(bytes);
      if (actual && actual !== known.sha256) throw new Error(`Cell: the download of ${text} does not match its checksum (got ${actual})`);
      fileName ??= known.file;
    } else if (typeof source === "string" && !looksLikePath(text)) {
      const names = [...Object.keys(VOCABULARIES), ...Object.keys(ALIASES)];
      throw new Error(`Cell: unknown vocabulary "${text}". Names that work: ${names.join(", ")}. Or pass a URL, a file path (Node) or the bytes of a vocabulary file.`);
    } else {
      bytes = await fetchBytes(source, "the vocabulary", signal);
      fileName ??= decodeURIComponent(text.split(/[?#]/)[0].split(/[\\/]/).pop() || "");
    }
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    if (!source.ok) throw new Error(`Cell: the vocabulary response is HTTP ${source.status}`);
    bytes = new Uint8Array(await source.arrayBuffer());
    fileName ??= decodeURIComponent((source.url || "").split(/[?#]/)[0].split("/").pop() || "");
  } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    bytes = toBytes(source);
  } else {
    throw new TypeError("Cell.load needs a vocabulary name, a URL, a Response or the bytes of a vocabulary file");
  }
  // The engine picks the format and the pre-tokenizer from the file name. tokenizer.json files are recognised by their content,
  // but a .tiktoken file needs a name that says which encoding it is (cl100k_base.tiktoken, o200k_base.tiktoken, gpt2.tiktoken).
  const first = bytes.find((b) => b !== 32 && b !== 10 && b !== 13 && b !== 9);
  if (!fileName || (!/\.(json|tiktoken)$/i.test(fileName) && first !== 0x7b)) {
    if (first === 0x7b) fileName = "vocabulary.tokenizer.json";
    else throw new Error('Cell: pass { name } with the file name of this vocabulary, for example { name: "cl100k_base.tiktoken" }');
  }

  const wasm = await fetchBytes(new URL("./cell.wasm", import.meta.url), "cell.wasm", signal);
  const engine = await loadEngine(wasm);
  engine.loadVocab(bytes, { name: fileName, table });
  // Defaults as the engine has them: special tokens in the text become tokens for tokenizer.json, and are refused for .tiktoken.
  const hf = /\.json$/i.test(fileName) || first === 0x7b;
  const defaults = { special: special ?? (hf ? "allow" : "deny"), addSpecial: addSpecial ?? true };
  let freed = false;
  const run = (text, o = {}) => {
    if (freed) throw new Error("Cell: this tokenizer was freed");
    if (typeof text !== "string") throw new TypeError("Cell: text must be a string");
    engine.setOptions({ special: o.special ?? defaults.special, addSpecial: o.addSpecial ?? defaults.addSpecial });
    return engine.encode(text);
  };
  return {
    name: fileName,
    /** Token ids of `text`, as a Uint32Array you own. */
    encode: (text, o) => run(text, o),
    /** Number of tokens in `text`. */
    count: (text, o) => run(text, o).length,
    /** Text of the token ids (an array or Uint32Array). */
    decode(ids) {
      if (freed) throw new Error("Cell: this tokenizer was freed");
      return engine.decode(ids);
    },
    /** Releases the memory. The tokenizer cannot be used afterwards. */
    free() { if (!freed) { freed = true; engine.free(); } },
  };
}

export const Cell = Object.freeze({ load, vocabularies: () => Object.entries(VOCABULARIES).map(([id, v]) => ({ id, ...v })) });
export default Cell;

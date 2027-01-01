// @primitive8/cell: a byte-level BPE tokenizer in WebAssembly. Same token ids as Hugging Face `tokenizers`
// and `tiktoken`, in the browser and in Node. The engine (plasma-tok-wasm/js/plasma-tok.ts and cell.wasm) is Cell's own code, unchanged.
import { load as loadEngine } from "../../../plasma-tok-wasm/js/plasma-tok.ts";
import { ALIASES, VOCABULARIES } from "./vocabularies.ts";

export interface CellOptions {
  /** The vocabulary's file name. Needed for bytes of a .tiktoken file (it selects the pre-tokenizer); optional otherwise. */
  name?: string;
  /** What to do with special-token text such as "<|endoftext|>": "allow" makes it the token, "text" encodes it as ordinary text, "deny" throws. */
  special?: "allow" | "text" | "deny";
  /** Add the special tokens the vocabulary adds around a text (for example a BOS token). Default true. */
  addSpecial?: boolean;
  /** Optional whole-word table (.wwt) for the exact vocabulary file. It only changes speed, never the ids. */
  table?: Uint8Array | ArrayBuffer | null;
  signal?: AbortSignal;
  /** Hugging Face token for a private or gated model. Sent with the download only; never stored. */
  hfToken?: string;
}

export interface GgufCellOptions extends CellOptions {
  /** Optional extra HTTP headers when fetching a GGUF header by URL. */
  headers?: Record<string, string>;
}

export interface EncodeOptions {
  special?: "allow" | "text" | "deny";
  addSpecial?: boolean;
}

export interface Tokenizer {
  readonly name: string;
  encode(text: string, options?: EncodeOptions): Uint32Array;
  count(text: string, options?: EncodeOptions): number;
  decode(ids: ArrayLike<number> | Iterable<number>): string;
  free(): void;
}

export interface VocabularyInfo {
  id: string;
  file: string;
  url: string;
  sha256: string;
  licence: string;
}

export type GgufSource = Blob | File | string | URL | Response | ArrayBuffer | ArrayBufferView;
export type VocabularySource = "gpt2" | "qwen2.5" | "cl100k" | "o200k" | "gpt-4o" | "gpt-4" | "gpt-3.5" | `hf:${string}/${string}` | (string & {}) | Blob | File | URL | Response | ArrayBuffer | ArrayBufferView;

type Bytes = Uint8Array<ArrayBuffer>;
type HeaderState = "ok" | "more" | "bad";

const isNode = typeof process !== "undefined" && !!process.versions?.node && typeof window === "undefined";
const isHttp = (s: string) => /^https?:\/\//i.test(s);
const isBlob = (v: unknown): v is Blob & { name?: string } => typeof Blob !== "undefined" && v instanceof Blob;
const isGgufMagic = (b: Uint8Array) => b.length >= 4 && b[0] === 0x47 && b[1] === 0x47 && b[2] === 0x55 && b[3] === 0x46;

const GGUF_HEADER_MAX = 32 * 1024 * 1024;
const GGUF_SCALAR_SIZE = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

// Walks only the GGUF KV section lengths to know whether a prefix contains all tokenizer metadata.
function ggufKvState(bytes: Uint8Array): HeaderState {
  if (bytes.length < 4) return "more";
  if (!isGgufMagic(bytes)) return "bad";
  if (bytes.length < 24) return "more";
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(4, true);
  if (version < 2 || version > 3) return "bad";
  const kvCount = Number(view.getBigUint64(16, true));
  if (kvCount > 262144) return "bad";
  let pos = 24;
  const skipStr = () => {
    if (pos + 8 > bytes.length) return -1;
    const len = Number(view.getBigUint64(pos, true));
    pos += 8;
    if (len < 0 || pos + len > bytes.length) return -1;
    pos += len;
    return 1;
  };
  const skipVal = (ty: number, depth: number): number => {
    if (depth > 4 || ty > 12) return 0;
    if (ty === 8) return skipStr();
    if (ty === 9) {
      if (pos + 12 > bytes.length) return -1;
      const elemTy = view.getUint32(pos, true);
      const count = Number(view.getBigUint64(pos + 4, true));
      pos += 12;
      if (elemTy > 12 || count < 0 || count > 16777216) return 0;
      if (elemTy !== 8 && elemTy !== 9) {
        const total = GGUF_SCALAR_SIZE[elemTy] * count;
        if (pos + total > bytes.length) return -1;
        pos += total;
        return 1;
      }
      for (let i = 0; i < count; i++) {
        const r = skipVal(elemTy, depth + 1);
        if (r !== 1) return r;
      }
      return 1;
    }
    const sz = GGUF_SCALAR_SIZE[ty];
    if (pos + sz > bytes.length) return -1;
    pos += sz;
    return 1;
  };
  for (let i = 0; i < kvCount; i++) {
    const k = skipStr();
    if (k !== 1) return k === -1 ? "more" : "bad";
    if (pos + 4 > bytes.length) return "more";
    const ty = view.getUint32(pos, true);
    pos += 4;
    const v = skipVal(ty, 0);
    if (v === -1) return "more";
    if (v === 0) return "bad";
  }
  return "ok";
}

async function resolveNodePath(target: string | URL): Promise<string> {
  if (target instanceof URL || /^file:/i.test(target)) {
    const url = "node:url";
    const { fileURLToPath } = await import(/* @vite-ignore */ /* webpackIgnore: true */ url);
    return fileURLToPath(target);
  }
  return target;
}

async function readFileUrl(target: string | URL): Promise<Bytes> {
  const fs = "node:fs/promises";
  const { readFile } = await import(/* @vite-ignore */ /* webpackIgnore: true */ fs);
  return new Uint8Array(await readFile(await resolveNodePath(target)));
}

async function readNodeGgufHeader(target: string | URL): Promise<Bytes> {
  const fs = "node:fs/promises";
  const { open } = await import(/* @vite-ignore */ /* webpackIgnore: true */ fs);
  const fh = await open(await resolveNodePath(target), "r");
  try {
    const stat = await fh.stat();
    const limit = Math.min(stat.size, GGUF_HEADER_MAX);
    let cap = Math.min(limit, 65536);
    let buf = new Uint8Array(cap);
    let have = 0;
    for (;;) {
      while (have < cap) {
        const { bytesRead } = await fh.read(buf, have, cap - have, have);
        if (!bytesRead) break;
        have += bytesRead;
      }
      const slice = buf.subarray(0, have);
      const state = ggufKvState(slice);
      if (state !== "more" || have >= limit) return slice;
      const nextCap = Math.min(limit, cap * 4);
      const grown = new Uint8Array(nextCap);
      grown.set(slice);
      buf = grown;
      cap = nextCap;
    }
  } finally {
    await fh.close();
  }
}

async function readBlobGgufHeader(blob: Blob): Promise<Bytes> {
  const limit = Math.min(blob.size, GGUF_HEADER_MAX);
  let cap = Math.min(limit, 65536);
  for (;;) {
    const bytes = new Uint8Array(await blob.slice(0, cap).arrayBuffer());
    const state = ggufKvState(bytes);
    if (state !== "more" || cap >= limit) return bytes;
    cap = Math.min(limit, cap * 4);
  }
}

async function readHttpGgufHeader(href: string, { signal, headers }: { signal?: AbortSignal; headers?: Record<string, string> } = {}): Promise<Bytes> {
  let buf = new Uint8Array(0);
  let cap = 65536;
  for (;;) {
    const reqHeaders = { ...(headers || {}), Range: `bytes=${buf.length}-${cap - 1}` };
    const response = await fetch(href, { signal, headers: reqHeaders });
    if (!response.ok && response.status !== 206) {
      throw new Error(`Cell: could not download GGUF header (${href}): HTTP ${response.status}`);
    }
    const chunk = new Uint8Array(await response.arrayBuffer());
    if (response.status === 200) {
      // Server ignored Range and returned the full body.
      return chunk;
    }
    const next = new Uint8Array(buf.length + chunk.length);
    next.set(buf);
    next.set(chunk, buf.length);
    buf = next;
    const state = ggufKvState(buf);
    if (state !== "more" || chunk.length === 0 || buf.length >= GGUF_HEADER_MAX) return buf;
    const cr = response.headers.get("content-range");
    const total = cr && /\/(\d+)$/.exec(cr) ? Number(RegExp.$1) : Infinity;
    if (buf.length >= total) return buf;
    cap = Math.min(GGUF_HEADER_MAX, total, cap * 4);
  }
}

async function fetchBytes(target: string | URL, what: string, signal?: AbortSignal, headers?: Record<string, string>): Promise<Bytes> {
  const href = target instanceof URL ? target.href : target;
  // In Node, fetch() has no file: support, so a file URL or a plain path is read from disk.
  if (isNode && !isHttp(href)) return readFileUrl(target);
  const response = await fetch(href, { signal, headers });
  if ((response.status === 401 || response.status === 403) && isHttp(href)) throw new Error(`Cell: ${what} (${href}) is private or gated: HTTP ${response.status}. Pass { hfToken } if you have access.`);
  if (!response.ok) throw new Error(`Cell: could not download ${what} (${href}): HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function sha256Hex(bytes: Bytes): Promise<string | undefined> {
  const digest = await globalThis.crypto?.subtle?.digest("SHA-256", bytes);
  return digest && Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

const toBytes = (data: ArrayBuffer | ArrayBufferView) => data instanceof Uint8Array ? data as Bytes : ArrayBuffer.isView(data)
  ? new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength) : new Uint8Array(data);

// "hf:owner/repo", "hf:owner/repo@revision" and "hf:owner/repo/path/file" -> the URL of that file (default: tokenizer.json).
function hfUrl(source: string): string {
  const m = /^hf:([\w.-]+)\/([\w.-]+)(?:@([\w.-]+))?(?:\/(.+))?$/.exec(source);
  if (!m) throw new Error(`Cell: "${source}" should look like hf:owner/repo or hf:owner/repo/file`);
  const [, owner, repo, revision = "main", file = "tokenizer.json"] = m;
  return `https://huggingface.co/${owner}/${repo}/resolve/${revision}/${file.split("/").map(encodeURIComponent).join("/")}`;
}

const looksLikePath = (s: string) => /^([a-z][a-z0-9+.-]*:|\.{0,2}\/|[A-Za-z]:[\\/])/i.test(s);

type BuildOptions = Pick<CellOptions, "table" | "special" | "addSpecial" | "signal"> & { defaultSpecial: "allow" | "deny" };

async function buildTokenizer(bytes: Bytes, fileName: string, { table = null, special, addSpecial, signal, defaultSpecial }: BuildOptions): Promise<Tokenizer> {
  const wasm = await fetchBytes(new URL("./cell.wasm", import.meta.url), "cell.wasm", signal);
  const engine = await loadEngine(wasm);
  engine.loadVocab(bytes, { name: fileName, table });
  const defaults = { special: special ?? defaultSpecial, addSpecial: addSpecial ?? true };
  let freed = false;
  const run = (text: string, o: EncodeOptions = {}) => {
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

/**
 * Loads the vocabulary embedded in a GGUF file's header (`tokenizer.ggml.*`).
 * For files, Blobs, local paths, and HTTP(S) URLs, only the GGUF header prefix is read — never the model weights.
 *
 * Cell.fromGGUF(localFile)                       browser File / Blob
 * Cell.fromGGUF("/path/to/model.gguf")           local file path (Node)
 * Cell.fromGGUF("https://.../model.gguf")        HTTP(S) URL via Range requests
 * Cell.fromGGUF(headerBytes)                     Uint8Array / ArrayBuffer
 */
export async function fromGGUF(source: GgufSource, options: GgufCellOptions = {}): Promise<Tokenizer> {
  const { name, table = null, special, addSpecial, signal, hfToken, headers } = options;
  const reqHeaders = hfToken ? { Authorization: `Bearer ${hfToken}`, ...(headers || {}) } : headers;
  let bytes: Bytes, fileName = name;
  if (isBlob(source)) {
    bytes = await readBlobGgufHeader(source);
    fileName ??= source.name || "model.gguf";
  } else if (typeof source === "string" || source instanceof URL) {
    const href = source instanceof URL ? source.href : source;
    fileName ??= decodeURIComponent(href.split(/[?#]/)[0].split(/[\\/]/).pop() || "model.gguf");
    if (isNode && !isHttp(href)) bytes = await readNodeGgufHeader(source);
    else bytes = await readHttpGgufHeader(href, { signal, headers: reqHeaders });
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    if (!source.ok) throw new Error(`Cell: the GGUF response is HTTP ${source.status}`);
    bytes = new Uint8Array(await source.arrayBuffer());
    fileName ??= decodeURIComponent((source.url || "").split(/[?#]/)[0].split("/").pop() || "model.gguf");
  } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    bytes = toBytes(source);
    fileName ??= "model.gguf";
  } else {
    throw new TypeError("Cell.fromGGUF needs a File/Blob, a GGUF URL, a file path (Node), a Response, or GGUF bytes");
  }
  if (!isGgufMagic(bytes)) throw new Error("Cell.fromGGUF: input does not begin with the GGUF magic header");
  return buildTokenizer(bytes, fileName, { table, special, addSpecial, signal, defaultSpecial: "allow" });
}

/**
 * Cell.load("gpt2" | "qwen2.5" | "gpt-4o")  a named vocabulary, downloaded and checked
 * Cell.load("hf:owner/repo")                the tokenizer.json of a Hugging Face model
 * Cell.load("https://…/tokenizer.json")     a URL (or a file path in Node)
 * Cell.load("https://…/model.gguf")         a GGUF file (reads header only)
 * Cell.load(bytes, { name: "x.tiktoken" })  the bytes of a vocabulary file or GGUF header
 * Cell.load(await fetch(url))               a Response
 */
export async function load(source: VocabularySource, options: CellOptions = {}): Promise<Tokenizer> {
  if (typeof source === "string" && source.startsWith("hf:")) source = hfUrl(source);
  if (isBlob(source)) return fromGGUF(source, options);
  if ((typeof source === "string" || source instanceof URL) && /\.gguf(?:[?#]|$)/i.test(source instanceof URL ? source.href : source)) {
    return fromGGUF(source, options);
  }
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    const b = toBytes(source);
    if (isGgufMagic(b)) return fromGGUF(b, options);
  }
  const { name, table = null, special, addSpecial, signal, hfToken } = options;
  const headers = hfToken ? { Authorization: `Bearer ${hfToken}` } : undefined;
  let bytes: Bytes, fileName = name;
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
      throw new Error(`Cell: unknown vocabulary "${text}". Names that work: ${names.join(", ")}. Or pass "hf:owner/repo", a URL, a file path (Node) or the bytes of a vocabulary file.`);
    } else {
      bytes = await fetchBytes(source, "the vocabulary", signal, headers);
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
  if (isGgufMagic(bytes)) {
    return buildTokenizer(bytes, fileName || "model.gguf", { table, special, addSpecial, signal, defaultSpecial: "allow" });
  }
  // The engine picks the format and the pre-tokenizer from the file name. tokenizer.json files are recognised by their content,
  // but a .tiktoken file needs a name that says which encoding it is (cl100k_base.tiktoken, o200k_base.tiktoken, gpt2.tiktoken).
  const first = bytes.find((b) => b !== 32 && b !== 10 && b !== 13 && b !== 9);
  if (!fileName || (!/\.(json|tiktoken)$/i.test(fileName) && first !== 0x7b)) {
    if (first === 0x7b) fileName = "vocabulary.tokenizer.json";
    else throw new Error('Cell: pass { name } with the file name of this vocabulary, for example { name: "cl100k_base.tiktoken" }');
  }
  const hf = /\.json$/i.test(fileName) || first === 0x7b;
  return buildTokenizer(bytes, fileName, { table, special, addSpecial, signal, defaultSpecial: hf ? "allow" : "deny" });
}

export const Cell = Object.freeze({
  load,
  fromGGUF,
  vocabularies: (): VocabularyInfo[] => Object.entries(VOCABULARIES).map(([id, v]) => ({ id, ...v })),
});
export default Cell;

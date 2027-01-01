// plasma-tok JS wrapper: works in browsers and Node (ES module, no dependencies).
//   const tok = await load(wasmBytesOrResponseOrUrl);
//   tok.loadVocab(bytes, { name: "gpt2.tokenizer.json", table: wwtBytes });   // name drives format + pre-tokenizer inference; table is optional
//   tok.setOptions({ special: "allow" | "text" | "deny", addSpecial: true });
//   tok.encodeBytes(Uint8Array) -> Uint32Array;  tok.encode("text") -> Uint32Array;  tok.decode(ids) -> string;  tok.decodeBytes(ids) -> Uint8Array
//
// Results. encode/encodeBytes return a Uint32Array COPY that you own (default), so nothing you hold can be invalidated by a later call.
// Pass { view: true } to get a no-copy Uint32Array VIEW of the module's linear memory instead (it saves one copy: about 0.3 us on a 1 KB prompt, nothing
// measurable at 64 KB). A view is valid only until the next call of encode, encodeBytes, decode, decodeBytes, loadVocab or free on the same tokenizer:
// any of them may overwrite the buffer, and any of them may grow the memory, which detaches the view (it then reads as length 0). Read or `.slice()` it
// before then. { copy: true } is accepted (same as the default); { copy: false } means { view: true } (the round-2 spelling).
// Passing ids back. Every method that takes ids (decode, decodeBytes) copies a view of the module's memory before it allocates, so decode(encode(text, { view: true }))
// is safe. A view this wrapper issued that is no longer valid (an earlier call ran since, even one that only overwrote the buffer) is detected and throws.
// What cannot be detected: a view you made yourself over the module's memory or a subarray() of an issued view (the wrapper does not know their age: they are
// copied before use, so they never detach mid-call, but their contents may be stale); and an already-detached array that does not come from this wrapper reads as
// an empty array (length 0) on engines without ArrayBuffer.prototype.detached.
// Input. encodeBytes reads UTF-8 bytes. encode(text) writes the string straight into the module's input buffer with TextEncoder.encodeInto (no
// intermediate byte array, no string is created on the way back). Lone surrogates become U+FFFD, as with TextEncoder.
// Whole-word table. `table` is the optional <sha256-of-vocabulary-file>.wwt file, kept apart from the module (the module is the same for every
// vocabulary). It is accepted only for the byte-identical vocabulary file it was built from; without it every id is still exact, only slower.
// The WebAssembly module is stateless (Blood has no global state), so the loaded tokenizer lives in four arrays in linear memory
// that this wrapper passes to every call. One boundary crossing per encode/decode call.

type Bytes = Uint8Array<ArrayBuffer>;
type Call<R = number> = (...args: (number | bigint)[]) => R;
export type SpecialMode = "allow" | "text" | "deny";
export type TokenIds = ArrayLike<number | bigint> | Iterable<number | bigint>;
/** Results are copies by default; `view: true` returns a view that the next call may overwrite (see above). */
export interface ResultOptions { view?: boolean; copy?: boolean }
export type WasmSource = string | URL | Response | BufferSource;

/** What cell.wasm exports (plasma-tok-wasm/src). Pointers and lengths are u32. */
interface Wasm {
  memory: WebAssembly.Memory;
  __wasm_call_ctors?: () => void;
  blood_alloc: Call;
  blood_free: Call;
  plasma_pack: Call;
  plasma_encode: Call<bigint>;
  plasma_decode: Call<bigint>;
}

/** The loaded tokenizer: four arrays in WebAssembly memory, each a pointer and a length. */
interface Packed { hdr: number; hn: number; b8: number; n8: number; b32: number; n32: number; b64: number; n64: number; prefix: number }

export interface Wrapper {
  wasmBytes: number;
  loadVocab(vocabBytes: Uint8Array | ArrayBuffer, options?: { name?: string; table?: Uint8Array | ArrayBuffer | null }): Wrapper;
  setOptions(options?: { special?: SpecialMode; addSpecial?: boolean }): Wrapper;
  encodeBytes(data: Uint8Array, options?: ResultOptions): Uint32Array;
  encode(text: string, options?: ResultOptions): Uint32Array;
  decodeBytes(ids: TokenIds): Uint8Array;
  decode(ids: TokenIds): string;
  free(): void;
}

const SPECIAL = { allow: 0, text: 1, deny: 2 };
const FAILED = 0xFFFFFFFFFFFFFFFFn; // the exports return u64; wasm i64 results arrive as signed BigInts, so they are normalised first

// Token ids are u32. `Uint32Array.from` would silently wrap -1 to 4294967295, truncate 1.5 to 1 and turn "65" or NaN into a valid id,
// so arrays are checked element by element instead. A Uint32Array is returned as it is (the caller makes the copy of a view of module memory).
function toIds(ids: TokenIds): Uint32Array {
  if (ids instanceof Uint32Array) return ids;
  if (ids == null || typeof (ids as Iterable<number>)[Symbol.iterator] !== "function") throw new TypeError("plasma-tok: decode needs an array of token ids");
  if (!Array.isArray(ids) && !ArrayBuffer.isView(ids)) ids = Array.from(ids);
  const out = new Uint32Array((ids as ArrayLike<number>).length);
  let i = 0;
  for (const x of ids as Iterable<number | bigint>) {
    const ok = typeof x === "number" ? Number.isInteger(x) && x >= 0 && x <= 0xFFFFFFFF : typeof x === "bigint" && x >= 0n && x <= 0xFFFFFFFFn;
    if (!ok) throw new RangeError(`plasma-tok: token id at index ${i} is not an integer in 0..4294967295: ${typeof x === "bigint" ? x + "n" : typeof x === "string" ? JSON.stringify(x) : String(x)}`);
    out[i++] = Number(x);
  }
  return out;
}

export async function load(source: WasmSource): Promise<Wrapper> {
  let bytes = source as BufferSource;
  if (typeof source === "string" || (typeof URL !== "undefined" && source instanceof URL)) {
    const res = await fetch(source);
    bytes = await res.arrayBuffer();
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    bytes = await source.arrayBuffer();
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const e = instance.exports as unknown as Wasm;
  if (e.__wasm_call_ctors) e.__wasm_call_ctors();
  const alloc = (n: number) => { const p = e.blood_alloc(Math.max(n, 1), 16) >>> 0; if (!p) throw new Error("plasma-tok: out of memory"); return p; };
  const free = (p: number, n: number) => { if (p) e.blood_free(p, Math.max(n, 1)); };
  const u8 = (p: number, n: number): Bytes => new Uint8Array(e.memory.buffer, p, n);
  const u32 = (p: number, n: number) => new Uint32Array(e.memory.buffer, p, n);
  const u64 = (p: number, n: number) => new BigUint64Array(e.memory.buffer, p, n);
  const wantView = ({ view, copy }: ResultOptions = {}) => view !== undefined ? !!view : copy === false;
  const dec = new TextDecoder("utf-8");
  const enc = new TextEncoder();

  const ERR_CAP = 1024;
  let errp = 0, infop = 0; // control blocks: allocated by loadVocab (again after free())
  const ensureCtl = () => { if (!errp) { errp = alloc(ERR_CAP); infop = alloc(16); } };
  // Views handed out with { view: true } -> the epoch they were made in. The epoch moves on every call that may overwrite the buffers or grow the memory.
  let epoch = 0;
  const issued = new WeakMap<object, number>();
  const STALE = "plasma-tok: this Uint32Array is a view of the tokenizer's memory from an earlier call and is no longer valid (the memory was overwritten or grown since). Use encode(text) without { view: true } for a copy you can keep, or .slice() the view before the next call";
  // Ids for a decode: checks an issued view for age, and copies anything that lives in this module's memory *before* the caller allocates (an alloc may grow the memory).
  const idsIn = (ids: TokenIds): Uint32Array => {
    if (ArrayBuffer.isView(ids)) {
      const born = issued.get(ids);
      if (born !== undefined && born !== epoch) throw new Error(STALE);
      if ((ids.buffer as ArrayBuffer).detached === true) throw new Error("plasma-tok: the array of ids is detached (its memory was transferred or the WebAssembly memory grew)");
      if (ids instanceof Uint32Array && ids.buffer === e.memory.buffer) return ids.slice();
    }
    return toIds(ids);
  };
  let v: Packed | null = null; // { hdr:[p,n], b8, b32, b64 }
  let defaultSpecial: SpecialMode = "allow";
  let opts: { special: SpecialMode | null; addSpecial: boolean } = { special: null, addSpecial: true };
  let inBuf = 0, inCap = 0, outBuf = 0, outCap = 0;

  const errText = (n: bigint) => dec.decode(u8(errp, Math.min(Number(n), ERR_CAP)).slice());
  const ensureIn = (n: number) => { if (n > inCap) { free(inBuf, inCap); inCap = Math.max(n, 65536) * 2; inBuf = alloc(inCap); } };
  const ensureOut = (n: number) => { if (n > outCap) { free(outBuf, outCap * 4); outCap = Math.max(n, 16384) * 2; outBuf = alloc(outCap * 4); } };

  function release() {
    if (!v) return;
    free(v.hdr, v.hn * 8); free(v.b8, v.n8); free(v.b32, v.n32 * 4); free(v.b64, v.n64 * 8);
    v = null;
  }

  // Encodes the n UTF-8 bytes already in the input buffer; returns a copy of the output buffer, or a registered view of it.
  function run(n: number, view: boolean): Uint32Array {
    ensureOut(n + v!.prefix + 16); // at most one id per byte, plus the ids every encoding starts with
    const mode = SPECIAL[opts.special ?? defaultSpecial] | ((opts.addSpecial ? 1 : 0) << 8);
    const r = BigInt.asUintN(64, e.plasma_encode(v!.hdr, v!.hn, v!.b8, v!.n8, v!.b32, v!.n32, v!.b64, v!.n64, inBuf, n, mode, outBuf, outCap, errp, ERR_CAP, infop, 2));
    if (r === FAILED) throw new Error(errText(u64(infop, 2)[0]));
    const ids = u32(outBuf, Number(r));
    if (!view) return ids.slice();
    issued.set(ids, epoch);
    return ids;
  }

  const api: Wrapper = {
    wasmBytes: bytes.byteLength,
    loadVocab(vocabBytes, { name = "vocab", table = null } = {}) {
      epoch++; ensureCtl();
      vocabBytes = vocabBytes instanceof Uint8Array ? vocabBytes : new Uint8Array(vocabBytes);
      const tableBytes: Uint8Array = table == null ? new Uint8Array(0) : table instanceof Uint8Array ? table : new Uint8Array(table);
      const nameBytes = enc.encode(name);
      const sp = alloc(vocabBytes.length), np = alloc(nameBytes.length), tp = alloc(tableBytes.length), sz = alloc(6 * 8);
      u8(sp, vocabBytes.length).set(vocabBytes); u8(np, nameBytes.length).set(nameBytes); u8(tp, tableBytes.length).set(tableBytes);
      try {
        let r = e.plasma_pack(sp, vocabBytes.length, np, nameBytes.length, tp, tableBytes.length, 0, 0, 0, 0, 0, 0, 0, 0, sz, 6, errp, ERR_CAP);
        if (r === 2) throw new Error(errText(u64(sz, 6)[4]));
        const s = Array.from(u64(sz, 6)).map(Number);
        const [hn, n8, n32, n64] = s, prefix = s[5];
        const hdr = alloc(hn * 8), b8 = alloc(n8), b32 = alloc(n32 * 4), b64 = alloc(n64 * 8);
        r = e.plasma_pack(sp, vocabBytes.length, np, nameBytes.length, tp, tableBytes.length, hdr, hn, b8, n8, b32, n32, b64, n64, sz, 6, errp, ERR_CAP);
        if (r !== 0) { free(hdr, hn * 8); free(b8, n8); free(b32, n32 * 4); free(b64, n64 * 8); throw new Error(r === 2 ? errText(u64(sz, 6)[4]) : "plasma-tok: load failed"); }
        release();
        v = { hdr, hn, b8, n8, b32, n32, b64, n64, prefix };
        const isGguf = vocabBytes.length >= 4 && vocabBytes[0] === 0x47 && vocabBytes[1] === 0x47 && vocabBytes[2] === 0x55 && vocabBytes[3] === 0x46;
        defaultSpecial = isGguf || name.endsWith(".json") || (vocabBytes.length && vocabBytes[0] === 0x7b) ? "allow" : "deny";
      } finally { free(sp, vocabBytes.length); free(np, nameBytes.length); free(tp, tableBytes.length); free(sz, 48); }
      return api;
    },
    setOptions({ special, addSpecial } = {}) {
      if (special !== undefined) { if (!(special in SPECIAL)) throw new Error("plasma-tok: special must be allow, text or deny"); opts.special = special; }
      if (addSpecial !== undefined) opts.addSpecial = !!addSpecial;
      return api;
    },
    encodeBytes(data, o) {
      if (!v) throw new Error("plasma-tok: no vocabulary loaded");
      epoch++;
      const n = data.length;
      ensureIn(n);
      u8(inBuf, n).set(data);
      return run(n, wantView(o));
    },
    encode(text, o) {
      if (!v) throw new Error("plasma-tok: no vocabulary loaded");
      epoch++;
      ensureIn(text.length * 3); // UTF-8 needs at most 3 bytes per UTF-16 code unit
      const n = enc.encodeInto(text, u8(inBuf, inCap)).written;
      return run(n, wantView(o));
    },
    decodeBytes(ids: TokenIds) {
      if (!v) throw new Error("plasma-tok: no vocabulary loaded");
      ids = idsIn(ids); // before anything is allocated, and before the epoch moves
      epoch++;
      const ip = alloc((ids as Uint32Array).length * 4); u32(ip, (ids as Uint32Array).length).set(ids as Uint32Array);
      let cap = (ids as Uint32Array).length * 8 + 64, op = alloc(cap);
      try {
        let r = BigInt.asUintN(64, e.plasma_decode(v.hdr, v.hn, v.b8, v.n8, v.b32, v.n32, v.b64, v.n64, ip, (ids as Uint32Array).length, op, cap, errp, ERR_CAP, infop, 2));
        if (r === FAILED) throw new Error(errText(u64(infop, 2)[0]));
        if (Number(r) > cap) {
          free(op, cap); cap = Number(r); op = alloc(cap);
          r = BigInt.asUintN(64, e.plasma_decode(v.hdr, v.hn, v.b8, v.n8, v.b32, v.n32, v.b64, v.n64, ip, (ids as Uint32Array).length, op, cap, errp, ERR_CAP, infop, 2));
        }
        return u8(op, Number(r)).slice();
      } finally { free(ip, (ids as Uint32Array).length * 4); free(op, cap); }
    },
    decode(ids) { return dec.decode(api.decodeBytes(ids)); },
    free() { epoch++; release(); free(inBuf, inCap); free(outBuf, outCap * 4); free(errp, ERR_CAP); free(infop, 16); inBuf = inCap = outBuf = outCap = errp = infop = 0; },
  };
  return api;
}

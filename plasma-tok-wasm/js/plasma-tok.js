// plasma-tok JS wrapper: works in browsers and Node (ES module, no dependencies).
//   const tok = await load(wasmBytesOrResponseOrUrl);
//   tok.loadVocab(bytes, { name: "gpt2.tokenizer.json" });   // name drives format + pre-tokenizer inference
//   tok.setOptions({ special: "allow" | "text" | "deny", addSpecial: true });
//   tok.encode("text") -> Uint32Array;  tok.encodeBytes(Uint8Array) -> Uint32Array;  tok.decode(ids) -> string;  tok.decodeBytes(ids) -> Uint8Array
// The WebAssembly module is stateless (Blood has no global state), so the loaded tokenizer lives in four arrays in linear memory
// that this wrapper passes to every call. One boundary crossing per encode/decode call.

const SPECIAL = { allow: 0, text: 1, deny: 2 };

export async function load(source) {
  let bytes = source;
  if (typeof source === "string" || (typeof URL !== "undefined" && source instanceof URL)) {
    const res = await fetch(source);
    bytes = await res.arrayBuffer();
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    bytes = await source.arrayBuffer();
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const e = instance.exports;
  if (e.__wasm_call_ctors) e.__wasm_call_ctors();
  const alloc = (n) => { const p = e.blood_alloc(Math.max(n, 1), 16) >>> 0; if (!p) throw new Error("plasma-tok: out of memory"); return p; };
  const free = (p, n) => { if (p) e.blood_free(p, Math.max(n, 1)); };
  const u8 = (p, n) => new Uint8Array(e.memory.buffer, p, n);
  const u32 = (p, n) => new Uint32Array(e.memory.buffer, p, n);
  const u64 = (p, n) => new BigUint64Array(e.memory.buffer, p, n);
  const dec = new TextDecoder("utf-8");
  const enc = new TextEncoder();

  const ERR_CAP = 1024;
  const errp = alloc(ERR_CAP);
  const infop = alloc(16);
  let v = null; // { hdr:[p,n], b8, b32, b64 }
  let defaultSpecial = "allow";
  let opts = { special: null, addSpecial: true };
  let inBuf = 0, inCap = 0, outBuf = 0, outCap = 0;

  const errText = (n) => dec.decode(u8(errp, Math.min(Number(n), ERR_CAP)).slice());
  const ensureIn = (n) => { if (n > inCap) { free(inBuf, inCap); inCap = Math.max(n, 65536) * 2; inBuf = alloc(inCap); } };
  const ensureOut = (n) => { if (n > outCap) { free(outBuf, outCap * 4); outCap = Math.max(n, 16384) * 2; outBuf = alloc(outCap * 4); } };

  function release() {
    if (!v) return;
    free(v.hdr, v.hn * 8); free(v.b8, v.n8); free(v.b32, v.n32 * 4); free(v.b64, v.n64 * 8);
    v = null;
  }

  const api = {
    wasmBytes: bytes.byteLength,
    loadVocab(vocabBytes, { name = "vocab" } = {}) {
      vocabBytes = vocabBytes instanceof Uint8Array ? vocabBytes : new Uint8Array(vocabBytes);
      const nameBytes = enc.encode(name);
      const sp = alloc(vocabBytes.length), np = alloc(nameBytes.length), sz = alloc(5 * 8);
      u8(sp, vocabBytes.length).set(vocabBytes); u8(np, nameBytes.length).set(nameBytes);
      try {
        let r = e.plasma_pack(sp, vocabBytes.length, np, nameBytes.length, 0, 0, 0, 0, 0, 0, 0, 0, sz, 5, errp, ERR_CAP);
        if (r === 2) throw new Error(errText(u64(sz, 5)[4]));
        const s = Array.from(u64(sz, 5)).map(Number);
        const [hn, n8, n32, n64] = s;
        const hdr = alloc(hn * 8), b8 = alloc(n8), b32 = alloc(n32 * 4), b64 = alloc(n64 * 8);
        r = e.plasma_pack(sp, vocabBytes.length, np, nameBytes.length, hdr, hn, b8, n8, b32, n32, b64, n64, sz, 5, errp, ERR_CAP);
        if (r !== 0) { free(hdr, hn * 8); free(b8, n8); free(b32, n32 * 4); free(b64, n64 * 8); throw new Error(r === 2 ? errText(u64(sz, 5)[4]) : "plasma-tok: load failed"); }
        release();
        v = { hdr, hn, b8, n8, b32, n32, b64, n64 };
        defaultSpecial = name.endsWith(".json") || (vocabBytes.length && vocabBytes[0] === 0x7b) ? "allow" : "deny";
      } finally { free(sp, vocabBytes.length); free(np, nameBytes.length); free(sz, 40); }
      return api;
    },
    setOptions({ special, addSpecial } = {}) {
      if (special !== undefined) { if (!(special in SPECIAL)) throw new Error("plasma-tok: special must be allow, text or deny"); opts.special = special; }
      if (addSpecial !== undefined) opts.addSpecial = !!addSpecial;
      return api;
    },
    encodeBytes(data) {
      if (!v) throw new Error("plasma-tok: no vocabulary loaded");
      const n = data.length;
      ensureIn(n); ensureOut(n + 16);
      u8(inBuf, n).set(data);
      const mode = SPECIAL[opts.special ?? defaultSpecial] | ((opts.addSpecial ? 1 : 0) << 8);
      const r = e.plasma_encode(v.hdr, v.hn, v.b8, v.n8, v.b32, v.n32, v.b64, v.n64, inBuf, n, mode, outBuf, outCap, errp, ERR_CAP, infop, 2);
      if (r === 0xFFFFFFFFFFFFFFFFn) throw new Error(errText(u64(infop, 2)[0]));
      return u32(outBuf, Number(r)).slice();
    },
    encode(text) { return api.encodeBytes(enc.encode(text)); },
    decodeBytes(ids) {
      if (!v) throw new Error("plasma-tok: no vocabulary loaded");
      ids = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
      const ip = alloc(ids.length * 4); u32(ip, ids.length).set(ids);
      let cap = ids.length * 8 + 64, op = alloc(cap);
      try {
        let r = e.plasma_decode(v.hdr, v.hn, v.b8, v.n8, v.b32, v.n32, v.b64, v.n64, ip, ids.length, op, cap, errp, ERR_CAP, infop, 2);
        if (r === 0xFFFFFFFFFFFFFFFFn) throw new Error(errText(u64(infop, 2)[0]));
        if (Number(r) > cap) {
          free(op, cap); cap = Number(r); op = alloc(cap);
          r = e.plasma_decode(v.hdr, v.hn, v.b8, v.n8, v.b32, v.n32, v.b64, v.n64, ip, ids.length, op, cap, errp, ERR_CAP, infop, 2);
        }
        return u8(op, Number(r)).slice();
      } finally { free(ip, ids.length * 4); free(op, cap); }
    },
    decode(ids) { return dec.decode(api.decodeBytes(ids)); },
    free() { release(); },
  };
  return api;
}

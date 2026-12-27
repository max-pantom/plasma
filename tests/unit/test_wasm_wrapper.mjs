// Unit tests for the WASM wrapper (plasma-tok-wasm/js/plasma-tok.js): decode id validation, output capacity for long prefixes,
// and load errors reaching the caller. Synthetic vocabularies only. Run: node tests/unit/test_wasm_wrapper.mjs
// Needs demo/dist/plasma_tok.wasm. PLASMA_WRAPPER / PLASMA_WASM override the paths (used to check the old code fails these tests).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(path.dirname(here));
const wrapper = process.env.PLASMA_WRAPPER || path.join(root, "plasma-tok-wasm", "js", "plasma-tok.js");
const wasm = process.env.PLASMA_WASM || path.join(root, "demo", "dist", "plasma_tok.wasm");
const { load } = await import(wrapper);

function b2u() {
  const bs = []; for (let i = 33; i < 127; i++) bs.push(i); for (let i = 161; i < 173; i++) bs.push(i); for (let i = 174; i < 256; i++) bs.push(i);
  const cs = bs.slice(); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const m = {}; bs.forEach((b, i) => (m[b] = String.fromCharCode(cs[i]))); return m;
}
const B2U = b2u();
function tiny({ added = [], post = null, extra = {}, top = {} } = {}) {
  const vocab = {}; for (let b = 0; b < 256; b++) vocab[B2U[b]] = b; Object.assign(vocab, extra);
  return new TextEncoder().encode(JSON.stringify({
    version: "1.0", truncation: null, padding: null, added_tokens: added, normalizer: null,
    pre_tokenizer: { type: "ByteLevel", add_prefix_space: false, trim_offsets: true, use_regex: true },
    post_processor: post, decoder: { type: "ByteLevel" },
    model: { type: "BPE", dropout: null, unk_token: null, continuing_subword_prefix: null, end_of_word_suffix: null, fuse_unk: false, byte_fallback: false, vocab, merges: [] },
    ...top,
  }));
}
const added = (content, id) => ({ id, content, single_word: false, lstrip: false, rstrip: false, normalized: false, special: true });
const template = (name, ids, repeat) => ({
  type: "TemplateProcessing",
  single: [...Array(repeat).fill({ SpecialToken: { id: name, type_id: 0 } }), { Sequence: { id: "A", type_id: 0 } }],
  pair: [], special_tokens: { [name]: { id: name, ids, tokens: [name] } },
});

let fails = 0, total = 0;
const check = (label, ok, detail = "") => { total++; if (!ok) fails++; console.log((ok ? "PASS " : "FAIL ") + label + (ok ? "" : "   -> " + detail)); };
const throws = (label, fn, needle) => {
  try { const r = fn(); check(label, false, "did not throw; returned " + JSON.stringify(Array.from(r ?? []).slice?.(0, 8) ?? r)); }
  catch (e) { check(label, String(e.message).toLowerCase().includes(needle.toLowerCase()), String(e.message)); }
};

const tok = await load(fs.readFileSync(wasm));
tok.loadVocab(tiny(), { name: "t.json" });
tok.setOptions({ special: "allow", addSpecial: true });

// ---- decode validates ids instead of letting Uint32Array.from coerce them
check("decode of valid ids", tok.decode([104, 105]) === "hi");
check("decode of Uint32Array", tok.decode(Uint32Array.of(104, 105)) === "hi");
check("decode of BigInt ids", tok.decode([104n, 105n]) === "hi");
throws("decode -1 does not wrap to 4294967295", () => tok.decode([-1]), "index 0");
throws("decode 1.5 does not truncate to 1", () => tok.decode([104, 1.5]), "index 1");
throws("decode 4294967361 does not wrap to 65", () => tok.decode([4294967361]), "4294967361");
throws("decode 2^32 does not wrap to 0", () => tok.decode([2 ** 32]), "4294967296");
throws("decode NaN does not become 0", () => tok.decode([NaN]), "NaN");
throws("decode Infinity", () => tok.decode([Infinity]), "Infinity");
throws('decode string "65" is not coerced', () => tok.decode(["65"]), '"65"');
throws("decode null / undefined", () => tok.decode([null]), "null");
throws("decode BigInt above u32", () => tok.decode([2n ** 32n]), "4294967296n");
throws("decode negative BigInt", () => tok.decode([-1n]), "-1n");
throws("decode of a non-iterable", () => tok.decode(5), "array");
throws("decode of an unknown (but valid u32) id", () => tok.decode([4294967295]), "unknown token id");
check("decode still works after errors", tok.decode([104, 105]) === "hi");

// ---- output capacity: every encoding starts with the template's ids, so capacity must cover text + prefix
for (const reps of [1, 17, 40, 40000]) {
  const tk = await load(fs.readFileSync(wasm)); // fresh instance: the output buffer only grows, so each case starts from its smallest size
  tk.loadVocab(tiny({ added: [added("<s>", 300)], post: template("<s>", [300], reps) }), { name: "t.json" });
  tk.setOptions({ special: "allow", addSpecial: true });
  let got;
  try { got = tk.encode("a"); } catch (e) { got = String(e.message); }
  check(`prefix of ${reps} ids + 1 byte encodes to ${reps + 1} ids`, got instanceof Uint32Array && got.length === reps + 1 && got[0] === 300 && got[reps] === 97, typeof got === "string" ? got : "length " + got.length);
  let big;
  try { big = tk.encode("x".repeat(100000)); } catch (e) { big = String(e.message); }
  check(`prefix of ${reps} ids + 100000 bytes`, big instanceof Uint32Array && big.length === reps + 100000, typeof big === "string" ? big : "length " + big.length);
}

// ---- encode/decode failures carry the real message (the u64 FAILED marker arrives as a signed -1n and must still be recognised)
tok.loadVocab(tiny({ added: [added("<s>", 300)] }), { name: "t.json" });
tok.setOptions({ special: "deny", addSpecial: false });
throws("encode in deny mode reports the special token", () => tok.encode("a <s> b"), "special token id 300");
tok.setOptions({ special: "allow", addSpecial: true });

// ---- load errors reach the caller with their real message, and a failed load keeps the previous vocabulary
tok.loadVocab(tiny(), { name: "t.json" });
throws("truncation error reaches JS", () => tok.loadVocab(tiny({ top: { truncation: { max_length: 8 } } }), { name: "t.json" }), "truncation");
throws("duplicate id error reaches JS", () => tok.loadVocab(tiny({ extra: { zz: 7 } }), { name: "t.json" }), "duplicate token id 7");
throws("huge id error reaches JS (and returns quickly)", () => tok.loadVocab(tiny({ extra: { zz: 3000000000 } }), { name: "t.json" }), "3000000000");
throws("not json", () => tok.loadVocab(new TextEncoder().encode("{this is not json"), { name: "t.json" }), "json");
throws("not a tokenizer at all", () => tok.loadVocab(new Uint8Array([1, 2, 3, 255, 254]), { name: "x.bin" }), "plasma-tok");
check("previous vocabulary still usable after failed loads", tok.encode("hi").length === 2);


// ---- result views, copies and ids that live in the module's memory (a decode allocates; an allocation may grow the memory and detach every view)
{
  const mk = async () => { const t = await load(fs.readFileSync(wasm)); t.loadVocab(tiny(), { name: "t.json" }); t.setOptions({ special: "allow", addSpecial: true }); return t; };
  const eqIds = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  const bytesOf = (t) => Uint8Array.from(Buffer.from(t, "latin1"));
  for (const [label, text] of [["16 bytes", "a b c d a b c d "], ["64 KB", "a b c d ".repeat(8192)], ["8 MB (the memory grows)", "a b c d ".repeat(1000000)]]) {
    const t = await mk();
    // 1) view -> decode: the original failure (decode allocates, the memory grows, the view detaches, the text comes back empty)
    const view = t.encode(text, { view: true });
    check(`${label}: { view: true } returns a view of the module memory`, view instanceof Uint32Array && view.buffer.byteLength > view.byteLength && view.length === text.length);
    check(`${label}: decode(encode(text, { view: true })) round-trips`, t.decode(view) === text);
    const v2 = t.encodeBytes(bytesOf(text), { view: true });
    check(`${label}: decodeBytes(encodeBytes(bytes, { view: true })) round-trips`, Buffer.from(t.decodeBytes(v2)).toString("latin1") === text);
    // 2) the default is a copy that stays valid however much memory later calls use
    const c = t.encode(text);
    const other = t.encode("x".repeat(text.length * 3 + 100000)); // allocates more: grows the memory when the first one was big
    check(`${label}: the default result is a copy that survives later calls`, c.length === text.length && c[0] === 97 && c.buffer.byteLength === c.byteLength && t.decode(c) === text && other.length === text.length * 3 + 100000);
    check(`${label}: { copy: true } is the default`, eqIds(t.encode(text.slice(0, 16), { copy: true }), t.encode(text.slice(0, 16))));
  }
  const t = await mk();
  const small = "hello ";
  // 3) stale views are detected: overwritten (same buffer) ...
  const a = t.encode(small, { view: true });
  const aCopy = a.slice();
  const b = t.encode("zzzzzz", { view: true });
  check("an earlier view was overwritten by the next call (the hazard being guarded)", a.buffer === b.buffer && !eqIds(a, aCopy));
  throws("decode of an overwritten view throws instead of returning the wrong text", () => t.decode(a), "no longer valid");
  throws("decodeBytes of an overwritten view throws", () => t.decodeBytes(a), "no longer valid");
  check("the newest view is still accepted", t.decode(b) === "zzzzzz");
  // ... and detached by memory growth
  const d = t.encode(small, { view: true });
  t.encode("q".repeat(20_000_000));
  check("memory growth detaches an old view (length 0)", d.length === 0);
  throws("decode of a detached view throws instead of returning an empty string", () => t.decode(d), "no longer valid");
  // a view is stale after decode / loadVocab / free as well
  const e1 = t.encode(small, { view: true }); t.decode([104]);
  throws("a view is stale after decode", () => t.decode(e1), "no longer valid");
  const e2 = t.encode(small, { view: true }); t.loadVocab(tiny(), { name: "t.json" });
  throws("a view is stale after loadVocab", () => t.decode(e2), "no longer valid");
  // 4) what is not detected is still safe: a subarray or a self-made view over the module memory is copied before the allocation
  const f = t.encode("hello world", { view: true });
  check("a subarray of a fresh view decodes (copied first)", t.decode(f.subarray(0, 5)) === "hello");
  // 5) the round-2 spelling, and ids that are the caller's own
  const g = t.encode(small, { copy: false });
  check("{ copy: false } still gives a view", g.buffer.byteLength > g.byteLength && eqIds(g, [104, 101, 108, 108, 111, 32]));
  check("a caller-owned Uint32Array decodes as before", t.decode(Uint32Array.of(104, 105)) === "hi");
  if ("detached" in ArrayBuffer.prototype) {
    const u = Uint32Array.of(104, 105); structuredClone(u.buffer, { transfer: [u.buffer] });
    throws("a detached caller-owned array throws instead of decoding as empty", () => t.decode(u), "detached");
  }
  // 6) free() releases the control blocks too: a later load must still report its error text correctly and encode must work
  t.free();
  throws("encode after free reports no vocabulary", () => t.encode("a"), "no vocabulary");
  throws("a failing load after free() reports the real error", () => t.loadVocab(tiny({ extra: { zz: 7 } }), { name: "t.json" }), "duplicate token id 7");
  t.loadVocab(tiny(), { name: "t.json" });
  check("load, encode and decode work again after free()", t.decode(t.encode("again", { view: true })) === "again");
}

console.log(`wasm wrapper tests: ${total} cases, ${fails} failures`);
process.exit(fails ? 1 : 0);

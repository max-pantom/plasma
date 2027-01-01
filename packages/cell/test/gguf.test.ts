// Run: node --test packages/cell/test/gguf.test.ts   (after scripts/build-packages.sh)
// Checks Cell.fromGGUF() and pulse.wasm's GGUF vocabulary loader against exact Hugging Face
// `tokenizers` 1.0.1 reference IDs for Qwen2.5-0.5B-Instruct and DeepSeek-R1-Distill-Qwen-1.5B.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

const here = new URL(".", import.meta.url);
const root = process.env.PLASMA_ROOT ? resolve(process.env.PLASMA_ROOT) : resolve(new URL("../../..", here).pathname);
const { Cell } = await import(process.env.CELL_MODULE ?? new URL("../dist/index.js", here).href);
const network = process.env.CELL_NETWORK !== "0";

const LOCAL_QWEN_GGUF = process.env.PULSE_MODEL ? resolve(process.env.PULSE_MODEL) : resolve(root, "data/models/qwen2.5-0.5b-instruct-q4_0.gguf");
const QWEN_GGUF_URL =
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf";
const DEEPSEEK_GGUF_URL =
  "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/9cc28b17e86fa2415fcb070f8ee5ec27c965aa61/DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf";

// Exact IDs computed with Hugging Face `tokenizers` 1.0.1 from the official tokenizer.json files.
const QWEN25_REF = [
  ["Hello, world!", [9707, 11, 1879, 0]],
  ["The quick brown fox jumps over the lazy dog.", [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13]],
  ["  leading spaces and\ttabs\nnewlines\n\n", [220, 6388, 12621, 323, 3244, 3435, 198, 931, 7969, 271]],
  ["Ünïcödé, 日本語のテキスト, emoji 🙂👍🏽", [52491, 77, 37572, 66, 2956, 128505, 11, 75402, 21894, 102819, 15767, 56833, 61803, 70534, 11, 42365, 27484, 144349, 145375]],
  ["def f(x):\n    return x**2  # square", [750, 282, 2075, 982, 262, 470, 856, 334, 17, 220, 671, 9334]],
  ["e\u0301", [963]],
  ["<|im_start|>user\nHi<|im_end|>\n<|endoftext|>", [151644, 872, 198, 13048, 151645, 198, 151643]],
  ['<tool_call>{"name":"x"}</tool_call>', [151657, 4913, 606, 3252, 87, 9207, 151658]],
  ["", []],
];

const DEEPSEEK_REF = [
  ["Hello, world!", [9707, 11, 1879, 0]],
  ["e\u0301", [963]],
  [
    "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>ok</think>Hello<｜end▁of▁sentence｜>",
    [151646, 151644, 13048, 151645, 151648, 562, 151649, 9707, 151643],
  ],
  // Qwen2.5 ChatML tokens are NOT special tokens in DeepSeek-R1-Distill-Qwen!
  ["<|im_start|>user<|im_end|>", [27, 91, 318, 4906, 91, 29, 872, 27, 91, 318, 6213, 91, 29]],
  ['<tool_call>{"name":"x"}</tool_call>', [151657, 4913, 606, 3252, 87, 9207, 151658]],
  ["Ünïcödé, 日本語のテキスト, emoji 🙂👍🏽", [52491, 77, 37572, 66, 2956, 128505, 11, 75402, 21894, 102819, 15767, 56833, 61803, 70534, 11, 42365, 27484, 144349, 145375]],
  ["", []],
];

// Helper: build a minimal valid GGUF v3 header with given string KV pairs (no tensors).
function makeMinimalGguf(kvEntries) {
  const enc = new TextEncoder();
  const chunks = [];
  const pushU32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); chunks.push(b); };
  const pushU64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); chunks.push(b); };
  const pushStr = (s) => { const bytes = enc.encode(s); pushU64(bytes.length); chunks.push(bytes); };
  chunks.push(enc.encode("GGUF"));
  pushU32(3); // version
  pushU64(0); // tensor_count
  pushU64(kvEntries.length);
  for (const [k, v] of kvEntries) {
    pushStr(k);
    pushU32(8); // GGUF_TYPE_STRING
    pushStr(v);
  }
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

test("Cell.fromGGUF: Qwen2.5-0.5B GGUF header matches HF tokenizers IDs", { skip: !existsSync(LOCAL_QWEN_GGUF) && !network && "no local GGUF and CELL_NETWORK=0" }, async () => {
  const source = existsSync(LOCAL_QWEN_GGUF) ? LOCAL_QWEN_GGUF : QWEN_GGUF_URL;
  const tok = await Cell.fromGGUF(source);
  for (const [text, ids] of QWEN25_REF) {
    const got = tok.encode(text, { special: "allow" });
    assert.deepEqual(Array.from(got), ids, `qwen2.5 GGUF encode ${JSON.stringify(text)}`);
    if (!/<\||<tool_call>/.test(text as string) && text !== "e\u0301") {
      assert.equal(tok.decode(got), text, `qwen2.5 GGUF decode ${JSON.stringify(text)}`);
    }
  }
  // SPECIAL_TEXT keeps <tool_call> (USER_DEFINED) as token 151657 but encodes <|im_end|> (CONTROL) as plain text.
  const userText = tok.encode("<|im_end|><tool_call>", { special: "text" });
  assert.ok(!userText.includes(151645), "CONTROL <|im_end|> must not fire in text mode");
  assert.ok(userText.includes(151657), "USER_DEFINED <tool_call> remains active in text mode");
  tok.free();

  // Also test Blob header-only reading and Cell.load() auto-detection when local file is present.
  if (existsSync(LOCAL_QWEN_GGUF)) {
    const blob = new Blob([readFileSync(LOCAL_QWEN_GGUF).subarray(0, 7 * 1024 * 1024)]);
    const fromBlob = await Cell.fromGGUF(blob);
    assert.deepEqual(Array.from(fromBlob.encode("Hello, world!")), [9707, 11, 1879, 0]);
    fromBlob.free();

    const viaLoad = await Cell.load(LOCAL_QWEN_GGUF);
    assert.deepEqual(Array.from(viaLoad.encode("Hello, world!")), [9707, 11, 1879, 0]);
    viaLoad.free();
  }
});

test("Cell.fromGGUF: DeepSeek-R1-Distill-Qwen-1.5B GGUF header (Range fetch) matches HF IDs and changed special tokens", { skip: !network && "CELL_NETWORK=0" }, async () => {
  // Fetches only the ~6 MB header via HTTP Range requests, never the model weights.
  const tok = await Cell.fromGGUF(DEEPSEEK_GGUF_URL);
  for (const [text, ids] of DEEPSEEK_REF) {
    // DeepSeek GGUF sets add_bos_token=true (BOS=151646): addSpecial=false matches raw HF tokenizers.json;
    // addSpecial=true prepends 151646 matching AutoTokenizer(add_special_tokens=True).
    const noBos = tok.encode(text, { special: "allow", addSpecial: false });
    assert.deepEqual(Array.from(noBos), ids, `deepseek GGUF encode(addSpecial:false) ${JSON.stringify(text)}`);
    const withBos = tok.encode(text, { special: "allow", addSpecial: true });
    assert.deepEqual(Array.from(withBos), [151646, ...ids], `deepseek GGUF encode(addSpecial:true) ${JSON.stringify(text)}`);
  }
  assert.equal(tok.decode([151646, 151644, 13048, 151645, 151648, 562, 151649, 9707, 151643]),
    "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>ok</think>Hello<｜end▁of▁sentence｜>");
  tok.free();
});

test("Cell.fromGGUF rejects non-GGUF, vocab-less GGUF, and unsupported tokenizer models clearly", async () => {
  await assert.rejects(Cell.fromGGUF(new Uint8Array([1, 2, 3, 4])), /GGUF magic/);
  const noVocab = makeMinimalGguf([["general.architecture", "qwen2"]]);
  await assert.rejects(Cell.fromGGUF(noVocab), /no embedded vocabulary/);
  const spm = makeMinimalGguf([["general.architecture", "llama"], ["tokenizer.ggml.model", "llama"]]);
  await assert.rejects(Cell.fromGGUF(spm), /unsupported GGUF tokenizer\.ggml\.model 'llama'/);
});

test("pulse.wasm packs GGUF vocab directly, renders DeepSeek chat, and signals fallback ONLY when vocab is absent", { skip: !existsSync(resolve(root, "packages/pulse/dist/engine/pulse.wasm")) && "pulse.wasm not built" }, async () => {
  const wasmBytes = readFileSync(resolve(root, "packages/pulse/dist/engine/pulse.wasm"));
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(wasmBytes) as unknown as { instance: { exports: any } };
  wasm.__wasm_call_ctors?.();
  const alloc = (n) => wasm.blood_alloc(Math.max(n, 1), 16) >>> 0;
  const free = (p, n) => wasm.blood_free(p, Math.max(n, 1));
  const u8 = (p, n) => new Uint8Array(wasm.memory.buffer, p, n);
  const u32 = (p, n) => new Uint32Array(wasm.memory.buffer, p, n);

  const probePack = (bytes) => {
    const src = alloc(bytes.length), sizes = alloc(32), err = alloc(1024);
    try {
      u8(src, bytes.length).set(bytes);
      const status = wasm.pulse_pack(src, bytes.length, 0, 0, 0, 0, 0, 0, 0, 0, sizes, 8, err, 1024) >>> 0;
      const errBytes = u8(err, 1024);
      const zero = errBytes.indexOf(0);
      const msg = new TextDecoder().decode(zero < 0 ? errBytes : errBytes.subarray(0, zero));
      return { status, sizes: Array.from(u32(sizes, 8)), msg };
    } finally {
      free(src, bytes.length); free(sizes, 32); free(err, 1024);
    }
  };

  // 1) GGUF without any embedded vocab -> returns 2 (fallback to bundled tokenizer.json allowed)
  const noVocab = probePack(makeMinimalGguf([["general.architecture", "qwen2"]]));
  assert.equal(noVocab.status, 2, "GGUF without vocab must return fallback status 2");

  // 2) GGUF with unsupported SentencePiece vocab -> returns 0xffffffff (hard error, NEVER silently fall back to Qwen2.5)
  const spm = probePack(makeMinimalGguf([["general.architecture", "llama"], ["tokenizer.ggml.model", "llama"]]));
  assert.equal(spm.status, 0xffffffff, "GGUF with unsupported vocab must error, not fall back");
  assert.match(spm.msg, /unsupported GGUF tokenizer\.ggml\.model 'llama'/);

  // 3) DeepSeek-R1-Distill-Qwen GGUF header -> packs directly and renders DeepSeek chat template with BOS/User/Assistant/EOS
  if (network) {
    const res = await fetch(DEEPSEEK_GGUF_URL, { headers: { Range: "bytes=0-6500000" } });
    assert.ok(res.status === 206 || res.status === 200);
    const hdrBytes = new Uint8Array(await res.arrayBuffer());
    const src = alloc(hdrBytes.length), sizes = alloc(32), err = alloc(1024);
    u8(src, hdrBytes.length).set(hdrBytes);
    const probe = wasm.pulse_pack(src, hdrBytes.length, 0, 0, 0, 0, 0, 0, 0, 0, sizes, 8, err, 1024) >>> 0;
    assert.equal(probe, 1, "DeepSeek GGUF header should size cleanly");
    const sz = Array.from(u32(sizes, 8));
    assert.equal(sz[5], 151643, "DeepSeek EOS must be 151643 (<｜end▁of▁sentence｜>)");
    assert.equal(sz[7], 151665, "UNUSED GGUF padding tokens must be excluded from vocab count");
    const packed = sz.slice(0, 4).flatMap((n, i) => [alloc(n * [8, 1, 4, 8][i]), n]);
    assert.equal(wasm.pulse_pack(src, hdrBytes.length, ...packed, sizes, 8, err, 1024) >>> 0, 0);
    const json = new TextEncoder().encode(JSON.stringify([{ role: "user", content: "Hi" }]));
    const jp = alloc(json.length), out = alloc(256 * 4);
    u8(jp, json.length).set(json);
    const n = wasm.pulse_chat(...packed, jp, json.length, out, 256, err, 1024) >>> 0;
    assert.deepEqual(Array.from(u32(out, n)), [151646, 151644, 13048, 151645],
      "DeepSeek chat prompt must be [<｜begin▁of▁sentence｜>, <｜User｜>, 'Hi', <｜Assistant｜>]");
    free(src, hdrBytes.length); free(sizes, 32); free(err, 1024); free(jp, json.length); free(out, 256 * 4);
    for (let i = 0; i < 8; i += 2) free(packed[i], packed[i + 1] * [8, 1, 4, 8][i / 2]);
  }
});

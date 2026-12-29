import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

// Only the GGUF prefix is present. Offsets model the declared payload without
// allocating gigabytes of weights for the overflow cases.
function gguf({ large = false, width = 32, heads = 1, vocab = 64, context = 4096, type = 2 } = {}) {
  const chunks = [];
  const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); chunks.push(b); };
  const u64 = n => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); chunks.push(b); };
  const str = s => { const b = Buffer.from(s); u64(b.length); chunks.push(b); };
  const ff = large ? 18944 : 64;
  const layers = large ? 28 : 1;
  const kvHeads = large ? 4 : 1;
  const metadata = {
    "general.architecture": "qwen2",
    "general.name": "Aé🚀",
    "qwen2.embedding_length": width,
    "qwen2.feed_forward_length": ff,
    "qwen2.block_count": layers,
    "qwen2.attention.head_count": heads,
    "qwen2.attention.head_count_kv": kvHeads,
    "qwen2.context_length": context,
    "qwen2.rope.freq_base": 10000,
    "qwen2.attention.layer_norm_rms_epsilon": 1e-5,
  };
  const kv = width / heads * kvHeads;
  const tensors = [
    ["token_embd.weight", width, vocab, type], ["output_norm.weight", width],
  ];
  for (let i = 0; i < layers; i++) tensors.push(
    [`blk.${i}.attn_norm.weight`, width], [`blk.${i}.attn_q.weight`, width, width],
    [`blk.${i}.attn_q.bias`, width], [`blk.${i}.attn_k.weight`, width, kv],
    [`blk.${i}.attn_k.bias`, kv], [`blk.${i}.attn_v.weight`, width, kv],
    [`blk.${i}.attn_v.bias`, kv], [`blk.${i}.attn_output.weight`, width, width],
    [`blk.${i}.ffn_norm.weight`, width], [`blk.${i}.ffn_gate.weight`, width, ff],
    [`blk.${i}.ffn_up.weight`, width, ff], [`blk.${i}.ffn_down.weight`, ff, width, large && i === 0 ? 3 : 2],
  );
  if (large) tensors.push(["output.weight", width, vocab, 14]);
  u32(0x46554747);
  u32(3);
  u64(tensors.length);
  u64(Object.keys(metadata).length);
  for (const [name, value] of Object.entries(metadata)) {
    str(name);
    if (typeof value === "string") {
      u32(8);
      str(value);
    } else if (name.endsWith("freq_base") || name.endsWith("epsilon")) {
      u32(6);
      const b = Buffer.alloc(4);
      b.writeFloatLE(value);
      chunks.push(b);
    } else {
      u32(4);
      u32(value);
    }
  }
  const pad = n => Math.ceil(n / 32) * 32;
  let offset = 0;
  for (const [name, cols, rows, ty = rows ? 2 : 0] of tensors) {
    str(name);
    u32(rows ? 2 : 1);
    u64(cols);
    if (rows) u64(rows);
    u32(ty);
    u64(offset);
    const elements = cols * (rows ?? 1);
    offset = pad(offset + (ty === 3 ? elements / 32 * 20 : ty === 14 ? elements / 256 * 210 : ty === 2 ? elements / 32 * 18 : elements * 4));
  }
  const prefix = Buffer.concat(chunks);
  const bytes = Buffer.alloc(pad(prefix.length));
  prefix.copy(bytes);
  return { bytes, fileBytes: BigInt(bytes.length + offset) };
}

const wasmFile = process.argv[2] ?? new URL("../../../demo-pulse/dist/pulse.wasm", import.meta.url);
const { instance: { exports: wasm } } = await WebAssembly.instantiate(await readFile(wasmFile));
function layout(fixture, { context = 4096, batch = 1, limit = 0xffffffff, errSize = 256, nameSize = 16 } = {}) {
  const { bytes, fileBytes } = gguf(fixture);
  const alloc = n => n ? wasm.blood_alloc(n, 16) >>> 0 : 0;
  const prefix = alloc(bytes.length);
  const header = alloc(128 * 4);
  const shards = alloc(4096 * 4);
  const name = alloc(nameSize);
  const err = alloc(errSize);
  new Uint8Array(wasm.memory.buffer, prefix, bytes.length).set(bytes);
  const status = wasm.pulse_layout(prefix, bytes.length, fileBytes, context, batch, limit, 65535, Number(!fixture.large),
    header, 128, shards, 4096, name, nameSize, err, errSize);
  if (fixture.large) {
    assert.equal(status, 1);
    const [vocab,,,,,,count] = new Uint32Array(wasm.memory.buffer, header, 7);
    assert.equal(vocab, 152064);
    const table = new Uint32Array(wasm.memory.buffer, shards, count * 9);
    assert.equal(new Uint32Array(wasm.memory.buffer, header, 128)[7 + 13], context * 2048);
    let outputRows = 0, high = false;
    for (let i = 0; i < table.length; i += 9) {
      high ||= table[i + 5] === 1;
      assert(table[i + 7] <= limit);
      if (table[i + 1] === 14) outputRows += table[i + 3];
    }
    assert(high);
    assert.equal(outputRows, vocab);
  }
  const read = (ptr, length) => {
    if (!length) return "";
    const bytes = new Uint8Array(wasm.memory.buffer, ptr, length);
    const end = bytes.indexOf(0);
    assert(end >= 0, "Expected NUL-terminated text");
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, end));
  };
  const result = { status, name: status === 1 ? read(name, nameSize) : "", error: status === 2 ? read(err, errSize) : "" };
  for (const [ptr, length] of [[prefix, bytes.length], [header, 512], [shards, 16384], [name, nameSize], [err, errSize]]) {
    if (ptr) wasm.blood_free(ptr, length, 16);
  }
  return result;
}

layout({ large: true, width: 3584, heads: 28, vocab: 152064 }, { limit: 128 << 20 });
assert.deepEqual(layout({}, { nameSize: 5 }), { status: 1, name: "Aé", error: "" });
assert.equal(layout({}, { nameSize: 0 }).status, 1);

function rejects(fixture, options, message) {
  const result = layout(fixture, options);
  assert.equal(result.status, 2);
  assert.match(result.error, message);
}
rejects({ width: 1024, heads: 4, context: 1048576 }, { context: 1048576, batch: 1048576 },
  /plan buffer byte length \(4294967296\)/);
rejects({}, { limit: 500000 }, /plan buffer byte length .*500000/);
rejects({ width: 32768, heads: 128, vocab: 245760 }, {},
  /shard source byte length \(4529848320\)/);
rejects({ type: 0 }, {}, /needs Q4_0 or Q8_0 matrix weights/);
assert.equal(layout({ type: 0 }, { errSize: 0 }).status, 2);
console.log("Pulse layout bounds and UTF-8 checks passed");

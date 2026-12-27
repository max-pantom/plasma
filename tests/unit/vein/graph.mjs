import { splitBlocks } from './gguf.mjs';

const div = (n, d) => Math.ceil(n / d);

// Full-model decode replay at a fixed position, with all real weights resident.
// The preceding cache entries are zero-initialized. The graph is a timing
// workload and a smoke test, while independent CPU comparisons live in suite.
export async function timeDecode(gpu, model, position = 127) {
  const { meta, tensors } = model;
  const width = meta['qwen2.embedding_length'];
  const hidden = meta['qwen2.feed_forward_length'];
  const qHeads = meta['qwen2.attention.head_count'];
  const kvHeads = meta['qwen2.attention.head_count_kv'];
  const headDim = width / qHeads;
  const kvWidth = kvHeads * headDim;
  const epsilon = meta['qwen2.attention.layer_norm_rms_epsilon'];
  const theta = meta['qwen2.rope.freq_base'];
  const limit = gpu.device.limits.maxStorageBufferBindingSize;
  const commands = [];
  const variants = new Map();
  const allocated = [];
  function alloc(data) {
    const buffer = gpu.buffer(data);
    allocated.push(buffer);
    return buffer;
  }
  const empty = n => alloc(n * 4);
  const dummy = empty(1);
  const ids = alloc(Uint32Array.of(53));
  let stream = empty(width);
  let residual = empty(width);
  const norm = empty(width), q = empty(width), k = empty(kvWidth), v = empty(kvWidth);
  const attended = empty(width), gate = empty(hidden), up = empty(hidden), activated = empty(hidden);

  function record(...args) {
    commands.push(gpu.command(...args));
  }
  async function* shards(name) {
    const { shape: [inner, outputWidth], type } = tensors[name];
    const bits = { 2: 4, 8: 8 }[type];
    if (!bits) throw Error(`Unsupported projection tensor type ${type}`);
    const chunk = Math.min(Math.floor(limit / (inner * bits / 8)), 4 * 65535);
    for (let rowBase = 0; rowBase < outputWidth; rowBase += chunk) {
      const rows = Math.min(chunk, outputWidth - rowBase);
      const packed = splitBlocks(await model.rows(name, rowBase, rows), bits);
      yield { weights: packed.map(alloc), bits, rows, rowBase, inner, outputWidth };
    }
  }
  async function linear(name, input, output, addend = dummy, epilogue = 0) {
    for await (const { weights, bits, rows, rowBase, inner, outputWidth } of shards(name)) {
      const name = `matmul_q${bits}_decode`;
      const buffers = [...weights, input, addend, output];
      const params = { width: inner, rows, tokens: 1, input_token: 0, output_width: outputWidth, row_base: rowBase, epilogue };
      const groups = [div(rows, 4)];
      record(name, buffers, params, groups);
      if (gpu.pipelines.has(name + '_subgroups')) {
        variants.set(commands.at(-1), gpu.command(name + '_subgroups', buffers, params, groups));
      }
    }
  }
  async function normWith(name, input) {
    const weights = alloc(await model.rows(name, 0, 1));
    record('rmsnorm', [input, weights, norm], { width, input_token: 0, epsilon }, [1]);
  }
  for await (const { weights, bits, rows, rowBase } of shards('token_embd.weight')) {
    record(`embedding_q${bits}`, [...weights, ids, stream],
      { width, tokens: 1, row_base: rowBase, rows }, [div(width, 128), 1]);
  }
  for (let layer = 0; layer < meta['qwen2.block_count']; layer++) {
    const prefix = `blk.${layer}.`;
    const cacheK = empty((position + 1) * kvWidth);
    const cacheV = empty((position + 1) * kvWidth);
    await normWith(prefix + 'attn_norm.weight', stream);
    for (const [name, target] of [['attn_q', q], ['attn_k', k], ['attn_v', v]]) {
      await linear(prefix + name + '.weight', norm, target,
        alloc(await model.rows(prefix + name + '.bias', 0, 1)), 1);
    }
    record('rope_cache', [q, k, v, cacheK, cacheV], {
      q_heads: qHeads, kv_heads: kvHeads, head_dim: headDim, rotary_dim: headDim,
      position, tokens: 1, theta,
    }, [div(headDim, 128), qHeads, 1]);
    record('attention', [q, cacheK, cacheV, attended], {
      q_heads: qHeads, kv_heads: kvHeads, head_dim: headDim, position, scale: 1 / Math.sqrt(headDim),
    }, [qHeads, 1]);
    await linear(prefix + 'attn_output.weight', attended, residual, stream, 2);
    await normWith(prefix + 'ffn_norm.weight', residual);
    await linear(prefix + 'ffn_gate.weight', norm, gate);
    await linear(prefix + 'ffn_up.weight', norm, up);
    record('swiglu', [gate, up, activated], { width: hidden, tokens: 1 }, [div(hidden, 128)]);
    await linear(prefix + 'ffn_down.weight', activated, stream, residual, 2);
  }
  await normWith('output_norm.weight', stream);
  const output = tensors['output.weight'] ? 'output.weight' : 'token_embd.weight';
  const vocab = tensors[output].shape[1];
  const logits = empty(vocab);
  await linear(output, norm, logits);
  const tileCount = div(vocab, 1024);
  const tiles = empty(2 * tileCount);
  const token = empty(2);
  record('select_tiles', [logits, tiles], { vocab, k: 1 }, [tileCount]);
  record('select_merge', [tiles, token], { tile_count: tileCount, k: 1 }, [1]);
  gpu.submit(commands);
  const [id] = await gpu.read(token, Uint32Array, 4);
  if (id >= vocab) throw Error(`Invalid decode graph token ${id}`);
  console.log(`Decode replay smoke test: token ${id}, position ${position}, device binding limit ${limit}`);
  await gpu.time(commands, { label: `full decode replay, ${commands.length} dispatches`, readToken: token });
  if (variants.size) {
    const subgroup = commands.map(command => variants.get(command) ?? command);
    gpu.submit(subgroup);
    const [parallelId] = await gpu.read(token, Uint32Array, 4);
    if (id !== parallelId) throw Error(`Decode variant differs: ${parallelId} vs ${id}`);
    await gpu.time(subgroup, { label: `full decode replay with subgroups, ${commands.length} dispatches`, readToken: token });
  }
  for (const { uniform } of [...commands, ...variants.values()]) uniform.destroy();
  for (const buffer of allocated) buffer.destroy();
}

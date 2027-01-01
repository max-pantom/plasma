import { openGguf, splitBlocks, weightReader } from './gguf.mjs';
import { makeGpu } from './gpu.mjs';
import { timeDecode } from './graph.mjs';

const div = (n, d) => Math.ceil(n / d);
let seed = 0x3ea75812;
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 2 ** 32;
}
const floats = (n, factor = 1) => Float32Array.from({ length: n }, () => (random() - 0.5) * factor);
const zeros = n => new Float32Array(n);
const ints = (...items) => Uint32Array.of(...items);

function randomBlocks(width, rows, bits) {
  const stride = bits === 4 ? 18 : 34;
  const bytes = new Uint8Array(div(width, 32) * rows * stride);
  const scales = [0, 1, 0x3380, 0x3800, 0xb400, 0x2600];
  for (let i = 0; i < bytes.length; i += stride) {
    const scale = scales[(i / stride) % scales.length];
    bytes[i] = scale & 255;
    bytes[i + 1] = scale >> 8;
    for (let j = 2; j < stride; j++) bytes[i + j] = Math.floor(random() * 256);
  }
  return bytes;
}

const exact = [0, 0];
const point = [3e-6, 3e-6];
const matrix = [5e-4, 2e-5];
// Opt-in f16-activation kernels: f16 activations and inner 32-element block dot product, f32 outer sum.
const matrixF16Act = [2e-2, 5e-3];
// Opt-in f16 subgroup-matrix kernels: f16 inputs and f16 8x8x8 matrix accumulator across full K.
const matrixSubgroupF16 = [5e-2, 1e-2];
const angles = [5e-5, 6e-5];
const softmax = [3e-5, 3e-5];
function compare(actual, expected, [atol, rtol], label) {
  if (actual.length !== expected.length) throw Error(`${label}: length mismatch`);
  let peak = 0;
  for (let i = 0; i < actual.length; i++) {
    const error = Math.abs(actual[i] - expected[i]);
    if (!(error <= atol + rtol * Math.abs(expected[i]))) {
      throw Error(`${label} at ${i}: GPU ${actual[i]}, CPU ${expected[i]}, error ${error}`);
    }
    peak = Math.max(error, peak);
  }
  return peak;
}

export async function run(file, { timing }) {
  if (!file?.size) throw Error('Supply the complete GGUF with VEIN_GGUF');
  const gguf = await openGguf(file);
  const info = gguf.meta;
  if (info['general.architecture'] !== 'qwen2') throw Error('Expected a Qwen2 GGUF');
  const width = info['qwen2.embedding_length'];
  const qHeads = info['qwen2.attention.head_count'];
  const kvHeads = info['qwen2.attention.head_count_kv'];
  const headDim = width / qHeads;
  const theta = info['qwen2.rope.freq_base'];
  const epsilon = info['qwen2.attention.layer_norm_rms_epsilon'];
  const hidden = info['qwen2.feed_forward_length'];
  const vocabulary = gguf.tensors['token_embd.weight'].shape[1];
  console.log(JSON.stringify({ width, qHeads, kvHeads, headDim, theta, epsilon, hidden, vocabulary,
    layers: info['qwen2.block_count'], tensorTypes: [...new Set(Object.values(gguf.tensors).map(t => t.type))] }));
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('WebGPU adapter unavailable');
  const { vendor, architecture, device, description, isFallbackAdapter } = adapter.info;
  console.log(JSON.stringify({ browser: navigator.userAgent, vendor, architecture, device, description,
    isFallbackAdapter, features: [...adapter.features], storageLimit: adapter.limits.maxStorageBufferBindingSize }));
  if (vendor.toLowerCase() !== 'apple' || isFallbackAdapter ||
      /swiftshader|software/i.test([architecture, device, description].join(' '))) {
    throw Error('Expected the physical Apple GPU');
  }
  const gpu = await makeGpu(adapter, timing);
  const smConfigs = adapter.info.subgroupMatrixConfigs ?? [];
  const hasSm888 = adapter.info.subgroupMinSize === 32 && adapter.info.subgroupMaxSize === 32 &&
    smConfigs.some(c => c.M === 8 && c.N === 8 && c.K === 8 && c.componentType === 'f32' && c.resultComponentType === 'f32');
  const optional = [
    'subgroups',
    'shader-f16',
    ...(hasSm888 ? ['chromium-experimental-subgroup-matrix'] : []),
  ].filter(feature => adapter.features.has(feature));
  const extended = optional.length ?
    await makeGpu(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), timing, optional) : null;
  const passed = new Map();
  async function check(name, inputs, params, counts, checks, label, measure = false, target = gpu) {
    const buffers = inputs.map(data => target.buffer(data));
    const command = target.command(name, buffers, params, counts);
    target.submit([command]);
    let error = 0;
    for (const [binding, expected, tolerance, type = Float32Array] of checks) {
      error = Math.max(error, compare(await target.read(buffers[binding], type), expected, tolerance, label));
    }
    const previous = passed.get(name) ?? { cases: 0, maxAbsError: 0 };
    passed.set(name, { cases: previous.cases + 1, maxAbsError: Math.max(previous.maxAbsError, error) });
    if (measure) await target.time([command], { repeat: 12, label });
    for (const buffer of buffers) buffer.destroy();
    command.uniform.destroy();
  }
  for (const six of [true, false]) {
    const name = six ? 'matmul_q6_k' : 'matmul_q4_1';
    const rows = 5, width = 512, tokens = six ? 1 : 3;
    const bytes = new Uint8Array(rows * width / (six ? 256 : 32) * (six ? 210 : 20));
    const x = floats(tokens * width), add = floats(tokens * rows);
    const expected = six ? zeros(rows) : add.slice();
    for (let j = 0; j < rows * width; j++) {
      const lane = j % 32;
      const q = Math.floor(random() * (six ? 64 : 16));
      let w;
      if (six) {
        const b = Math.floor(j / 256) * 210;
        bytes[b + 209] = 0x38; // d = 0.5
        const scale = Math.floor(j / 16) % 16 - 8;
        bytes[b + 192 + Math.floor(j / 16) % 16] = scale;
        bytes[b + Math.floor(j / 128) % 2 * 64 + j % 64] |= (q & 15) << (j % 128 >= 64 ? 4 : 0);
        bytes[b + 128 + Math.floor(j / 128) % 2 * 32 + lane] |= (q >> 4) << (2 * Math.floor(j / 32) % 8);
        w = (q - 32) * scale / 2;
      } else {
        const b = Math.floor(j / 32) * 20;
        bytes[b + 1] = 0x38;
        bytes[b + 3] = 0xbc;
        bytes[b + 4 + j % 16] |= q << (lane >= 16 ? 4 : 0);
        w = q / 2 - 1;
      }
      for (let t = 0; t < tokens; t++) expected[t * rows + Math.floor(j / width)] += w * x[t * width + j % width];
    }
    await check(name, [new Uint32Array(bytes.buffer), x, add, zeros(expected.length)],
      { width, rows, tokens, input_token: 0, output_width: rows, row_base: 0, epilogue: six ? 0 : 2 },
      [div(rows, 4), tokens], [[3, expected, matrix]], name);
  }
  for (const bits of [4, 8]) {
    const realName = bits === 4 ? 'token_embd.weight' : 'output.weight';
    const real = gguf.tensors[realName];
    if (real?.type !== (bits === 4 ? 2 : 8)) throw Error(`Missing real Q${bits}_0 test matrix`);
    const realData = await gguf.rows(realName, 53, 137);
    const ffn = [];
    if (bits === 4) {
      for (const name of ['blk.0.ffn_up.weight', 'blk.0.ffn_down.weight']) {
        const [w, rows] = gguf.tensors[name].shape;
        ffn.push([w, rows, await gguf.rows(name, 0, rows), true]);
      }
    }
    for (const [w, rows, bytes, realCase] of [
      [1, 1, randomBlocks(1, 1, bits), false],
      [35, 5, randomBlocks(35, 5, bits), false],
      [97, 7, randomBlocks(97, 7, bits), false],
      [width, 137, realData, true],
      ...ffn,
    ]) {
      const payloads = splitBlocks(bytes, bits);
      const get = weightReader(bytes, bits);
      const stride = div(w, 32) * 32;
      const rowBase = 3;
      const ids = ints(rowBase + rows - 1, rowBase, 0);
      const embedded = Float32Array.from({ length: ids.length * w }, (_, i) => {
        const row = ids[Math.floor(i / w)] - rowBase;
        return row >= 0 ? get(row * stride + i % w) : 23;
      });
      await check(`embedding_q${bits}`, [...payloads, ids, zeros(embedded.length).fill(23)],
        { width: w, tokens: ids.length, row_base: rowBase, rows }, [div(w, 128), ids.length],
        [[3, embedded, exact]], `embedding Q${bits} ${w}x${rows}`, realCase);
      for (const [mode, tokens, tile] of [['decode', 1, 1], ['prefill', 7, 4], ['prefill', 35, 4]]) {
        const outputWidth = rows + rowBase + 2;
        const inputToken = 1;
        const input = floats((tokens + inputToken) * w);
        const output = zeros(tokens * outputWidth).fill(23);
        const epilogue = realCase ? 0 : w > 35 ? 2 : 1;
        const addend = floats(epilogue === 2 ? output.length : outputWidth);
        const expected = Float64Array.from(output);
        for (let t = 0; t < tokens; t++) {
          for (let r = 0; r < rows; r++) {
            let dot = 0;
            for (let i = 0; i < w; i++) dot += get(r * stride + i) * input[(inputToken + t) * w + i];
            const column = rowBase + r;
            const index = t * outputWidth + column;
            expected[index] = dot + (epilogue === 1 ? addend[column] : epilogue === 2 ? addend[index] : 0);
          }
        }
        const common = `matmul_q${bits}_${mode}`;
        const params = { width: w, rows, tokens, input_token: inputToken, output_width: outputWidth, row_base: rowBase, epilogue };
        const tiled = mode === 'prefill' && bits === 4;
        const groups = [div(rows, tiled ? 32 : 4), div(tokens, tiled ? 64 : tile)];
        const buffers = [...payloads, input, addend, output];
        const label = `matmul Q${bits} ${mode} ${w}x${rows}`;
        await check(common, buffers, params, groups, [[4, expected, matrix]], label, realCase);
        const subgroup = common + '_subgroups';
        const half = common + '_f16';
        const halfSubgroup = common + '_f16_subgroups';
        if (extended?.pipelines.has(half)) {
          await check(half, buffers, params, groups, [[4, expected, matrix]],
            label + ' f16', realCase, extended);
        }
        if (extended?.pipelines.has(subgroup)) {
          await check(subgroup, buffers, params, groups, [[4, expected, matrix]],
            label + ' subgroups', realCase, extended);
        }
        if (extended?.pipelines.has(halfSubgroup)) {
          await check(halfSubgroup, buffers, params, groups, [[4, expected, matrix]],
            label + ' f16 subgroups', realCase, extended);
        }
        if (tiled) {
          for (const [suffix, tol, tag] of [
            ['_f16act', matrixF16Act, ' f16act (opt-in f16 activations)'],
            ['_f16act_subgroups', matrixF16Act, ' f16act subgroups (opt-in f16 activations)'],
            ['_sm_f32', matrix, ' subgroup-matrix f32'],
            ['_sm_f16', matrixSubgroupF16, ' subgroup-matrix f16 (opt-in f16 activations)'],
          ]) {
            const name = common + suffix;
            if (extended?.pipelines.has(name)) {
              await check(name, buffers, params, groups, [[4, expected, tol]],
                label + tag, realCase, extended);
            }
          }
        }
      }
    }
  }

  {
    const [fgW, fgRows] = gguf.tensors['blk.0.ffn_gate.weight'].shape;
    const realGate = await gguf.rows('blk.0.ffn_gate.weight', 0, fgRows);
    const realUp = await gguf.rows('blk.0.ffn_up.weight', 0, fgRows);
    for (const [w, rows, gateBytes, upBytes, realCase] of [
      [32, 5, randomBlocks(32, 5, 4), randomBlocks(32, 5, 4), false],
      [64, 37, randomBlocks(64, 37, 4), randomBlocks(64, 37, 4), false],
      [fgW, fgRows, realGate, realUp, true],
    ]) {
      const gatePayloads = splitBlocks(gateBytes, 4);
      const upPayloads = splitBlocks(upBytes, 4);
      const getG = weightReader(gateBytes, 4);
      const getU = weightReader(upBytes, 4);
      const stride = div(w, 32) * 32;
      const rowBase = 3;
      for (const tokens of [7, 35]) {
        const outputWidth = rows + rowBase + 2;
        const inputToken = 1;
        const input = floats((tokens + inputToken) * w);
        const output = zeros(tokens * outputWidth).fill(23);
        const expected = Float64Array.from(output);
        for (let t = 0; t < tokens; t++) {
          for (let r = 0; r < rows; r++) {
            let g = 0, u = 0;
            for (let i = 0; i < w; i++) {
              const x = input[(inputToken + t) * w + i];
              g += getG(r * stride + i) * x;
              u += getU(r * stride + i) * x;
            }
            expected[t * outputWidth + rowBase + r] = (g / (1 + Math.exp(-g))) * u;
          }
        }
        const params = { width: w, rows, tokens, input_token: inputToken, output_width: outputWidth, row_base: rowBase };
        const groups = [div(rows, 32), div(tokens, 32)];
        const buffers = [...gatePayloads, ...upPayloads, input, output];
        const label = `matmul Q4 prefill swiglu ${w}x${rows}`;
        await check('matmul_q4_prefill_swiglu', buffers, params, groups, [[5, expected, matrix]], label, realCase);
        for (const [suffix, tol, tag] of [
          ['_f16', matrix, '_f16'],
          ['_subgroups', matrix, '_subgroups'],
          ['_f16_subgroups', matrix, '_f16_subgroups'],
          ['_f16act', matrixF16Act, '_f16act (opt-in f16 activations)'],
          ['_f16act_subgroups', matrixF16Act, '_f16act_subgroups (opt-in f16 activations)'],
          ['_sm_f32', matrix, '_sm_f32'],
          ['_sm_f16', matrixSubgroupF16, '_sm_f16 (opt-in f16 activations)'],
        ]) {
          const name = 'matmul_q4_prefill_swiglu' + suffix;
          if (extended?.pipelines.has(name)) {
            await check(name, buffers, params, groups, [[5, expected, tol]], label + tag, realCase, extended);
          }
        }
      }
    }
  }

  for (const w of [1, 129, width, hidden]) {
    const tokens = w === 1 ? 1 : 5;
    const length = tokens * w;
    const input = floats(length + w, 8);
    const weight = w === width ?
      new Float32Array((await gguf.rows('blk.0.attn_norm.weight', 0, 1)).buffer) : floats(w);
    const normalized = Float64Array.from({ length }, (_, i) => {
      const base = w * (1 + Math.floor(i / w));
      const sum = input.subarray(base, base + w).reduce((acc, x) => acc + x * x, 0);
      return input[w + i] * weight[i % w] / Math.sqrt(sum / w + epsilon);
    });
    await check('rmsnorm', [input, weight, zeros(length)], { width: w, input_token: 1, epsilon },
      [tokens], [[2, normalized, point]], `rmsnorm ${w}x${tokens}`, w === width);
    const second = floats(length, 3);
    for (const [name, formula] of [
      ['bias_add', (x, i) => x + second[i % w]],
      ['swiglu', (x, i) => x * second[i] / (1 + Math.exp(-x))],
      ['residual_add', (x, i) => x + second[i]],
    ]) {
      const expected = Float64Array.from({ length }, (_, i) => formula(input[i], i));
      await check(name, [input, second, zeros(length)], { width: w, tokens },
        [div(length, 128)], [[2, expected, point]], `${name} ${w}x${tokens}`, w === width);
    }
  }

  const f32Buf = new ArrayBuffer(4);
  const f32View = new Float32Array(f32Buf);
  const u32View = new Uint32Array(f32Buf);
  function f32ToF16(v) {
    f32View[0] = Math.max(-65504, Math.min(65504, v));
    const bits = u32View[0];
    const sign = (bits >>> 16) & 0x8000;
    const exp = ((bits >>> 23) & 0xff) - 127;
    const mant = bits & 0x7fffff;
    if (exp < -24) return sign;
    if (exp < -14) {
      const shift = -14 - exp;
      const m = (mant | 0x800000);
      const round = 1 << (shift + 12);
      const mask = (1 << (shift + 13)) - 1;
      const rounded = m + round - 1 + ((m >>> (shift + 13)) & 1);
      return sign | (rounded >>> (shift + 13));
    }
    const biased = exp + 15;
    const r = mant + 0xfff + ((mant >>> 13) & 1);
    if (r >= 0x800000) return sign | ((biased + 1) << 10);
    return sign | (biased << 10) | (r >>> 13);
  }
  function f16ToF32(h) {
    const sign = (h & 0x8000) ? -1 : 1;
    const exp = (h >>> 10) & 0x1f;
    const mant = h & 0x3ff;
    if (exp === 0) return sign * mant * 2 ** -24;
    if (exp === 31) return mant ? NaN : sign * Infinity;
    return sign * (1 + mant / 1024) * 2 ** (exp - 15);
  }
  function F16AsF32(buf) {
    const u16 = new Uint16Array(buf);
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) out[i] = f16ToF32(u16[i]);
    return out;
  }

  for (const [qh, kh, dim, rotary, position, tokens] of [
    [28, 4, 128, 128, 37, 3], [16, 8, 128, 128, 37, 3], [12, 2, 128, 128, 13, 4], [1, 1, 1, 0, 0, 1], [6, 2, 11, 8, 3, 5], [4, 2, 129, 128, 17, 3],
    [qHeads, kvHeads, headDim, headDim, 0, 17], [2, 1, 64, 64, 63, 3], [qHeads, kvHeads, 64, 64, 62, 130],
    [qHeads, kvHeads, headDim, headDim, 127, 1],
    [qHeads, kvHeads, headDim, headDim, 1023, 1],
    [qHeads, kvHeads, headDim, headDim, info['qwen2.context_length'] - 1, 1],
  ]) {
    const q = floats(tokens * qh * dim, 2);
    const k = floats(tokens * kh * dim, 2);
    const v = floats(k.length, 2);
    const stride = dim * kh;
    const cacheK = floats((position + tokens + 2) * stride, 2);
    const cacheV = floats(cacheK.length, 2);
    function referenceRotate(input, heads) {
      const half = rotary / 2;
      return Float32Array.from(input, (x, i) => {
        const d = i % dim;
        if (d >= rotary) return x;
        const pair = d % half;
        const angle = (position + Math.floor(i / (dim * heads))) / theta ** (2 * pair / rotary);
        const other = input[i + (d < half ? half : -half)];
        return x * Math.cos(angle) + (d < half ? -1 : 1) * other * Math.sin(angle);
      });
    }
    const qAfter = referenceRotate(q, qh);
    const kAfter = cacheK.slice();
    const vAfter = cacheV.slice();
    kAfter.set(referenceRotate(k, kh), position * stride);
    vAfter.set(v, position * stride);
    const label = `d=${dim} pos=${position} tokens=${tokens}`;
    // f32 frequency and angle rounding accumulate in proportion to position.
    // Keep the short-context bound, and cover the full-context FMA/trig path.
    const ropeTolerance = position > 1023 ? [2e-7 * position, angles[1]] : angles;
    await check('rope_cache', [q, k, v, cacheK, cacheV],
      { q_heads: qh, kv_heads: kh, head_dim: dim, rotary_dim: rotary, position, tokens, theta },
      [div(dim, 128), qh, tokens], [[0, qAfter, ropeTolerance], [3, kAfter, ropeTolerance], [4, vAfter, exact]],
      `rope_cache ${label}`, dim === headDim);
    // Uses two passes and materializes scores in float64, independent of the online GPU algorithm.
    const scale = 1 / Math.sqrt(dim);
    function referenceAttention(kSrc, vSrc) {
      const out = new Float64Array(q.length);
      for (let t = 0; t < tokens; t++) {
        for (let h = 0; h < qh; h++) {
          const scores = new Float64Array(position + t + 1);
          const base = (t * qh + h) * dim;
          const kv = Math.floor(h / (qh / kh)) * dim;
          for (let pos = 0; pos < scores.length; pos++) {
            for (let d = 0; d < dim; d++) scores[pos] += qAfter[base + d] * kSrc[pos * stride + kv + d];
            scores[pos] *= scale;
          }
          const max = Math.max(...scores);
          for (let pos = 0; pos < scores.length; pos++) scores[pos] = Math.exp(scores[pos] - max);
          const total = scores.reduce((acc, s) => acc + s, 0);
          for (let d = 0; d < dim; d++) {
            for (let pos = 0; pos < scores.length; pos++) {
              out[base + d] += scores[pos] / total * vSrc[pos * stride + kv + d];
            }
          }
        }
      }
      return out;
    }
    const expected = referenceAttention(kAfter, vAfter);
    await check('attention', [qAfter, kAfter, vAfter, zeros(q.length)],
      { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale }, [qh, tokens],
      [[3, expected, softmax]], `attention ${label}`, dim === headDim);
    if (dim === 64) {
      await check('attention_64', [qAfter, kAfter, vAfter, zeros(q.length)],
        { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale }, [qh, tokens],
        [[3, expected, softmax]], `attention_64 ${label}`, dim === headDim);
      const prefillGroups = [kh, div(tokens * (qh / kh), 16)];
      const prefillParams = { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale, tokens };
      await check('attention_64_prefill', [qAfter, kAfter, vAfter, zeros(q.length)],
        prefillParams, prefillGroups,
        [[3, expected, softmax]], `attention_64_prefill ${label}`, dim === headDim);
      if (extended?.pipelines.has('attention_64_prefill_subgroups')) {
        await check('attention_64_prefill_subgroups', [qAfter, kAfter, vAfter, zeros(q.length)],
          prefillParams, prefillGroups,
          [[3, expected, softmax]], `attention_64_prefill_subgroups ${label}`, dim === headDim, extended);
      }
    }
    if (extended?.pipelines.has('rope_cache_f16') && cacheK.length % 2 === 0) {
      const cacheKH = Uint16Array.from(cacheK, f32ToF16);
      const cacheVH = Uint16Array.from(cacheV, f32ToF16);
      const kAfterH = Uint16Array.from(kAfter, f32ToF16);
      const vAfterH = Uint16Array.from(vAfter, f32ToF16);
      const kAfterF16 = Float32Array.from(kAfterH, f16ToF32);
      const vAfterF16 = Float32Array.from(vAfterH, f16ToF32);
      const f16RopeTol = [Math.max(2e-3, ropeTolerance[0]), 2e-3];
      await check('rope_cache_f16', [q, k, v, cacheKH, cacheVH],
        { q_heads: qh, kv_heads: kh, head_dim: dim, rotary_dim: rotary, position, tokens, theta },
        [div(dim, 128), qh, tokens],
        [[0, qAfter, ropeTolerance], [3, kAfterF16, f16RopeTol, F16AsF32], [4, vAfterF16, [1e-6, 0], F16AsF32]],
        `rope_cache_f16 ${label}`, dim === headDim, extended);
      const expectedF16 = referenceAttention(kAfterF16, vAfterF16);
      await check('attention_f16', [qAfter, kAfterH, vAfterH, zeros(q.length)],
        { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale }, [qh, tokens],
        [[3, expectedF16, softmax]], `attention_f16 ${label}`, dim === headDim, extended);
      if (dim === 64) {
        await check('attention_64_f16', [qAfter, kAfterH, vAfterH, zeros(q.length)],
          { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale }, [qh, tokens],
          [[3, expectedF16, softmax]], `attention_64_f16 ${label}`, dim === headDim, extended);
        const prefillGroups = [kh, div(tokens * (qh / kh), 16)];
        const prefillParams = { q_heads: qh, kv_heads: kh, head_dim: dim, position, scale, tokens };
        await check('attention_64_prefill_f16', [qAfter, kAfterH, vAfterH, zeros(q.length)],
          prefillParams, prefillGroups,
          [[3, expectedF16, softmax]], `attention_64_prefill_f16 ${label}`, dim === headDim, extended);
        if (extended.pipelines.has('attention_64_prefill_subgroups_f16')) {
          await check('attention_64_prefill_subgroups_f16', [qAfter, kAfterH, vAfterH, zeros(q.length)],
            prefillParams, prefillGroups,
            [[3, expectedF16, softmax]], `attention_64_prefill_subgroups_f16 ${label}`, dim === headDim, extended);
        }
      }
    }
  }

  for (const [vocab, k] of [[1, 1], [17, 32], [1025, 4], [vocabulary, 1], [vocabulary, 8]]) {
    const logits = floats(vocab, 14);
    if (vocab > 1024) {
      logits[1023] = 16;
      logits[1024] = 16;
    }
    const words = new Uint32Array(logits.buffer);
    const tiles = div(vocab, 1024);
    function select(first, end) {
      const ranked = Array.from({ length: end - first }, (_, i) => first + i);
      ranked.sort((a, b) => logits[b] - logits[a] || a - b);
      return Array.from({ length: k }, (_, i) => ranked[i] === undefined ?
        [0xffffffff, 0] : [ranked[i], words[ranked[i]]]).flat();
    }
    const local = new Uint32Array(tiles * k * 2);
    for (let tile = 0; tile < tiles; tile++) {
      local.set(select(tile * 1024, Math.min(vocab, (tile + 1) * 1024)), tile * k * 2);
    }
    const label = `vocab=${vocab} k=${k}`;
    await check('select_tiles', [logits, new Uint32Array(local.length)], { vocab, k }, [tiles],
      [[1, local, exact, Uint32Array]], `select_tiles ${label}`, vocab === vocabulary);
    await check('select_merge', [local, new Uint32Array(k * 2)], { tile_count: tiles, k }, [1],
      [[1, select(0, vocab), exact, Uint32Array]], `select_merge ${label}`, vocab === vocabulary);
  }
  for (const name of (extended ?? gpu).pipelines.keys()) {
    if (!passed.has(name)) throw Error(`Untested pipeline ${name}`);
  }
  console.log(`PASS ${JSON.stringify(Object.fromEntries(passed))}`);
  if (timing) await timeDecode(extended ?? gpu, gguf);
  extended?.device.destroy();
  gpu.device.destroy();
}

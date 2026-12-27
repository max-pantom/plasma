# Pulse model package (`pulse/`)

Builder C's part of step 2: GGUF loading, conversion to the GPU layouts of `docs/step-2-contract.md`, the model plan, and a
CPU reference forward pass for Qwen2. Everything except the CLI (`pulse/src/main.blood`) compiles to wasm32.

| File | Contents |
|---|---|
| `model.blood` | `parse_gguf`, hyperparameters, tensor table, tokenizer/chat-template metadata, validation |
| `quant.blood` | GPU layouts, streaming `Splitter`, dequantization, `row_splits` |
| `stream.blood` | `TensorStream`: file bytes in, GPU buffer pieces out |
| `plan.blood` | buffers and ordered operations of a prefill and a decode step |
| `cpu.blood` | CPU reference that executes the plan |

## Build and test

```sh
. scripts/env.sh
blood test pulse
blood build pulse.main --opt 3 -o build/pulse
pulse/scripts/check_wasm.sh [model.gguf]        # builds for wasm32; with a model, also runs it in Node
python3 -I pulse/scripts/compare_llama.py model.gguf [--llama-model f32.gguf] [--report out.md]
```

## Loading

```
g = parse_gguf(prefix, file_size, tied) // None: pass a longer prefix (the Qwen2.5-0.5B header needs under 8 MiB)
st = TensorStream.new(g, start)        // start = file position of the first byte you will push (<= g.data_offset)
st.push(chunk, mut pieces)             // any chunk size; each Piece has tensor, data_offset, scales_offset, data, scales, last
```

A piece is a multiple of 4 bytes, ready for `queue.writeBuffer`. The file never has to be whole in WASM memory. `tied = true` drops `output.weight` from
the tensor table, so it is never loaded and logits come from `token_embd.weight` ([tied model](step-2-tied-model.md)). `gpu_layout(t)`
gives the buffer sizes to allocate first. `gguf_strings(prefix, "tokenizer.ggml.tokens")` reads token strings on demand.

Layouts: Q4_0 -> `scales` (u16 = f16 per block, padded to 4 bytes) + 16 nibble bytes per block; Q8_0 -> `scales` + 32 signed
bytes per block; F32, F16 and BF16 -> f32. The native CPU reference also accepts matrices in those three formats. The WebGPU loader requires Q4_0 or Q8_0 for matrices.

Rejected with a message: bad magic/version, truncation, non-qwen2 architectures, RoPE scaling, missing, extra or wrong-shaped
tensors, unsupported types (anything but F32, F16, BF16, Q4_0, Q8_0), quantized 1-D tensors, out-of-range hyperparameters.

## What the model file contains

`qwen2.5-0.5b-instruct-q4_0.gguf`: 291 tensors: 169 Q4_0 (including `token_embd.weight`), 121 F32 (norms, biases), and
1 Q8_0: **`output.weight`** (the file's output is not tied; the browser engine drops it and ties by default, see
[tied model](step-2-tied-model.md)). 24 layers, width 896, 14 heads, 2 KV heads, head 64, FFN 4864, vocabulary
151936, RoPE base 1e6, RMS eps 1e-6, EOS 151645, no BOS.

## The plan (for the integrator)

`Plan.new(g, max_seq, max_batch)`. A step runs tokens `[pos, pos + n)`; `plan.prefill` for n >= 1, `plan.decode` for n = 1.
Walking the lists allocates nothing (tested with `@budget(max_heap_allocs: 0)`).

Buffers (`Plan.buffers`, all 4-byte elements, row-major; B = max_batch):

| id | role | shape |
|---|---|---|
| 0 | token ids (u32) | B x 1 |
| 1 | X (hidden states) | B x 896 |
| 2 | Norm | B x 896 |
| 3, 4, 5 | Query, Key, Value | B x 896, B x 128, B x 128 |
| 6 | Attention output | B x 896 |
| 7 | Projection output | B x 896 |
| 8, 9, 10 | Gate, Up, Mlp | B x 4864 |
| 11 | Last (row n-1 of X) | 1 x 896 |
| 12 | Logits | 1 x 151936 |
| 13+2l, 14+2l | K and V cache of layer l | max_seq x 128 |

Operations (`Op`: kind, layer, `one_row`, `head`, weight, bias, a, b, c, out, n_in, n_out). Rows = `one_row ? 1 : n`.
`weight`/`bias` index `g.tensors`; `NO_TENSOR` = none. Ops with `head = true` are only needed when logits are wanted
(skip them on all but the last prefill chunk).

| kind | meaning |
|---|---|
| Embed | out[r] = row ids[r] of `weight` (Q4_0 dequantization) |
| MatMul | out[r] = weight · a[r] (+ bias); Q4_0, or Q8_0 for an untied output |
| RmsNorm | a[r] / sqrt(mean(a[r]²) + eps) * weight |
| Rope | in place; **NEOX pairing** (element i with i + head_dim/2, not i with i+1), angle = (pos + r) · base^(-2i/head_dim) |
| KvWrite | cache rows [pos, pos + n) = a |
| Attention | a = Q, b = K cache, c = V cache; row r attends to positions 0..=pos+r; softmax of q·k/sqrt(64); KV head = head / 7 |
| Add | out += a |
| SiluMul | out = silu(a) * b |
| SelectLast | out = a[n - 1] (prefill only) |

Untied, `output.weight` is 136,134,656 data bytes, above WebGPU's default `maxStorageBufferBindingSize` (128 MiB). `row_splits(layout,
max_binding)` returns row groups whose data, scales and f32 logits offsets are all 256-byte aligned; the output MatMul then
becomes one dispatch per group.

## CPU reference

`Cpu.new(g, plan)`, `cpu.write(piece)`, `cpu.check_loaded()`, `cpu.eval(tokens, mut trace)`, `cpu.logits_into(mut v)`,
`cpu.argmax()`, `cpu.reset()`. It reads weights in the GPU layouts, so it also checks the conversion. Matmul rows run on all
threads natively, one thread in WASM. It is a reference, not a fast path: it allocates scratch per operation.

### CLI and dumps

```
pulse inspect  <model>
pulse logits   <model> --ids 1,2,3 [--top 10] [--out logits.f32]
pulse generate <model> --ids 1,2,3 [--n 32] [--top 5]
pulse batch    <model> <prompts.txt> [--n 32] [--top 5]
pulse dump     <model> --ids 1,2,3 --out <dir>          [--max-seq 512] [--max-batch 64]
```

`dump` writes raw little-endian f32 files, row-major, plus `index.tsv` (`file`, `name`, `rows`, `width`): `embd`, `layer_0` ..
`layer_23` (each block's output), `final_norm` (last row), `logits` (last row). With more tokens than `max_batch`, each prefill
chunk adds its own entries.

## Comparison with llama.cpp

12 prompts, greedy, up to 32 new tokens, llama.cpp CPU only, identical prompt ids (tokenized by llama-server).

llama.cpp computes Q4_0 matrix products with activations quantized to 8 bits, so on the Q4_0 file it is not an f32 reference.
The second run below gives llama.cpp the same weights dequantized to F32 (`llama-quantize --allow-requantize in out F32`), which
makes both sides f32: **all 12 prompts are token-for-token identical**, logprobs within 0.017. On the Q4_0 file, 4 of 12 are
identical; every first difference is a near-tie in both implementations (tables below).

### llama.cpp with F32 dequantized weights

Model: qwen2.5-0.5b-instruct-q4_0.gguf (llama.cpp side: qwen-f32.gguf). version: 1.1.1 (build 12977, commit 1579b0254), CPU only (`--device none -ngl 0`), temperature 0, up to 32 new tokens. Last column: largest |logprob difference| of the chosen token over the matching steps.

| # | prompt | prompt tokens | new tokens | result | max logprob diff |
|---|---|---|---|---|---|
| 0 | plain | 5 | 32 | identical | 0.0099 |
| 1 | chat-fact | 31 | 7 | identical | 0.0007 |
| 2 | chat-math | 33 | 32 | identical | 0.0068 |
| 3 | chat-code | 30 | 32 | identical | 0.0043 |
| 4 | code-completion | 13 | 32 | identical | 0.0024 |
| 5 | chinese | 25 | 32 | identical | 0.0052 |
| 6 | unicode | 26 | 32 | identical | 0.0094 |
| 7 | chat-story | 31 | 32 | identical | 0.0042 |
| 8 | chat-list | 29 | 32 | identical | 0.0075 |
| 9 | json | 22 | 32 | identical | 0.0161 |
| 10 | long | 127 | 32 | identical | 0.0039 |
| 11 | chat-translate | 32 | 12 | identical | 0.0131 |

Identical: 12 of 12.


### llama.cpp with the Q4_0 file


Model: qwen2.5-0.5b-instruct-q4_0.gguf (llama.cpp side: qwen2.5-0.5b-instruct-q4_0.gguf). version: 1.1.1 (build 12977, commit 1579b0254), CPU only (`--device none -ngl 0`), temperature 0, up to 32 new tokens. Last column: largest |logprob difference| of the chosen token over the matching steps.

| # | prompt | prompt tokens | new tokens | result | max logprob diff |
|---|---|---|---|---|---|
| 0 | plain | 5 | 32 | differs at token 12 | 0.0397 |
| 1 | chat-fact | 31 | 7 | identical | 0.0071 |
| 2 | chat-math | 33 | 32 | differs at token 31 | 0.0836 |
| 3 | chat-code | 30 | 32 | differs at token 25 | 0.0484 |
| 4 | code-completion | 13 | 32 | differs at token 13 | 0.0505 |
| 5 | chinese | 25 | 32 | identical | 0.1292 |
| 6 | unicode | 26 | 32 | differs at token 11 | 0.1074 |
| 7 | chat-story | 31 | 32 | differs at token 27 | 0.0612 |
| 8 | chat-list | 29 | 32 | identical | 0.0481 |
| 9 | json | 22 | 32 | differs at token 5 | 0.0583 |
| 10 | long | 127 | 32 | differs at token 0 | 0.0000 |
| 11 | chat-translate | 32 | 12 | identical | 0.0880 |

Identical: 4 of 12.

#### 0 plain: first difference at generated token 12

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 1083 | -1.5249 | 279 | -1.5281 |
| 2 | 279 | -1.6031 | 1083 | -1.6418 |
| 3 | 264 | -1.9549 | 264 | -1.9322 |
| 4 | 7407 | -2.1908 | 7407 | -2.2129 |
| 5 | 825 | -3.4347 | 825 | -3.4002 |
#### 2 chat-math: first difference at generated token 31

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 3070 | -1.1662 | 71059 | -1.1753 |
| 2 | 71059 | -1.2965 | 3070 | -1.2893 |
| 3 | 15623 | -1.8765 | 15623 | -1.9508 |
| 4 | 5512 | -2.4866 | 5512 | -2.3559 |
| 5 | 9645 | -2.8264 | 9645 | -2.8896 |
#### 3 chat-code: first difference at generated token 25

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 897 | -0.8481 | 1044 | -0.8392 |
| 2 | 1044 | -0.9037 | 897 | -0.8778 |
| 3 | 821 | -2.2976 | 821 | -2.4248 |
| 4 | 856 | -2.8379 | 856 | -2.8911 |
| 5 | 14116 | -6.5105 | 14116 | -6.3293 |
#### 4 code-completion: first difference at generated token 13

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 4409 | -0.6907 | 421 | -0.6874 |
| 2 | 421 | -0.7101 | 4409 | -0.7130 |
| 3 | 470 | -6.1217 | 470 | -6.1415 |
| 4 | 770 | -6.3243 | 770 | -6.4056 |
| 5 | 671 | -6.9086 | 671 | -7.0399 |
#### 6 unicode: first difference at generated token 11

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 11 | -2.4542 | 12486 | -2.4461 |
| 2 | 12486 | -2.4883 | 4929 | -2.5332 |
| 3 | 4929 | -2.5461 | 11 | -2.5385 |
| 4 | 444 | -2.5581 | 444 | -2.5516 |
| 5 | 1967 | -3.0620 | 1967 | -3.0147 |
#### 7 chat-story: first difference at generated token 27

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 3776 | -1.4184 | 1260 | -1.4651 |
| 2 | 3757 | -1.4518 | 7209 | -1.5075 |
| 3 | 1260 | -1.5334 | 3757 | -1.5225 |
| 4 | 7209 | -1.6067 | 3776 | -1.5234 |
| 5 | 576 | -3.4238 | 576 | -3.3727 |
#### 9 json: first difference at generated token 5

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 2007 | -2.6544 | 4684 | -2.7159 |
| 2 | 4684 | -2.7175 | 2007 | -2.7638 |
| 3 | 15998 | -2.9683 | 15998 | -3.0044 |
| 4 | 11141 | -3.2292 | 27713 | -3.2766 |
| 5 | 27713 | -3.2356 | 11141 | -3.3173 |
#### 10 long: first difference at generated token 0

| rank | llama.cpp id | logprob | Pulse id | logprob |
|---|---|---|---|---|
| 1 | 25 | -1.8510 | 3015 | -1.8517 |
| 2 | 3015 | -1.8814 | 25 | -1.9431 |
| 3 | 279 | -1.9443 | 279 | -2.0027 |
| 4 | 3637 | -3.0758 | 3637 | -3.0678 |
| 5 | 37652 | -3.5867 | 37652 | -3.4750 |

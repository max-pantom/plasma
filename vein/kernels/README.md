# Vein compute kernels

`manifest.json` is a JSON array ordered by stable kernel ID. A binding
descriptor gives its `name`, `access` and scalar `type`. The final binding is
the uniform struct `Params`. The ordered `params` entries give its field
names and scalar types. All fields occupy four bytes, little-endian. Bind these
bytes at a device-aligned uniform offset. Each shader exports `main` in group
0. Storage bindings use the device's storage offset alignment. Bind distinct,
non-overlapping ranges whenever an output is writable. The sole in-place
operation is the explicitly read-write Q binding in `rope_cache`.

The base device needs no optional features. A manifest entry with
`requires` requires those features at device creation. `languageFeatures`
names WGSL features checked through `navigator.gpu.wgslLanguageFeatures`.
Use the corresponding base entry when either check fails. The subgroup
variants share the baseline binding ABI, including dispatch dimensions.
The subgroup implementation uses Chrome's standardized subgroup ID built-ins.
[Chrome WebGPU release notes](https://developer.chrome.com/blog/new-in-webgpu-144)

## Shapes and weights

All dense activation tensors are contiguous f32 arrays with token as the
outermost dimension. Within a token, heads are contiguous, then head
dimensions. K and V caches are separate, each `[capacity, kv_heads, head_dim]`
per layer. Derive the model dimensions, theta and epsilon from the GGUF on
load. In the supplied file the GGUF metadata reports 24 layers, width 896,
MLP width 4864, 14 Q heads, 2 KV heads, head width 64, a context of 32768,
theta 1000000 and RMS epsilon near 1e-6. Prefer the GGUF rotary dimension if
present and otherwise use the head width for Qwen2. The file has
`token_embd.weight` Q4_0 and a separate `output.weight` Q8_0, each
`[151936, 896]` in row-major notation. A tied model instead projects with
`token_embd.weight` when `output.weight` is absent.

Packed weights are shard-local. For each row pack `ceil(width/32)` blocks
and pack scales continuously across row boundaries. The scales buffer holds
two binary16 encodings per u32, first block in the low half. Zero-pad the
unused high half for a shard with an odd block count. Shards start packing
at their own low half, even if the first row began in a high half in a
different buffer. Q4_0 uses four u32 words per block. In each of the 16
bytes, the low nibble is the first half of the block and the high nibble is
the second half. Subtract eight from the code and multiply by the signed
scale. Q8_0 uses eight u32 words per block, with signed byte codes in
little-endian order. Matmul and embedding handle padded partial final blocks
for synthetic widths. Real quantized GGUF rows are block-aligned.

Choose whole-row shards subject to buffer binding and dispatch limits. At the
default 128 MiB storage binding limit the 136,134,656-byte Q8_0 quant payload
of the separate output matrix needs two shards. The corresponding scales
use 8,508,416 bytes. Keep each shard at or below
`4 * maxComputeWorkgroupsPerDimension` rows for matmul. Logits from all
shards go into the full global output window before selection.

## Bindings and dispatch

Names in each list are in binding order. Storage is read-only unless
marked **RW**. Uniform fields are u32 unless marked f32. Dispatch entries
give `(x, y, z)` with omitted dimensions equal to one. All sizes in
dispatch formulas are element counts. Skip empty work on the host.

| IDs and kernels | Storage bindings and shapes | Uniform fields, in order | Workgroup size and dispatch |
| --- | --- | --- | --- |
| 1–2 `embedding_q4`, `embedding_q8` | scales u32, quants u32, ids u32 `[tokens]`, output **RW** `[tokens,width]` | width, tokens, row_base, rows | 128 lanes. `(ceil(width/128),tokens)`. |
| 3–6 `matmul_q4_decode`, `matmul_q8_decode`, `matmul_q4_prefill`, `matmul_q8_prefill` | scales u32, quants u32, input `[input_token+tokens,width]`, addend, output **RW** `[tokens,output_width]` | width, rows, tokens, input_token, output_width, row_base, epilogue | `(32,4)` lanes. Decode `(ceil(rows/4),1)`, exactly one token. Q4 prefill uses `(8,16)` lanes and `(ceil(rows/32),ceil(tokens/64))`. Q8 prefill `(ceil(rows/4),ceil(tokens/4))`. |
| 17–19 `matmul_q4_prefill_f16`, `matmul_q4_prefill_subgroups`, `matmul_q4_prefill_f16_subgroups` | Same as `matmul_q4_prefill` | Same | `(8,16)` lanes and `(ceil(rows/32),ceil(tokens/64))`. Require `shader-f16`, `subgroups`, or both; Pulse substitutes them for IDs 5 and 18. |
| 20–23 `matmul_q4_prefill_swiglu` (+ `_subgroups`, `_f16`, `_f16_subgroups`) | gate_scales u32, gate_quants u32, up_scales u32, up_quants u32, input `[input_token+tokens,width]`, output **RW** `[tokens,output_width]` | width, rows, tokens, input_token, output_width, row_base | `(8,8)` lanes and `(ceil(rows/32),ceil(tokens/32))`. Fuses Q4 `ffn_gate`, `ffn_up`, and SwiGLU in one pass over shared activations. |
| 7 `rmsnorm` | input `[input_token+T,width]`, weight `[width]`, output **RW** `[T,width]` | width, input_token, epsilon f32 | 128 lanes. `(T)`. |
| 8 `rope_cache` | q **RW** `[tokens,q_heads,head_dim]`, k and v each `[tokens,kv_heads,head_dim]`, cache_k and cache_v each **RW** `[capacity,kv_heads,head_dim]` | q_heads, kv_heads, head_dim, rotary_dim, position, tokens, theta f32 | 128 lanes. `(ceil(head_dim/128),q_heads,tokens)`. |
| 9 `attention` | q `[T,q_heads,head_dim]`, cache_k and cache_v each `[capacity,kv_heads,head_dim]`, output **RW** `[T,q_heads,head_dim]` | q_heads, kv_heads, head_dim, position, scale f32 | 128 lanes. `(q_heads,T)` for either prefill or decode. |
| 30 `attention_64` | Same as attention, for head_dim 64 | Same as attention | 64 lanes. `(q_heads,T)`. |
| 31–32 `attention_64_prefill`, `attention_64_prefill_subgroups` | Same as attention, for head_dim 64 prefill | q_heads, kv_heads, head_dim, position, scale f32, tokens | `(16,4)` lanes. `(kv_heads,ceil(tokens*(q_heads/kv_heads)/16))`. Tiles K and V across 16 queries per KV head. |
| 10 `bias_add` | left `[tokens,width]`, right `[width]`, output **RW** `[tokens,width]` | width, tokens | 128 lanes. `(ceil(width*tokens/128))`. |
| 11 `swiglu` | left (gate), right (up), output **RW**, all `[tokens,width]` | width, tokens | 128 lanes. `(ceil(width*tokens/128))`. |
| 12 `residual_add` | left, right, output **RW**, all `[tokens,width]` | width, tokens | 128 lanes. `(ceil(width*tokens/128))`. |
| 13 `select_tiles` | logits `[vocab]`, tiles **RW** u32 `[ceil(vocab/1024),k,2]` | vocab, k | 128 lanes. `(ceil(vocab/1024))`. |
| 14 `select_merge` | tiles u32 `[tile_count,k,2]`, selected **RW** u32 `[k,2]` | tile_count, k | 128 lanes. `(1)`. |
| 15–16 subgroup matmul decode | Same as the matching base matmul | Same as the matching base matmul | 128 lanes in one dimension. `(ceil(rows/4),1)`. |

Embedding takes global token IDs. A shard writes only IDs in
`[row_base,row_base+rows)`, so the host must validate IDs and cover their rows.
The matmul output column is `row_base + local_row`. Its epilogue selects
plain projection (0, bind any distinct one-f32 dummy), bias broadcast
(1, bind `[output_width]`), or residual (2, bind `[tokens,output_width]`).
Q4 prefill shares a dequantized tile across up to 32 tokens. Its f16 form
shares the integer codes (nibble minus eight, exact in binary16) instead and
applies each block scale once to the f32 partial sum, so no weight is rounded. Q8 prefill reuses each unpacked word across up to four tokens. Use matmul
with epilogue 0 and the output tensor's actual format for final logits.

RoPE uses Qwen2's split halves within each head. For pair `i`, rotate
dimensions `i` and `i + rotary_dim/2` by
`(position + token) * theta^(-2*i/rotary_dim)`.
`rotary_dim` must be even and at most `head_dim`.
Pass `position` as the cache insertion position of batch token zero,
with `position + tokens <= capacity`. RoPE stores rotated K and raw V
and leaves other cache positions intact. Attention requires
`q_heads % kv_heads == 0` and supports `1 <= head_dim <= 256`.
It assigns Q head `h` to cache head `floor(h/(q_heads/kv_heads))`.
Pass scale `1/sqrt(head_dim)`. Each query attends to the initialized
prefix through `position + token` inclusive. Multi-sequence batching,
sliding windows and sparse cache positions would need additional ABI.

Selection ranks finite logits descending, with lower token ID winning on
ties, for `1 <= k <= 32`. Each pair contains the ID in word zero and raw
f32 logit bits in word one. A tile with fewer than k candidates fills its
unused slots with `(0xffffffff, 0)`. Set k to one for greedy and copy only
the first four bytes of `selected` into a staging buffer. For top-k copy
`8*k` bytes and apply the sampling policy on the CPU. Nucleus sampling
over the full vocabulary requires a larger candidate path or full logits
if a capped candidate set is insufficient.

## Dispatch sequence

For prefill use `T = prompt_chunk_length`, `P = cached_prefix_length`.
For decode use `T = 1`, `P = length_of_previous_prefix` and use decode
matmul throughout. Dispatch everything in order with one compute pass.
Copy the selection result to a staging buffer after the pass.

1. Embed input IDs into `stream[T,width]`. Dispatch for all relevant
   embedding shards.
2. For each layer, dispatch the following in order. Sharded projections use
   one dispatch per shard.
   1. RMSNorm `stream -> norm` with its attention norm weights.
   2. Project `norm -> Q`, `norm -> K`, then `norm -> V` using the
      Q, K and V weights and their respective bias vectors, epilogue 1.
   3. Dispatch `rope_cache` with P and T. Q is rotated in place.
   4. Dispatch `attention` (`attention_64` when head_dim is 64) with P and T
      into `attended[T,width]`.
   5. Project `attended -> residual` with the attention output weight,
      epilogue 2 and `stream` as the addend.
   6. RMSNorm `residual -> norm` with the FFN norm weights.
   7. Project `norm -> gate`, then `norm -> up`, both with epilogue 0
      and both `[T,ffn_width]`.
   8. Dispatch `swiglu(gate, up) -> activated[T,ffn_width]`.
   9. Project `activated -> stream` with the FFN down weight, epilogue 2
      and `residual` as the addend.
3. When a next token is needed, apply final RMSNorm to just the last stream
   row using `input_token=T-1`, dispatch `(1)), and write one normalized
   row. Project this row to the vocabulary with decode matmul for each
   output shard, `input_token=0`, `tokens=1` and epilogue 0.
4. Dispatch `select_tiles`, then `select_merge`, and read the selected
   bytes. The returned token becomes the input for the next decode step.

This uses `E + 12*L + 1 + O + 2` dispatches with E embedding shards and
O output shards, assuming one shard per layer projection. This model uses
293 with one output shard and 294 with two. A prefill chunk with no next
token selection ends after its last layer.

## Verification

Run `tests/unit/vein/run.sh` from the repository root using Node 22 and
the cached Chromium. Set `VEIN_CHROMIUM` or `VEIN_GGUF` to override the
default paths. Append `--timing` for timestamp-query measurements and a
real-weight decode replay. The timing wrapper uses the shared machine lock.
The harness enforces physical Apple WebGPU and establishes f32 correctness
on a device created without shader feature requirements. See the [test report](../../tests/unit/vein/README.md) for tolerances and
provisional results.

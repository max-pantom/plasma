# Pulse decode profile before tuning

Engine at `91c96c9`, Apple M4 (10 GPU cores), Chromium 158, physical Metal adapter, subgroups on. Load average about 2.2. A temporary probe (not in the tree) served the current engine, wrapped `GPUCommandEncoder` in the page and gave each dispatch its own timestamped compute pass, with `--enable-webgpu-developer-features` so timestamps are not rounded to 100 µs. Prompts are a repeated 10-id sequence. These are ranking numbers, not benchmark numbers: splitting passes adds overhead, and per-dispatch intervals can overlap.

## One decode step, per kernel type (ms, median of 7 steps)

| Cache length | 128 | 640 | 2000 | 4000 |
|---|---:|---:|---:|---:|
| attention (24 dispatches) | 1.92 | 8.28 | 24.26 | 43.73 |
| Q4 matmul (layer projections) | 5.13 | 4.38 | 4.26 | 3.97 |
| Q8 matmul (output head) | 1.45 | 1.38 | 1.40 | 1.37 |
| rmsnorm (49 dispatches) | 0.44 | 0.40 | 0.33 | 0.32 |
| rope_cache | 0.09 | 0.09 | 0.08 | 0.08 |
| swiglu, embedding, selector | 0.09 | 0.09 | 0.09 | 0.09 |
| sum of 293 dispatches | 9.13 | 14.70 | 30.45 | 49.52 |

## One decode step, engine as shipped (ms, median of 48 steps)

| Cache length | 128 | 640 | 2000 | 4000 |
|---|---:|---:|---:|---:|
| decode tok/s | 105.5 | 68.6 | 34.3 | 19.4 |
| step | 9.48 | 14.57 | 29.14 | 51.56 |
| GPU span (one timestamp pair) | 7.77 | 13.25 | 27.12 | 49.01 |
| submit to mapped | 8.96 | 14.51 | 28.32 | 50.87 |
| queue and map wait beyond GPU | 1.10 | 1.13 | 1.14 | 1.56 |
| command patch, upload, encode, submit, copy, text | 0.12 | 0.12 | 0.12 | 0.18 |

## Reading

- Attention is the only cost that grows. It takes about 11 µs per cached position per step. The arithmetic there is tiny (24 layers × 14 heads × 64 × 4 flops per position, about 86 kFLOP), so the kernel is spending its time on the six or so workgroup barriers it takes for every 16 positions, not on math or memory.
- Q4 matmul reads about 280 MB of weights per step, roughly 55–70 GB/s. The Q8 output head reads about 145 MB in 1.4 ms, roughly 100 GB/s, which is near what this memory can do.
- Queue and readback wait is about 1.1 ms, smaller than the 2.8 ms measured in step 2. JavaScript is about 0.1 ms.
- Long prefills: the [prefill profile](step-2-prefill-profile.md) and the round 1 re-profile put attention at about 223 ms of a 512-token prefill.

Order of work: attention first (it is the whole of the growth), then the Q4 decode matmul, then dispatch count and the readback wait.

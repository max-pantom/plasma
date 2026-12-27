# Step 2 provisional baseline (2026-12-27)

**Provisional.** One base M4 (16 GB) shared with the other builders. Final numbers need a quiet machine. Method and
definitions: `docs/step-2-bench.md`. Each new run writes to `build/step2/results/`; this file is a dated snapshot.

The correctness proof on the engine at this point:
`correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8 equivalence=PASS`

What stands out:

- Decode beats WebLLM by 1.22x on the 128-token prompt, only just over the 1.2x target, and by 1.05x (miss) on the
  512-token prompt.
- **Prefill is about 6x slower than WebLLM** and time to first token about 6x longer. This is the biggest gap.
- Peak memory and engine size meet their targets; weights do not (429 vs 278 MB, see the format notes).

## Run 1: Plasma, WebLLM and llama.cpp (samples alternating)

**PROVISIONAL**: the machine was shared or busy. 2026-12-27T09:01:47.821Z, Apple M4, 16 GB, macOS 27.0.1, commit b2580b5, 5 timed runs after a warm-up. Cells are median (min..max).

| tool | browser | library / model | load average start -> end |
|---|---|---|---|
| plasma | Chromium 158.0.8127.18 (Playwright chromium-1254, headless, full build) |  qwen2.5-0.5b-instruct | 2.2 2.8 3.7 -> 2.2 2.6 3.5 |
| webllm | Chromium 158.0.8127.18 (Playwright chromium-1254, headless, full build) | @mlc-ai/web-llm 0.2.89 Qwen2.5-0.5B-Instruct-q4f16_1-MLC | 2.2 2.8 3.7 -> 2.2 2.6 3.5 |
| llama.cpp Metal (native, same GGUF) | native |  12977 | 2.2 2.6 3.5 -> 2.4 2.6 3.5 |

### Speed (harness clock, same definitions for every tool)

| workload | tool | decode tok/s | TTFT ms | prefill tok/s | tool's own decode tok/s | tool's own TTFT ms | tool's own prefill tok/s |
|---|---|---|---|---|---|---|---|
| p128 (128+128) | plasma | 98.4 (96.5..99.7) | 502 (427..528) | 255 (243..300) | 98.4 (96.5..99.7) | 502 (427..528) | - |
| p128 (128+128) | webllm | 80.4 (75.0..81.6) | 85 (82..96) | 1503 (1334..1562) | 80.9 (75.5..82.2) | 85 (82..96) | 1508 (1337..1568) |
| p128 (128+128) | llama.cpp Metal (native, same GGUF) | 160.3 (154.1..164.9) | 48 (43..52) | 2676 (2447..2994) | - | - | - |
| p512 (512+128) | plasma | 73.0 (72.5..73.7) | 2134 (2063..2151) | 240 (238..248) | 73.0 (72.5..73.7) | 2134 (2063..2151) | - |
| p512 (512+128) | webllm | 69.5 (64.6..72.2) | 346 (263..360) | 1482 (1421..1944) | 69.9 (65.1..72.6) | 345 (263..360) | 1483 (1422..1946) |
| p512 (512+128) | llama.cpp Metal (native, same GGUF) | 155.5 (151.5..157.1) | 219 (207..256) | 2336 (1998..2477) | - | - | - |
| code (40+128) | plasma | 108.4 (106.6..109.4) | 156 (149..164) | 256 (244..268) | 108.4 (106.6..109.4) | 156 (149..164) | - |
| code (40+128) | webllm | 81.4 (80.3..83.5) | 46 (41..49) | 870 (812..967) | 81.9 (80.8..84.1) | 46 (41..49) | 875 (816..970) |
| code (40+128) | llama.cpp Metal (native, same GGUF) | 157.3 (156.7..161.7) | 26 (25..27) | 1531 (1461..1630) | - | - | - |
| french (42+128) | plasma | 107.7 (105.9..111.0) | 171 (151..178) | 246 (236..277) | 107.7 (105.9..111.0) | 171 (151..178) | - |
| french (42+128) | webllm | 82.0 (76.6..89.7) | 49 (34..53) | 856 (796..1236) | 82.5 (77.1..90.3) | 49 (34..53) | 860 (798..1245) |
| french (42+128) | llama.cpp Metal (native, same GGUF) | 156.3 (152.6..162.7) | 26 (24..28) | 1608 (1523..1776) | - | - | - |

### Load, memory, download

| tool | load ms | ready ms (first token) | peak footprint MB | same minus blank page | weights MB | tokenizer + config MB | engine MB raw (as served) | engine MB minified + gzip -9 |
|---|---|---|---|---|---|---|---|---|
| plasma | 1725 (1717..2066) | 2298 (2215..2557) | 852.3 | 586.8 | 428.7 | 7.0 | 0.8 | 0.3 |
| webllm | 1192 (1139..1337) | 1868 (1773..1967) | 1258.5 | 992.5 | 278.0 | 7.1 | 12.6 | 3.1 |

llama-bench (its own definitions): pp 128 3483.0 +- 182.7 tok/s, pp 512 2472.9 +- 42.2 tok/s, tg 128 141.6 +- 13.9 tok/s

### Target scoreboard (Chromium)

Ratios are Plasma / rival, medians; the range is per round (samples alternate, so both saw the same load).

| target | needed | Plasma | WebLLM | ratio (per-round range) | verdict |
|---|---|---|---|---|---|
| decode tok/s, p128 | >= 1.2x | 98.4 | 80.4 | 1.22x (1.21..1.29) | MET |
| decode tok/s, p128 (stretch) | >= 1.5x | 98.4 | 80.4 | 1.22x (1.21..1.29) | MISS |
| decode tok/s, p512 | >= 1.2x | 73.0 | 69.5 | 1.05x (1.02..1.14) | MISS |
| decode tok/s, code | >= 1.2x | 108.4 | 81.4 | 1.33x (1.28..1.36) | MET |
| decode tok/s, french | >= 1.2x | 107.7 | 82.0 | 1.31x (1.20..1.41) | MET |
| TTFT ms, 128-token prompt | <= 0.8x | 502 | 85 | 5.90x (5.05..6.44) | MISS |
| prefill tok/s, 128-token prompt | >= 1.2x | 255 | 1503 | 0.17x (0.16..0.20) | MISS |
| prefill tok/s, 512-token prompt | >= 1.2x | 240 | 1482 | 0.16x (0.12..0.17) | MISS |
| peak memory MB (all browser processes) | <= 0.8x | 852 | 1259 | 0.68x | MET |
| peak memory MB above a blank page | <= 0.8x | 587 | 993 | 0.59x | MET |
| engine WASM + JS (+ kernels), gzip | <= 1 MB | 0.3 MB | 3.1 MB | - | MET |
| weights download | <= rival, same quantization | 428.7 MB | 278.0 MB | 1.54x | MISS (formats differ: see docs/step-2-bench.md) |
| native macOS path vs llama.cpp Metal and MLX | no win required | not built | - | - | N/A |
| Safari, reported separately | report | not measured | see docs/step-2-baseline.md | - | OPEN |
| Transformers.js (WebGPU), reported as a rival | report | not in this run | see docs/step-2-baseline.md | - | separate run |


## Run 2: Transformers.js (separate, earlier session, before the engine joined)

Chromium 158, `q4` (its `q4f16` is broken here), 5 runs, load average 4.6 -> 7.8 on the 1-minute figure. Not interleaved,
so compare with Run 1 only roughly. WebLLM in that same session decoded 80.2 tok/s on p128.

| workload | tool | decode tok/s | TTFT ms | prefill tok/s | tool's own decode tok/s | tool's own TTFT ms | tool's own prefill tok/s |
|---|---|---|---|---|---|---|---|
| p128 (128+128) | transformersjs | 29.0 (28.2..32.1) | 254 (233..263) | 504 (486..548) | - | - | - |
| p512 (512+128) | transformersjs | 25.7 (22.8..27.6) | 1086 (1063..1645) | 471 (311..482) | - | - | - |
| code (40+128) | transformersjs | 31.7 (28.0..34.2) | 104 (92..140) | 384 (286..433) | - | - | - |
| french (42+128) | transformersjs | 33.4 (30.2..33.7) | 98 (91..112) | 429 (375..462) | - | - | - |

| tool | load ms | ready ms (first token) | peak footprint MB | same minus blank page | weights MB | tokenizer + config MB | engine MB raw (as served) | engine MB minified + gzip -9 |
|---|---|---|---|---|---|---|---|---|
| transformersjs | 6119 (5585..6455) | 6939 (6529..7383) | 9067.2 | 8800.3 | 786.2 | 7.0 | 27.5 | 6.8 |

## Run 3: Safari 27.0.1

WebLLM only, 5 runs, load average 7.1 -> 3.6 (1 minute), so much noisier than Run 1. Do not compare it with the Chromium
rows as a browser-against-browser result.

| workload | tool | decode tok/s | TTFT ms | prefill tok/s | tool's own decode tok/s | tool's own TTFT ms | tool's own prefill tok/s |
|---|---|---|---|---|---|---|---|
| p128 (128+128) | webllm | 34.5 (27.1..55.3) | 256 (237..264) | 500 (485..540) | 34.7 (27.2..55.9) | 253 (237..263) | 506 (486..540) |
| p512 (512+128) | webllm | 27.1 (20.8..35.5) | 942 (879..1116) | 544 (459..582) | 27.2 (20.9..35.7) | 942 (879..1115) | 544 (459..583) |
| code (40+128) | webllm | 34.1 (31.5..41.2) | 138 (119..158) | 290 (254..335) | 34.3 (31.7..41.5) | 135 (119..157) | 297 (254..336) |
| french (42+128) | webllm | 32.3 (24.0..46.8) | 136 (112..149) | 308 (282..376) | 32.5 (24.2..47.2) | 135 (111..148) | 310 (284..378) |

- Transformers.js in Safari: **not automated**. It did not report within 9 minutes; the cause was not examined.
- Plasma in Safari: **not measured** (not automated).
- Safari peak memory: not measured (no per-process accounting that excludes your other tabs).

Manual steps: `sh bench/step2/build-wasm.sh && node bench/step2/serve.mjs`, open the printed URL in Safari, keep the
window in front, press a tool's button, copy the JSON it prints, reload before the next tool.

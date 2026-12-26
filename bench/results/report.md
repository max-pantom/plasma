# Plasma step 1 - benchmark report

| | |
|---|---|
| Date/time (WAT, UTC+1) | 2026-12-26 20:00:24 |
| Machine | Mac16,10, Apple M4, 10 cores, 16 GB, macOS 27.0.1 |
| Blood | None |
| Plasma | plasma-tok 0.1.0 (Blood 0.0.23) |
| Rivals | Hugging Face tokenizers 1.0.1, tiktoken 0.14.0 |
| Load average at start / end | [2.76708984375, 3.154296875, 4.6796875] / [3.46826171875, 4.880859375, 5.232421875] (1, 5, 15 min) |
| Input | wikitext-103 train, first ~120 MB cut at a newline, 64 KiB chunks cut at a newline, batches of 1024 chunks |

## Encode throughput (median of runs after 1 warm-up; spread = min..max)

| vocab | tool | threads | MB/s | Mtokens/s | spread (s) |
|---|---|---|---|---|---|
| gpt2-json | Plasma | 1 | 75.0 | 16.55 | 1.573..1.640 |
| gpt2-json | Plasma | 10 | 553.4 | 122.08 | 0.214..0.224 |
| gpt2-json | HF tokenizers (gpt2-json) | 1 | 128.5 | 28.35 | 0.929..0.937 |
| gpt2-json | HF tokenizers (gpt2-json) | 10 | 252.6 | 55.73 | 0.472..0.479 |
| gpt2-json | tiktoken (gpt2-tt) | 1 | 14.8 | 3.27 | 8.087..8.111 |
| gpt2-json | tiktoken (gpt2-tt) | 10 | 56.0 | 12.35 | 2.055..2.204 |
| gpt2-tt | Plasma | 1 | 95.0 | 20.96 | 1.261..1.283 |
| gpt2-tt | Plasma | 10 | 677.9 | 149.54 | 0.176..0.188 |
| gpt2-tt | HF tokenizers (gpt2-json) | 1 | 125.6 | 27.70 | 0.940..0.963 |
| gpt2-tt | HF tokenizers (gpt2-json) | 10 | 246.2 | 54.32 | 0.477..0.490 |
| gpt2-tt | tiktoken (gpt2-tt) | 1 | 14.9 | 3.29 | 8.030..8.092 |
| gpt2-tt | tiktoken (gpt2-tt) | 10 | 54.0 | 11.92 | 2.115..2.369 |
| cl100k | Plasma | 1 | 88.5 | 19.69 | 1.313..1.401 |
| cl100k | Plasma | 10 | 626.2 | 139.38 | 0.190..0.200 |
| cl100k | tiktoken (cl100k) | 1 | 12.3 | 2.74 | 9.622..9.792 |
| cl100k | tiktoken (cl100k) | 10 | 43.3 | 9.63 | 2.643..2.932 |
| o200k | Plasma | 1 | 56.1 | 12.37 | 2.057..2.152 |
| o200k | Plasma | 10 | 395.3 | 87.23 | 0.280..0.310 |
| o200k | tiktoken (o200k) | 1 | 18.3 | 4.04 | 6.528..6.878 |
| o200k | tiktoken (o200k) | 10 | 62.6 | 13.81 | 1.730..2.009 |
| llama3 | Plasma | 1 | 81.4 | 18.10 | 1.472..1.643 |
| llama3 | Plasma | 10 | 581.9 | 129.41 | 0.201..0.217 |
| llama3 | HF tokenizers (llama3) | 1 | 119.1 | 26.48 | 0.988..1.051 |
| llama3 | HF tokenizers (llama3) | 10 | 218.4 | 48.58 | 0.516..0.573 |
| qwen2.5 | Plasma | 1 | 60.7 | 13.97 | 1.957..1.990 |
| qwen2.5 | Plasma | 10 | 449.7 | 103.50 | 0.261..0.282 |
| qwen2.5 | HF tokenizers (qwen2.5) | 1 | 109.1 | 25.10 | 1.086..1.108 |
| qwen2.5 | HF tokenizers (qwen2.5) | 10 | 225.5 | 51.89 | 0.531..0.536 |

## Throughput ratios vs the best rival of the same vocabulary family

| vocab | Plasma 1T / best rival 1T (target 1.5x, stretch 2x) | Plasma all cores / best rival default threads (target 1.5x, stretch 2x) |
|---|---|---|
| gpt2-json | 0.58x MISS  | 2.19x MET (stretch met) |
| gpt2-tt | 0.76x MISS  | 2.75x MET (stretch met) |
| cl100k | 7.19x MET (stretch met) | 14.48x MET (stretch met) |
| o200k | 3.06x MET (stretch met) | 6.32x MET (stretch met) |
| llama3 | 0.68x MISS  | 2.66x MET (stretch met) |
| qwen2.5 | 0.56x MISS  | 1.99x MET  |

End-to-end `plasma-tok count` (process start + load + encode of the whole file, single run): gpt2-json 4.29 s, gpt2-tt 1.85 s, cl100k 2.13 s, o200k 2.33 s, llama3 2.04 s, qwen2.5 7.83 s

## Short-input latency (~1 KB prompts, 4000 distinct prompts x runs; Python-call overhead is inside the rival numbers)

| vocab | tool | p50 us | p99 us | ratio p50 | ratio p99 | target <= 0.67 |
|---|---|---|---|---|---|---|
| gpt2-json | Plasma | 14.3 | 23.8 | 1.95 | 2.16 | MISS |
| gpt2-json | HF (gpt2-json) | 7.3 | 11.0 | | | |
| gpt2-json | tiktoken (gpt2-tt) | 54.8 | 80.0 | | | |
| gpt2-tt | Plasma | 10.6 | 22.7 | 1.44 | 2.05 | MISS |
| gpt2-tt | HF (gpt2-json) | 7.4 | 11.1 | | | |
| gpt2-tt | tiktoken (gpt2-tt) | 54.0 | 77.2 | | | |
| cl100k | Plasma | 10.8 | 24.6 | 0.17 | 0.24 | MET |
| cl100k | tiktoken (cl100k) | 65.5 | 100.8 | | | |
| o200k | Plasma | 14.0 | 29.8 | 0.30 | 0.42 | MET |
| o200k | tiktoken (o200k) | 46.8 | 71.0 | | | |
| llama3 | Plasma | 11.8 | 23.8 | 1.52 | 2.16 | MISS |
| llama3 | HF (llama3) | 7.7 | 11.0 | | | |
| qwen2.5 | Plasma | 15.2 | 26.5 | 1.87 | 2.18 | MISS |
| qwen2.5 | HF (qwen2.5) | 8.2 | 12.2 | | | |

## Vocabulary load time (median of 7)

| vocab | Plasma s | rival s | ratio | target <= 0.67 |
|---|---|---|---|---|
| gpt2-json | 0.0310 | 0.1097 (HF) | 0.28 | MET |
| gpt2-tt | 0.0214 | 0.1099 (HF) | 0.19 | MET |
| cl100k | 0.0442 | 0.0857 (tiktoken) | 0.52 | MET |
| o200k | 0.1048 | 0.1824 (tiktoken) | 0.57 | MET |
| llama3 | 0.0908 | 0.4140 (HF) | 0.22 | MET |
| qwen2.5 | 0.0750 | 0.3756 (HF) | 0.20 | MET |

## Peak resident memory encoding the file (`/usr/bin/time -l`, single run, 1 thread)

| vocab | Plasma MB | Plasma all-cores MB | rivals MB | ratio vs HF (or tiktoken) | target <= 0.8 |
|---|---|---|---|---|---|
| gpt2-json | 346 | 365 | gpt2-json:1t 678, gpt2-json:default 772, gpt2-tt:1t 1095, gpt2-tt:default 1171 | 0.51 | MET |
| gpt2-tt | 321 | 350 | gpt2-json:1t 679, gpt2-json:default 771, gpt2-tt:1t 1095, gpt2-tt:default 1170 | 0.47 | MET |
| cl100k | 333 | 353 | cl100k:1t 1115, cl100k:default 1191 | 0.30 | MET |
| o200k | 356 | 375 | o200k:1t 1151, o200k:default 1232 | 0.31 | MET |
| llama3 | 351 | 372 | llama3:1t 795, llama3:default 861 | 0.44 | MET |
| qwen2.5 | 375 | 377 | qwen2.5:1t 751, qwen2.5:default 842 | 0.50 | MET |

## Hot-path allocations (after warm-up, reused output buffer, ~1 KB prompts)

| vocab | heap allocs / call | buffer copies / call | target 0 |
|---|---|---|---|
| gpt2-json | 0.0 | 0 | MET |
| gpt2-tt | 0.0 | 0 | MET |
| cl100k | 0.0 | 0 | MET |
| o200k | 0.0 | 0 | MET |
| llama3 | 0.0 | 0 | MET |
| qwen2.5 | 0.00525 | 0 | MISS |

## WASM

Module (without vocabulary): 658774 bytes raw, 221746 bytes `gzip -9` (216.5 KB, target <= 300 KB: MET). Vocabulary files (separate): gpt2-json 1.4 MB, gpt2-tt 0.8 MB, cl100k 1.7 MB, o200k 3.6 MB, llama3 9.1 MB, qwen2.5 7.0 MB.

| vocab | tool (Node v22.23.3) | MB/s | vs Plasma native 1T | vs best JS/WASM rival |
|---|---|---|---|---|
| gpt2-json | Plasma WASM | 23.6 | 0.33x MISS | 3.59x MET |
| gpt2-json | Plasma native 1T (same 7999765-byte input) | 70.9 | | |
| gpt2-json | hf-js | 1.4 | | |
| gpt2-json | js-tiktoken | 3.5 | | |
| gpt2-json | tiktoken-wasm | 6.6 | | |
| o200k | Plasma WASM | 19.6 | 0.28x MISS | 4.72x MET |
| o200k | Plasma native 1T (same 7999765-byte input) | 70.1 | | |
| o200k | js-tiktoken | 3.0 | | |
| o200k | tiktoken-wasm | 4.2 | | |
| cl100k | Plasma WASM | 30.7 | 0.35x MISS | 6.84x MET |
| cl100k | Plasma native 1T (same 7999765-byte input) | 88.6 | | |
| cl100k | js-tiktoken | 3.2 | | |
| cl100k | tiktoken-wasm | 4.5 | | |
| qwen2.5 | Plasma WASM | 21.2 | 0.35x MISS | 17.22x MET |
| qwen2.5 | Plasma native 1T (same 7999765-byte input) | 61.3 | | |
| qwen2.5 | hf-js | 1.2 | | |

Browser (Chrome/Safari) numbers were not collected by this script; use the demo page's own timing readout. The Node numbers above run the same V8/JavaScriptCore-class WASM engine used by Chrome (V8) only.

## Target scoreboard

| target | vocab | measured | threshold | verdict |
|---|---|---|---|---|
| native single-thread throughput | gpt2-json | 0.58 x | >= 1.5 | MISS |
| native multi-thread throughput | gpt2-json | 2.19 x | >= 1.5 | MET |
| native single-thread throughput | gpt2-tt | 0.76 x | >= 1.5 | MISS |
| native multi-thread throughput | gpt2-tt | 2.75 x | >= 1.5 | MET |
| native single-thread throughput | cl100k | 7.19 x | >= 1.5 | MET |
| native multi-thread throughput | cl100k | 14.48 x | >= 1.5 | MET |
| native single-thread throughput | o200k | 3.06 x | >= 1.5 | MET |
| native multi-thread throughput | o200k | 6.32 x | >= 1.5 | MET |
| native single-thread throughput | llama3 | 0.68 x | >= 1.5 | MISS |
| native multi-thread throughput | llama3 | 2.66 x | >= 1.5 | MET |
| native single-thread throughput | qwen2.5 | 0.56 x | >= 1.5 | MISS |
| native multi-thread throughput | qwen2.5 | 1.99 x | >= 1.5 | MET |
| latency p50 | gpt2-json | 1.95 x | <= 0.67 | MISS |
| latency p99 | gpt2-json | 2.16 x | <= 0.67 | MISS |
| latency p50 | gpt2-tt | 1.44 x | <= 0.67 | MISS |
| latency p99 | gpt2-tt | 2.05 x | <= 0.67 | MISS |
| latency p50 | cl100k | 0.17 x | <= 0.67 | MET |
| latency p99 | cl100k | 0.24 x | <= 0.67 | MET |
| latency p50 | o200k | 0.30 x | <= 0.67 | MET |
| latency p99 | o200k | 0.42 x | <= 0.67 | MET |
| latency p50 | llama3 | 1.52 x | <= 0.67 | MISS |
| latency p99 | llama3 | 2.16 x | <= 0.67 | MISS |
| latency p50 | qwen2.5 | 1.87 x | <= 0.67 | MISS |
| latency p99 | qwen2.5 | 2.18 x | <= 0.67 | MISS |
| vocabulary load time | gpt2-json | 0.28 x | <= 0.67 | MET |
| vocabulary load time | gpt2-tt | 0.19 x | <= 0.67 | MET |
| vocabulary load time | cl100k | 0.52 x | <= 0.67 | MET |
| vocabulary load time | o200k | 0.57 x | <= 0.67 | MET |
| vocabulary load time | llama3 | 0.22 x | <= 0.67 | MET |
| vocabulary load time | qwen2.5 | 0.20 x | <= 0.67 | MET |
| peak memory | gpt2-json | 0.51 x | <= 0.8 | MET |
| peak memory | gpt2-tt | 0.47 x | <= 0.8 | MET |
| peak memory | cl100k | 0.30 x | <= 0.8 | MET |
| peak memory | o200k | 0.31 x | <= 0.8 | MET |
| peak memory | llama3 | 0.44 x | <= 0.8 | MET |
| peak memory | qwen2.5 | 0.50 x | <= 0.8 | MET |
| hot-path allocations | gpt2-json | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | gpt2-tt | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | cl100k | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | o200k | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | llama3 | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | qwen2.5 | 0.01 allocs/call | <= 0 | MISS |
| WASM size gzip | - | 216.55 KB | <= 300 | MET |
| WASM throughput vs native | gpt2-json | 0.33 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | gpt2-json | 3.59 x | >= 2.0 | MET |
| WASM throughput vs native | o200k | 0.28 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | o200k | 4.72 x | >= 2.0 | MET |
| WASM throughput vs native | cl100k | 0.35 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | cl100k | 6.84 x | >= 2.0 | MET |
| WASM throughput vs native | qwen2.5 | 0.35 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | qwen2.5 | 17.22 x | >= 2.0 | MET |

34 of 51 target checks met.


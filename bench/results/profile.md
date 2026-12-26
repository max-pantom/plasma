# Plasma speed round 2: Step A profile (no tokenizer code changed)

Measured on the unmodified head `91739af` (tokenizer code identical to the locked-benchmark build), Apple M4 (4 performance + 6 efficiency cores), macOS 27.0.1, shared machine (load average 4-7 from other processes during every run below). Plasma and the probes ran one at a time, never next to each other. Raw sampler output and the probe source are not committed; the numbers below are the record.

## How time was attributed

Blood inlines aggressively (`Vocab.find` and `Vocab.pair` are `@inline(always)`), so a function-level profile blurs lookups into their callers. Two independent methods, which agree:

1. **Sampling profile** (`sample` on a `--symbols` build, 1 thread, 60 MB prefix, 4 s of samples, collapsed by top-of-stack function). Function-level only: `bpe_piece` includes its inlined pair-table lookups, `encode_pieces` includes the piece-cache probe, the whole-token lookup and the output writes.
2. **Stage ablation** (a probe program outside the repo, linking the repo's `plasma_tok` package). It replays `encode_pieces` on the same 64 KiB chunks as the benchmark, 1 thread, first 30 MB, median of 5, and adds one stage at a time, so each stage's cost is the difference of two runs: (1) pre-tokenizer only, (2) + key packing and piece-cache probe, (3) + whole-token hash lookup on cache misses, (4) + BPE merging and cache insert/ID output (replica), (5) the real `Tok.encode_into`. Stage 4 matches stage 5 within about 10%, so the replica is faithful; the stage costs are indicative, not exact (cache pollution differs between stages).

## A1. Single-core encode, where the time goes

Sampling shares (top-of-stack, % of samples):

| function | cl100k | llama3 | qwen2.5 | gpt2-json | gpt2-tt |
|---|---|---|---|---|---|
| `bpe_piece` (BPE merging, pair-table lookups inlined) | 37.3 | 32.6 | 42.7 | 49.2 | 40.9 |
| `fast_end` (ASCII pre-tokenizer) | 29.1 | 28.9 | 22.4 | 23.1 | 28.0 |
| `encode_pieces` (piece cache probe, whole-token lookup, ID output) | 29.7 | 28.6 | 13.7 | 19.5 | 26.6 |
| `encode_text` (per-byte special-token scan) | 0 (no specials in text mode) | 5.6 | 4.8 | 5.2 | 0 |
| NFC (`needs_work`, `normalize`, `compose`, `push_cp`) | n/a | n/a | 14.2 | n/a | n/a |
| regex fallback, UTF-8 check, `memmove`, batch glue | about 3 | about 3 | about 2 | about 2 | about 3 |

Stage ablation, cl100k, 30 MB, ms (share of the 369 ms replica):

| stage | ms | step cost | share |
|---|---|---|---|
| 1 pre-tokenizer only | 113 | 113 | 31% |
| 2 + key packing + cache probe | 171 | 58 | 16% |
| 3 + whole-token `find` on cache miss | 206 | 34 | 9% |
| 4 + BPE merge + insert + output | 369 | 164 | 44% |
| 5 real `encode_into` | 342-409 | | |

Piece statistics (30 MB prefix, wikitext): cl100k 6.15 M pieces, 92.0% piece-cache hits, 5.3% whole-token hits, 2.6% (163 k) go to BPE (1.45 MB of bytes, about 9 bytes each); llama3 the same; qwen2.5 (no whole-token shortcut, `ignore_merges` false) 7.5% of pieces go to BPE (477 k calls, 3.8 MB); gpt2-json 8.6% (508 k calls). 2.7% of pieces start at a non-ASCII byte and fall to the regex scanner.

Reading: the pre-tokenizer alone runs at 265-300 MB/s, which is about the whole speed of the rival engine (HF engine-only 215 MB/s on cl100k). It costs about 18 ns per piece (3.5 ns per byte), far more than a table-driven scanner should. BPE merging is 33-49% of the time even though only 2.6-8.6% of pieces reach it: roughly 1 microsecond per BPE call. Cache probe plus key packing is 16% (11 ns per hit, mostly the byte-by-byte key packing). The remaining ceiling for the current design is therefore set by the splitter (about 30%), and the BPE-miss path (33-49%), which is what the whole-word table, the SIMD splitter and the linear miss path address.

Other findings from the same profile:
* **o200k has no fast pre-tokenizer.** `fast_kind` only knows the gpt2, cl100k, llama3 and qwen patterns; the o200k pattern (case-aware letter classes) differs from cl100k and goes through the regex scanner for every piece. That is why o200k is 69 MB/s against cl100k's 93 MB/s. The cl100k/o200k pairing in the brief is therefore not valid: they need separate splitters.
* **Qwen NFC cost.** Every 64 KiB chunk that contains any code point that can change under NFC is normalized entirely (all code points, ASCII included): about 14% of qwen's single-core time. The normalizer builds a `Vec<u32>` of all code points, sorts, composes, and re-encodes.
* **`encode_text` scans every input byte** for the first byte of any special token when the vocabulary has specials in the active mode (llama3, qwen2.5, gpt2-json): 5% of the time.

## A2. Why `plasma-tok count` takes 8.45 s (qwen2.5) and 4.64 s (gpt2-json)

The numbers reproduce (three runs each, `/usr/bin/time -p`, whole 120 MB file): gpt2-json 5.96 / 5.60 / 4.73 s, gpt2-tt 2.19 / 1.93 / 1.88, cl100k 2.47 / 1.86 / 1.90, o200k 2.96 / 2.19 / 2.32, llama3 2.28 / 1.82 / 1.95, **qwen2.5 8.48 / 8.08 / 8.22**. They are not noise. The probe replays the CLI path on the whole file as one document (valid-UTF-8 check, NFC, encode without piece cache), in ms:

| vocab | UTF-8 check | NFC | encode, no cache (what the CLI does) | encode, with piece cache |
|---|---|---|---|---|
| gpt2-json | 7 | 0 | 4385 | 1569 |
| gpt2-tt | 7 | 0 | 1724 | 1322 |
| llama3 | 7 | 0 | 1691 | 1311 |
| qwen2.5 | 8 | **3303** (+26 clone) | 7876 (includes the NFC pass again inside `encode_into`, so about 4570 of encoding) | 4847 (about 1540 of encoding) |

Causes:
1. **The CLI encodes without the piece cache** (`Tok.encode` builds `Scratch.new()`, cache disabled), while the benchmark path (`encode_batch`) uses `Scratch.with_cache()`. Without the cache every piece is looked up or merged from scratch.
2. **gpt2-json has no direct whole-token lookup** (`ignore_merges` false in `gpt2.tokenizer.json`), so every cache-missing piece runs BPE; the tiktoken-format GPT-2 and llama3/cl100k/o200k have it and resolve 5% of pieces with one hash lookup. Without the cache gpt2-json pays BPE on every piece: 4.4 s against 1.7 s. This is also why gpt2-json encodes slower than gpt2-tt in the benchmark (72.6 vs 91.4 MB/s): same vocabulary and ids, but gpt2-tt resolves 5.3% of pieces by lookup that gpt2-json sends through BPE (508 k BPE calls against 163 k). The two give identical ids; the whole-word table will make this difference disappear.
3. **Qwen's NFC runs over the whole 120 MB as one document**: 3.3 s, and it allocates a 480 MB code-point array plus another 480 MB composed array, then clones the result. The qwen encode itself (no `ignore_merges`, 477 k BPE calls) is the other 4.6 s without the cache.
4. o200k's extra 0.4 s is the regex scanner (no fast path, see above).

## A3. Cores busy on the all-core rows, and the scaling gap

Measured with `/usr/bin/time -p` around `plasma-tok bench --threads 0 --repeat 20 --warmup 1` on the 120 MB file (21 encode passes; encode is 96-97% of wall time, so process-level cpu/wall is the encode figure). The machine is 4 performance + 6 efficiency cores; `--threads 0` starts 10 workers.

| vocab | 1 thread MB/s | 10 threads MB/s | speed-up | user+sys / wall (cores busy) | CPU seconds per pass, 1T -> 10T |
|---|---|---|---|---|---|
| cl100k | 88.9 | 558.9 | 6.3x | **6.96** | 1.36 -> 1.55 (+14%) |
| qwen2.5 | 61.6 | 411.8 | 6.7x | **7.06** | 1.95 -> 2.17 (+11%) |
| gpt2-json | 74.7 | 434.3 | 5.8x | **6.78** | 1.62 -> 1.96 (+21%) |

HF engine-only reaches 6.9-8.6 cores busy in the benchmark report (8.38 on gpt2-json), and has a better one-core speed to start from, so even at equal busy the absolute number is 3-4x Plasma's. Why Plasma stops at about 7:
1. **Static, byte-balanced contiguous ranges**: `encode_batch` cuts the 1024 documents of a batch into one range per worker by byte count, and joins on the slowest. On 4 fast + 6 slow cores equal byte shares finish at different times (the efficiency cores are about half as fast), so the fast cores idle at the end of every batch: this is a straggler effect, cores-busy 7 rather than 10. A shared work queue of small chunks (what HF's rayon does) removes it.
2. **A serial tail per batch**: each worker copies its ids into a result vector, then the calling thread concatenates all parts id by id with `Vec.push` (about 13 M pushes per 64 MB batch, single thread) and builds `rel` offsets before. This is the other idle-cores source.
3. **CPU time per byte rises 11-21%** with 10 threads (shared L2/SLC and memory bandwidth, efficiency-core clocks, plus the other users' load on this machine), so even 10 busy cores would not scale 10x.
4. Each batch call allocates and zeroes a fresh 1.3 MB piece cache per worker (cold cache at the start of every batch, 2 batches per pass).

Step B wish 5 targets 1, 2 and 4 (dynamic chunk queue, direct writes into preallocated output) and wish 1 shrinks the per-byte work that item 3 multiplies.

## Measurement notes

* End-to-end `count` is a single process run; each figure above is one of three.
* Harness repeats the same 120 MB file. Today the piece cache is rebuilt for every `encode_batch` call, so nothing carries over between repeats; the cold first pass is therefore about the same as the warm median. This changes with the whole-word table (static, built into the vocabulary) only if the table is derived from the benchmark input, which Step B forbids; cold first-pass and warm speeds are both reported for each wish.

# plasma-tok

A byte-level BPE tokenizer written in [Blood](https://github.com/anomalyco/blood) (Anomaly's systems language, v0.0.23). It reads Hugging Face `tokenizer.json` and tiktoken `.tiktoken` vocabularies and produces the same ids as `tokenizers` 1.0.1 and `tiktoken` 0.14.0 on every locked test, and rejects (instead of ignoring) vocabulary features it does not implement. It is a CLI, a Blood library, and a ~224 KB (gzip) WebAssembly module with a JS wrapper.

**Demo:** https://plasma-tok-demo.pages.dev (runs in your browser; GPT-2 and Qwen 2.5 vocabularies, or your own file).

Status: step 1 of `ROADMAP.md`, speed round 2 (fair benchmark, `bench/results/report-fair.md`). Correct on every locked test. Far faster than `tiktoken` on every vocabulary, and 1.2-1.3x Hugging Face `tokenizers` on one core when HF returns Python id lists, but **slower than HF's engine-only path (no Python id list) on one core (0.66-0.84x), and on all cores between 0.60x and 1.22x of it: ahead on two vocabularies (cl100k 1.22x, Qwen 1.18x), level on three (0.92-1.03x), well behind on GPT-2 `.tiktoken` (0.60x)**. The 1.5x target is missed on every vocabulary and thread count (see [Benchmarks](#benchmarks)). The headline native numbers need the optional whole-word tables: see [Speed without the tables](#speed-without-the-tables).

## Build

Needs Blood 0.0.23, and `wasm-ld` for the WebAssembly build. `scripts/setup.sh` installs/checks everything: it fetches the Blood installer from the commit the `v0.0.23` tag points to and refuses to run it unless its SHA-256 matches the value recorded in the script (the installer then verifies the release archive against the release's `SHA256SUMS.txt`), fetches vocabularies and verifies their hashes, and builds the Python venv with the reference libraries.

```sh
scripts/setup.sh                          # Blood, wasm-ld, Python venv, the six vocabularies, the benchmark corpus
. scripts/env.sh                          # PATH, BLOOD_WASM_LD, SDKROOT (see below)
blood build plasma_tok.main -o build/plasma-tok
blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o demo/dist/plasma_tok.wasm
scripts/setup-tables.sh                   # OPT-IN, about a 645 MB download: the whole-word tables + compiled images the headline speeds use
```

`scripts/setup.sh` does **not** make the whole-word tables (`data/tables/*.wwt`) or compiled images (`*.pcv`); `scripts/setup-tables.sh [--yes] [--status]` does (open corpus from allenai/c4 and 12 source archives, licences in `docs/wordtable-sources.md`; about 1.5 GB of disk and several minutes; every step is skipped when its output exists). Without it everything is exact, only slower. It has not been tested on a clean machine yet.

macOS note: the Command Line Tools SDK of macOS 27 has a `libSystem.tbd` that Apple's linker cannot read; `scripts/env.sh` points `SDKROOT` at the Xcode 26.5 SDK. WebAssembly builds are not affected. `wasm-ld` comes from `brew install lld` (`BLOOD_WASM_LD`).

## CLI

```
plasma-tok encode  --vocab FILE [--special allow|text|deny] [--no-add-special] [--json] [FILE|-]
plasma-tok decode  --vocab FILE [FILE|-]          # ids (text) -> bytes
plasma-tok count   --vocab FILE [FILE|-]
plasma-tok inspect --vocab FILE
plasma-tok bench   --vocab FILE --input FILE --mode throughput|latency|load|allocs [--threads N] [--repeat N] [--warmup N] [--limit-bytes N] --json
plasma-tok batch   --vocab FILE [--op encode|decode] [--threads N]   # length-framed documents on stdin/stdout (used by the tests)
```

`--special`: `allow` encodes special-token text as the token, `text` treats it as ordinary text, `deny` fails if it appears (default for `.tiktoken`, like tiktoken; `allow` is the default for `tokenizer.json`). Unsupported vocabulary features fail with an error that names the part; see `docs/format-notes.md`.

## Speed without the tables

The native numbers in [Benchmarks](#benchmarks) were measured with the whole-word table and compiled image of every vocabulary present (`data/tables/`, made by `scripts/setup-tables.sh`). A clone that only ran `scripts/setup.sh` has neither; every id is the same (tested with and without the table), but it is slower. Measured on the machine of the benchmark, with this commit's build, medians of 3 runs of the first 60 MB of the benchmark text on one core, shared machine (load average about 3), so read the ratios, not the digits (not part of `report-fair.md`):

| vocabulary | 1 core, tables + image | 1 core, no tables | load, image | load, table file but no image | load, nothing |
|---|---|---|---|---|---|
| GPT-2 (tokenizer.json) | 180 MB/s | 105 (0.58x) | 11 ms | 57 ms | 36 ms |
| GPT-2 (.tiktoken) | 163 | 128 (0.79x) | 8 ms | 41 ms | 23 ms |
| cl100k | 143 | 115 (0.81x) | 12 ms | 66 ms | 47 ms |
| o200k | 121 | 100 (0.82x) | 14 ms | 129 ms | 111 ms |
| Llama 3 | 134 | 102 (0.76x) | 19 ms | 126 ms | 112 ms |
| Qwen 2.5 | 134 | 82 (0.61x) | 17 ms | 108 ms | 95 ms |

So without the tables expect roughly 0.6-0.8x of the throughput and 2-7x the load time (still faster than the rivals' loads in `report-fair.md` for most vocabularies, but the load-time targets there were measured with the images). The WASM numbers in `report-fair.md` were measured without a table (the harness loads the vocabulary only); with the table file passed to `loadVocab` Node 22 measured 29-61 MB/s instead of 27-45 on an 8 MB slice (GPT-2 61 vs 30, cl100k 53 vs 45, o200k 30 vs 27, Qwen 55 vs 29; same measurement conditions, also not part of the report).

A compiled image is used only when it is current (same pack and engine format version, same vocabulary file, a table file of the length it was built with that is not newer than it); a stale one is ignored with a notice on stderr and the vocabulary is parsed. `plasma-tok check-image --vocab V` rebuilds the image and compares it byte for byte. Details: `docs/wordtable.md`.

## Library (Blood)

```
let t: Tokenizer = load_tokenizer(file_bytes, "gpt2.tokenizer.json")?   // owned tables
let p: Packed = t.pack()                                                // flat arrays
let k: Tok = Tok.from_packed(p)?                                        // zero-copy view used for encode/decode
let ids: Vec<u32> = k.encode(bytes, Options.default(k))?                // or encode_into(bytes, o, mut out, mut scratch)
let batch: Batch = k.encode_batch(flat_bytes, doc_ends, o, threads)?    // parallel on native, serial on WASM
k.decode_into(ids, mut out)?
```

Core code does no file access, so the same code runs natively and in WASM. Invalid UTF-8: each byte that is not part of a valid UTF-8 prefix becomes its own single-byte token; valid runs are encoded independently (Plasma's own rule; neither reference accepts invalid UTF-8).

## JavaScript / WASM

```js
import { load } from "./plasma-tok.js";
const tok = await load(await fetch("plasma_tok.wasm"));
tok.loadVocab(vocabBytes, { name: "gpt2.tokenizer.json", table: wwtBytes /* optional */ });
const ids = tok.encode("Hello, world!");      // Uint32Array you own (a copy)
tok.decode(ids);                               // "Hello, world!"
```

* **Results are copies by default.** `encode` / `encodeBytes` return a `Uint32Array` you own: later calls cannot change it. For the no-copy path pass `{ view: true }` (the 2nd-round spelling `{ copy: false }` still works, `{ copy: true }` is the default): you then get a `Uint32Array` that is a view of the module's linear memory, valid only until the next `encode`, `encodeBytes`, `decode`, `decodeBytes`, `loadVocab` or `free` on the same tokenizer (any of them may overwrite the buffer or grow the memory, which detaches the view: it reads as length 0). The copy costs about 0.3 us on a ~1 KB prompt (5% of a 6 us call) and 1-3% on 64 KB chunks (Node 22, interleaved with the old view-only wrapper: 0.97-1.00x; the `{ view: true }` path measured 0.98-1.02x, i.e. unchanged). It was made the default after `decode(encode(text))` on a view silently returned the wrong text once `decode`'s own allocation grew the memory (reproduced with GPT-2 and `"a b c d ".repeat(1000000)`: the view detached and `decode` returned `""`).
* **Ids you pass in.** `decode` / `decodeBytes` copy a `Uint32Array` that lives in the module's memory before they allocate, so `decode(encode(text, { view: true }))` is safe. A view this wrapper issued that is no longer valid (any call since, including one that only overwrote the buffer) is detected and throws; so does an array detached by a transfer. Not detectable: a `subarray()` of a view or a view you built over the module's memory yourself (copied before use, but its contents may be stale), and, on engines without `ArrayBuffer.prototype.detached`, an array detached elsewhere (it reads as empty). `encodeBytes` takes UTF-8 bytes; `encode(text)` writes the string into the input buffer with `TextEncoder.encodeInto`.
* **Whole-word table.** The module is the same for every vocabulary. The optional table is a separate file (`data/tables/<sha256 of the vocabulary file>.wwt`, 18 MB, made by `scripts/setup-tables.sh`) passed as `table`; it is accepted only for the byte-identical vocabulary it was built from (and a malformed one is refused with a clear error: ids outside the vocabulary, bad id counts or key lengths, a wrong entry count), and ids are identical with or without it (tested), only the speed differs.
* **Build.** `--opt 3 --lto full`; the module is 648 KB, 226 KB gzip (231,315 bytes; `report-fair.md` measured the previous build at 224 KB). SIMD128 is on (default for wasm32) and used by the block pre-tokenizer: confirmed by disassembling the module (`llvm-objdump -d --mattr=+simd128`; 137 SIMD instructions in `encode_pieces`, which inlines the splitter). Vocabulary and table lookups are scalar hash probes.
* **Statelessness and its cost.** Blood has no process-wide state, so the exports are stateless: the tokenizer lives in four flat arrays in linear memory that the wrapper passes to every call. The regex scanner cannot be kept between calls (its tables are private in Blood's `regex` package), so it is compiled lazily, once per call, when the fast path cannot decide: a short ASCII prompt costs 5 us (was 620 us), but any document with non-ASCII text still pays about 0.6 ms (o200k's pattern more) per call. This is the measured reason WASM stays at 0.17-0.33x of native on the 64 KB wikitext chunks (**target 0.8x: missed**). A Unicode-aware scalar pre-tokenizer that never needs the regex is the next step, not done.
* WASM is single-threaded. The wrapper validates what it is given: `decode` accepts only integers in 0..4294967295 (numbers or BigInts), and load/encode/decode failures throw an `Error` carrying Plasma's message. If the pre-tokenizer pattern of a corrupt packed tokenizer cannot be compiled, encode now fails with the compiler's message instead of silently using an empty scanner.

## Tests

Locked acceptance tests (never edited after the lock commit `5bae2a8`; they compare against the real libraries):

```sh
tests/locked/run.sh      # goldens (6 vocabularies x 92 cases + 120 MB hashes), error cases, batch parity, 1.2M differential comparisons, WASM parity
blood test               # Blood unit tests (plasma-tok/src/tokenizer_tests.blood)
python3 -I tests/unit/test_loader.py     # loader / CLI regressions on synthetic vocabularies (id bounds, decode ids, ignored HF fields, duplicate ids, template ids)
node tests/unit/test_wasm_wrapper.mjs    # WASM wrapper: decode id validation, output capacity, load errors, views vs copies, memory growth during decode
node tests/unit/test_wasm_table.mjs      # WASM table file (needs scripts/setup-tables.sh), malformed tables, result views, the 8 MB view -> decode round trip
python3 -I tests/unit/test_image.py     # compiled images: golden hash + engine version, stale images, file-name consistency, malformed tables
data/venv/bin/python tests/unit/test_batch.py tests/unit/test_nfc_spans.py   # chunked threading (all thread counts); 120k adversarial NFC strings vs HF
blood check && blood lint                # both must pass (BLOOD_NO_VERDICT_CACHE=1 blood test runs the tests uncached)
```

Latest run (all pass, uncached `blood test`): locked run.sh (goldens 14,632 checks / 0 mismatches, errors 16 cases, batch parity 0 mismatches, differential 1,200,000 comparisons / 0 mismatches, WASM parity 8,916 / 0), unit: batch 120, loader 48, splitter 10, word table 54, NFC spans 120,000 strings, WASM wrapper 61, WASM table 35, image 36; `blood test` 14 (uncached), `blood check`, `blood lint` clean.

## Benchmarks

`bench/run.sh` runs the locked harness (lock commit `039c397`, the fair benchmark: HF `tokenizers` also on cl100k/o200k, identical explicit thread counts, the faster of HF's Python-list path and its engine-only path as the rival). The committed result of this round is `bench/results/report-fair.md` (+ `.json`); the older `report.md` is left as it was. Apple M4 (4 performance + 6 efficiency cores), shared machine, load average 3.4-3.6 at the start and end, wikitext-103 first 120 MB, 64 KiB chunks, Python 3 rivals `tokenizers` 1.0.1 / `tiktoken` 0.14.0.

| MB/s | Plasma 1T | best rival 1T | ratio | Plasma 10T | best rival 10T | ratio | committed `report.json` 1T -> now |
|---|---|---|---|---|---|---|---|
| GPT-2 (tokenizer.json) | 158 | HF engine-only 215 | **0.74x** | 1646 | HF engine-only 1597 | **1.03x** | 75.0 -> 158 |
| GPT-2 (.tiktoken) | 151 | HF engine-only 231 | **0.66x** | 1098 | HF engine-only 1844 | **0.60x** | 95.0 -> 151 |
| cl100k | 147 | HF engine-only 180 | **0.82x** | 1356 | HF engine-only 1109 | **1.22x** | 88.5 -> 147 |
| o200k | 121 | HF engine-only 145 | **0.84x** | 1144 | HF engine-only 1244 | **0.92x** | 56.1 -> 121 |
| Llama 3 | 130 | HF engine-only 170 | **0.77x** | 1196 | HF engine-only 1200 | **1.00x** | 81.4 -> 130 |
| Qwen 2.5 | 124 | HF engine-only 153 | **0.81x** | 1189 | HF engine-only 1011 | **1.18x** | 60.7 -> 124 |

Against HF's Python-list path (what a Python user gets from `tokenizers`), Plasma 1T is 1.2-1.3x HF (e.g. cl100k 147 vs 114, Qwen 124 vs 100) and, on the four vocabularies `tiktoken` covers, 7-12x `tiktoken`. Against the faster rival the 1.5x target is missed everywhere: HF's engine-only path (no Python id list) is faster than Plasma on one core (0.66-0.84x), and on all cores the ratios are 0.60-1.22x: that is parity-or-better on some vocabularies, not a win by the target, and a loss on GPT-2 `.tiktoken`. The all-core rows do not show a CPU-time check for Plasma (`cores busy` is n/a for it in `report-fair.md`).

| other targets | result |
|---|---|
| latency p50 / p99 (~1 KB prompts), Plasma vs HF | p50 5.5-7.3 us vs 7.8-9.2 (0.69-0.91x; target 0.67x: **missed on all six**, closest cl100k 0.69, gpt2-tt 0.72, o200k 0.72); p99 17-37 us vs 13-25 (1.15-1.83x: **missed**, Plasma's tail is worse) |
| vocabulary load | 0.007-0.018 s vs 0.044-0.42 s (0.04-0.23x: met) |
| peak memory (1 thread) | 291-331 MB vs 678-1152 MB (0.42-0.47x: met) |
| allocations per call | 0 on all six, Qwen included (met) |
| WASM gzip | 224 KB in the report (met, <= 300 KB); this commit's module: 226 KB |
| WASM vs the JS/WASM tokenizers tested (`@huggingface/tokenizers`, `js-tiktoken`, `tiktoken` wasm), in Node 22 | 4.4-22x (met, >= 2x; the 22x is Qwen, where the only JS rival is `hf-js`). Browsers were not measured; the harness loads no table |
| WASM vs native | 0.17-0.33x (**target 0.8x: missed**; see the JavaScript / WASM section) |

23 of 51 target checks are met. These runs had every table and image present; without them see [Speed without the tables](#speed-without-the-tables). The word table is 500k pieces, 18.3 MB per vocabulary, built from an open corpus (not WikiText, English Wikipedia or any benchmark input); hit rate on the benchmark text 95.7-95.9% of pieces, on held-out text 97.7-98.2% (English web), 81.9-88.8% (multilingual web), 89.9-95.0% (code). Per-wish numbers, equivalence checks and the ideas that were reverted (backtracking BPE: 1.7x slower on table misses) are in `.wish/plasma-tok-speed-2/log.md`.

What is left in the profile (one core, cl100k): the block pre-tokenizer, piece-cache probe and table lookup are 62% of the time and BPE merging of the ~4% of pieces that miss the table is 31%. Closing the gap to HF's engine-only path needs another structural change, not polish.

## Layout

```
plasma-tok/src/        tokenizer (vocab tables, BPE, loaders, NFC, pre-tokenizer fast path, batch, CLI)
plasma-tok-wasm/       WASM exports + JS wrapper (js/plasma-tok.js)
demo/                  browser demo (index.html, app.js, style.css); demo/dist is generated
bench/, tests/locked/  locked proof (goldens live in tests/locked/golden)
spikes/spike-1a/       regex-splitter spike; docs/spike-1a.md
scripts/               setup, env, generators (NFC tables, presets, icons), try.sh (wish loop), deploy-demo.sh
docs/format-notes.md   supported vocabulary parts
```

## Demo and deploy

`scripts/deploy-demo.sh` builds the WASM module, assembles `demo/dist` (including only the GPT-2 and Qwen 2.5 vocabularies) and deploys to the Cloudflare Pages project `plasma-tok-demo` with wrangler. Credentials come from the environment, `.env.local` (gitignored) or `wrangler login`. Use `--build-only` to assemble without deploying.

The page was meant to use Primitive Systems (P8); that library's hosted API and `p8.js` returned HTTP 402 (deployment disabled) when this was built, so the page follows its published conventions (named tokens, 4/8 grid, 12 px control padding, 0.5 px strokes, one primary button) in plain CSS. Icons are real Primitive8 Icon Factory icons (16 px, `scripts/gen_icons.py`).

## Third-party licences and data

* GPT-2 vocabulary: MIT (OpenAI). Qwen 2.5: Apache-2.0 (Alibaba Cloud). Both are hosted by the demo.
* Llama 3 (`NousResearch/Meta-Llama-3-8B` tokenizer.json, an ungated re-upload): Llama 3 Community License. Used only locally for tests and benchmarks; never committed and never hosted.
* tiktoken encodings (gpt2, cl100k_base, o200k_base): MIT.
* Benchmark corpus: wikitext-103 (CC BY-SA 3.0), downloaded into the gitignored `data/` by `scripts/setup.sh`.
* Regex engine: Blood's `regex` package (Unicode 16.0.0 tables). NFC tables: Python `unicodedata`, Unicode 17.0.0.

## Pulse browser inference

Pulse runs Qwen2.5-0.5B-Instruct Q4_0 with Blood compiled to WASM and Vein kernels on WebGPU. The engine streams GGUF weights through Blood to the GPU and uses Cell for chat tokenization.

Run `scripts/deploy-pulse-demo.sh --build-only` to assemble `demo-pulse/dist`, then serve that directory on localhost or a secure origin. The demo fetches the model on demand and uses Cache Storage for later loads when available. Open `?mock=1` to exercise the interface with the mock engine.

See the [Pulse engine guide](pulse-wasm/README.md) for the API, staging layout, and integration tests against the native CPU reference.

# plasma-tok

A byte-level BPE tokenizer written in [Blood](https://github.com/anomalyco/blood) (Anomaly's systems language, v0.0.23). It reads Hugging Face `tokenizer.json` and tiktoken `.tiktoken` vocabularies and produces the same ids as `tokenizers` 1.0.1 and `tiktoken` 0.14.0 on every locked test, and rejects (instead of ignoring) vocabulary features it does not implement. It is a CLI, a Blood library, and a ~222 KB (gzip) WebAssembly module with a JS wrapper.

**Demo:** https://plasma-tok-demo.pages.dev (runs in your browser; GPT-2 and Qwen 2.5 vocabularies, or your own file).

Status: step 1 of `ROADMAP.md`. Correct on every locked test. With all cores it is faster than the rivals on every vocabulary measured (2.0-14.5x). On one thread it is faster than `tiktoken` (cl100k 7.2x, o200k 3.1x) but **slower than Hugging Face `tokenizers` on every vocabulary HF can load (0.56-0.76x), including GPT-2 in tiktoken format** (see [Benchmarks](#benchmarks)).

## Build

Needs Blood 0.0.23, and `wasm-ld` for the WebAssembly build. `scripts/setup.sh` installs/checks everything: it fetches the Blood installer from the commit the `v0.0.23` tag points to and refuses to run it unless its SHA-256 matches the value recorded in the script (the installer then verifies the release archive against the release's `SHA256SUMS.txt`), fetches vocabularies and verifies their hashes, and builds the Python venv with the reference libraries.

```sh
. scripts/env.sh                          # PATH, BLOOD_WASM_LD, SDKROOT (see below)
blood build plasma_tok.main -o build/plasma-tok
blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib -o demo/dist/plasma_tok.wasm
```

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
tok.loadVocab(new Uint8Array(await (await fetch("vocab/gpt2.tokenizer.json")).arrayBuffer()), { name: "gpt2.tokenizer.json" });
const ids = tok.encode("Hello, world!");      // Uint32Array
tok.decode(ids);                               // "Hello, world!"
```

Blood has no process-wide state, so the WASM exports are stateless: the loaded tokenizer lives in four flat arrays in linear memory that the wrapper passes to every call (one boundary crossing per call). Each call re-creates the regex scanner. WASM reaches 0.28-0.35x of native speed in the benchmark report; how much of that gap is the per-call scanner setup has not been measured. WASM is single-threaded.

The wrapper validates what it is given: `decode` accepts only integers in 0..4294967295 (numbers or BigInts) and throws on anything else instead of letting typed-array coercion wrap or truncate it, and load/encode/decode failures throw an `Error` carrying Plasma's message.

## Tests

Locked acceptance tests (never edited after the lock commit `5bae2a8`; they compare against the real libraries):

```sh
tests/locked/run.sh      # goldens (6 vocabularies x 92 cases + 120 MB hashes), error cases, batch parity, 1.2M differential comparisons, WASM parity
blood test               # Blood unit tests (plasma-tok/src/tokenizer_tests.blood)
python3 -I tests/unit/test_loader.py     # loader / CLI regressions on synthetic vocabularies (id bounds, decode ids, ignored HF fields, duplicate ids, template ids)
node tests/unit/test_wasm_wrapper.mjs    # WASM wrapper: decode id validation, output capacity, load errors reaching JS
blood check && blood lint                # both must pass
```

Latest run: goldens 14,632 checks / 0 mismatches (1 large case skipped because tiktoken itself fails on o200k with 1 MB of spaces: "Max stack size exceeded"; Plasma's ids for it decode back to the input), errors 16 cases / 0 failures, batch parity 0 mismatches, differential 1,200,000 comparisons / 0 mismatches, WASM parity 8,916 comparisons / 0 mismatches, 9 Blood unit tests pass, plus 48 loader cases (tests/unit/test_loader.py) and 31 WASM wrapper cases (tests/unit/test_wasm_wrapper.mjs).

## Benchmarks

`bench/run.sh --publish` writes `bench/results/report.md` (full tables, machine, load, versions). Highlights (Apple M4, 10 cores, wikitext-103 first 120 MB, 64 KiB chunks):

| | Plasma | best rival | ratio |
|---|---|---|---|
| GPT-2 (tokenizer.json), 1 thread | 75 MB/s | HF 128 MB/s | **0.58x (target 1.5x: missed)** |
| GPT-2 (tokenizer.json), 10 threads | 553 MB/s | HF 253 MB/s | 2.19x (met) |
| GPT-2 (.tiktoken), 1 thread | 95 MB/s | HF 126 MB/s (tiktoken 15) | **0.76x (missed)**; 6.4x over tiktoken |
| GPT-2 (.tiktoken), 10 threads | 678 MB/s | HF 246 MB/s | 2.75x (met) |
| cl100k, 1 / 10 threads | 88 / 626 MB/s | tiktoken 12 / 43 | 7.2x / 14.5x |
| o200k, 1 / 10 threads | 56 / 395 MB/s | tiktoken 18 / 63 | 3.1x / 6.3x |
| Llama 3, 1 / 10 threads | 81 / 582 MB/s | HF 119 / 218 | 0.68x (missed) / 2.66x |
| Qwen 2.5, 1 / 10 threads | 61 / 450 MB/s | HF 109 / 226 | 0.56x (missed) / 1.99x |
| load time (all vocabularies) | 0.02-0.10 s | 0.09-0.41 s | 0.19-0.57x (met) |
| peak memory | 321-375 MB | 751-1232 MB | 0.30-0.51x (met) |
| WASM size | 217 KB gzip | | met (<= 300 KB) |
| WASM vs best JS/WASM rival (Node) | 20-31 MB/s | 1.2-6.6 MB/s | 3.6-17x (met); vs native 0.28-0.35x (target 0.8x: missed) |

The benchmark report header says `Blood: None`: the harness could not read the compiler version. The compiler used was Blood 0.0.23 (see the `Plasma` row of the same header and `workspace.blood`).

Misses, plainly: single-thread throughput against HF on GPT-2 (both formats), Llama 3 and Qwen 2.5 (0.56-0.76x), short-input latency on the same four vocabularies (10.6-15.2 us p50 vs 7.3-8.2 us for HF), WASM vs native, and 0.005 allocations per call for Qwen (NFC normalization of non-ASCII prompts allocates). 34 of 51 target checks are met. The speed work is logged in `.wish/plasma-tok-speed/log.md`. What is left in the profile is BPE merging of rare words (pair-table lookups) and the pre-tokenizer.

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

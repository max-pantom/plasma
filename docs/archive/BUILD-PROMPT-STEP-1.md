# Build prompt — Plasma Step 1: Tokenizer in Blood

You are the coding agent building **Plasma step 1**, a byte-level BPE tokenizer written in **Blood**. Read this whole prompt before starting. Also read `SPEC.md` and `ROADMAP.md` in this folder.

## Rules for this build

- Only build because Max said go. If you were not told that, stop and report.
- Builder model: Claude Sonnet 5.5 at medium effort (`--model claude-sonnet-5-5 --effort medium`). Review: Opus 5.5 at low effort. Never use Opus to write code. Never use Claude Fable.
- Work in `~/Desktop/code/plasma/` on Max's Mac (base M4 Mac mini, 16 GB, macOS). The spec files are already there.
- Commit as max-pantom with his GitHub noreply email:
  ```sh
  git config user.name "max-pantom"
  git config user.email "207670636+max-pantom@users.noreply.github.com"
  ```
- Commit and push finished work. Do not merge a feature branch into main unless Max asks. Work on a branch such as `step-1-tokenizer`.
- No secrets in the repo. Cloudflare credentials stay in the environment or a gitignored file (for example `.env.local`), never committed. Add such files to `.gitignore`.
- Do not upload files anywhere except the Cloudflare Pages deploy of the demo, and only when the deploy step is reached.
- Any UI uses the Icon Factory / P8 icon pack (https://factory.primitive8.cc/icons) and Primitive Systems. Keep it minimal and clean.
- Share the demo preview as a wormkey.run link if it is served locally; the deployed demo is shared by its Pages URL.
- Do not redesign anything that already exists.

## Wish kit: lock the tests, then chase speed

Use Max's wish kit (https://github.com/max-pantom/wish-kit) in full mode. Set it up in the repo right after `git init`, before writing tokenizer code:

```sh
echo '{ "mode": "full" }' > .wish.json
npx github:max-pantom/wish-kit --mode full
```

Then follow the wish skill and the AGENTS.md rules it installs:

- Write the correctness tests (byte-identical IDs, round-trip, differential) and the benchmark harness first, put them in `tests/locked/` and `bench/`, and lock them with a lock commit.
- Every speed attempt after that is a wish: change only the tokenizer code, re-run the locked tests and benchmarks, and keep the change only if every test still passes and the numbers improve. Log each try.
- Never edit locked tests or benchmarks to make a number look better. Never add `wish-lock: approved` to a commit; only Max adds that.
- Keep wishing until the targets in "Benchmarks" are met or you run out of ideas worth trying, then report what's left.

## What Blood is, for this build

Blood is a pre-alpha systems language from Anomaly: https://github.com/anomalyco/blood. It compiles to native code and WebAssembly, has no garbage collector, and changes often.

Facts checked on 2026-12-26 against the repo (newest release notes v0.0.23):

- CLI: `blood new`, `check`, `lint`, `test`, `bench`, `profile`, `build`, `run`, `pkg add`, `toolchain`.
- WASM targets `wasm32-unknown-unknown` and `wasm32-wasip1`; WASM links need `wasm-ld`. WASM is **single-threaded** (`Tasks.width() == 1`). SIMD128 is on by default.
- WASM can import host functions through an `extern service` plus `ffi.symbols`, linked with `--allow-undefined`. Buffers cross as pointer + length; JS must treat `u32` as unsigned (`>>> 0`) and refresh views after `memory.grow`.
- `std.json` parses JSON (typed decode, DOM, tape `Doc`, pull parser).
- The `regex` package is pure Blood and supports Unicode properties such as `\p{L}` and `\p{N}`, plus a splitter `Scanner`.
- `Map<Vec<u8>, V>` has `index_of_slice` / `index_of_slice_opt` for lookups by byte slice without copying.
- `std.sys.Fs.mmap_ro_os` memory-maps a file read-only.
- `std.tasks.par_for_chunks_mut` and `par_map_dynamic` run work in parallel on native.
- `std.perf.now_ns()`, `heap_allocs()`, `@budget(max_heap_allocs: 0)`, `blood bench`, `blood profile --alloc`.
- Syntax (v0.0.23 snapshot): files begin with `namespace name`; exported items are `pub`; `let i: u64 = 0` and `i += 1`; `fn f(x: T) -> U needs { S } fails { E }`; `.Some`, `.None`, `.Ok`, `.Err`; no trailing semicolons; `std.os.args()[0]` is the first argument. CLI parsing can use `@derive(cli.Command)` from the `cli` package.

On 2026-12-26 Blood was **not installed** on the Mac and `wasm-ld` was **not found**. Node, Python 3 and Wrangler were present.

Before writing code, install Blood with its official installer if it is missing, and install `wasm-ld` if it is missing (`brew install llvm lld`, or point `BLOOD_WASM_LD` at it). Then read the installed version's agent skill and guide (`skills/blood/SKILL.md`, `skills/blood/references/language.md`, `docs/guide/` in the Blood repo or the installed docs) and follow that version's syntax. Pin the version with `toolchain` in `workspace.blood`. If the installed version differs from v0.0.23, note the differences in the README.

## Goal

A byte-level BPE tokenizer, designed in Blood (not a port), that produces **exactly the same token IDs** as the reference implementations for existing vocabularies, and ships as:

1. A native CLI, `plasma-tok`.
2. A Blood library that later Plasma steps import.
3. A WASM build with a small JavaScript wrapper, and a demo page.

### Vocabularies to support

| ID | Source format | Reference to match |
|---|---|---|
| `gpt2` | tiktoken `.tiktoken` ranks (GPT-2 encoding) and HF `tokenizer.json` for GPT-2 | `tiktoken.get_encoding("gpt2")` and HF `tokenizers` |
| `cl100k_base` or `o200k_base` | tiktoken ranks | `tiktoken` |
| `llama3` | HF `tokenizer.json` from a Llama 3 tokenizer | HF `tokenizers` |
| `qwen` | HF `tokenizer.json` from Qwen2.5 or Qwen3 | HF `tokenizers` |

Llama 3 files on Hugging Face may need accepting a license. If they cannot be downloaded, use an openly downloadable Llama 3 tokenizer copy only if its license allows it, or record that Llama 3 was skipped and why. Do not commit vocabulary files whose license forbids redistribution; download them in a setup script into a gitignored `data/` folder instead.

Support the parts of `tokenizer.json` that these models use: normalizer (none, or NFC if present), pre-tokenizer (`Split` with a regex and `ByteLevel`, or a `Sequence` of them), `BPE` model with `vocab` and `merges`, `added_tokens` including special tokens, and a post-processor that only adds special tokens. If a file uses something outside this, fail with a clear error naming the unsupported part. Do not guess.

Handle:
- Special tokens in the input: split them out as their own IDs when allowed, and treat them as plain text when the caller asks for that (match each reference's default and offer the other mode as a flag).
- Invalid UTF-8 input for byte-level vocabularies: operate on bytes.
- Empty input → empty output.

## Spike first

Before the full build, do spike 1a from `ROADMAP.md`:

1. Load GPT-2 `tokenizer.json` and a tiktoken encoding.
2. Pre-tokenize a few hundred tricky strings with the `regex` package and compare splits with the references.
3. Build and run a hello-world WASM module from Node.

Write `docs/spike-1a.md` with the results. If the `regex` package cannot reproduce a reference pattern exactly, write a dedicated scanner for that pattern in Blood and document why.

## Repo layout

```
plasma/
  SPEC.md  ROADMAP.md  BUILD-PROMPT-STEP-1.md  REFERENCES.md   (already present)
  README.md
  workspace.blood            pinned toolchain, members below
  package.lock
  plasma-tok/                library + CLI
    package.blood
    src/                     vocab loading, pre-tokenize, BPE, decode, special tokens
    src/main.blood           CLI
    *_tests.blood
  plasma-tok-wasm/           WASM cdylib exports + JS wrapper
    package.blood
    src/
    js/plasma-tok.js
  demo/                      static demo page (built into demo/dist)
  bench/
    corpus/                  fixed corpus + manifest with SHA-256 (small files committed; large ones fetched by script)
    reference/               scripts that produce reference IDs with HF tokenizers and tiktoken
    run.sh                   runs all benchmarks
    results/                 report.md, report.json
  tests/
    golden/                  reference token IDs per corpus case and vocabulary
    differential/            random + fuzz-style comparison scripts
  scripts/
    setup.sh                 install checks, fetch vocabularies and corpus
    deploy-demo.sh           Cloudflare Pages deploy
  docs/
    spike-1a.md
    format-notes.md          what of tokenizer.json / tiktoken is supported
  .gitignore                 data/, demo/dist/, bench/results/*.tmp, .env*, secrets
```

Adjust names if Blood's package rules require it, and explain any change in the README.

## CLI

```
plasma-tok encode  --vocab <path> [--format tokenizer.json|tiktoken] [--special allow|text] [--json] [FILE|-]
plasma-tok decode  --vocab <path> [--json] [FILE|-]
plasma-tok count   --vocab <path> [FILE|-]
plasma-tok bench   --vocab <path> --input FILE [--threads N] [--repeat N] [--json]
plasma-tok inspect --vocab <path>
```

- `encode` prints token IDs separated by spaces, or a JSON array with `--json`.
- `bench` prints tokens, bytes, seconds, MB/s and tokens/s as JSON, timing only encoding after the vocabulary is loaded.
- Exit code non-zero with a clear message on bad input or unsupported vocabulary features.

## Library API (shape, adapt to Blood style)

- Load a vocabulary from bytes or a path → `Tokenizer`.
- `encode(bytes) -> Vec<u32>` and `encode_into(bytes, mut out)` to reuse the output buffer.
- `encode_batch(docs)` using parallel chunks on native and serial on WASM.
- `decode(ids) -> Vec<u8>`.
- `count(bytes) -> u64`.

Keep file access out of the core encode/decode functions so the same code runs in WASM.

## WASM build

```sh
blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib -o demo/dist/plasma_tok.wasm
```

(Use the real package/entry name and flags the installed Blood version expects.)

JS wrapper `plasma-tok.js`:
- `load(wasmUrl)`, `loadVocab(bytes)`, `encode(text) -> Uint32Array`, `decode(ids) -> string`.
- Copies input into WASM memory once per call and reads output once per call. No per-token crossings.
- Works in browsers and in Node (for tests).

## Correctness: acceptance tests

Build a fixed corpus in `bench/corpus/` with a manifest of SHA-256 hashes. It must include:

- English prose, and a slice of wikitext.
- Source code (several languages), JSON, and Markdown.
- Many languages and scripts: French accents, German, Spanish, Turkish, Russian, Greek, Arabic, Hebrew, Hindi, Thai, Chinese, Japanese, Korean.
- Emoji, including ZWJ sequences, skin tones and flags; combining characters; NFC vs NFD forms.
- Whitespace edge cases: leading/trailing spaces, tabs, newlines, CRLF, many spaces in a row, non-breaking spaces, ideographic spaces.
- Numbers of different lengths, URLs, emails, hashtags.
- Special-token strings appearing in text (for example `<|endoftext|>`, `<|im_start|>`).
- Empty string, single characters, very long lines (1 MB without spaces), and invalid UTF-8 byte sequences stored as binary files.
- At least one large file (≥ 100 MB) for throughput, fetched by script and hash-checked.

Reference outputs: a script using pinned versions of Hugging Face `tokenizers` and `tiktoken` writes golden token IDs for every corpus case and vocabulary into `tests/golden/`. Record the versions.

Acceptance:

1. **Byte-identical IDs:** for every corpus case and every supported vocabulary, Plasma's IDs equal the golden IDs exactly. The test prints the first mismatch with case name, position, and both ID lists. Zero mismatches allowed.
2. **Round trip:** `decode(encode(x)) == x` for every case where the reference round-trips. List any case where the reference itself does not round-trip.
3. **Differential test:** at least 100,000 random strings built from mixed scripts, whitespace and special-token fragments, compared against the reference. Zero mismatches.
4. **WASM parity:** the WASM build gives the same IDs as the native build on the whole corpus, checked in Node.
5. **Batch parity:** multi-thread native batch encoding gives the same IDs as single-thread.
6. **Errors:** unsupported `tokenizer.json` features produce a clear error, covered by a test.
7. `blood check`, `blood lint` and `blood test` pass.

## Benchmarks

`bench/run.sh` runs, on the same machine and inputs:

- Plasma native, single thread and all cores.
- Hugging Face `tokenizers` (Rust core, Python or Node binding), single thread and default threads.
- `tiktoken`, single thread (and its batch encoding if available).
- Plasma WASM in Node, and in Chrome and Safari if they can be driven from the command line; otherwise report Node and say the browser numbers came from the demo page's own timing button.

Measure and report:

| Metric | How |
|---|---|
| Encode throughput (MB/s and tokens/s) | Large file, median of ≥ 5 runs after warm-up, spread shown |
| Short-input latency p50 / p99 | ~1 KB prompts, thousands of calls |
| Peak memory | `/usr/bin/time -l` peak resident set size, encoding the 100 MB file |
| Vocabulary load time | Time to load `tokenizer.json` / ranks file |
| WASM size | Raw and `gzip -9` bytes, without vocabulary; vocabulary size listed separately |
| Hot-path allocations | `blood profile --alloc` or `heap_allocs()` around encode after warm-up |

Write `bench/results/report.md` (tables, machine, OS, Blood version, rival versions, date and time in WAT) and `bench/results/report.json` with the same data.

Targets (from `SPEC.md`):

The goal is to clearly beat the rivals, not tie them. Matching them counts as a miss.

- Native single-thread throughput ≥ 1.5× the faster rival on the same vocabulary family. Stretch ≥ 2×.
- Native multi-thread throughput ≥ 1.5× HF `tokenizers` batch encoding with default threads. Stretch ≥ 2×.
- Short-input latency (p50 and p99) ≤ 0.67× the best rival (at least 1.5× faster).
- Peak memory ≤ 0.8× HF `tokenizers` for the same file and vocabulary.
- Load time ≤ 0.67× HF `tokenizers`.
- WASM module ≤ 300 KB gzip without vocabulary.
- WASM throughput ≥ 0.8× Plasma native single-thread, and ≥ 2× the fastest tokenizer that runs in the same browser (HF `tokenizers` WASM, `js-tiktoken` or `tiktoken` WASM).

Correctness comes first. If a speed target is missed, do not weaken tests; report the gap and the likely reason.

Be fair: same input bytes, same vocabulary, timing excludes process startup where possible, and end-to-end CLI time is reported separately. Do not change rival settings to make them slower.

## Demo page

A single static page in `demo/`, built into `demo/dist/`:

- Paste or type text, pick a vocabulary, see token IDs, token count, character/byte count, and the text split into coloured token pieces.
- Show encode time and throughput for the typed text, measured in the page.
- Show the WASM module size.
- Optional: compare with a reference only if it can run in the browser without a large download; otherwise leave it out.
- Uses Icon Factory / P8 icons (https://factory.primitive8.cc/icons) and Primitive Systems. Minimal and clean. Works on phone and desktop.
- Vocabulary files are loaded from the same site or chosen by the user as a local file; respect their licenses.
- If WebAssembly is unavailable, show a clear message.

## Deploy script

Commit `scripts/deploy-demo.sh` that:

1. Builds the WASM module and assembles `demo/dist/`.
2. Runs `wrangler pages deploy demo/dist --project-name plasma-tok-demo` (create the Pages project if it does not exist, using direct upload).
3. Reads credentials from the environment or a gitignored file, never from the repo.
4. Prints the deployed URL.

Do not deploy until the demo works locally. Report the URL.

## README

`README.md` covers: what Plasma is, what step 1 does, supported vocabularies and formats, install (Blood version, `wasm-ld`), build commands for native and WASM, CLI usage, library usage, how to run tests, how to run benchmarks, the latest results table, the demo URL, known limits (for example single-threaded WASM), and licenses of third-party vocabularies and data.

## Done when

- Wish kit set up in full mode, tests and benchmarks locked, wish log committed.
- All acceptance tests pass, including byte-identical IDs.
- Benchmark report written, with targets met or gaps explained.
- Demo page works and is deployed by the committed script.
- README complete.
- Opus 5.5 at low effort has reviewed the code; fixes made or findings listed.
- Work committed as max-pantom with the noreply email and pushed on the step branch.

Final report: what was built, test results (counts and any mismatches), benchmark table against targets, demo URL, Blood version used, anything skipped and why.

# Plasma — Spec

**Plasma** is Primitive 8's AI stack written in **Blood**, the pre-alpha systems language from Anomaly (the company behind OpenCode). The name is a working title: plasma is what carries things in blood. Max can rename it at any time.

Status (updated 2026-12-27): **Step 1 (Cell, the tokenizer) is merged into `main`** (merge commit `7561835`, from `step-1-tokenizer` at `ee94e35`). Step 2 (Pulse + Vein) is planned in `BUILD-PROMPT-STEP-2.md` and has not been started. Do not start a build until Max says go.

### Names

Working names proposed for the parts of Plasma. Max has not confirmed them yet.

| Part | Name | Notes |
|---|---|---|
| Step 1 tokenizer | **Cell** | CLI `plasma-tok`, library `plasma-tok`, WASM `plasma-tok-wasm` |
| Step 2 browser inference engine | **Pulse** | Blood compiled to WASM, driving WebGPU |
| GPU layer (WebGPU bridge + kernels, later native Metal) | **Vein** | Replaces the earlier proposal "Marrow", which is already a Minecraft mod loader written in Blood |
| Small JavaScript bridge to WebGPU | **Capillary** | The JS half of Vein in the browser |
| Step 3 tiny model from scratch | **Stem** | |
| Step 4 2–3B LoRA fine-tune | **Infusion** | |

### Step 1 (Cell) result

Merged 2026-12-27. Final numbers are from the fair benchmark `bench/results/report-fair.md` (run 2026-12-27 07:11 WAT, six vocabularies: GPT-2 json, GPT-2 tiktoken, cl100k, o200k, Llama 3, Qwen 2.5), measured against Hugging Face `tokenizers` 1.0.1 engine-only (no Python id list) and `tiktoken` 0.14.0:

- Correct: byte-identical token IDs on every locked test, all six vocabularies.
- Native one core vs HF engine: **0.66–0.84×** (was 0.32–0.44× on the fair baseline). Target 1.5× missed.
- Native all cores vs HF engine: **0.60–1.22×** (was 0.25–0.47×). Ahead on cl100k (1.22×) and Qwen 2.5 (1.18×). Target 1.5× missed.
- WASM vs the JS/WASM tokenizers tested (`@huggingface/tokenizers`, `js-tiktoken`, `tiktoken` WASM), in Node 22: **4.4–22× faster**. Target ≥ 2× met. Browsers were not measured by the harness.
- WASM module: 224.3 KB gzip in the report (≤ 300 KB, met); the current build is 226 KB gzip.
- Peak memory: 0.42–0.47× the lowest-memory rival, about half (met). Load time 0.04–0.23× (met). Zero allocations per call (met).
- Missed: short-prompt latency p50 0.69–0.91× HF (target ≤ 0.67×), p99 1.15–1.83×; WASM vs native 0.17–0.33× (target 0.8×). 23 of 51 target checks met.
- The headline native speeds need the optional whole-word tables built by `scripts/setup-tables.sh` (about a 645 MB download, not yet tested on a clean machine). Without them ids are identical, throughput is about 0.6–0.8× of the headline.
- Demo: https://plasma-tok-demo.pages.dev

Written 2026-12-26. Blood facts below come from a read of `github.com/anomalyco/blood` at commit `47d6856` (2026-12-26 17:06 WAT). The newest release notes in that tree are **v0.0.23**. Blood is pre-alpha and says it will change with no backward compatibility before 1.0, so pin the toolchain and re-check syntax when the pin moves.

---

## 1. Vision

Max's goal: instead of writing the AI tooling in Python, build it in Blood, make it fast enough to run on the web (WebGPU, maybe a "Blood GPU" layer), write our own tokenizer and the rest of the training and inference stack as a new design in Blood rather than a port, then fine-tune an existing 2–3B model on his Mac and release it.

The framing already agreed with Max:

- **Raw model speed comes from GPU kernels, not from the host language.** Python, and Blood, mostly hand work to GPU code. Rewriting Python in Blood does not by itself make training or inference faster.
- **Blood's wins are everything around the GPU:** data cleaning, tokenizing, batching and loading, memory use, one small binary instead of a Python environment, and running in the browser.
- **Where we can beat other tools is hand-written GPU kernels** (WGSL for WebGPU, Metal Shading Language on the Mac) plus a lean host that keeps the GPU fed.
- **Training a 2–3B model from scratch on a Mac is not realistic.** Fine-tuning with LoRA is.

Each of the four steps is a shippable project and an X post of its own:

1. A tokenizer in Blood.
2. A browser inference engine (Blood → WebAssembly + WebGPU).
3. A tiny model trained from scratch in Blood.
4. A LoRA fine-tune of a 2–3B model, run on step 2's engine, released.

## 2. Hardware and machine facts

| Item | Value (checked 2026-12-26) |
|---|---|
| Machine | Base M4 Mac mini, user `mac`, home `/Users/mac` |
| CPU | Apple M4 |
| Memory | 16 GB unified (17,179,869,184 bytes) |
| OS | macOS 27.0.1 |
| Xcode Command Line Tools | Present (`/Applications/Xcode-26.app/Contents/Developer`). Blood needs CLT 16.3+ for its `ui` library; the tokenizer does not need `ui`. |
| Blood installed | **No.** `~/.blood/bin/blood` does not exist. |
| `wasm-ld` | **Not found** on PATH, and Homebrew `lld` is not installed. WASM builds need `wasm-ld` (`brew install llvm lld`, or set `BLOOD_WASM_LD`). |
| Node / Python / Wrangler | Node at `~/.local/node/bin/node`, `/usr/bin/python3`, Wrangler at `~/.local/node/bin/wrangler`. Bun not found. |

Installing Blood and `wasm-ld` is part of step 1's setup, and only after Max says build.

## 3. What Blood actually has (researched, not assumed)

### 3.1 Language and tooling that exist

- Systems language, no garbage collector, compile-time ownership checks without lifetime parameters. Compiles to native code and WebAssembly. MIT license. macOS 15+ on Apple Silicon is a supported host.
- `blood` CLI: `new`, `check`, `lint`, `test`, `bench`, `profile`, `build`, `run`, `pkg`, `toolchain`, `update`, language server.
- `blood bench` runs public `bench_*` functions. `blood profile` can show lines, allocations (`--alloc`), assembly (`--asm`), and compare against a rival command (`--against CMD`, `--runs`). `std.perf.now_ns()`, `heap_allocs()`, `heap_bytes()`, `buffer_copies()`.
- `@budget(max_heap_allocs: 0)` traps if a function allocates, which is useful for hot-path tests.
- Packages: `package.blood` / `workspace.blood`, `blood pkg add`. No central registry; Git tags or paths. `toolchain: "X.Y.Z"` pins the compiler.
- Services (`needs { ... }`, `provide { ... }`) let tests swap the file system, clock, and so on. Property-based tests are built in.
- Parallelism on native: `std.tasks.par_for_chunks_mut`, `par_map_dynamic`, `PoolTasks`. `BLOOD_THREADS` sets pool width.
- SIMD: `std.simd` (`simd<u8, 32>` and friends, `load_slice` / `store_slice`).
- `f16` exists, with casts to and from `f32`. `bf16` is named in `std/math` and in the GGUF reader; a full `bf16` arithmetic type was not confirmed. **Unknown:** treat bf16 math as something we may have to write.
- Useful libraries already in the repo:
  - `std.json` (typed decode, DOM, tape `Doc`, pull parser).
  - `regex` package: pure Blood, Unicode properties (`\p{L}`, `\p{N}`, scripts), a splitter `Scanner`, and matchers.
  - `std.sys.Fs.mmap_ro_os` for read-only memory mapping.
  - `Map<Vec<u8>, V>` with `index_of_slice` / `index_of_slice_opt` so byte keys can be looked up without copying.
  - `std.compress` (gzip, zstd), `csv`, `parquet`, `arrow`.
  - `pkg/gguf`: pure-Blood, zero-copy GGUF v2/v3 header, metadata and tensor-table reader, including block layouts for F32, F16, BF16, Q4_0, Q4_K, Q8_0 and the IQ/MXFP4 types. It reads the file layout; it does not run a model.
  - `pkg/blas`: pure-Blood BLAS levels 1–3 (`f32`/`f64`), plus `pkg/blas/cblas` bindings to Apple Accelerate on macOS.
  - `pkg/objc`: Objective-C interop on Darwin.
- **No safetensors package** was found in the repo. We write our own safetensors reader (the format is a small JSON header plus raw tensor bytes).

Syntax notes the builder must follow (from Blood's agent skill, stated for the v0.0.23 snapshot): files start with `namespace name`; exported items are `pub`; `let i: u64 = 0` then `i += 1` (no `let mut`); `fn f(x: T) -> U needs { S } fails { E }`; `.Some` / `.None` / `.Ok` / `.Err`; `main` returns `u8` or declares `fails`; no trailing semicolons; `std.os.args()[0]` is the first argument. Blood changes often, so the builder reads the installed version's skill (`skills/blood/SKILL.md` in the Blood repo) before writing code.

### 3.2 GPU: what exists and what does not

| Piece | Reality |
|---|---|
| `pkg/gpu` | Exists. Pure Blood, no FFI. Host-side primitives "designed for GPU hosts": alignment and row layout, buffer leases, frame rings, cache keys, linear handles including `ComputePipeline`, and a `service Gpu` contract. Its README says: **"Backend drivers (Metal, D3D12, Vulkan/wgpu, browser WebGPU) stay outside this package and own the hardware last mile."** Its simulator does not run on a GPU. |
| `pkg/shader` | Exists. WGSL **fragment** shaders as data, a CPU reference interpreter, and WGSL/MSL output for hosts. "This package contains no GPU code." It is for visual shaders, not compute kernels. |
| Metal | Used internally by Blood's `ui` library on macOS (`pkg/ui/mac/metal_mac.m`, Objective-C). That is a UI renderer, not a public compute API for us. |
| wgpu | Used internally by `ui` on Linux (`wgpu-native` v29). Not a Plasma compute backend. |
| Browser WebGPU | `pkg/ui/web` renders UI in the browser through JavaScript, with a WebGPU path and a Canvas 2D fallback. It draws UI planes. It is not a compute interface. |
| Compute kernels, tensor ops on GPU, training on GPU | **Do not exist in Blood.** |

So there is no "Blood GPU" today. Plasma's GPU layer is ours to build:

- **Browser:** JavaScript owns the WebGPU device. Blood compiles to `wasm32-unknown-unknown` and talks to a small JS bridge (details in 3.3 and section 5).
- **Native macOS:** Blood calls Metal through C/Objective-C via its FFI (`pkg/objc` exists, and packages can compile `c_sources` and link `frameworks`). Alternative: link Dawn or wgpu-native and speak WebGPU natively, so the same WGSL kernels run on the Mac. **Unknown** how much glue either needs; step 2 and step 3 start with spikes.
- `pkg/gpu`'s `service Gpu` contract is a candidate interface to implement behind, so tests can use `Gpu.Sim`. Whether its shape fits compute-heavy ML (it was written for UI rendering) is **unknown** until the spike reads it closely. If it does not fit, Plasma defines its own `Device` service with the same idea: one interface, swappable backends.

### 3.3 WebAssembly

- Targets: `wasm32-unknown-unknown` (short name path `wasm32`) and `wasm32-wasip1`. WASM links need `wasm-ld`. Output can be `exe` or `cdylib`.
- **One thread.** Blood's FFI guide: "One thread (`Tasks.width() == 1`; `PoolTasks` runs inline)." WASM `ld_flags` do not include `-pthread`. So Plasma's browser tokenizer and host logic are single-threaded unless a later Blood release adds threads. **Unknown** whether that will happen.
- **SIMD128 is on** by default for WASM (`BLOOD_CPU=-mno-simd128` turns it off).
- Host calls: a WASM module can import functions through an `extern service` plus `ffi.symbols`, with `--allow-undefined` in the WASM link flags. Buffers cross as pointer + length. JS sees `u32` as signed (use `>>> 0`) and `u64` as `BigInt`, and must refresh views after `memory.grow`. `blood_alloc` / `blood_free` are exported for scratch buffers.
- Size: Blood's own WASM benchmark (six workloads, measured 2026-12-22, Blood 0.0.18) reports gzip sizes 25–27% smaller than Rust. Speed numbers in that file are deliberately left out "until they are measured again", so we do not cite a Blood-vs-Rust WASM speed claim.
- Browser support for WASM SIMD is broad in current Chrome, Safari and Firefox. WASM threads need cross-origin isolation headers (COOP/COEP); since Blood WASM is single-threaded anyway, the step 1 demo does not need those headers.

### 3.4 Blockers and open questions

1. Blood is not installed on the Mac, and `wasm-ld` is missing. Setup work, not a design blocker.
2. No GPU driver in Blood. Every GPU path is FFI or a JS bridge that we write.
3. WASM is single-threaded, so browser tokenization cannot use multiple cores inside Blood. Parallelism would have to come from several WASM instances in Web Workers, each with its own memory. That is a later optimization, not step 1.
4. Pre-alpha churn: syntax and library APIs can break between 0.0.x releases. Pin the version.
5. 16 GB unified memory is shared by macOS, the CPU and the GPU. See section 8.

## 4. Architecture

Layers, bottom to top. Each borrowed piece sits behind a Plasma interface so it can be replaced.

```
  apps / CLI / browser demo
  ─────────────────────────────────────────────
  serving        generate loop, sampling, streaming, chat templates
  training       data pipeline, optimizer, LoRA, checkpoints, eval
  model          architectures (GPT-style, Llama/Qwen-style), quant formats
  tensor/runtime shapes, dtypes, ops, autograd (step 3+)
  GPU backend    Vein: Plasma Device interface
                   ├─ WebGPU via JS bridge (browser, WGSL)
                   ├─ Metal via FFI (macOS, MSL)            [spike]
                   └─ WebGPU-native via Dawn/wgpu (macOS)   [spike]
                 CPU fallback: pkg/blas (+ Accelerate cblas) for reference and tests
  formats        safetensors (ours), GGUF (pkg/gguf reader + our dequant)
  tokenizer      Cell: byte-level BPE, tokenizer.json + tiktoken vocabularies
```

### 4.1 Tokenizer (step 1)

- Byte-level BPE. Two families:
  - **tiktoken-style** (GPT-2 / GPT-4 encodings): a mergeable-ranks file plus a pre-tokenization regex and special tokens.
  - **Hugging Face `tokenizer.json`** for byte-level BPE models (GPT-2 family, Llama 3 style, Qwen style): normalizer, pre-tokenizer (regex split, byte-level mapping), BPE merges, added/special tokens, and post-processor where it only adds special tokens.
- Outputs: native CLI `plasma-tok`, a Blood library other Plasma layers import, and a WASM build with a JS wrapper.
- Design, not a port: pre-tokenize into pieces, look pieces up in a cache of piece → token IDs, run BPE only on cache misses, write IDs into a caller-owned buffer. Vocabulary stored as flat byte arenas plus offset tables rather than one heap string per token, to keep memory low. Exact data structures are the builder's choice as long as the acceptance tests pass.

### 4.2 Tensor and runtime (steps 2–3)

- Tensors are flat buffers with shape, strides and dtype (f32, f16, bf16 storage, i32 token IDs, and packed 4-bit weights).
- Inference ops needed first: embedding lookup, RMSNorm/LayerNorm, matmul (including quantized matmul), RoPE, attention (prefill and decode, with KV cache), SwiGLU/GELU, softmax, sampling.
- Training adds backward ops and an autograd tape (step 3). Keep the op list small and explicit.

### 4.3 GPU backend abstraction

One Plasma service, call it `Device`, with a narrow set of operations: create/upload/read buffers, compile a kernel from source (WGSL or MSL), bind and dispatch, and synchronize. Backends:

| Backend | Where | Kernel language | Status |
|---|---|---|---|
| WebGPU (browser) | Chrome/Edge, Safari with WebGPU | WGSL | Planned; needs the step 2 spike |
| Metal | macOS native | MSL | Planned if the spike shows FFI is workable |
| WebGPU native (Dawn or wgpu-native) | macOS native | WGSL, same kernels as browser | Alternative to Metal; spike decides |
| CPU reference | anywhere, including tests | Blood + `pkg/blas` | For correctness checks, not speed |

Kernels are written by hand and kept in `kernels/`. Correctness is checked against the CPU reference within a numeric tolerance.

### 4.4 Model formats

- **safetensors**: our reader. Header is a little-endian u64 length, then JSON with tensor names, dtypes, shapes and byte offsets, then raw data. Support F32, F16, BF16 first.
- **GGUF**: use `pkg/gguf` to read headers and tensor tables; write our own dequantization for the formats we use (start with Q4_K_M and Q8_0, or the 4-bit format the chosen browser model ships in).
- Browser delivery: shard large weights into files under the host's limits and stream them into GPU buffers.

### 4.5 Training (steps 3–4)

- Dataset pipeline in Blood: read text, tokenize with step 1, pack into fixed-length sequences, shuffle with a seeded generator, feed batches.
- Step 3: tiny GPT, 10–100M parameters, trained from scratch.
- Step 4: LoRA adapters on a frozen 2–3B base. Only adapter weights get gradients and optimizer state, which is what makes it fit in 16 GB.

### 4.6 Serving

- CLI chat on the Mac, and the browser demo page. Streaming tokens, temperature/top-p sampling, stop tokens, chat template from the model's tokenizer config.

## 5. Blood-specific design notes

- **Keep allocation off hot paths.** Reuse buffers (`clear()` keeps capacity), look up byte slices without copying (`index_of_slice_opt`), and guard hot functions in tests with `@budget`.
- **Services for I/O.** File and clock access go through services so tests can use in-memory layers. Pure tokenizer logic needs no services.
- **Parallel on native, serial on WASM.** Use `par_for_chunks_mut` over documents on native. The same code must also run correctly with one thread, because WASM has one.
- **WASM boundary is coarse.** Cross between JS and WASM once per call with whole buffers, never once per token. For WebGPU, Blood should produce command descriptions or call imported JS functions that batch GPU work; measure the cost of each crossing in the step 2 spike.
- **FFI is explicit.** C or Objective-C code needs `ffi` / `allow_ffi` in `package.blood`. Keep all FFI in one backend package.
- **Pin the toolchain** in `workspace.blood` and commit `package.lock`.

## 6. Measurable performance targets

All numbers are measured on the M4 Mac mini unless stated, with the machine otherwise idle, on AC power, and with the same inputs for every tool. Report medians of at least 5 runs after a warm-up, plus the spread. Record Blood version, OS version, and rival versions.

### Step 1 — Tokenizer

Correctness gate (must pass before any speed number counts):

- Byte-identical token IDs against the reference for every case in the fixed corpus, for every supported vocabulary. Zero mismatches.
- `decode(encode(x)) == x` for every corpus case that the reference also round-trips.

Speed and size targets. The bar is to clearly beat the rivals, not tie them (rivals: Hugging Face `tokenizers` and `tiktoken`, same corpus, same vocabulary):

| Metric | Target |
|---|---|
| Native single-thread encode throughput | ≥ 1.5× the faster of HF `tokenizers` (single thread) and `tiktoken` (single thread) on the same vocabulary family. Stretch: ≥ 2×. |
| Native multi-thread throughput (large file, all cores) | ≥ 1.5× HF `tokenizers` batch encoding with its default threads. Stretch: ≥ 2×. |
| Short-input latency (a ~1 KB prompt, p50 and p99) | ≤ 0.67× the best rival's latency (at least 1.5× faster). |
| Peak memory, native, encoding a 100 MB file | ≤ 0.8× HF `tokenizers` peak RSS for the same file and vocabulary. |
| Tokenizer load time (`tokenizer.json`) | ≤ 0.67× HF `tokenizers` load time. |
| WASM module size (gzip, without vocabulary) | ≤ 300 KB gzip. Report raw and gzip. |
| WASM encode throughput (single thread, in Chrome and Safari) | ≥ 0.8× Plasma native single-thread on the same input, and ≥ 2× the fastest tokenizer that runs in the same browser (HF `tokenizers` WASM, `js-tiktoken`, `tiktoken` WASM). |
| Hot-path allocations | After warm-up, encoding a cached piece allocates nothing beyond the output buffer; checked with `heap_allocs()` or `@budget` in a test. |

How measured: a harness script runs each tool over the same files, times only the encode call (not process start) where the tool allows it, and also reports end-to-end CLI time separately. Memory is peak resident set size from `/usr/bin/time -l`. WASM size is the `.wasm` file before and after `gzip -9`. Results go into `bench/results/report.md` and `report.json`.

If a target is missed, the step is not failed automatically: the report must show the measured gap and the reason, and Max decides.

### Step 2 — Browser inference (Pulse + Vein)

Plan: `BUILD-PROMPT-STEP-2.md`. Not started.

Model: an existing ~0.5–1B open model, 4-bit. Candidates (all pages reachable 2026-12-26):

- Qwen2.5-0.5B-Instruct (Apache-2.0) — primary candidate; WebLLM ships `mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC`, and Transformers.js has ONNX builds such as `onnx-community/Qwen2.5-0.5B-Instruct`.
- Qwen3-0.6B.
- SmolLM2-360M-Instruct (smaller, for bring-up).
- Llama-3.2-1B-Instruct (upper end; its license requires accepting Meta's terms, so check before redistributing).

| Metric | Target |
|---|---|
| Correctness | Greedy output matches a reference (llama.cpp or the HF model on CPU) for a fixed prompt set, allowing only differences explained by numeric precision, which must be listed. Per-layer logits within tolerance of the reference on a short prompt. |
| Decode speed (tokens/sec, after first token) | ≥ 1.2× WebLLM on the same model size, quantization and browser. Stretch: ≥ 1.5×. |
| Time to first token (prompt of 128 tokens) | ≤ 0.8× WebLLM. |
| Prefill speed (tokens/sec) | ≥ 1.2× WebLLM. |
| Peak memory | ≤ 0.8× WebLLM for the same model. |
| Download size (engine WASM + JS + weights) | Engine (WASM + JS, gzip) ≤ 1 MB; weights no larger than the rival's weights for the same quantization. |
| Native macOS path | If built: decode tokens/sec reported against llama.cpp (Metal) and MLX on the same model and quantization. No win required in step 2; the number is the baseline. |

Rivals: WebLLM and Transformers.js (WebGPU backend), same browser, same machine, same prompts, same generated length.

### Step 3 — Tiny model from scratch

| Metric | Target |
|---|---|
| Correctness | Forward pass and gradients match a float64 CPU reference (or nanoGPT in PyTorch on CPU) within tolerance on a tiny fixed model. |
| Loss curve | On the same dataset, tokenizer, model size, batch size and step count as a nanoGPT reference run, validation loss within 0.05 of nanoGPT's at the end, and the curves overlap within noise. |
| Throughput | Training tokens/sec reported against nanoGPT on PyTorch MPS and against MLX on the same Mac. Target: within 20% of the faster of those two by the end of step 3. |
| Memory | A ~100M parameter run fits in 16 GB without swapping. |
| Dataset pipeline | Tokenizing + packing throughput reported; the GPU should not be idle waiting for batches more than 5% of step time. |

Datasets: TinyStories, or Shakespeare as used by nanoGPT (small and quick), with wikitext-103 as an optional larger check.

### Step 4 — LoRA fine-tune of a 2–3B model

| Metric | Target |
|---|---|
| Fits | LoRA fine-tune of a ~3B model (for example Qwen2.5-3B-Instruct) completes on the 16 GB Mac without swapping. |
| Quality | Held-out loss on P8's own data goes down versus the base model; a fixed eval prompt set is scored before and after, with the rubric written down before training. |
| Baseline | Same LoRA run with MLX-LM on the same data: compare final held-out loss and training time. |
| Export | Merged or adapter weights load in step 2's engine and produce the fine-tuned behaviour in the browser. |
| Release | Model card with data description, license of the base model, eval results, and how to run it. |

## 7. Non-goals

- Not a port of PyTorch, llama.cpp, Hugging Face `tokenizers` or any other project. Compatibility is at the file-format and output level only.
- Not training a 2–3B model from scratch.
- Not a general ML framework for other people in the first four steps. It is for Primitive 8 first.
- Not Windows, Linux or mobile in the first four steps (Blood supports some of them; we just don't target them yet).
- Not image, audio or multimodal models.
- Not changing Blood itself or sending pull requests upstream (Blood is not taking outside pull requests).
- No UI framework work. Demo pages are small static pages.

## 8. Risks and unknowns

| Risk | Impact | Mitigation |
|---|---|---|
| Blood pre-alpha breaks syntax or APIs | Build churn | Pin toolchain; keep a short upgrade note; run tests after any upgrade |
| No GPU driver in Blood | Steps 2–4 depend on FFI or a JS bridge | Spikes first; keep GPU access behind one interface |
| Blood WASM ↔ JS ↔ WebGPU call overhead | Browser speed | Coarse calls, batch GPU commands, measure in the spike |
| WASM single thread | Browser tokenizer slower than native multi-thread | Accept for step 1; consider multiple Workers later |
| WASM 32-bit memory and browser buffer limits | Large models may not fit or load | 4-bit weights, shard files, stream into GPU buffers; check `maxBufferSize` / `maxStorageBufferBindingSize` at runtime |
| WebGPU availability | Safari and older browsers | Detect and show a clear message; list supported browsers in the demo |
| 16 GB shared memory | Training or 3B fine-tune swaps | LoRA only, gradient checkpointing if needed, 4-bit base if LoRA on full precision does not fit (QLoRA-style), close other apps while measuring |
| Regex pre-tokenization parity | Token IDs differ from references | Differential tests against references on a large, nasty corpus; Unicode edge cases |
| `regex` package semantics differ from the regex engines the references use | Same | Spike in step 1 compares splits before building the full BPE |
| Missing `wasm-ld`, Blood not installed | Step 1 setup | Install step in the build prompt, only after Max says build |
| Base model licenses | Release of step 4 | Prefer Apache-2.0 bases (Qwen) unless Max picks otherwise |

## 9. Project rules that apply

- Build only when Max says go.
- Builder: Claude Sonnet 5.5 at medium effort (`--model claude-sonnet-5-5 --effort medium`). Reviewer: Opus 5.5 at low effort. Never use Opus to write code. Never use Claude Fable.
- Any UI or demo page uses the Icon Factory / P8 icon pack (factory.primitive8.cc/icons) and Primitive Systems, and stays minimal and clean.
- Commit as max-pantom with his GitHub noreply email (`207670636+max-pantom@users.noreply.github.com`).
- No secrets in the repo. Tokens for deploys stay in gitignored files or the environment.
- Any web demo gets a deploy script committed in the repo (Cloudflare Pages).
- HTML previews are shared as wormkey.run links, not file attachments.
- Finished work is committed and pushed; feature branches are not merged into main unless Max asks.


## Process: wish kit

Every Plasma build runs Max's wish kit in full mode (`echo '{ "mode": "full" }' > .wish.json` then `npx github:max-pantom/wish-kit --mode full`). Correctness tests and benchmarks are written and locked first; speed work is a series of logged wishes that may only change the implementation, never the locked tests or benchmarks.

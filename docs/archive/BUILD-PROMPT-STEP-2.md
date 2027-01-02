# Build prompt — Plasma Step 2: Pulse + Vein (browser inference in Blood + WebGPU)

You are the coding agent building **Plasma step 2**: **Pulse**, a browser inference engine written in **Blood** and compiled to WebAssembly, driving **Vein**, Plasma's GPU layer, through **Capillary**, a thin JavaScript bridge to WebGPU. It runs a small existing open model (4-bit) in the browser and races WebLLM and Transformers.js. It uses **Cell**, the step 1 tokenizer, for the model's vocabulary.

Read this whole prompt before starting. Also read `SPEC.md` (sections 3.2, 3.3, 4.2–4.4, 5 and 6 "Step 2"), `ROADMAP.md` (Step 2), `README.md` (Cell's build, library and WASM wrapper), and Cell's final benchmark `bench/results/report-fair.md`.

All seven Plasma component names are confirmed and locked by Max (2026-12-27): Plasma (the full stack), Cell (tokenizer), Pulse (browser inference engine), Vein (GPU / WebGPU compute layer), Capillary (thin JS WebGPU bridge), Stem (tiny from-scratch model), Infusion (LoRA fine-tuning). See the Component names section in `AGENTS.md`. Use them in docs and folder names, but keep the existing package names (`plasma-tok`, `plasma-tok-wasm`) unchanged.

## Rules for this build

- Only build because Max said go. If you were not told that, stop and report.
- Builders (Max, 2026-12-27), in parallel: GPT-6.3 Astra (low), GPT-6.2 Sol (medium), Claude Sonnet 5.6 on Claude-hub and on Claude (medium), Gemini Neon (medium). The split and shared interfaces are in `docs/step-2-contract.md`. Review: Opus 5.5 at low effort. Never use Opus to write code. Never use Claude Fable.
- Work in `~/Desktop/code/plasma/` on Max's Mac (base M4 Mac mini, 16 GB unified memory, macOS 27). Step 1 is merged into `main` (merge commit `7561835`).
- Work on the branch `step-2-pulse` (already created from `main`). Commit and push finished work on that branch. **Do not merge into `main` unless Max asks.**
- Commit as max-pantom with his GitHub noreply email:
  ```sh
  git config user.name "max-pantom"
  git config user.email "207670636+max-pantom@users.noreply.github.com"
  ```
- No secrets in the repo. Cloudflare and Hugging Face credentials stay in the environment or a gitignored file (for example `.env.local`).
- Do not deploy, publish or upload anything except the Cloudflare Pages deploy of the step 2 demo, and only when the deploy step is reached. Never post to X or anywhere else.
- Any UI uses the Icon Factory / P8 icon pack (https://factory.primitive8.cc/icons) and Primitive Systems conventions. Keep it minimal and clean, and do not redesign Cell's existing demo.
- Share a locally served preview as a wormkey.run link; the deployed demo is shared by its Pages URL.
- If a spike ends in "no", stop and report to Max before building on it.

## Wish kit: full mode

The repo already has the wish kit installed: `.wish.json`, `AGENTS.md`, `.claude/skills/wish/SKILL.md`, `.claude/commands/wish.md`, the lock check `scripts/wish-lock-check.sh`, the hooks installer `scripts/install-wish-lock-hooks.sh`, and the CI workflow `.github/workflows/wish-lock.yml`. Step 1 used two wishes, `.wish/plasma-tok-speed` and `.wish/plasma-tok-speed-2`; leave those as they are.

Make sure full mode is on before writing step 2 code:

```sh
cat .wish.json                      # must contain "mode": "full"
npx github:max-pantom/wish-kit --mode full   # only if the wish files are missing or out of date
```

(The working tree may have an uncommitted `.wish.json` that adds `"budget"` and `"viz": true`. Leave it as it is; do not commit or revert someone else's uncommitted change.)

Then follow the wish skill and `AGENTS.md`:

- Write the correctness tests and the benchmark harness for step 2 first, put them under `tests/locked/` (new files, for example `tests/locked/step2/`) and `bench/` (new files, for example `bench/step2/`), and lock them with a lock commit.
- **Cell's locked proof stays locked.** Never edit, delete, rename or skip existing files in `bench/` or `tests/locked/`, including `bench/results/report-fair.md`. Cell's locked tests must still pass at the end.
- Every speed attempt after the lock is a wish: change only the implementation, re-run the locked tests and benchmarks, keep the change only if every test still passes and the numbers improve, and log each try under `.wish/<wish-name>/`.
- Never make a number pass by special-casing test inputs, shrinking the workload, or weakening a check. Never add `wish-lock: approved` to a commit; only Max adds that.
- Keep wishing until the targets are met or no idea worth trying is left, then report what is left.

## What already exists (step 1, Cell)

Toolchain on the Mac: Blood **0.0.23** (`~/.blood/bin/blood`), `wasm-ld` from Homebrew `lld`, Node, Python 3 with a venv at `data/venv`, Wrangler, and `llama-cli` / `llama-server` (Homebrew) which can serve as the greedy-output reference. `scripts/env.sh` sets `PATH`, `SDKROOT` and `BLOOD_WASM_LD`; source it before building.

```sh
. scripts/env.sh
blood build plasma_tok.main -o build/plasma-tok
blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o demo/dist/plasma_tok.wasm
tests/locked/run.sh        # Cell's locked tests; must still pass
```

Layout:

- `workspace.blood`: members `plasma-tok`, `plasma-tok-wasm`, `spikes/spike-1a`; `toolchain: "0.0.23"`.
- `plasma-tok/src/`: the tokenizer library. Public entry points include `load_tokenizer(data, name)`, `load_bytes(data, name)`, `Tokenizer.pack()` → `Packed`, `Tok.from_packed`, `Tok.encode` / `encode_into`, `Tok.encode_batch`, `decode_into`. Core code does no file access, so it runs in WASM.
- `plasma-tok-wasm/src/exports.blood`: stateless WASM exports `plasma_pack`, `plasma_encode`, `plasma_decode`. The packed tokenizer lives in four flat arrays (`hdr`, `b8`, `b32`, `b64`) that the caller keeps in linear memory.
- `plasma-tok-wasm/js/plasma-tok.js`: the JS wrapper.
  ```js
  import { load } from "./plasma-tok.js";
  const tok = await load(await fetch("plasma_tok.wasm"));
  tok.loadVocab(vocabBytes, { name: "qwen2.5.tokenizer.json", table: wwtBytes /* optional */ });
  tok.setOptions({ special: "allow" | "text" | "deny", addSpecial: true });
  const ids = tok.encode("Hello");          // Uint32Array copy you own; { view: true } for a no-copy view
  tok.encodeBytes(uint8);
  tok.decode(ids);                          // string
  tok.decodeBytes(ids);                     // Uint8Array
  tok.free();
  ```
- `demo/`: Cell's browser demo (live at https://plasma-tok-demo.pages.dev), deployed by `scripts/deploy-demo.sh`. Icons come from `demo/src/icons.js`, generated by `scripts/gen_icons.py` from Icon Factory.
- Vocabularies in `data/vocab/` (gitignored): `qwen2.5.tokenizer.json`, `gpt2.tokenizer.json`, and others. Qwen 2.5 is Apache-2.0; Llama 3 files must never be committed or hosted.
- Known WASM limit from step 1: Blood WASM is single-threaded, and a document with non-ASCII text pays about 0.6 ms per encode call because the regex scanner is compiled lazily. That is negligible next to model decode, but measure tokenization time inside time to first token anyway.

Blood facts that matter for step 2 (from `SPEC.md`):

- WASM can import host functions through an `extern service` plus `ffi.symbols`, linked with `--allow-undefined`. Buffers cross as pointer + length. JS sees `u32` as signed (use `>>> 0`) and `u64` as `BigInt`, and must refresh typed-array views after `memory.grow`. `blood_alloc` / `blood_free` are exported.
- `pkg/gguf` reads GGUF v2/v3 headers, metadata and tensor tables (F32, F16, BF16, Q4_0, Q4_K, Q8_0, IQ/MXFP4 layouts). It does not run a model; dequantization is ours.
- `pkg/gpu` has host-side primitives and a `service Gpu` contract, but no backend drivers. `pkg/blas` is a CPU reference.
- Blood's agent skill for the installed version is at `~/.blood/toolchains/v0.0.23/share/skill/SKILL.md`. Read it before writing code.

## Goal

Run an existing ~0.5–1B open model, 4-bit, in the browser: Blood (WASM) does the model logic, scheduling, tokenizer, sampling and chat template; WebGPU runs hand-written WGSL kernels. Beat WebLLM on decode speed.

Primary model: **Qwen2.5-0.5B-Instruct** (Apache-2.0). WebLLM ships `mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC`; Transformers.js has ONNX builds such as `onnx-community/Qwen2.5-0.5B-Instruct`. Bring-up may use SmolLM2-360M-Instruct if it is easier. Qwen3-0.6B is the second model if time allows.

Model file: prefer **GGUF** (for example a Q4_K_M or Q4_0 file of Qwen2.5-0.5B-Instruct) read with `pkg/gguf`, because Blood already has the reader. If the fairest comparison with WebLLM needs the same quantization WebLLM uses (q4f16_1), say so in the report and either convert or report both. Record every model file's source URL, SHA-256 and license; download into gitignored `data/`.

## Spike 2a: can Blood WASM drive WebGPU? (do this first)

Build it under `spikes/spike-2a/` and write the answer to `docs/spike-2a.md`.

1. From a Blood WASM module, reach WebGPU through Capillary, a small JS bridge: either imported JS functions (`extern service` + `ffi.symbols`, `--allow-undefined`) or exported functions that JS polls.
2. Create a device, upload a buffer, run one trivial WGSL compute kernel (add two arrays), read the result back, check it.
3. Measure the cost of one round trip, and of dispatching 1,000 small kernels, because decode runs many small kernels per token. Also measure one batched submission of the same 1,000 kernels.
4. Try the alternative design: Blood records a command list (kernel id, bindings, dispatch sizes) into a buffer in WASM memory, and Capillary replays it in one call per token. Compare its cost with per-dispatch calls.
5. Check WebGPU in Chrome and Safari on the Mac. Record adapter limits (`maxBufferSize`, `maxStorageBufferBindingSize`, `maxComputeWorkgroupSizeX`, supported features such as `shader-f16`).
6. **Exit:** the kernel result is correct and the per-dispatch and per-batch overheads are written down. Pick the bridge design (direct calls or recorded command batches) from the numbers. If overhead is too high for either, stop and report to Max.

## Spike 2b: native GPU from Blood on macOS (optional in step 2)

- Try Metal from Blood through C/Objective-C FFI (`pkg/objc`, `c_sources`, `frameworks`), running the same trivial kernel.
- Try Dawn or wgpu-native as native WebGPU so WGSL kernels are shared with the browser.
- **Exit:** pick one native backend, or record that native GPU waits until step 3. Do not let 2b block the browser work. Write `docs/spike-2b.md`.

## Build 2c: Pulse

Suggested layout (adjust if the code wants otherwise, and document it):

```
vein/            Vein: Device interface, command recording, WGSL kernels in vein/kernels/
vein/js/         Capillary: the JS WebGPU bridge
pulse/           model loading, forward pass, KV cache, sampling, generate loop, chat template
pulse-wasm/      WASM exports + JS wrapper for the browser
demo-pulse/      step 2 browser demo (separate from Cell's demo/)
bench/step2/     step 2 benchmark harness and results (new files only)
tests/locked/step2/  step 2 locked correctness tests (new files only)
spikes/spike-2a/, spikes/spike-2b/
scripts/deploy-pulse-demo.sh
```

Add new packages to `workspace.blood`.

Work in this order:

1. **Formats.** GGUF reader via `pkg/gguf` plus dequantization for the chosen 4-bit format(s) (start with Q4_K_M and Q4_0, or Q8_0 for a reference). A safetensors reader (ours) if the chosen weights need it. Stream weights into GPU buffers in shards under the adapter limits.
2. **CPU reference forward pass** in Blood (f32, `pkg/blas`), used only to check kernels.
3. **Vein kernels in WGSL:** quantized matmul (the 4-bit format), embedding lookup, RMSNorm, RoPE, attention for prefill and decode with a KV cache, SwiGLU, softmax / sampling support. Check each kernel against the CPU reference within a stated numeric tolerance.
4. **Tokenizer: Cell.** Use `plasma-tok` as a Blood library dependency for native tests, and `plasma-tok-wasm` + `plasma-tok-wasm/js/plasma-tok.js` in the browser, with `data/vocab/qwen2.5.tokenizer.json`. Token IDs must match the reference tokenizer. Apply the model's chat template (from its tokenizer config / GGUF metadata) and stop on its end-of-turn tokens. Streaming decode must handle tokens that split a UTF-8 character.
5. **Generate loop:** greedy first (for correctness), then temperature / top-p sampling, streaming tokens to the page, and a stop button.
6. **Decode path efficiency:** keep weights on the GPU, avoid per-token readbacks (read back only the sampled token or logits), batch all kernels of one token into as few submissions as the spike supports, and reuse buffers. Keep allocations off the per-token path.
7. **Demo page** (`demo-pulse/`): clean and minimal, prompt box, streaming output, readouts for tokens/sec, time to first token, load time and download size, a clear message when WebGPU is missing. Icons only from Icon Factory (https://factory.primitive8.cc/icons), following Cell's `scripts/gen_icons.py` approach. Commit `scripts/deploy-pulse-demo.sh` for a separate Cloudflare Pages project (for example `plasma-pulse-demo`), modelled on `scripts/deploy-demo.sh`, with `--build-only`. Host only weights whose license allows redistribution.

## Correctness and benchmarks (lock first)

Correctness (locked before speed work):

- Greedy output matches a reference (llama.cpp via `llama-cli`, or the HF model on CPU) for a fixed prompt set of at least 10 prompts, allowing only differences explained by numeric precision, which must be listed.
- Per-layer logits (or at least final logits) within a stated tolerance of the reference on a short prompt.
- Tokenizer IDs for the prompt set match the reference tokenizer.
- Each kernel matches the CPU reference within tolerance.

Benchmarks, same browser, same machine, same prompts, same generated length, medians of at least 5 runs after a warm-up, with spread, browser versions, and rival versions recorded:

| Metric | Target |
|---|---|
| Decode speed (tokens/sec, after first token) | ≥ 1.2× WebLLM on the same model size, quantization and browser. Stretch: ≥ 1.5×. |
| Time to first token (prompt of 128 tokens) | ≤ 0.8× WebLLM. |
| Prefill speed (tokens/sec) | ≥ 1.2× WebLLM. |
| Peak memory | ≤ 0.8× WebLLM for the same model. |
| Download size | Engine (WASM + JS, gzip) ≤ 1 MB; weights no larger than the rival's weights for the same quantization. |
| Native macOS path | If built: decode tokens/sec against llama.cpp (Metal) and MLX. No win required; it is the baseline. |

Rivals: WebLLM and Transformers.js (WebGPU backend). Report Chrome and Safari separately. If a target is missed, the step is not failed automatically: show the gap and the reason, and Max decides.

Write results to `bench/step2/results/report.md` and `report.json`, with a target scoreboard.

## Finish

- Run Cell's locked tests (`tests/locked/run.sh`), `blood check`, `blood lint`, `blood test`, and the step 2 locked tests.
- Opus 5.5 at low effort reviews the branch. Fix the findings or list them with reasons.
- Push `step-2-pulse`. **Do not merge into `main`.**
- Update `README.md` with a step 2 section (build, run, demo, results), without changing Cell's reported numbers.
- Final report: spike 2a and 2b answers with measurements, the bridge design chosen, each wish with before/after numbers, the target scoreboard, correctness results with any precision differences listed, model files with sources and licenses, demo URL if deployed, review findings, and confirmation that Cell's locked tests still pass.

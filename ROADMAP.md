# Plasma — Roadmap

Four steps. Each step is a shippable project and one X post. Each step that touches something unproven starts with a short feasibility spike. A spike ends with a written answer (yes / no / yes with limits) and the measurements behind it, and nothing more is built on a "no" until Max decides.

Nothing starts until Max says go. Build with Claude Sonnet 5.5 at medium effort; review with Opus 5.5 at low effort.

Status (2026-12-27): **Step 1 (Cell) is merged into `main`** (merge commit `7561835`). **Step 2 (Pulse, the browser engine, + Vein, the GPU layer) is finished and merged**, with the prefill target missed and accepted by Max; see `docs/step-2-report.md`. KV-cache reuse for Pulse (`.wish/pulse-kv/`) is finished. Next: step 3 (Stem).

Names (confirmed and locked by Max, 2026-12-27): Plasma = the full Blood AI stack, Cell = tokenizer, Pulse = browser inference engine, Vein = GPU layer (was "Marrow", already taken by a Blood Minecraft mod loader), Capillary = the small JS WebGPU bridge, Stem = tiny model from scratch, Infusion = 2–3B LoRA fine-tune.

Machine: base M4 Mac mini, 16 GB unified memory, macOS. As of 2026-12-26 Blood is not installed there and `wasm-ld` is missing.

---

## Step 1 — Tokenizer in Blood

**Done and merged into `main` on 2026-12-27** (merge commit `7561835`, branch `step-1-tokenizer`). Final fair benchmark (`bench/results/report-fair.md`):

- Byte-identical IDs on every locked test, all six vocabularies.
- Native one core: **0.66–0.84×** Hugging Face `tokenizers` engine-only. All cores: **0.60–1.22×**. The 1.5× target was missed; Max chose to merge and move on.
- WASM in Node 22: **4.4–22× faster** than the JS/WASM tokenizers tested (target ≥ 2× met). Module 224.3 KB gzip (met).
- Peak memory about half the rivals' (0.42–0.47×, met); load time 0.04–0.23× (met); zero allocations per call (met).
- Also missed: short-prompt latency and WASM vs native (0.17–0.33×). 23 of 51 target checks met.
- Caveat: `scripts/setup-tables.sh` (about a 645 MB download, builds the optional whole-word tables the headline native speeds need) has not been tested on a clean machine.
- Demo: https://plasma-tok-demo.pages.dev

**Goal:** a byte-level BPE tokenizer, compatible with existing vocabularies, as a native CLI, a Blood library, and a WASM build for the browser.

**Spike 1a (half a day): can Blood split text the way the references do?**
- Install Blood (pinned version) and `wasm-ld`.
- Load one `tokenizer.json` (GPT-2) and one tiktoken encoding with `std.json`.
- Use the `regex` package to pre-tokenize a few hundred tricky strings (emoji, accents, CJK, mixed whitespace, code).
- Compare the splits with Hugging Face `tokenizers` and `tiktoken`.
- Also build a hello-world WASM module and call it from Node, to prove the WASM toolchain works on the Mac.
- **Exit:** splits match, or every difference is listed with a plan (for example a hand-written scanner for that pattern). WASM module builds and runs.

**Build 1b:** see `docs/archive/BUILD-PROMPT-STEP-1.md`.

**Exit criteria for step 1:**
- Byte-identical token IDs versus the reference on the whole fixed corpus, for GPT-2 (tiktoken and `tokenizer.json`), a Llama 3 style tokenizer and a Qwen style tokenizer.
- Round-trip decode works wherever the reference round-trips.
- Benchmark report (`bench/results/report.md` + `report.json`) with throughput, latency, memory, load time and WASM size against the targets in `SPEC.md` section 6.
- WASM demo page live on Cloudflare Pages, deployed by the committed script, using Icon Factory icons and Primitive Systems.
- README with install, usage, benchmark method and results.
- Reviewed by Opus 5.5 at low effort; findings fixed or listed.
- Committed and pushed as max-pantom.

**X post angle:** "A tokenizer written in Blood, running natively and in the browser", with the benchmark table.

---

## Step 2 — Browser inference engine (Pulse + Vein)

Build prompt: `docs/archive/BUILD-PROMPT-STEP-2.md`. Uses Cell's WASM tokenizer (`plasma-tok-wasm`). Not started.

**Goal:** run an existing ~0.5–1B open model, 4-bit, in the browser with Blood compiled to WASM driving WebGPU kernels, and race WebLLM and Transformers.js.

**Spike 2a: can Blood WASM drive WebGPU at all?**
- From a Blood WASM module, reach WebGPU through a small JS bridge: imported JS functions (`extern service` + `ffi.symbols`, `--allow-undefined`) or exported functions that JS polls.
- Create a device, upload a buffer, run one trivial WGSL compute kernel (for example add two arrays), read the result back, check it.
- Measure the cost of one round trip and of dispatching 1,000 small kernels, because decode runs many small kernels per token.
- Check WebGPU in Chrome and Safari on the Mac, and record the adapter limits (`maxBufferSize`, `maxStorageBufferBindingSize`).
- **Exit:** kernel result is correct, and the per-dispatch overhead is written down. If overhead is too high, the design moves to recording command batches in WASM memory that JS replays.

**Spike 2b: native GPU from Blood on macOS.**
- Try calling Metal from Blood through C/Objective-C FFI (`pkg/objc`, `c_sources`, `frameworks`), running the same trivial compute kernel.
- Try Dawn or wgpu-native as a native WebGPU, so WGSL kernels are shared with the browser.
- **Exit:** pick one native backend, or record that native GPU waits until step 3.

**Build 2c:**
- safetensors reader; GGUF reader via `pkg/gguf` plus dequant for the chosen 4-bit format.
- Kernels: quantized matmul, RMSNorm, RoPE, attention with KV cache, SwiGLU, sampling.
- Model: Qwen2.5-0.5B-Instruct first (Apache-2.0). Bring-up on SmolLM2-360M-Instruct if smaller is easier. Qwen3-0.6B as a second model.
- Step 1 tokenizer for the model's vocabulary.
- Browser demo page: prompt box, streaming output, tokens/sec and time-to-first-token readout.
- Benchmark against WebLLM and Transformers.js.

**Exit criteria:**
- Greedy outputs match a reference on the fixed prompt set, with any precision differences listed.
- Benchmark table: decode tokens/sec, prefill tokens/sec, time to first token, peak memory, download size, against the step 2 targets in `SPEC.md`.
- Demo deployed with the committed Cloudflare Pages script.
- Native path either working with numbers against llama.cpp and MLX, or deferred with the spike's reason.

**X post angle:** "An LLM running in the browser, engine written in Blood", with the race results.

---

## Step 3 — Tiny model trained from scratch in Blood

**Goal:** our own tensor library and autograd, a 10–100M parameter GPT-style model, a dataset pipeline, and a training loop on the Mac's GPU, with loss curves comparable to nanoGPT.

**Spike 3a: training kernels on the GPU.**
- Backward kernels for matmul, and an optimizer step (AdamW), on the native backend chosen in 2b.
- Check gradients against a float64 CPU reference.
- **Exit:** gradients match within tolerance, and a rough tokens/sec for one layer is recorded.

**Build 3b:**
- Tensor type, ops, autograd tape, AdamW, learning-rate schedule, checkpoint save/load (safetensors).
- Data pipeline: text → step 1 tokenizer (or a small BPE trained by us, if we want nanoGPT's tokenizer setup matched exactly; decide at the start of the step) → packed sequences → batches.
- Models from ~10M up to ~100M parameters.
- Reference runs: nanoGPT on PyTorch MPS, and MLX, same data and settings.

**Exit criteria:**
- Gradient checks pass.
- Validation loss within 0.05 of the nanoGPT reference at the end of the same run, curves plotted together.
- Tokens/sec within 20% of the faster of nanoGPT-MPS and MLX, or the gap explained.
- ~100M run fits in 16 GB without swapping.
- Samples generated from the trained model, in the browser via step 2's engine if the architecture matches, otherwise natively.

**X post angle:** "Trained a GPT from scratch with a stack written in Blood", with the loss curve chart.

---

## Step 4 — LoRA fine-tune of a 2–3B model

**Goal:** fine-tune an existing 2–3B model on Primitive 8's own data on the Mac, export it, run it on step 2's engine, and release it.

**Spike 4a: memory fit.**
- Load the chosen 3B base (for example Qwen2.5-3B-Instruct, Apache-2.0) and run one LoRA forward/backward on a small batch.
- Record peak memory. If it does not fit, try a 4-bit frozen base with LoRA adapters (QLoRA-style) or a smaller 2B-class base.
- **Exit:** a configuration that fits in 16 GB without swapping, with the memory number.

**Build 4b:**
- LoRA layers on attention and MLP projections; frozen base.
- Data: P8's own dataset, cleaned and tokenized with step 1. The dataset choice is Max's.
- Eval set held out before training; rubric written before training.
- Baseline: the same LoRA run in MLX-LM.
- Export merged weights (or base + adapter) in a format step 2 loads; quantize for the browser.
- Release: model card, license, eval results, demo page.

**Exit criteria:**
- Training completes on the Mac without swapping.
- Held-out loss lower than the base model; eval rubric results reported before and after.
- Comparison with MLX-LM (loss and time) reported.
- Fine-tuned model runs in the browser on step 2's engine.
- Release approved by Max before anything is published. Nothing is posted or uploaded without his ok.

**X post angle:** "Fine-tuned a 3B model on my Mac with our own Blood stack, and it runs in the browser." Draft only; Max approves and posts.

---

## Order and dependencies

```
Step 1 ──► Step 2 ──► Step 4
              │
              └──► Step 3 (needs the native GPU backend from 2b)
```

Step 3 can run alongside step 4 once the native GPU backend works, if Max wants that.

# Plasma — References

Links Max shared, plus the Blood sources and the projects Plasma measures itself against. X posts were checked on 2026-12-26 through a public post reader; project links returned HTTP 200 on 2026-12-26.

## The six X posts Max shared

1. [BLOOD (@blood_lang): "oh wow"](https://x.com/blood_lang/status/2131463024737423455) — @blood_lang, Dec 11, 2026. The official Blood account saying "oh wow", quoting Kit Langton's (@kitlangton) "blood for the blood god ;-)" demo video.
2. [Yahia Bakour (@mynameisyahia): browser built from scratch in Blood](https://x.com/mynameisyahia/status/2136600291478798415) — Yahia Bakour (@mynameisyahia, Context.dev). A browser built from scratch in Blood: 26 MB, zero Chromium, screenshots, a custom JavaScript engine, Playwright, Puppeteer and Selenium support, MIT licensed; compared with lightweight headless Chromium it claims ~4× faster, 97% less memory and 94% less CPU time.
3. [amartya (@decocereus): BLOOD CODE](https://x.com/decocereus/status/2136454793405341790) — amartya (@decocereus). Announces Blood Code ([bloodcode.dev](https://bloodcode.dev/)), an open-source custom frontend for T3 Code, written in Blood and compiled to WebAssembly.
4. [Han Wang (@handotdev): Vessel](https://x.com/handotdev/status/2136853601142341794) — Han Wang (@handotdev, Mintlify). Vessel ([vesseljs.com](https://vesseljs.com)), a React framework with a native server written in Blood: 18× faster than Next.js App Router in their catalog benchmark, forms work with zero JS, server-rendered by default, 883 KB SDK, MIT.
5. [@promptsson: Hemoglobin](https://x.com/promptsson/status/2136504620117578214) — @promptsson. Hemoglobin ([github.com/G-man3207/Hemoglobin](https://github.com/G-man3207/Hemoglobin), [hemoglobin.io](https://www.hemoglobin.io/)), a web browser built from scratch in Blood: HTML, CSS, JavaScript, WebAssembly, layout, rendering, fonts, media decoding, networking and windowing all in Blood; ~15 MB single binary, kernel-enforced process isolation, no JIT, native CLI and MCP for automation; Linux for now, still early.
6. [Taylor Otwell (@taylorotwell): "First full-stack web framework written in Blood"](https://x.com/taylorotwell/status/2135507398039106009) — Taylor Otwell (@taylorotwell, Laravel). A one-line post with a photo: "First full-stack web framework written in Blood".

## Blood

- [anomalyco/blood on GitHub](https://github.com/anomalyco/blood) — the language, compiler, standard library and first-party packages. MIT. Pre-alpha.
- [Blood website](https://blood-lang.org)
- [Kit Langton (@kitlangton): "BLOOD"](https://x.com/kitlangton/status/2135472599459320165) — the BLOOD launch post, Dec 22, 2026, with a video.
- Files read for this spec (in the repo at commit `47d6856`, 2026-12-26): `README.md`, `skills/blood/SKILL.md`, `skills/blood/references/language.md`, `docs/targets.md`, `docs/guide/ffi.md`, `docs/guide/perf.md`, `docs/guide/packages.md`, `bench/wasm/README.md`, `pkg/gpu/README.md`, `pkg/shader/README.md`, `pkg/gguf/README.md`, `pkg/blas/README.md`, `pkg/objc/README.md`, `pkg/regex/README.md`, `pkg/ui/web/README.md`, `tools/ui-preview/README.md`, release notes v0.0.19–v0.0.23.

## Step 1 — Tokenizer

- [huggingface/tokenizers](https://github.com/huggingface/tokenizers) — Hugging Face's Rust tokenizer library; main speed and correctness rival.
- [Hugging Face Tokenizers docs](https://huggingface.co/docs/tokenizers/index)
- [openai/tiktoken](https://github.com/openai/tiktoken) — OpenAI's BPE tokenizer; rival for tiktoken-style encodings.
- [karpathy/minbpe](https://github.com/karpathy/minbpe) — small, readable BPE reference, useful for understanding the algorithm.

## Step 2 — Browser inference

- [mlc-ai/web-llm](https://github.com/mlc-ai/web-llm) — LLM inference in the browser on WebGPU; main rival.
- [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) — the compiler and runtime behind WebLLM.
- [huggingface/transformers.js](https://github.com/huggingface/transformers.js) — Transformers in the browser (WASM and WebGPU); second rival.
- [gpuweb/gpuweb](https://github.com/gpuweb/gpuweb) — WebGPU and WGSL specification.
- [google/dawn](https://github.com/google/dawn) — native WebGPU implementation, candidate for a native backend that shares WGSL kernels.
- [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu) — another native WebGPU implementation (Rust), candidate for the same.

## Steps 2–4 — Models, formats and native baselines

- [safetensors/safetensors](https://github.com/safetensors/safetensors) — the safetensors weight format (Plasma writes its own reader).
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — native inference with Metal on Apple Silicon; GGUF format; baseline and correctness reference.
- [ggml-org/ggml](https://github.com/ggml-org/ggml) — tensor library under llama.cpp; defines the GGUF quantization types.
- [ml-explore/mlx](https://github.com/ml-explore/mlx) — Apple's array framework for Apple Silicon; native baseline.
- [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) — LLM inference and LoRA fine-tuning on MLX; baseline for step 4.

## Step 3 — Training from scratch

- [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — small GPT training reference; loss-curve comparison.
- [karpathy/llm.c](https://github.com/karpathy/llm.c) — GPT-2 training in plain C/CUDA; a reference for a from-scratch stack without Python.

## Candidate models and datasets

- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC](https://huggingface.co/mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC)
- [onnx-community/Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)
- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) (gated license)
- [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)

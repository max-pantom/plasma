# Pulse in the browser

Build the demo from the repository root with `scripts/deploy-pulse-demo.sh --build-only`. Serve `demo-pulse/dist` on a secure origin or localhost. The page uses Qwen2.5-0.5B-Instruct Q4_0 by default. Use `?mock=1` for the mock. The GGUF is fetched as a stream and stored in Cache Storage when available. Capillary uploads the converted pieces as they arrive. The Pulse WASM binary includes Cell and the Pulse chat template and sampler.

```js
import { load } from "./pulse-wasm/js/pulse.js";

const engine = await load({
  wasmUrl: "pulse.wasm",
  tokenizerUrl: "vocab/qwen2.5.tokenizer.json",
  kernelsUrl: "vein/kernels/manifest.json",
  modelUrl,
  onProgress: ({ stage, loaded, total }) => updateProgress(stage, loaded, total),
  onDeviceLost: error => showError(error.message),
});
const result = await engine.generate({
  messages: [{ role: "user", content: "What is the capital of France?" }],
  maxTokens: 32,
  temperature: 0.7,
  topK: 20,
  topP: 0.8,
  seed: 123,
  onToken: ({ text }) => append(text),
});
engine.unload();
```

- `tiedOutput` (default `true`) computes logits with the 4-bit embedding and skips `output.weight` with HTTP Range requests: a 284 MB download instead of 429 MB. `tiedOutput: false` loads the file's separate 8-bit output layer, which gives different logits and predicts text somewhat better. `isWeightsCached(url, { tiedOutput })` has the same default. See [the tied model](../docs/step-2-tied-model.md).
- `kernelsUrl` points to the Vein manifest. `onDeviceLost` receives an error, and `engine.lost` resolves with the same error. `unload()` releases the device and does not signal device loss.
- `generate()` also accepts a `Uint32Array` of `promptIds`. One request runs at a time. Pass an `AbortSignal` to cancel between submissions. `decodeTokensPerSec` is zero for fewer than two emitted tokens.
- `reuseKv: true` (default) reuses the common token prefix in GPU memory. Pulse always computes the final prompt token. `stats.reusedTokens` counts skipped positions within `stats.promptTokens`. Pass `{ reuse: true }` to `engine.logits(ids, options)` to use the same path. Ordinary logits and debug calls start fresh.
- **Privacy.** `saveKv: false` (default) keeps KV in memory only. With `reuseKv: false`, saving is disabled. Enabling `saveKv: true` or `saveKv: { maxBytes }` stores the user's conversation, including readable token IDs, in this origin's Cache Storage across visits. Scripts on the same origin can read it. Import and await `clearSavedKv()` from `pulse.js` to delete all saved conversations (returns false on failure). Unload the engine to discard its live prefix. `savedKvBytes()` reports payload and index bytes. The default budget is 256 MiB total, evicting least recently used entries first. Saves are best effort. Await `engine.kvSaved()` before unloading to let them finish.
- `load()` defaults to a 4,096-token context and prefill batches of 128 tokens (less if the context is shorter). Set `contextLength` or `prefillBatchSize` to change them, within the GGUF context limit. At most `promptTokens + maxTokens - 1` positions are consumed when generating tokens. The engine rejects an oversized request before submitting GPU work.
- Greedy copies one u32 token ID per step. In greedy decoding the ID also stays on the GPU, and Pulse queues the next step before reading the current one back. After a stop or abort at most one queued step is discarded; `generate()` waits for it before returning. Sampling runs one step at a time because the CPU picks the token. Sampling with `topK` from 2 through 32 copies that many ID and logit pairs. `topK: 0` disables the cap, and values above 32 request a larger set. Both cases copy full logits for non-greedy sampling so the candidate pool and nucleus probability mass are exact for the model's logits. The seed is an integer accepted by `BigInt`.
- When the device supports the subgroup kernels, Pulse compares their end-to-end decode logits and top ID with baseline and uses them only if the check passes. `subgroups: false` forces baseline and `subgroups: true` requires a verified subgroup path. When the adapter has `shader-f16`, Q4 prefill matmul and fused SwiGLU can use their f16 variants (kernels 17, 19, 22 and 23). `f16: false` forces the corresponding f32 kernels. Two opt-in prefill switches (both default `false`) accelerate Q4 prefill further:
  - `f16Activations: true` stages Q4 prefill activations in `f16` with `f16` inner FMA (kernels 24–27, requiring `shader-f16`; falls back if unavailable).
  - `subgroupMatrix: true` uses experimental WebGPU subgroup matrices (`chromium-experimental-subgroup-matrix` + `subgroup_id` with 8×8×8 `f32` or `f16` configs, kernels 28–29 / 35–36) when the adapter reports support and verification passes, falling back silently to today's kernels otherwise.
  - `engine.info()` reports `f16Activations`, `subgroupMatrix`, and `prefillPath` (`"f32"`, `"f32-subgroups"`, `"f16-activations"`, `"f16-activations-subgroups"`, `"subgroup-matrix-f32"`, or `"subgroup-matrix-f16"`) reflecting the path actually active.
  `bindingLimit` can force a smaller storage binding limit. With `tiedOutput: false` the Q8_0 output projection runs as a single binding on adapters with sufficient space and as multiple whole-row shards otherwise.
- `generate()` returns `promptIds`, a copy of the token IDs it ran (after chat templating and tokenizing). `engine.logits(promptIds)` returns the final-position f32 logits; the step 2 proof (`tests/locked/step2/run.sh`) uses both.
- `engine.debugLogits(promptIds, { batchSize })` returns a copy of the final f32 logits. Add `trace: true` with a one-batch prompt to return `{ logits, activations }`. Set `decodeLast: true` to prefill the prefix, then capture the last token as a decode step. Each activation entry has a checkpoint `name` and f32 `values`. Use these calls outside an active generation.
- `profile: true` adds timings for emitted decode steps. `waitMs` covers the GPU workload, queueing and mapping. `gpuMs` is the timestamp-query compute span when the feature is available. JS records upload, encoding, submit, mapped copy and text timings separately from the Blood command patch.

## Integration tests

`tests/unit/pulse/run.sh` rebuilds `demo-pulse/dist` from the current sources via `scripts/deploy-pulse-demo.sh --build-only` inside the shared machine lock before running browser tests (every mode except `--reference`), and `tests/unit/pulse/run.mjs` verifies that the served `pulse.js`, `capillary.js`, `manifest.json`, and every `.wgsl` file are byte-identical to the sources.

Every mode except `--demo` runs twice, with `tiedOutput` false and true. For `--full` runs, generate `build/pulse-reference` and `build/pulse-reference-tied` first: build the CPU binary with `. scripts/env.sh` followed by `blood build pulse.main --opt 3 -o build/pulse`, then run `tests/unit/pulse/run.sh --reference`. The fixture script reads the 12 prompts in `pulse/scripts/compare_llama.py` and uses llama.cpp for tokenization only. Pulse's native f32 reference supplies the activations, logits, and greedy IDs, once per variant. If either folder is missing, `--full` fails early with instructions to generate it.

```sh
tests/unit/pulse/run.sh
tests/unit/pulse/run.sh --subgroups
tests/unit/pulse/run.sh --split
tests/unit/pulse/run.sh --no-f16
tests/unit/pulse/run.sh --full
tests/unit/pulse/run.sh --full --split
tests/unit/pulse/run.sh --full --subgroups
tests/unit/pulse/run.sh --full --subgroups --split
tests/unit/pulse/run.sh --full --no-f16
tests/unit/pulse/run.sh --demo
```

The wrapper holds the shared machine lock for each invocation (both build and browser run). Chromium is launched without `--enable-unsafe-webgpu`. The demo exercise serves the same GGUF over loopback HTTP and saves `build/pulse-real-output.png`.

## Model checks and resumable downloads

Call `checkModel({ modelUrl, tiedOutput, contextLength, kernelsUrl, signal })` before load. It uses the same layout as the engine. By default the WASM URL is relative to the deployed module at `../../pulse.wasm`. Pass `wasmUrl` for another location. The result includes `ok`, `reason`, `name`, `contextLength`, `downloadBytes`, `cachedBytes`, `gpuBytes` and `storageFree`. GPU bytes cover weights, KV, plan buffers, uniforms, selection and readback at the requested batch size. The estimate excludes driver overhead, pending queue writes and optional KV snapshots. WebGPU cannot report free memory. Storage estimates can be unavailable. A storage warning still allows streaming.

Pass an AbortSignal as `load({ signal, ... })`. Cache Storage checkpoints are 16 MiB each. A retry streams the committed prefix and requests the remaining ranges if the model has a strong ETag or a pinned Hugging Face revision. Quota failures disable further saves for that load. `listSavedModels()` reports absolute URLs, `tiedOutput`, logical bytes and completion. `deleteSavedModel(url)` removes both variants, including checkpoints. These operations concern weights only. Use `clearSavedKv()` for conversations.

For Qwen2.5 1.5B use tied output. For 7B set `tiedOutput: false`. Pulse reads the separate Q6_K projection and supports Q4_1 down projections. Cell limits sampling to the tokenizer's IDs while `logits()` retains all GGUF rows. Split files are unsupported.

With an approved local file, run `tests/unit/pulse/real.sh MODEL.gguf [--tied]` from the repository root. This requires Homebrew llama.cpp and ggml, the Chromium setup for the tied suite, and temporary disk space for a tied copy if requested. It compares a fixed prompt's full first-step logits and up to 32 greedy IDs with llama.cpp on CPU.

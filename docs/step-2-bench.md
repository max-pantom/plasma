# Step 2 proof: correctness and benchmarks

Builder D's proof. The prompts, goldens and tolerance were fixed before the engine existed; the runner was then pointed
at it. Locked at the commit in `.wish/pulse-prefill/lock-sha`. Provisional numbers: `docs/step-2-baseline.md`.

## Run it

```sh
(cd bench/step2 && npm ci)
python3 bench/step2/fetch_models.py          # pinned rival weights and tokenizers, SHA-256 checked
tests/locked/step2/selftest.sh               # proves the checks can fail (mock engine, ~20 s)
tests/locked/step2/run.sh                    # correctness of pulse-wasm/js/pulse.js
bench/step2/run.sh                           # rivals + llama.cpp baselines
bench/step2/run.sh --tools plasma,webllm,llama  # engine vs WebLLM; runs correctness first, adds the scoreboard
node bench/step2/bench.mjs --tools webllm,transformersjs --safari --out bench/step2/results
tests/locked/step2/make_reference.sh         # only to regenerate goldens (needs build/d/venv, see the script)
```

Reports go to `build/step2/results/` (gitignored), so a run never edits a locked file. `pulse.wasm` is rebuilt from the
current sources on every run.

Safari by hand: `sh bench/step2/build-wasm.sh`, then `node bench/step2/serve.mjs`, open the printed URL in Safari, keep
the window in front and press one button; the page prints its JSON. Reload between tools.

## Correctness

- 13 development and 7 held-out prompts: chat, no system message, multi-turn, Python, SQL, French, Chinese, Arabic to
  Japanese, emoji, long (712 and 949 tokens), empty, one character, one that stops by itself. 48 forced tokens each.
- The reference model is the engine's default: output tied to the 4-bit embedding (`tiedOutput: true`). The runner does
  not cover `tiedOutput: false`; `tests/unit/pulse/run.sh --full` does, against the Blood CPU reference.
- **Primary reference:** llama.cpp (CPU, F32 KV cache) on the tied Q4_0 weights expanded to F32 with
  `llama-quantize --allow-requantize`: every tensor is bit-identical to dequantizing the Q4_0 file, and there is no
  separate output tensor, so llama.cpp projects with the dequantized embedding.
- **Cross-check:** Transformers 4.57.3 on CPU, every GGUF tensor dequantized to f32, teacher-forced. It agrees with the
  primary on 913/914 greedy steps (the one difference has a logit regret of 0.0004).
- **Secondary, information only:** llama.cpp on the tied Q4_0 file. Metal agrees on 883 of 884 compared steps (the one
  difference is an exact tie). CPU rounds activations to 8 bits and
  diverges on several prompts (builder C found the same independently), so it is not a reference.
- Ids come from the reference tokenizer with the model's chat template, and llama.cpp's tokenizer agrees on every prompt.

### Tolerance (`tolerance.json`, chosen before any engine output)

The limits were chosen on the 8-bit output references and are unchanged. The measured columns are for the tied ones.

| check | rule | primary vs exact | llama.cpp CPU on Q4_0 |
|---|---|---|---|
| top-50 logit max abs difference | <= 0.10 | 0.028 | 0.446 |
| RMSE over the vocabulary | <= 0.03 | 0.009 | 0.188 |
| Pearson over the vocabulary | >= 0.9999 | 0.999997 | 0.99884 |
| greedy divergence | only if the reference's margin between its token and ours <= 0.05; then the reference token is forced and comparison continues; <= 2 per prompt, <= 8 per run | regret up to 0.0004 | regret up to 0.25 |

15 of the 914 reference steps have a top-two margin of 0.05 or less, so these are the only places a tie can occur.

Also checked: `messages` gives the same prompt ids and output as `promptIds`; streamed ids and text equal the result;
finish reasons; abort; seeded sampling repeats; greedy is unchanged after sampling. Held-out results are totals only.

### What the proof needs beyond the contract API

1. `result.promptIds` (Uint32Array): the only way to check the engine's tokenizer and chat template id for id.
2. `engine.logits(promptIds)` -> Float32Array of the last position's raw logits.
3. `load()` takes `kernelsUrl` (the Vein manifest) beside `wasmUrl`, `modelUrl` and `tokenizerUrl`.

`pulse-wasm/js/pulse.js` provides all three.

## Benchmark definitions (same clock and code for every tool: `performance.now()` in `web/bench.js`)

| metric | definition |
|---|---|
| TTFT | `generate(messages)` call to first token callback; includes templating and tokenizing |
| decode tok/s | (new tokens - 1) / (last callback - first callback) |
| prefill tok/s | prompt tokens / TTFT |
| load ms | `load()` call to resolved; new browser and empty profile each time, files over loopback (no network) |
| ready ms | `load()` call to the first token of a first request (includes lazy shader compilation) |
| peak memory | largest sum of `phys_footprint` over all browser processes, sampled every 100 ms; includes Metal buffers and staging copies |
| download | bytes served, each file counted once (a file read in ranges counts the ranges sent): weights, tokenizer and config, engine (all JS minified with esbuild, then gzip -9) |

With `plasma` and `webllm` together, both are loaded in two tabs of one browser and the samples alternate between them.
Load and memory come from separate one-tool sessions, also taking turns. Chromium is launched without
`--enable-unsafe-webgpu` for every tool (Playwright's default flags, plus `--use-angle=metal`; the report lists them).

Workloads (`workloads.json`): prompts of exactly 128 and 512 tokens, a code and a French chat; 128 tokens forced
(end of text ignored), greedy, one warm-up per workload, then 5 round-robin runs. A run with the wrong prompt length or
token count fails, and so does a tool that cannot answer "What is the capital of France?" with "Paris".
WebLLM's own `usage.extra` numbers are recorded beside the harness numbers.

The native row (llama.cpp Metal on the same GGUF) uses the same token ids; its clock starts after context creation and
does not include tokenizing. `llama-bench` numbers are printed too.

## Rivals

| | WebLLM | Transformers.js |
|---|---|---|
| version | @mlc-ai/web-llm 0.2.89 | @huggingface/transformers 4.3.2 (onnxruntime-web 1.31.0-dev.20260914) |
| model | mlc-ai/Qwen2.5-0.5B-Instruct-q4f16_1-MLC | onnx-community/Qwen2.5-0.5B-Instruct, dtype `q4` |
| settings | prebuilt record (cs1k kernels, context 4096), main thread | `device: "webgpu"`, main thread |

URLs, pinned revisions, SHA-256 and licences: `bench/step2/models.json` and `models.lock.json`. Base model and GGUF are
Apache-2.0; the two conversion repositories declare no licence of their own.

**`q4f16` is excluded because it is broken here.** On WebGPU (M4, Chromium 158) it answers "What is the capital of
France?" with "What is the answer to the question? What is the next step for the people? ...". The same file on the wasm
backend answers "The capital of France is Paris." and `q4` on WebGPU does too.

## Fairness: the 4-bit formats

| | Q4_0 GGUF (ours) | WebLLM q4f16_1 | Transformers.js q4 |
|---|---|---|---|
| layer weights | 4 bit, groups of 32, f16 scale (4.5 bits/weight) | 4 bit, groups of 32, f16 scale (4.5) | 4 bit, blocks of 32, f32 scale (5.0) |
| embedding | Q4_0, 77 MB | 4 bit, one copy, tied | f32, 544 MB, tied |
| output matrix | the 4-bit embedding (77 MB), tied | the 4-bit embedding (77 MB) | the f32 embedding (544 MB) |
| activations | f32 (baseline) | f16 (`shader-f16`) | f32 |
| weight download | 284 MB | 278 MB | 786 MB |
| matrix bytes read per decode token (computed, not measured) | **about 278 MB** | **about 278 MB** | about 768 MB |

- The engine loads the official Q4_0 GGUF and by default ties the output layer to its 4-bit embedding
  ([tied model](step-2-tied-model.md)), the same output layer form as WebLLM. `tiedOutput: false` uses the file's separate
  Q8_0 output matrix instead (429 MB download, about 346 MB read per decode token).
- **The download is still slightly larger than WebLLM's** (284.2 against 278.0 MB), mostly the GGUF header. Closing that
  needs our own hosted file or a parser that skips the tokenizer tables.
- WebLLM computes in f16, the engine's baseline in f32: WebLLM moves half the activation bytes; its logits are less exact.
- Transformers.js `q4` reads a f32 output matrix, so it is a weak rival for decode; `q4f16` would halve that if it worked.

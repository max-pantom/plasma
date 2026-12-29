# @primitive8/pulse

Run a small language model in the browser, on the visitor's GPU, with no server. Pulse is a WebAssembly and WebGPU engine that loads a 4-bit Qwen 2.5 model, keeps it in the browser's storage, and streams text.

```js
import { Pulse } from "@primitive8/pulse";

if (Pulse.supported()) {
  const ai = await Pulse.load("qwen2.5-0.5b", {
    onProgress: ({ stage, fraction }) => console.log(stage, fraction),
  });
  for await (const text of ai.stream("Why is the sky blue?")) document.body.append(text);
}
```

- **No asset URLs.** The engine (`pulse.wasm`), the GPU kernels and the Qwen 2.5 tokenizer file ship inside the package. You pass a model name.
- **Private.** The text never leaves the page. The only download is the model file, from Hugging Face, once.
- **One tested model.** Qwen2.5-0.5B-Instruct, 4-bit (Q4_0): 284 MB to download, then it loads from the browser's storage in about one to one and a half seconds (Apple M4).
- **Small.** 0.30 MB of engine, gzipped. No other dependencies.

Licence: MIT OR Apache-2.0. Pulse is part of Plasma, together with [Cell](../cell) (the tokenizer, `@primitive8/cell`).

## Requirements

- A browser with **WebGPU**, on **HTTPS or `localhost`**. `Pulse.supported()` checks the first part (it cannot know whether an adapter exists; `Pulse.checkModel()` finds that out).
- About 0.7 GB of memory for the 0.5B model (measured: 725 MB peak) and room in the browser's storage for 284 MB.
- A bundler (Vite 6 is the one tested) or plain `<script type="module">`. Pulse does not run in Node.

## Install

```sh
npm install @primitive8/pulse
```

## Quickstart

### With a bundler

```js
import { Pulse } from "@primitive8/pulse";

const ai = await Pulse.load("qwen2.5-0.5b");
const answer = await ai.generate("Name three uses of a paperclip.");
console.log(answer.text);
```

Vite builds need no configuration. For `vite dev`, keep Vite from pre-bundling the package, because the files it ships must stay next to its code:

```js
// vite.config.js
export default { optimizeDeps: { exclude: ["@primitive8/pulse"] } };
```

Other bundlers have not been tried. The package finds its own files with `new URL("./file", import.meta.url)`, which Vite, webpack 5 and Parcel understand.

### Without a bundler

Serve `node_modules/@primitive8/pulse/dist/` as it is and import it:

```html
<script type="module">
  import { Pulse } from "/node_modules/@primitive8/pulse/dist/index.js";
  const ai = await Pulse.load();
  for await (const text of ai.stream("Hello!")) document.body.append(text);
</script>
```

See [`examples/html`](../../examples/html) and the React app in [`examples/vite`](../../examples/vite).

### A chat

```js
const chat = ai.chat({ system: "You are a concise assistant." });
for await (const text of chat.send("My name is Zed.")) output.append(text);
const reply = await chat.send("What is my name?").text();   // "Your name is Zed."
```

### React

```jsx
import { usePulse } from "@primitive8/pulse/react";

function Chat() {
  const { status, progress, error, ai, load } = usePulse("qwen2.5-0.5b");
  if (status === "unsupported") return <p>This browser has no WebGPU.</p>;
  if (status !== "ready") return <button onClick={load} disabled={status === "loading"}>Load the model {progress?.fraction != null && `${Math.round(progress.fraction * 100)}%`}</button>;
  return <Ask ai={ai} />;
}
```

`status` is `"idle"`, `"loading"`, `"ready"`, `"error"` or `"unsupported"`. Pass `{ autoLoad: true }` to start on mount. The hook frees the model (and aborts a download) when the component unmounts or `model` changes. React 18 or later is an optional peer dependency.

## API

### `Pulse.supported(): boolean`

True when `navigator.gpu` exists in a secure context. It says nothing about the GPU itself.

### `Pulse.load(model?, options?): Promise<PulseModel>`

`model` is a short name (default `"qwen2.5-0.5b"`) or the URL of a GGUF file (see [Models](#models)).

| option | |
|---|---|
| `onProgress({ stage, loaded, total, fraction })` | `stage` is `"wasm"`, then the download and upload stages, `"tokenizer"` and `"ready"`. `fraction` is `loaded / total` or `null` when unknown. `loaded` includes bytes saved by an earlier, interrupted download. |
| `signal` | An `AbortSignal`. Aborting rejects with an `AbortError` and frees the GPU. Bytes already saved stay, and the next load resumes. |
| `worker` | `true` runs the engine in a module Web Worker, so loading and generating never block the page. You can pass your own `Worker` that runs `dist/worker.js`. Default `false`. |
| `tiedOutput` | Required for a model loaded by URL. Not allowed to differ from the short name's setting. |
| `contextLength` | Tokens of memory for prompt plus answer. Default 4096 (1 to 32768). |
| `assets` | `{ wasm, tokenizer, kernels }`: URLs that replace the files inside the package, for hosting them elsewhere. `kernels` is a `manifest.json` with the `.wgsl` files beside it (the folder `vein/kernels` of this repository). |

### `PulseModel`

- `ai.stream(prompt, options?)` returns a **stream**, an async iterator of text pieces. `prompt` is a string or an array of `{ role, content }` messages.
  - Stream: `for await (const text of stream)`, plus `stream.result` (a promise of `{ text, finishReason, stats }`), `stream.text()` and `stream.abort()`. Leaving the loop early (`break`) stops the generation.
  - `finishReason` is `"stop"`, `"length"` (hit `maxTokens`) or `"abort"`. An aborted stream ends normally with the text so far.
  - `stats`: `promptTokens`, `reusedTokens`, `newTokens`, `ttftMs`, `prefillMs`, `decodeMs`, `decodeTokensPerSec`.
- `ai.generate(prompt, options?)` is `ai.stream(...).result`.
- Options for both: `system`, `maxTokens` (default 512), `temperature` (default 0, greedy), `topP`, `topK`, `seed`, `signal`.
- `ai.chat({ system, maxTokens, temperature, ... })` returns `{ send(text, options?), messages, reset() }`. `send` returns a stream and adds both sides of the turn to the history when it ends. An aborted turn keeps the text produced so far. A failed turn is taken out of the history. When the history no longer fits the context, the oldest turns are dropped; a single message that is too long for the context rejects with a `RangeError`.
- `ai.info()` describes the model, the adapter and the memory in use. In worker mode it is the snapshot taken when the load finished.
- `ai.lost` is a promise that settles with an error if the GPU device is lost. The model cannot be used afterwards; load it again.
- `ai.dispose()` frees the GPU memory (and ends the worker). The same as `ai.unload()`.

One request runs at a time. Starting a second stream while one is running throws; abort the first or wait for it. A request that continues the previous conversation starts almost at once, because the engine keeps the shared part of the prompt in memory.

### `Pulse.checkModel(model?, { signal, tiedOutput, contextLength, assets }): Promise<Check>`

Reads only the file's header. Resolves with `{ ok, reason, name, contextLength, downloadBytes, gpuBytes, cachedBytes, storageFree }`. `reason` is `null` or `"no-webgpu"`, `"gpu-limits"`, `"storage"`, `"unsupported-model"` or `"network"`. It cannot know how much GPU memory is free, so compare `gpuBytes` with what you know.

### `Pulse.listSavedModels()` and `Pulse.deleteSavedModel(model)`

The weights are kept in Cache Storage. `listSavedModels()` resolves with `[{ id, url, tiedOutput, bytes, complete }]` (`id` is `null` for a model loaded by URL). `deleteSavedModel("qwen2.5-0.5b")` or `deleteSavedModel(url)` deletes every saved copy of it and resolves with `true` or `false`.

### `Pulse.models()`

The models that resolve by short name, with their size, pinned URL, SHA-256 and licence.

TypeScript types are included (`dist/index.d.ts`, `dist/react.d.ts`).

## Models

| name | model | download | file | licence |
|---|---|---|---|---|
| `qwen2.5-0.5b` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), Q4_0 | 284 MB | 429 MB | Apache-2.0 |

The URL is pinned to a revision, and the engine does not verify the file's SHA-256 (it is `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`). The download is smaller than the file because Pulse reads the 4-bit embedding as the output layer and skips the separate output weights.

Only a model that has been loaded and run with Pulse gets a short name. Others can be loaded by URL, at your own risk:

```js
await Pulse.load("https://example.com/qwen2.5-1.5b-instruct-q4_0.gguf", { tiedOutput: true });
```

What a file must be: the `qwen2` architecture, Q4_0 weights, the Qwen 2.5 vocabulary and chat format (the tokenizer in the package is Qwen 2.5's), and a server that sends CORS headers and supports HTTP Range requests. Set `tiedOutput: true` when the file has no separate `output.weight` tensor, `false` when it has one. **Nothing but Qwen2.5-0.5B-Instruct has been run through this package.**

## Browser support and limits

- **Measured:** Chromium 158 on an Apple M4 MacBook, 2026-12-27 and later. The package was loaded and run, with generation checked, in that browser in a plain page, in a production Vite 6 build and in `vite dev`, each with and without a Worker.
- **Not tested:** Safari, Firefox, any GPU other than the Apple M4, Windows, Linux, phones and tablets. They may work or may not. The engine falls back to plainer kernels where a GPU lacks `shader-f16` or subgroups, and its own tests run those paths, but only on the M4.
- **Content Security Policy:** the page needs `script-src 'wasm-unsafe-eval'`, `connect-src blob: https://huggingface.co https://*.huggingface.co https://*.hf.co` (Pulse hands its GPU kernels to the engine as short-lived `blob:` URLs; without `blob:` the load fails), and `worker-src 'self'` when you use `worker: true`.
- Weights are saved in Cache Storage. A browser that refuses to save (private windows, a full disk) still runs the model and downloads it again on the next visit. A dropped download resumes from the saved parts.
- One model per `PulseModel`, one request at a time, no embeddings, no images.
- Greedy decoding (temperature 0) gave identical text on repeated runs in the checks, and a fixed `seed` repeats sampled text. The model is small, though: it gets facts wrong.
- Qwen2.5-0.5B-Instruct with the 4-bit output layer predicts text 1.9% to 6.1% less well (perplexity) than with the separate 8-bit output layer ([quality report](../../docs/step-2-quality.md)).

## Benchmarks

Measured by this project's harness against WebLLM 0.2.89, both running Qwen2.5-0.5B-Instruct in 4-bit, on one Apple M4 in Chromium 158 on 2026-12-27 (commit `58c9823`, two runs of five alternating rounds). **Provisional:** Low Power Mode was on and the machine was shared. Ratios are Pulse divided by WebLLM.

| measure | Pulse | WebLLM | ratio | |
|---|---:|---:|---:|---|
| decode, 128-token prompt | 136–140 tok/s | 77–81 tok/s | 1.68–1.82x | faster |
| decode, 512-token prompt | 128–129 tok/s | 68–70 tok/s | 1.86–1.89x | faster |
| prefill, 128 tokens | 1376–1539 tok/s | 1586–1608 tok/s | 0.87–0.96x | **slower** |
| prefill, 512 tokens | 1529–1587 tok/s | 1557–1579 tok/s | 0.97–1.02x | about level |
| time to first token, 128 tokens | 83–93 ms | 80–81 ms | 1.05–1.15x | **slower** |
| peak memory | 725 MB | 1258 MB | 0.58x | smaller |
| engine, gzip | 0.30 MB | 3.05 MB | | smaller |
| weights downloaded | 284.2 MB | 278.0 MB | | **2% more** |
| load to ready | 1.53 s | 1.80–1.86 s | | |

Reading a long prompt is not faster than WebLLM: about 94% of Pulse's prefill time is exact 4-bit matrix multiplication with f32 activations, where WebLLM uses f16. When each engine runs alone rather than alternating, WebLLM's prefill lead is larger. Full account: [step 2 report](../../docs/step-2-report.md), [method](../../docs/step-2-bench.md). These numbers were measured on the engine in the demo page, before it was packaged; the package was not benchmarked separately.

## What is in the package

`dist/index.js` and friends (the API above), `dist/engine/` (the engine's own JavaScript, unchanged, and `pulse.wasm` built from [Blood](https://github.com/anomalyco/blood) source), `dist/kernels.js` (the WGSL kernels as strings), `dist/qwen2.5.tokenizer.json` (7 MB, Apache-2.0) and `dist/worker.js`. About 2.3 MB packed, 8.1 MB unpacked, almost all of it the tokenizer.

Licences: [LICENSE-MIT](LICENSE-MIT) or [LICENSE-APACHE](LICENSE-APACHE), at your choice. Third-party files are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

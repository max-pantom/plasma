# @primitive8/pulse

Run a small language model in the browser, on the visitor's GPU, with no server. Pulse is a WebAssembly and WebGPU engine that loads a 4-bit Qwen 2.5 model, keeps it in the browser's storage, and streams text.

```ts
import { Pulse } from "@primitive8/pulse";

if (Pulse.supported()) {
  const ai = await Pulse.load("qwen2.5-0.5b", {
    onProgress: ({ stage, fraction }) => console.log(stage, fraction),
  });
  for await (const text of ai.stream("Why is the sky blue?")) document.body.append(text);
}
```

- **No asset URLs.** The engine (`pulse.wasm`), the GPU kernels, and a fallback Qwen 2.5 tokenizer file ship inside the package. Every model's own vocabulary (tokens, merges, special tokens, pre-tokenizer) is read straight from its GGUF header; the bundled `tokenizer.json` is only fetched if a GGUF carries no embedded vocabulary. Pass a built-in name, an `hf:owner/repo` string, a `.gguf` URL, or a local `File`.
- **Private.** The text never leaves the page. Weights download once and stay in browser storage.
- **Small.** 0.30 MB of engine, gzipped. Zero runtime dependencies.

License: MIT. Pulse is part of Plasma, together with [Cell](../cell) (`@primitive8/cell`) and [`@primitive8/create-pulse`](../create-pulse).

## Requirements

- A browser with **WebGPU**, on **HTTPS or `localhost`**. `Pulse.supported()` checks the first part (it cannot know whether an adapter exists; `Pulse.checkModel()` finds that out).
- About 0.7 GB of memory for the 0.5B model (measured: 725 MB peak) and room in the browser's storage for 284 MB.
- A bundler (Vite 6 is the one tested) or plain `<script type="module">`. Pulse does not run in Node.

## Install

```sh
npm install @primitive8/pulse
```

## Use a model from Hugging Face

Put its name in the code. Pulse picks a file it can run, pins the exact version and keeps it in the browser:

```ts
const ai = await Pulse.load("hf:Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF");
```

| you write | what loads |
|---|---|
| `"hf:owner/repo"` or `"owner/repo"` | the `Q4_0` (4-bit) file, or else the next format Pulse supports |
| `"hf:owner/repo/file.gguf"` | exactly that file |
| `"hf:owner/repo@revision"` | that version of the repo |
| `"hf:owner/repo"` with `{ hfToken }` | a private or gated repo. Never put your own token in a public page: visitors can read it. |
| `"https://.../model.gguf"` or a `File` | any GGUF URL, or a file the visitor picks |

**What fits today:** single-file GGUF models of the `qwen2` type, in `Q4_0`, `Q8_0`, `F16`, `BF16` or `F32`. That covers Qwen2.5, Qwen2.5 Coder, DeepSeek-R1-Distill-Qwen and fine-tunes of them. From the next release, SmolLM and SmolLM2 (`llama` type) also run; other Llama models are refused, and `Q4_K_M` files do not load yet. Check before downloading:

```ts
const check = await Pulse.checkModel("hf:owner/repo"); // reads only the start of the file
if (!check.ok) console.log(check.detail);
```

## Quickstart

### With a bundler

```ts
import { Pulse } from "@primitive8/pulse";

const ai = await Pulse.load("qwen2.5-0.5b");
const answer = await ai.generate("Name three uses of a paperclip.");
console.log(answer.text);
```

Vite builds need no configuration. For `vite dev`, keep Vite from pre-bundling the package, because the files it ships must stay next to its code:

```ts
// vite.config.ts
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

```ts
const chat = ai.chat({ system: "You are a concise assistant." });
for await (const text of chat.send("My name is Zed.")) output.append(text);
const reply = await chat.send("What is my name?").text();   // "Your name is Zed."
```

### React

A whole chat, with streaming, stop and retry. The first `send()` also loads the model:

```tsx
import { useState } from "react";
import { usePulseChat } from "@primitive8/pulse/react";

export function Chat() {
  const [text, setText] = useState("");
  const { messages, send, stop, isBusy, status, percent, error } = usePulseChat({
    model: "hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    system: "You are a concise assistant.",
  });
  return (
    <form onSubmit={(e) => { e.preventDefault(); if (!isBusy) { send(text); setText(""); } }}>
      {messages.map((m) => <p key={m.id}><b>{m.role}</b> {m.content}</p>)}
      {status === "loading" && <p>Loading {percent ?? 0}%</p>}
      {error && <p role="alert">{error.message}</p>}
      <input value={text} onChange={(e) => setText(e.target.value)} />
      {isBusy ? <button type="button" onClick={stop}>Stop</button> : <button>Send</button>}
    </form>
  );
}
```

| from `usePulseChat` | |
|---|---|
| `messages` | `{ id, role, content }[]`. `id` is stable, so use it as the key. |
| `status` | `"idle"`, `"loading"`, `"ready"`, `"thinking"`, `"writing"`, `"error"` or `"unsupported"` |
| `isBusy` | true from `send()` until the answer ends |
| `send(text)`, `stop()`, `retry()`, `clear(messages?)` | `stop()` keeps the text so far. `retry()` answers the last question again. |
| `percent`, `progress`, `error`, `stats` | loading progress, what went wrong, speed of the last answer |
| `ai`, `load()`, `dispose()` | the model itself; load it early or free it |

Options: `model`, `system`, `initialMessages`, `onFinish`, `onError`, the sampling options (`temperature`, `maxTokens`, ...), `autoLoad`, and everything `Pulse.load` takes.

`usePulse(model, options)` gives you only the model: `{ status, percent, progress, error, ai, load, dispose }`.

- **One copy per model.** Components that ask for the same model with the same options share it, and it is freed when the last one unmounts. Everything that uses a shared model takes turns ([One request at a time](#one-request-at-a-time)).
- **Server rendering** is safe: nothing runs until the page is in the browser, and the file is marked `"use client"`.
- React 18 or later. It is an optional peer dependency.

### Vue

The same two functions, returning refs. Pass a getter to follow options that change:

```vue
<script setup lang="ts">
import { usePulseChat } from "@primitive8/pulse/vue";
const { messages, send, stop, isBusy, percent } = usePulseChat({ model: "Qwen/Qwen2.5-1.5B-Instruct-GGUF" });
</script>
```

### Svelte

`createChat` from `@primitive8/pulse/chat` is a Svelte store:

```svelte
<script lang="ts">
  import { onDestroy } from "svelte";
  import { createChat } from "@primitive8/pulse/chat";
  const chat = createChat();
  onDestroy(chat.destroy);
</script>

{#each $chat.messages as m (m.id)}<p>{m.content}</p>{/each}
<button onclick={() => chat.send("Hello!")}>Say hello</button>
```

### Anything else

The same store works in plain TypeScript, or under any framework:

```ts
import { createChat } from "@primitive8/pulse/chat";

const chat = createChat({ system: "You are a concise assistant." });
chat.subscribe(({ messages, status }) => render(messages, status)); // called at once, then after every change
await chat.send("Hello!");
```

### Vercel AI SDK

`@primitive8/pulse/ai-sdk` makes Pulse a language model for the [AI SDK](https://ai-sdk.dev) (version 7), so `streamText`, `generateText` and `useChat` run in the browser.

Starting fresh? Use [`usePulseChat`](#react): it needs no other package and shows loading progress. Already using the AI SDK? Use this.

```sh
npm install @primitive8/pulse ai @ai-sdk/provider
```

```ts
import { streamText } from "ai";
import { pulse } from "@primitive8/pulse/ai-sdk";

const { textStream } = streamText({ model: pulse("qwen2.5-0.5b"), prompt: "Why is the sky blue?" });
for await (const text of textStream) document.body.append(text);
```

`useChat` needs no server or API route. Give it the AI SDK's `DirectChatTransport` (this also needs `@ai-sdk/react`):

```tsx
"use client";
import { useChat } from "@ai-sdk/react";
import { pulse } from "@primitive8/pulse/ai-sdk";
import { DirectChatTransport, ToolLoopAgent } from "ai";

const transport = new DirectChatTransport({ agent: new ToolLoopAgent({ model: pulse("qwen2.5-0.5b") }) });

export function Chat() {
  const { messages, sendMessage, status } = useChat({ transport });
  return (
    <>
      {messages.map((m) => <p key={m.id}>{m.parts.map((p) => (p.type === "text" ? p.text : ""))}</p>)}
      <button disabled={status !== "ready"} onClick={() => sendMessage({ text: "Hello!" })}>Say hello</button>
    </>
  );
}
```

- `pulse(model, options)` takes what `Pulse.load()` takes (including `worker`, `onProgress`, `hfToken`), or a model you have already loaded. The download starts at the first request; call `model.load()` to start it sooner and `model.dispose()` to free it.
- `maxOutputTokens` (default 512), `temperature` (default greedy), `topP`, `topK`, `seed` and `abortSignal` work. Usage counts and finish reasons (`stop`, `length`) are reported, and Pulse's timings are in `providerMetadata.pulse`.
- `Output.object()`, `Output.array()`, `Output.choice()` and `Output.json()` work, with the guarantee and limits in [JSON that matches a schema](#json-that-matches-a-schema). Pass `providerOptions: { pulse: { addSchemaToPrompt: false } }` to keep the schema out of the prompt.
- Penalties, stop sequences, tools and reasoning effort are not supported yet: you get a warning and ordinary text. Images and files are refused with `UnsupportedFunctionalityError`.
- Requests to one model take turns, including with a `usePulseChat` on the same model (see [One request at a time](#one-request-at-a-time)).

### JSON that matches a schema

Pass a JSON Schema and the model can only pick tokens that keep the answer valid, so a finished answer matches on the first try. There are no retries.

```ts
import { Pulse } from "@primitive8/pulse";

const ai = await Pulse.load("qwen2.5-0.5b");
const result = await ai.generate("Invent a person.", {
  schema: {
    type: "object",
    properties: { name: { type: "string", maxLength: 40 }, age: { type: "integer", minimum: 0, maximum: 120 } },
    required: ["name", "age"],
  },
});
const person = result.object as { name: string; age: number };
```

With the AI SDK:

```ts
import { generateText, jsonSchema, Output } from "ai";
import { pulse } from "@primitive8/pulse/ai-sdk";

const { output } = await generateText({
  model: pulse("qwen2.5-0.5b"),
  prompt: "Invent a person.",
  output: Output.object({ schema: jsonSchema<{ name: string }>({ type: "object", properties: { name: { type: "string" } }, required: ["name"] }) }),
});
```

- **Supported:** `type` (`object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or a list of them), `properties`, `required`, `items` (one schema for all items), `enum`, `const`, `anyOf`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `$ref` to a definition that does not contain itself, and `oneOf` when no value can fit two branches.
- **Anything else** (for example `pattern` or `format`, so Zod's `z.email()` too) is refused before generation with a `PulseSchemaError` that names the keyword and where it is.
- **The output** is compact JSON with keys in the schema's order. Only keys listed in `properties` are written, and optional ones may be left out. `{}` means any JSON.
- **Cut off:** if `maxTokens` ends the answer before the JSON is whole, `generate` and `stream` reject with a `PulseJsonError` that carries the partial `text`. It is never returned as an object. The AI SDK reports finish reason `length` and does not give you an object. An aborted answer has no `object`.
- **Valid is not the same as true.** The shape is guaranteed; the values are only as good as the model.
- The schema is also added to the prompt, so the model knows what the fields mean. `addSchemaToPrompt: false` turns that off.
- **Speed:** on an Apple M-series GPU with the 0.5B model, JSON was written about 23% slower than plain text (about 86 against 112 tokens per second). Generation without a schema is unchanged.

## API

### `Pulse.supported(): boolean`

True when `navigator.gpu` exists in a secure context. It says nothing about the GPU itself.

### `Pulse.load(model?, options?): Promise<PulseModel>`

`model` is a short name (default `"qwen2.5-0.5b"`), a Hugging Face reference (`"hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF"` or `"hf:owner/repo/file.gguf"`), a direct GGUF URL, or a local `File`/`Blob`.

| option | |
|---|---|
| `onProgress({ stage, loaded, total, fraction })` | `stage` is `"wasm"`, then the download and upload stages, `"tokenizer"` and `"ready"`. `fraction` is `loaded / total` or `null` when unknown. `loaded` includes bytes saved by an earlier, interrupted download. |
| `signal` | An `AbortSignal`. Aborting rejects with an `AbortError` and frees the GPU. Bytes already saved stay, and the next load resumes. |
| `worker` | `true` runs the engine in a module Web Worker, so loading and generating never block the page. You can pass your own `Worker` that runs `dist/worker.js`. Default `false`. |
| `hfToken` | Optional Hugging Face token for gated or private repos. Sent on live requests only; never stored. |
| `preferQuant` | Preferred quant when resolving an `hf:owner/repo` (`"Q4_0"`, `"Q8_0"`, `"F16"`, `"BF16"`, `"F32"`). Defaults to `"Q4_0"`. |
| `tiedOutput` | Skip downloading a separate `output.weight` tensor when `true`. Defaults to the catalog setting, or `false` for custom URLs/files. |
| `contextLength` | Tokens of memory for prompt plus answer. Default 4096 (1 to 32768). |
| `assets` | `{ wasm, tokenizer, kernels }`: URLs that replace the files inside the package, for hosting them elsewhere. `kernels` is a `manifest.json` with the `.wgsl` files beside it (the folder `vein/kernels` of this repository). |

### `PulseModel`

- `ai.stream(prompt, options?)` returns a **stream**, an async iterator of text pieces. `prompt` is a string or an array of `{ role, content }` messages.
  - Stream: `for await (const text of stream)`, plus `stream.result` (a promise of `{ text, finishReason, stats }`), `stream.text()` and `stream.abort()`. Leaving the loop early (`break`) stops the generation.
  - `finishReason` is `"stop"`, `"length"` (hit `maxTokens`) or `"abort"`. An aborted stream ends normally with the text so far.
  - `stats`: `promptTokens`, `reusedTokens`, `newTokens`, `ttftMs`, `prefillMs`, `decodeMs`, `decodeTokensPerSec`.
- `ai.generate(prompt, options?)` is `ai.stream(...).result`.
- Options for both: `system`, `maxTokens` (default 512), `temperature` (default 0, greedy), `topP`, `topK`, `seed`, `signal`, and `schema` (see [JSON that matches a schema](#json-that-matches-a-schema)).
- `ai.chat({ system, messages, maxTokens, temperature, ... })` (`messages` carries on a saved conversation) returns `{ send(text, options?), stream(text, options?), messages, reset() }`. `send` and `stream` return a stream and add both sides of the turn to the history when it ends. An aborted turn keeps the text produced so far. A failed turn is taken out of the history. When the history no longer fits the context, the oldest turns are dropped; a single message that is too long for the context rejects with a `RangeError`.
- `ai.info()` describes the model, the adapter and the memory in use. In worker mode it is the snapshot taken when the load finished.
- `ai.lost` is a promise that settles with an error if the GPU device is lost. The model cannot be used afterwards; load it again.
- `ai.dispose()` frees the GPU memory (and ends the worker). The same as `ai.unload()`.

#### One request at a time

The engine answers one request at a time.

- **A model you load with `Pulse.load()`** refuses a second stream while one is running: it throws, so abort the first or wait for it.
- **A shared model** makes the second request wait instead. A model is shared when it comes from the store: `usePulse`, `usePulseChat`, `createModel`, `createChat` and `pulse("name")`. This covers chats, the AI SDK and your own `ai.generate()` or `ai.stream()` on that model. `pulse(ai)` also waits for whatever `ai` is doing.
- A waiting request can be aborted (`signal`, `abort()`, `stop()`, `abortSignal`). If the running one fails or is aborted, the next one starts. Disposing the model rejects the waiting ones with "Pulse was disposed".
- One chat still takes one message at a time: a second `chat.send()` on the same `ai.chat()` throws.

A request that continues the previous conversation starts almost at once, because the engine keeps the shared part of the prompt in memory.

### `Pulse.checkModel(model?, { signal, tiedOutput, contextLength, hfToken, preferQuant, assets }): Promise<Check>`

Reads only the file's header. Resolves with `{ ok, reason, detail, name, contextLength, downloadBytes, gpuBytes, cachedBytes, storageFree, maxBufferSize, maxStorageBufferBindingSize }`. `reason` is `null` or `"no-webgpu"`, `"gpu-limits"`, `"storage"`, `"unsupported-model"` or `"network"`.

### `Pulse.listSavedModels()` and `Pulse.deleteSavedModel(model)`

The weights are kept in Cache Storage. `listSavedModels()` resolves with `[{ id, url, tiedOutput, bytes, complete }]` (`id` is `null` for a model loaded by URL). `deleteSavedModel("qwen2.5-0.5b")` or `deleteSavedModel(url)` deletes every saved copy of it and resolves with `true` or `false`.

### `Pulse.models()`

The models that resolve by short name, with their size, pinned URL, SHA-256 and licence.

Pulse is written in TypeScript, and its types are included.

## Models

| name | model | download | file | licence |
|---|---|---|---|---|
| `qwen2.5-0.5b` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), Q4_0 | 284 MB | 429 MB | Apache-2.0 |

The URL is pinned to revision `9217f5db79a29953eb74d5343926648285ec7e67` (file SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`). The download is smaller than the file because Pulse reads the 4-bit embedding as the output layer and skips the separate output weights.

Bring your own `qwen2` model (`Q4_0`, `Q8_0`, `F16`, `BF16`, or `F32`) from Hugging Face, any CORS-enabled URL, or a local `File`:

```ts
await Pulse.load("hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF");
await Pulse.load("hf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_0.gguf");
await Pulse.load("https://example.com/qwen2.5-1.5b-instruct-q4_0.gguf");
await Pulse.load(fileInput.files[0]);
```

Pulse reads the GGUF header first and fails fast with a clear message if it cannot run the architecture or weight format. Browsers do not say how much GPU memory there is, so a model that is too big fails while loading; `checkModel()` tells you how much it needs (`gpuBytes`). Wider Llama support and `Q4_K_M` K-quants are planned next.

**Run end to end so far: Qwen2.5-0.5B-Instruct, and (from the next release) SmolLM and SmolLM2 135M and 360M Instruct in `Q4_0`.** `checkModel()` accepted the headers of these on 2027-01-01 (4096 tokens of context):

| model on Hugging Face | download | GPU memory |
|---|---:|---:|
| `Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF`, `Qwen/Qwen2-0.5B-Instruct-GGUF` | 0.4 GB | 0.5 GB |
| `Qwen/Qwen1.5-0.5B-Chat-GGUF` | 0.4 GB | 1.2 GB |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`, `bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` | 1.1 GB | 1.3 GB |
| `Qwen/Qwen2.5-3B-Instruct-GGUF`, `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` | 2.0 GB | 2.3 GB |
| `bartowski/Qwen2.5-7B-Instruct-GGUF`, `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF`, `bartowski/Qwen2.5-Math-7B-Instruct-GGUF`, `bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF` | 4.4 GB | 4.9 GB |
| `bartowski/Qwen2.5-14B-Instruct-GGUF`, `Qwen/Qwen2.5-Coder-14B-Instruct-GGUF`, `bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF` | 8.5 GB | 10.2 GB |

The uploader matters: `bartowski`'s 1.5B and 3B Qwen2.5 `Q4_0` files are refused, because their embedding is in `Q6_K`. Use Qwen's own files for those sizes.

## Browser support and limits

- **Measured:** Chromium 158 on an Apple M4 Mac mini, 2026-12-27 and later. The package was loaded and run, with generation checked, in that browser in a plain page, in a production Vite 6 build and in `vite dev`, each with and without a Worker.
- **Tried by hand:** Pulse also answered in Safari on a Mac. Its speed was not measured there and the test suite has not run in it.
- **Not tested:** Firefox, any GPU other than the Apple M4, Windows, Linux, phones and tablets. They may work or may not. The engine falls back to plainer kernels where a GPU lacks `shader-f16` or subgroups, and its own tests run those paths, but only on the M4.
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

`dist/index.js` and friends (the API above, with `ai-sdk.js` for the AI SDK), `dist/engine/` (the engine, and `pulse.wasm` built from [Blood](https://github.com/anomalyco/blood) source), `dist/kernels.js` (the WGSL kernels as strings), `dist/qwen2.5.tokenizer.json` (7 MB, Apache-2.0) and `dist/worker.js`. About 2.3 MB packed, 8.1 MB unpacked, almost all of it the tokenizer.

Licence: [LICENSE](LICENSE) (MIT, Primitive 8). Third-party files are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

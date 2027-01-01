# @primitive8/cell

A tokenizer for the browser and Node. Cell turns text into the token ids a language model reads, and back, with the same ids as Hugging Face `tokenizers` and `tiktoken`. It is a 233 KB (gzipped) WebAssembly module with a small JavaScript wrapper.

```ts
import { Cell } from "@primitive8/cell";

const tok = await Cell.load("qwen2.5");
tok.encode("Hello, world!");      // Uint32Array [9707, 11, 1879, 0]
tok.count("Hello, world!");       // 4
tok.decode([9707, 11, 1879, 0]);  // "Hello, world!"
```

Use it to count tokens before sending a prompt, to cut text to a token budget, to tokenize with the exact vocabulary embedded in any local or remote `.gguf` model header (`Cell.fromGGUF()`), or to feed a model that runs in the page (it is the tokenizer step of [Plasma](../..)).

Licence: MIT (Primitive 8). For Python, see [`primitive8-cell`](../cell-python); for Blood, [`examples/blood`](../../examples/blood).

## Install

```sh
npm install @primitive8/cell
```

Works in current browsers and in Node 18 or later, as an ES module. No dependencies. With a bundler (Vite 6 is the one tested) `cell.wasm` is found and copied by the bundler; for `vite dev` add `optimizeDeps: { exclude: ["@primitive8/cell"] }` to the Vite config. Without a bundler, serve `node_modules/@primitive8/cell/dist/` and import `index.js` from it.

## API

### `Cell.load(source, options?): Promise<Tokenizer>`

`source` is one of:

| source | what happens |
|---|---|
| `"gpt2"`, `"qwen2.5"`, `"cl100k"`, `"o200k"`, `"gpt-4o"`, `"gpt-4"`, `"gpt-3.5"` | The vocabulary is **downloaded** (Hugging Face at a pinned revision, or OpenAI's storage for the two tiktoken files) and its SHA-256 is checked. `"gpt-4o"` aliases `"o200k"`; `"gpt-4"` and `"gpt-3.5"` alias `"cl100k"`. |
| `"hf:owner/repo"` | The `tokenizer.json` of a Hugging Face model. Also `"hf:owner/repo/model.gguf"` and `"hf:owner/repo@revision"`. |
| a URL or a file path | A `tokenizer.json` (Hugging Face), a `.tiktoken` file, or a `.gguf` model file (header only). In Node a path or `file:` URL is read from disk. |
| `File` / `Blob` | A `.gguf` model file (slices only the metadata header, never the weights) or a vocabulary file. |
| `Uint8Array` / `ArrayBuffer` | The bytes of a vocabulary file or a GGUF header. |
| `Response` | A fetched vocabulary file or GGUF header. |

### `Cell.fromGGUF(source, options?): Promise<Tokenizer>`

Reads the embedded byte-level BPE vocabulary (`tokenizer.ggml.*`) straight from a GGUF model's metadata header without loading the model weights:

```ts
import { Cell } from "@primitive8/cell";

const tok = await Cell.fromGGUF("./DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf");
// or a browser File/Blob, or a CORS-enabled GGUF URL (fetches only the ~6 MB header via HTTP Range)
tok.encode("<think>ok</think>");
```

Accepts a local file path (Node), a `File`/`Blob`, a URL (uses HTTP `Range` requests to read only the header), a `Response`, or raw bytes. Supports optional `hfToken` / `headers` for gated or private URLs, plus all `Cell.load` options (`special`, `addSpecial`, `signal`, `wasmUrl`).

Options:

- `name`: the vocabulary's file name. Cell picks the format and, for `.tiktoken` files, the pre-tokenizer from it, so bytes of a `.tiktoken` file need a name such as `cl100k_base.tiktoken`, `o200k_base.tiktoken` or `gpt2.tiktoken`. `tokenizer.json` and GGUF files are recognised by their content.
- `special`: what to do with special-token text such as `<|endoftext|>` inside the text. `"allow"` turns it into the token (default for `tokenizer.json` and GGUF), `"text"` encodes it as ordinary text (while keeping `USER_DEFINED` tokens active), `"deny"` throws (default for `.tiktoken`, like tiktoken).
- `addSpecial`: add the special tokens the vocabulary puts around a text, for example a BOS token when `tokenizer.ggml.add_bos_token` is true (default `true`).
- `table`: the optional whole-word table for exactly that vocabulary file. It changes speed, never the ids. Making one is described in [docs/engineering.md](../../docs/engineering.md).
- `signal`: an `AbortSignal` for the downloads.
- `hfToken` / `headers`: optional authentication token or HTTP headers for remote GGUF/vocabulary URLs.

### The tokenizer

- `tok.encode(text, { special?, addSpecial? })`: a `Uint32Array` of ids that you own.
- `tok.count(text, options?)`: the number of ids.
- `tok.decode(ids)`: the text. `ids` is an array or typed array of integers from 0 to 4294967295; anything else throws a `RangeError`.
- `tok.free()`: releases the WebAssembly memory. Not needed when the tokenizer lives as long as the page.
- `Cell.vocabularies()`: the named vocabularies with their source, SHA-256 and licence.

Invalid UTF-8 cannot occur in a JavaScript string. (The WebAssembly module also accepts raw bytes; the wrapper's `encodeBytes` is not exposed here.) A lone surrogate becomes U+FFFD.

## Vocabularies and licences

Cell **does not bundle any vocabulary**. The names above fetch these files, each checked against a SHA-256 in the package:

| name | file | licence |
|---|---|---|
| `gpt2` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) `tokenizer.json` | MIT |
| `qwen2.5` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) `tokenizer.json` | Apache-2.0 |
| `cl100k` (`gpt-4`, `gpt-3.5`) | `cl100k_base.tiktoken` from `openaipublic.blob.core.windows.net/encodings`, the file `tiktoken` downloads | not stated by OpenAI |
| `o200k` (`gpt-4o`) | `o200k_base.tiktoken`, same place | not stated by OpenAI |

The two tiktoken files have no licence text of their own (the `tiktoken` library is MIT; the data files are not covered by a statement I could find), which is why Cell downloads them for you instead of shipping them. Any other vocabulary the engine can read works by URL, path or bytes. The Llama 3 `tokenizer.json` also passed the project's tests with Cell, but it is under the Llama 3 Community License, so it is neither bundled nor given a name; fetch it under its own terms.

Cell reads a defined subset of the `tokenizer.json` format (byte-level BPE with the common normalisers and pre-tokenizers) and refuses the rest with an error that names the part ([supported parts](../../docs/format-notes.md)).

## Correctness

Every id matches the reference libraries on the project's locked tests: 6 vocabularies, 14,632 golden checks, 1.2 million differential comparisons against `tokenizers` 1.0.1 and `tiktoken` 0.14.0, and 8,916 comparisons through the WebAssembly module, with no mismatch. This package has its own check: `node --test packages/cell/test` compares ids with `tokenizers` (GPT-2, Qwen 2.5) and `tiktoken` (cl100k, o200k) on texts with accents, Japanese, emoji, tabs, newlines and special tokens, and `packages/cell/test/browser.mjs` repeats the Qwen 2.5 cases in Chromium.

## Speed

Measured in Node 22 on one Apple M4 core (the same engine Chrome runs), 8 MB of wikitext, no whole-word table, by the project's benchmark ([report](../../bench/results/report-fair.md)):

| vocabulary | Cell (WebAssembly) | best other JavaScript/WebAssembly tokenizer | native Cell, one core |
|---|---:|---:|---:|
| GPT-2 | 29.0 MB/s | tiktoken-wasm 6.6 MB/s | 171 MB/s |
| cl100k | 34.7 MB/s | tiktoken-wasm 4.5 MB/s | 104 MB/s |
| o200k | 24.0 MB/s | tiktoken-wasm 4.0 MB/s | 119 MB/s |
| Qwen 2.5 | 27.2 MB/s | hf-js 1.2 MB/s | 136 MB/s |

In WebAssembly Cell runs at 0.17x to 0.33x of its native speed; the project's own target was 0.8x, so that goal was **missed**. Against native Hugging Face `tokenizers` and `tiktoken` (Python), native Cell is faster than `tiktoken` and between 0.66x and 0.84x of `tokenizers`' engine-only path on one core. Browser speeds were not measured. A short text takes microseconds; text with non-ASCII characters costs about 0.6 ms more per call in the current build.

## What is in the package

`dist/index.js` (the API above), `dist/engine/plasma-tok.js` (the engine's own wrapper, unchanged) and `dist/cell.wasm` (built from [Blood](https://github.com/anomalyco/blood) source), 0.73 MB unpacked, 0.26 MB packed.

Licence: [LICENSE](LICENSE) (MIT, Primitive 8). Third-party notices: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

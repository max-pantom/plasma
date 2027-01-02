<p align="center">
  <a href="https://pulse.primitive8.cc"><img src="docs/pulse-logo.gif" alt="Pulse" width="396"></a>
</p>

# Plasma

Language-model tools that run in the browser, with no server. Three npm packages come out of this repository:

| package | version | what it does | size (packed) |
|---|---|---|---|
| [`@primitive8/pulse`](packages/pulse) | `0.1.2` | Runs `qwen2` GGUF language models (`Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`) on the visitor's GPU (WebAssembly + WebGPU) and streams text. | ~2.3 MB, almost all of it the tokenizer file |
| [`@primitive8/cell`](packages/cell) | `1.0.2` | Turns text into token ids and back, in the browser and Node. Same ids as Hugging Face `tokenizers` and `tiktoken`. | ~0.26 MB |
| [`@primitive8/create-pulse`](packages/create-pulse) | `0.1.2` | Scaffolds a local Vite chat app in TypeScript: React, Vue, Svelte or plain (`npm create @primitive8/pulse@latest my-chat`). | ~3 KB |

Both engines are written in [Blood](https://github.com/anomalyco/blood) and compiled to WebAssembly, with a small JavaScript layer on top. Plasma is the whole stack: **Cell** (tokenizer), **Pulse** (browser inference engine), **Vein** (the WebGPU kernels) and **Capillary** (the thin JavaScript WebGPU bridge).

## Pulse in 10 lines

```sh
npm install @primitive8/pulse
# or scaffold a starter app:
npm create @primitive8/pulse@latest my-chat
```

```ts
import { Pulse } from "@primitive8/pulse";

if (Pulse.supported()) {
  // Short name, Hugging Face repo/file, plain GGUF URL, or a local File:
  // Put any qwen2 model from Hugging Face here:
  const ai = await Pulse.load("hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF", {
    worker: true,
    onProgress: (p) => console.log(p.stage, p.fraction),
  });
  const chat = ai.chat({ system: "You are brief." });   // history is kept for you
  for await (const word of chat.stream("My name is Zed.")) document.body.append(word);
  console.log(await chat.send("What is my name?").text());
}
```

The engine, the GPU kernels, and a fallback tokenizer file are inside the package: you pass a model name, `hf:owner/repo`, a GGUF URL, or a local file, not asset URLs. Pulse reads each model's own vocabulary straight from its GGUF header (including custom special tokens on fine-tunes such as DeepSeek-R1-Distill-Qwen), and only falls back to the bundled `tokenizer.json` if a GGUF has no embedded vocabulary. Weights download from Hugging Face on first use with resume and are cached in the browser. There are React hooks (`usePulseChat` for a whole chat, `usePulse` for the model), a Web Worker mode (`{ worker: true }`), cancellation, `Pulse.checkModel()`, saved-model management and TypeScript types. Read the [Pulse README](packages/pulse/README.md).

## Which language can use what

| | TypeScript, JavaScript | React | Python | Blood |
|---|---|---|---|---|
| **Pulse** (run a model) | `@primitive8/pulse` | `@primitive8/pulse/react` | no: it needs a browser with WebGPU | no: it needs a browser with WebGPU |
| **Cell** (tokens) | `@primitive8/cell` | `@primitive8/cell` | [`primitive8-cell`](packages/cell-python) | [`plasma-tok`](examples/blood) |

`plasma-tok` is the name of Cell's Blood package.

## Cell in 5 lines

```sh
npm install @primitive8/cell
```

```ts
import { Cell } from "@primitive8/cell";
const tok = await Cell.load("qwen2.5");          // gpt2, qwen2.5, gpt-4o, o200k, cl100k; or a URL, path or bytes
// Or read the exact vocabulary directly from any GGUF model header (local file, Blob, or HTTP Range URL):
const modelTok = await Cell.fromGGUF("./DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf");
tok.encode("Hello, world!");                     // Uint32Array [9707, 11, 1879, 0]
tok.count("Hello, world!");                      // 4
tok.decode([9707, 11, 1879, 0]);                 // "Hello, world!"
```

The same in Python ([README](packages/cell-python/README.md)):

```python
from primitive8_cell import Cell

tok = Cell.load("hf:Qwen/Qwen2.5-0.5B-Instruct")
tok.encode("Hello, world!")   # [9707, 11, 1879, 0]
```

And in Blood ([whole program](examples/blood/src/main.blood)):

```blood
let tokenizer: plasma_tok.Tokenizer = plasma_tok.load_tokenizer(file.view_of(), path)?
let packed: plasma_tok.Packed = tokenizer.pack()
let tok: plasma_tok.Tok = plasma_tok.Tok.from_packed(packed)?
let ids: Vec<u32> = tok.encode(std.bytes.of_str(text).view_of(), plasma_tok.Options.default(tok))?
```

No vocabulary is bundled: named vocabularies are downloaded and checked against a SHA-256, and `Cell.fromGGUF()` reads the vocabulary directly from a model's GGUF header without loading the weights. Read the [Cell README](packages/cell/README.md).

## Examples

- [`packages/create-pulse`](packages/create-pulse): starter template (`npm create @primitive8/pulse@latest my-chat`).
- [`examples/html/pulse.html`](examples/html/pulse.html) and [`examples/html/cell.html`](examples/html/cell.html): one file each, no build step.
- [`examples/vite`](examples/vite): a Vite + React chat in TypeScript, with `usePulseChat` and a live token count from Cell.
- [`examples/blood`](examples/blood): counts tokens with Cell in Blood.

## What works, and where

- **Needs:** a browser with WebGPU, on HTTPS or `localhost` (Pulse); any current browser or Node 18+ (Cell).
- **Models:** Pulse accepts the `qwen2` architecture in `Q4_0`, `Q8_0`, `F16`, `BF16`, or `F32` single-file GGUF format, loading each model's own vocabulary from its GGUF header (with bundled Qwen 2.5 `tokenizer.json` as fallback only when a GGUF has no embedded vocab). **Verified:** Qwen2.5-0.5B-Instruct (`Q4_0`), plus GGUF header tokenizer parity against Hugging Face `tokenizers` for Qwen2.5-0.5B and DeepSeek-R1-Distill-Qwen-1.5B. **Should work:** any other `qwen2` model in a supported format that fits GPU memory (`hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF`, Qwen2.5 Coder, DeepSeek-R1-Distill-Qwen, Qwen2.5 fine-tunes). **In this repository, coming to npm in `0.1.2`:** SmolLM and SmolLM2 135M and 360M Instruct (`llama` architecture, `Q4_0`), matching a reference on 20 prompts each. Wider Llama support and `Q4_K_M` K-quants are next.
- **Measured:** Chromium 158 on one Apple M4 MacBook. **Not tested:** Safari, Firefox, other GPUs, Windows, Linux, phones and tablets.
- **One request at a time** per loaded model. No server fallback: a browser without WebGPU cannot run Pulse (Cell still works).
- The page's Content Security Policy must allow `'wasm-unsafe-eval'` and `blob:` in `connect-src` ([details](packages/pulse/README.md#browser-support-and-limits)).

## Benchmarks

Pulse against WebLLM 0.2.89, both running Qwen2.5-0.5B-Instruct in 4-bit, one Apple M4, Chromium 158, 2026-12-27. **Provisional** (Low Power Mode was on and the machine was shared). Ratio is Pulse divided by WebLLM.

| measure | Pulse | WebLLM | ratio | |
|---|---:|---:|---:|---|
| decode, 128-token prompt | 136–140 tok/s | 77–81 tok/s | 1.68–1.82x | faster |
| decode, 512-token prompt | 128–129 tok/s | 68–70 tok/s | 1.86–1.89x | faster |
| prefill, 128 tokens | 1376–1539 tok/s | 1586–1608 tok/s | 0.87–0.96x | **slower** |
| prefill, 512 tokens | 1529–1587 tok/s | 1557–1579 tok/s | 0.97–1.02x | about level |
| time to first token, 128 tokens | 83–93 ms | 80–81 ms | 1.05–1.15x | **slower** |
| peak memory | 725 MB | 1258 MB | 0.58x | smaller |
| engine size, gzip | 0.30 MB | 3.05 MB | | smaller |
| weights downloaded | 284.2 MB | 278.0 MB | | **2% more** |

Cell in WebAssembly (Node 22, one core of the M4, 8 MB of text): 24 to 35 MB/s, 4x to 22x the other JavaScript/WebAssembly tokenizers measured, and 0.17x to 0.33x of Cell's own native speed (a 0.8x goal that was missed). Details, other vocabularies and the native comparison with `tokenizers` and `tiktoken`: [Cell README](packages/cell/README.md#speed), [report](bench/results/report-fair.md). The Pulse method and the misses: [step 2 report](docs/step-2-report.md).

## Build the packages

Needs Blood 0.0.23 and `wasm-ld` (`scripts/setup.sh` installs and checks them), Node 22.18+ and npm. The packages themselves run on Node 18+.

```sh
scripts/build-packages.sh          # builds both .wasm files, assembles packages/*/dist, packs build/packages/*.tgz
node --test packages/cell/test     # Cell against reference ids (needs network: downloads the vocabularies)
scripts/verify-packages.sh         # installs the tarballs into a clean Vite project and checks it, in Node and in WebGPU Chromium
```

The build is reproducible: a second run gives byte-identical tarballs (the script prints their SHA-256). `scripts/verify-packages.sh` needs the Playwright setup of the Step 2 benchmark (`bench/step2`, see [docs/engineering.md](docs/engineering.md)) and a local copy of the model.

## Repository

| folder | |
|---|---|
| `packages/` | the npm packages (`pulse`, `cell`, `create-pulse`): hand-written sources and tests (`dist/` is generated) |
| `examples/` | plain HTML pages and a Vite app |
| `plasma-tok/`, `plasma-tok-wasm/`, `plasma-tok-cli/` | Cell: the Blood library (`caps: []`), its WebAssembly exports and TypeScript wrapper, the command line tool |
| `pulse/`, `pulse-text/`, `pulse-wasm/`, `vein/` | Pulse: plan and model loading, chat template and sampling, WebAssembly exports and TypeScript, the WebGPU kernels and Capillary. `node scripts/build-ts.ts` writes the `.js` files that the benchmarks and demos load. |
| `docs/engineering.md` | how Plasma is built, tested and measured (the tokenizer CLI, Blood library, locked tests, benchmarks) |
| `bench/`, `tests/locked/` | the locked proof and benchmarks |

## Licence

MIT: [LICENSE](LICENSE). Copyright 2026 Primitive 8. The WebAssembly files include code compiled from Blood's standard library; the packages carry their third-party notices ([Pulse](packages/pulse/THIRD-PARTY-NOTICES.md), [Cell](packages/cell/THIRD-PARTY-NOTICES.md)). The Qwen 2.5 tokenizer file inside Pulse is Apache-2.0 (Alibaba Cloud). The model weights are not part of any package; Qwen2.5-0.5B-Instruct is Apache-2.0.

# Changelog

## Unreleased

- Changed: messages about unsupported formats no longer say that K-quants are next.

### @primitive8/pulse 0.1.2

- New: `generate` and `stream` take a JSON `schema`, and a finished answer matches it: the model can only pick tokens that keep it valid. It is returned as `result.object`, and works with the AI SDK's `Output.object()`.
- New: Pulse runs SmolLM and SmolLM2 models (`llama` architecture), including models trained from them. Other Llama models are refused with a clear message.
- New: SmolLM2 chats get its own default system prompt. Models whose chat template has none get none.

### @primitive8/create-pulse 0.1.2

- New: all four templates start with the chat from the Pulse site: streaming Markdown, Stop, Retry, New chat, a Models window, Settings and measured speed, with the model in a Web Worker.

### @primitive8/cell 1.0.2

- Fixed: Cell loads the vocabulary of `smollm` GGUF files (it was refused), and splits digits one by one as Hugging Face does.

### @primitive8/pulse 0.1.1

- New: `usePulseChat` for React, a whole chat in one hook. Components that ask for the same model share one copy.
- New: `@primitive8/pulse/vue`, and `@primitive8/pulse/chat` for Svelte, plain TypeScript and any other framework.
- New: `@primitive8/pulse/ai-sdk`, for the Vercel AI SDK 7: `streamText`, `generateText`, and `useChat` with no server. `ai` and `@ai-sdk/provider` are optional.
- Changed: a model from the store (`usePulse`, `usePulseChat`, `createModel`, `createChat`) now makes requests wait their turn, where a second one used to throw "already generating". A model loaded with `Pulse.load()` is unchanged.
- New: Hugging Face models by plain `owner/repo` name.
- Fixed: models larger than the biggest single GPU buffer (7B and up) were refused before loading.
- Fixed: `Q4_0_4_4` files were mistaken for `Q4_0`.
- Written in TypeScript. The published types now come from the source.

### @primitive8/cell 1.0.1

- New: `{ hfToken }` also works for `hf:` and URL vocabularies, not only GGUF files.
- Written in TypeScript.

### @primitive8/create-pulse 0.1.1

- New: Vue, Svelte and plain TypeScript templates next to React.
- New projects get a `.gitignore`, and the next steps name the package manager you used.

### primitive8-cell (Python)

- First version: Cell for Python, with the same token ids.

# @primitive8/create-pulse

Scaffold a local browser LLM chat app powered by [`@primitive8/pulse`](https://pulse.primitive8.cc) and WebGPU.

```sh
npm create @primitive8/pulse@latest my-chat                        # React + TypeScript
npm create @primitive8/pulse@latest my-chat -- --template vue      # or svelte, or vanilla (no framework)
cd my-chat
npm install
npm run dev
```

Open `http://localhost:5173`. WebGPU works on `localhost` without HTTPS, and models run locally on your GPU with no server.

You get a whole chat app: streaming answers with Markdown, Stop, Retry and New chat, a Models window, Settings that are kept in the browser, measured speed, and recovery from a GPU reset. The model runs in a Web Worker, and the app sends nothing anywhere: the only requests are for the model file.

## Change it

| file | |
|---|---|
| `src/config.ts` | app name and logo, models, default instructions, example prompts |
| `src/styles/chat.css` | colours and fonts are at the top |
| `src/core/` | what the chat does, with no framework in it. It is the same in all four templates. |
| `src/components/` (`src/ui/` in vanilla) | what is on screen |

The first model in `src/config.ts` is the default. A model's `source` can be the short name `qwen2.5-0.5b`, a Hugging Face repo or file (`hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF`), or the URL of a Qwen2.5, SmolLM or SmolLM2 GGUF file.

The fonts in `public/fonts/` are Geist, under the SIL Open Font License (`LICENSE-geist.txt`).

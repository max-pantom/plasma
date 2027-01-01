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

To use another model, change `MODEL` in `src/App.tsx`, `src/App.vue` or `src/App.svelte`, or paste its name into the page (vanilla). You can load a built-in short name (`qwen2.5-0.5b`), a Hugging Face repo or file (`hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF`), any `qwen2` GGUF URL, or a local `.gguf` file.

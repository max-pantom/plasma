// Any engine with the contract's API (the real one, or the mock).
export async function load({ engineUrl }) {
  const url = engineUrl || "/repo/pulse-wasm/js/pulse.js";
  const { load } = await import(url);
  const engine = await load({ wasmUrl: "/repo/build/step2/pulse.wasm", modelUrl: "/models/qwen2.5-0.5b-instruct-q4_0.gguf",
    tokenizerUrl: "/vocab/qwen2.5.tokenizer.json", kernelsUrl: "/repo/vein/kernels/manifest.json" });
  return {
    info: { ...engine.info(), engineUrl: url },
    async generate({ messages, maxTokens }, onToken) {
      const r = await engine.generate({ messages, maxTokens, temperature: 0, ignoreEos: true, onToken: () => onToken() });
      return { newTokens: r.ids.length, promptTokens: r.stats.promptTokens, text: r.text.slice(0, 160),
        self: { ttftMs: r.stats.ttftMs, decodeTps: r.stats.decodeTokensPerSec, prefillMs: r.stats.prefillMs, gpuBytes: engine.info().gpuBytes } };
    },
    unload: () => engine.unload(),
  };
}

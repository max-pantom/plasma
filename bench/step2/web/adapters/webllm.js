// WebLLM, its own prebuilt model record, files served from loopback instead of huggingface.co / GitHub.
import * as webllm from "@mlc-ai/web-llm";

const ID = "Qwen2.5-0.5B-Instruct-q4f16_1-MLC";

export async function load() {
  const record = webllm.prebuiltAppConfig.model_list.find((m) => m.model_id === ID);
  const lib = record.model_lib.split("/").pop();
  const appConfig = { ...webllm.prebuiltAppConfig, model_list: [{ ...record,
    model: `${location.origin}/models/d-webllm/${ID}/`, model_lib: `${location.origin}/models/d-webllm/libs/${lib}` }] };
  const engine = await webllm.CreateMLCEngine(ID, { appConfig, logLevel: "ERROR" });
  return {
    info: { model: ID, library: "@mlc-ai/web-llm 0.2.89", modelLib: lib, overrides: record.overrides },
    async generate({ messages, maxTokens }, onToken) {
      await engine.resetChat(); // no KV reuse between runs
      const stream = await engine.chat.completions.create({ messages, max_tokens: maxTokens, temperature: 0, ignore_eos: true,
        stream: true, stream_options: { include_usage: true } });
      let usage, text = "";
      for await (const chunk of stream) {
        const piece = chunk.choices[0]?.delta?.content;
        if (piece) { onToken(); text += piece; }
        if (chunk.usage) usage = chunk.usage;
      }
      const x = usage.extra || {};
      return { newTokens: usage.completion_tokens, promptTokens: usage.prompt_tokens, text: text.slice(0, 160),
        self: { ttftMs: x.time_to_first_token_s * 1000, decodeTps: x.decode_tokens_per_s, prefillTps: x.prefill_tokens_per_s } };
    },
    unload: () => engine.unload(),
  };
}

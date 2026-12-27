// Transformers.js on the WebGPU backend, dtype q4 (4-bit matmuls, fp32 everything else).
// Its usual fastest setting, q4f16, is NOT used: on WebGPU here (M4, Chromium 158) it emits garbage for this model,
// while the same file is correct on its wasm backend. See docs/step-2-bench.md.
import { AutoModelForCausalLM, AutoTokenizer, BaseStreamer, env } from "@huggingface/transformers";

const ID = "onnx-community/Qwen2.5-0.5B-Instruct";

export async function load() {
  env.allowLocalModels = false;
  env.remoteHost = `${location.origin}/models/d-transformersjs/`;
  env.remotePathTemplate = "{model}/";
  env.backends.onnx.wasm.wasmPaths = `${location.origin}/nm/onnxruntime-web/dist/`;
  const tokenizer = await AutoTokenizer.from_pretrained(ID);
  const model = await AutoModelForCausalLM.from_pretrained(ID, { device: "webgpu", dtype: "q4" });
  return {
    info: { model: ID, library: "@huggingface/transformers 4.3.2", dtype: "q4", device: "webgpu", ort: env.backends.onnx.versions?.web },
    async generate({ messages, maxTokens }, onToken) {
      const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
      let calls = 0, n = 0;
      const streamer = new (class extends BaseStreamer {
        put(v) { if (calls++) { n += v[0].length; onToken(); } } // first call is the prompt
        end() {}
      })();
      const out = await model.generate({ ...inputs, max_new_tokens: maxTokens, min_new_tokens: maxTokens, do_sample: false, streamer });
      const prompt = inputs.input_ids.dims.at(-1);
      const text = tokenizer.decode(Array.from(out.data.slice(prompt)));
      return { newTokens: n, promptTokens: prompt, text: text.slice(0, 160), self: null };
    },
    unload: () => model.dispose(),
  };
}

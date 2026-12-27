// Teacher-forced scoring of WebLLM's own model through its public LogitProcessor hook.
// processLogits runs on the raw logits, before logit_bias, penalties and temperature
// (web-llm 0.2.89, sampleFromRawLogits), so nothing below alters what is scored.
import * as webllm from "@mlc-ai/web-llm";

const ID = "Qwen2.5-0.5B-Instruct-q4f16_1-MLC";
const VOCAB = 151936;
// Every penalty and sampling knob neutral; the shipped config has repetition_penalty 1.1.
const NEUTRAL = { temperature: 0, top_p: 1, repetition_penalty: 1, frequency_penalty: 0, presence_penalty: 0 };
let engine, tokenizer, step = null, seen = [];

const processor = {
  processLogits(logits) {
    if (logits.length !== VOCAB) throw new Error("vocabulary size " + logits.length);
    const force = step?.(logits);
    if (force === undefined || force === null) return logits;
    const out = new Float32Array(VOCAB);
    out[force] = 100;
    return out;
  },
  processSampledToken(token) { seen.push(token); },
  resetState() {},
};

export async function load(score = true) {
  const record = webllm.prebuiltAppConfig.model_list.find((m) => m.model_id === ID);
  const lib = record.model_lib.split("/").pop();
  const appConfig = { ...webllm.prebuiltAppConfig, model_list: [{ ...record,
    model: `${location.origin}/models/d-webllm/${ID}/`, model_lib: `${location.origin}/models/d-webllm/libs/${lib}` }] };
  engine = await webllm.CreateMLCEngine(ID, { appConfig, logLevel: "ERROR",
    ...(score ? { logitProcessorRegistry: new Map([[ID, processor]]) } : {}) });
  tokenizer = engine.loadedModelIdToPipeline.get(ID).tokenizer; // the engine's own, to check round trips
}

const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const encode = (text) => Array.from(tokenizer.encode(text));
const decode = (ids) => tokenizer.decode(Int32Array.from(ids));

async function complete(prompt, promptTokens, options) {
  await engine.resetChat();
  seen = [];
  const r = await engine.completions.create({ prompt, ...NEUTRAL, ...options });
  if (r.usage.prompt_tokens !== promptTokens) throw new Error(`prompt tokens ${r.usage.prompt_tokens}, want ${promptTokens}`);
  return r;
}

function logSoftmax(logits) {
  let max = -Infinity, sum = 0, top = 0;
  for (let i = 0; i < VOCAB; i++) if (logits[i] > max) { max = logits[i]; top = i; } // first maximum
  for (let i = 0; i < VOCAB; i++) sum += Math.exp(logits[i] - max);
  return { shift: max + Math.log(sum), top };
}

// ids: 256 tokens. ids[128..255] are scored against A's saved logits (rows offset..offset+127).
export async function textBlock(ids, refUrl, offset) {
  const res = await fetch(refUrl, { headers: { Range: `bytes=${offset * VOCAB * 4}-${(offset + 128) * VOCAB * 4 - 1}` } });
  if (res.status !== 206) throw new Error("reference fetch " + res.status);
  const a = new Float32Array(await res.arrayBuffer());
  if (a.length !== 128 * VOCAB) throw new Error("short reference");

  let cut = 128;
  while (cut > 0 && !same(encode(decode(ids.slice(0, cut))), ids.slice(0, cut))) cut--;
  if (!cut) throw new Error("no prefix round-trips");

  const rows = [];
  let pos = cut;
  step = (w) => {
    const target = ids[pos];
    if (pos >= 128) {
      const ref = a.subarray((pos - 128) * VOCAB, (pos - 127) * VOCAB);
      const la = logSoftmax(ref), lw = logSoftmax(w);
      let kl = 0;
      for (let i = 0; i < VOCAB; i++) {
        const p = ref[i] - la.shift;
        kl += Math.exp(p) * (p - (w[i] - lw.shift));
      }
      rows.push([lw.shift - w[target], kl, la.top === lw.top ? 1 : 0, la.shift - ref[target]]);
    }
    pos++;
    return target;
  };
  await complete(decode(ids.slice(0, cut)), cut, { max_tokens: 256 - cut, ignore_eos: true });
  step = null;
  if (!same(seen, ids.slice(cut))) throw new Error("forced tokens were not taken");
  if (rows.length !== 128) throw new Error("scored " + rows.length);
  return { cut, rows };
}

export async function choice(ids, labels) {
  const text = decode(ids);
  if (!same(encode(text), ids)) throw new Error("ARC prompt does not round-trip");
  let best = -1, calls = 0;
  step = (w) => {
    calls++;
    let score = -Infinity;
    labels.forEach((id, i) => { if (w[id] > score) { best = i; score = w[id]; } });
    return null;
  };
  await complete(text, ids.length, { max_tokens: 1, ignore_eos: true });
  step = null;
  if (calls !== 1) throw new Error("calls " + calls);
  return best;
}

export async function chat(text, ids) {
  if (!same(encode(text), ids)) throw new Error("chat prompt does not tokenize to the shared ids");
  const r = await complete(text, ids.length, { max_tokens: 96 });
  const stop = r.choices[0].finish_reason;
  const out = stop === "stop" ? seen.slice(0, -1) : seen.slice(); // drop the end-of-generation token
  return { text: r.choices[0].text, stop, ids: out };
}

// Same request as bench/step2/web/adapters/webllm.js; `penalty` null keeps the shipped 1.1.
export async function speed(workload, penalty) {
  await engine.resetChat();
  const times = [];
  const stream = await engine.chat.completions.create({ messages: workload.messages, max_tokens: workload.maxTokens,
    temperature: 0, ignore_eos: true, stream: true, stream_options: { include_usage: true },
    ...(penalty === null ? {} : { repetition_penalty: penalty }) });
  let usage;
  for await (const chunk of stream) {
    if (chunk.choices[0]?.delta?.content) times.push(performance.now());
    if (chunk.usage) usage = chunk.usage;
  }
  if (usage.completion_tokens !== workload.maxTokens || usage.prompt_tokens !== workload.promptIds.length) throw new Error("wrong lengths");
  return { selfTps: usage.extra.decode_tokens_per_s, wallTps: ((usage.completion_tokens - 1) * 1000) / (times.at(-1) - times[0]), callbacks: times.length };
}

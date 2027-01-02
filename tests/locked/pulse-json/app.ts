// The page for the GPU checks: an app that uses schemas through the public API and the AI SDK.
import { Pulse } from "@primitive8/pulse";
import { pulse } from "@primitive8/pulse/ai-sdk";
import { Output, generateText, jsonSchema, streamText } from "ai";

const w = window as any;
const failed = (error: any) => ({ error: { name: error?.name ?? "", message: String(error?.message), text: error?.text, finishReason: error?.finishReason } });
const attempt = (run: () => Promise<any>) => run().catch(failed);
let model: ReturnType<typeof pulse>;

w.load = async (url: string) => { model = pulse(url, { tiedOutput: true, contextLength: 2048 }); await model.load(); };

w.cases = async (list: [string, object][]) => {
  const ai = await model.load();
  const out = [];
  for (const [prompt, schema] of list) {
    out.push(await attempt(async () => {
      const r = await ai.generate(prompt, { schema: schema as any });
      return { text: r.text, object: r.object, finishReason: r.finishReason };
    }));
  }
  return out;
};

w.features = async (url: string, person: any, list: any) => {
  const ai = await model.load();
  const prompt = "Invent a person.";
  const first = await attempt(async () => { const r = await ai.generate(prompt, { schema: person }); return { text: r.text, object: r.object, finishReason: r.finishReason, promptTokens: r.stats.promptTokens }; });
  const truncated = await attempt(async () => ({ returned: await ai.generate(prompt, { schema: person, maxTokens: 5 }) }));
  const truncatedStream = await attempt(async () => {
    const s = ai.stream(prompt, { schema: person, maxTokens: 5 });
    let pieces = "";
    try { for await (const piece of s) pieces += piece; } catch (error) { return { pieces, ...failed(error) }; }
    return { pieces, returned: true };
  });
  const stream = await attempt(async () => {
    const s = ai.stream(prompt, { schema: person });
    const pieces = [];
    for await (const piece of s) pieces.push(piece);
    const r = await s.result;
    return { pieces: pieces.length, joined: pieces.join(""), text: r.text, object: r.object };
  });
  const sampled = await attempt(async () => {
    const out = [];
    for (const seed of [1, 2, 3, 4, 5, 6, 1]) out.push((await ai.generate(prompt, { schema: person, temperature: 1.2, topK: 30, topP: 0.95, seed })).text);
    return { out };
  });
  const noPrompt = await attempt(async () => { const r = await ai.generate(prompt, { schema: person, addSchemaToPrompt: false }); return { text: r.text, promptTokens: r.stats.promptTokens, object: r.object }; });
  const unsupported = await attempt(async () => ({ returned: await ai.generate(prompt, { schema: { type: "object", properties: { email: { type: "string", pattern: "a" } } } }) }));
  const afterError = await attempt(async () => ({ text: (await ai.generate("Say OK.", { maxTokens: 4 })).text }));
  const abort = await attempt(async () => {
    const s = ai.stream("Plan a long trip.", { schema: list, maxTokens: 300 });
    let n = 0;
    for await (const _ of s) if (++n === 6) s.abort();
    const r = await s.result;
    return { finishReason: r.finishReason, object: r.object, text: r.text };
  });
  const chat = await attempt(async () => {
    const c = ai.chat();
    const r = await c.send(prompt, { schema: person }).result;
    return { object: r.object, messages: c.messages.length, last: c.messages.at(-1)!.content, text: r.text };
  });
  const output = () => Output.object({ schema: jsonSchema(person) });
  const sdkObject = await attempt(async () => { const r = await generateText({ model, prompt, output: output() }); return { object: r.output, warnings: r.warnings?.length, text: r.text }; });
  const sdkStream = await attempt(async () => {
    const s = streamText({ model, prompt, output: output() });
    let partials = 0;
    for await (const _ of s.partialOutputStream) partials++;
    return { object: await s.output, partials };
  });
  const sdkJson = await attempt(async () => ({ object: (await generateText({ model, prompt: "Give a small JSON object describing a cat.", output: Output.json() })).output }));
  const sdkLength = await attempt(async () => { const r = await generateText({ model, prompt, output: output(), maxOutputTokens: 5, maxRetries: 0 }); return { returned: r.output }; });
  const worker = await attempt(async () => {
    const other = pulse(url, { tiedOutput: true, contextLength: 2048, worker: true });
    const inWorker = await other.load();
    const r = await inWorker.generate(prompt, { schema: person });
    const bad = await attempt(() => inWorker.generate(prompt, { schema: { type: "string", pattern: "a" } }));
    const cut = await attempt(() => inWorker.generate(prompt, { schema: person, maxTokens: 5 }));
    other.dispose();
    return { text: r.text, object: r.object, bad, cut };
  });
  return { first, truncated, truncatedStream, stream, sampled, noPrompt, unsupported, afterError, abort, chat, sdkObject, sdkStream, sdkJson, sdkLength, worker };
};

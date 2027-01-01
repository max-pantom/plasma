// The provider against the real `ai` package, with a fake Pulse model in place of the GPU. node checks.mjs RESULTS
import fs from "node:fs";
import { DirectChatTransport, ToolLoopAgent, generateText, streamText, tool, jsonSchema } from "ai";

globalThis.AI_SDK_LOG_WARNINGS = false;
const [results] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const assert = (ok, what) => { if (!ok) throw new Error(what); };
const equal = (a, b, what) => assert(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`);
const rejects = async (promise) => { try { await promise; } catch (error) { return error; } throw new Error("did not throw"); };

// A stand-in with the same contract as a PulseModel: one generation at a time, a Stream of text pieces, abort through a signal.
function fake({ pieces = ["Hel", "lo", " there"], finishReason = "stop", delay = 5, fail = 0 } = {}) {
  const calls = [];
  let active = false, failures = fail;
  const ai = {
    model: "fake", name: "Fake", disposed: false, lost: new Promise(() => {}), info: () => ({}),
    calls,
    stream(messages, options = {}) {
      if (active) throw new Error("Pulse is already generating");
      active = true;
      const call = { messages: structuredClone(messages), options, aborted: false };
      calls.push(call);
      const controller = new AbortController();
      const abort = () => controller.abort();
      if (options.signal?.aborted) abort();
      else options.signal?.addEventListener("abort", abort, { once: true });
      const queue = [];
      let finished = false, failure = null, wake = null;
      const notify = () => { wake?.(); wake = null; };
      const result = (async () => {
        let text = "", n = 0;
        try {
          await sleep(delay);
          if (failures > 0) { failures--; throw new Error("engine exploded"); }
          for (const piece of pieces) {
            if (controller.signal.aborted) break;
            queue.push(piece); text += piece; n++; notify();
            await sleep(delay);
          }
          call.aborted = controller.signal.aborted;
          return { text, finishReason: call.aborted ? "abort" : finishReason, stats: { reusedTokens: 3, promptTokens: 7, newTokens: n, tokenizeMs: 1, prefillMs: 2, ttftMs: 3, decodeMs: 4, decodeTokensPerSec: 5 } };
        } finally { active = false; }
      })();
      result.then(() => { finished = true; notify(); }, (error) => { finished = true; failure = error; notify(); });
      return {
        result, text: () => result.then((r) => r.text), abort,
        [Symbol.asyncIterator]() { return this; },
        async next() {
          for (;;) {
            if (queue.length) return { value: queue.shift(), done: false };
            if (failure) { const e = failure; failure = null; throw e; }
            if (finished) return { value: undefined, done: true };
            await new Promise((r) => { wake = r; });
          }
        },
        async return() { abort(); await result.catch(() => {}); return { value: undefined, done: true }; },
      };
    },
    generate(messages, options) { return this.stream(messages, options).result; },
    dispose() { this.disposed = true; },
    unload() { this.disposed = true; },
  };
  return ai;
}

let pulse, loadError;
try { ({ pulse } = await import("@primitive8/pulse/ai-sdk")); } catch (error) { loadError = error; }

async function check(name, body) {
  let timer;
  try {
    if (loadError) throw loadError;
    await Promise.race([body(), new Promise((_, reject) => { timer = setTimeout(() => reject(new Error("timed out")), 5000); })]);
    console.log(`ok   ${name}`);
    fs.appendFileSync(results, JSON.stringify({ name, ok: true }) + "\n");
  } catch (error) {
    console.log(`FAIL ${name}: ${String(error?.message).split("\n")[0].slice(0, 200)}`);
    fs.appendFileSync(results, JSON.stringify({ name, ok: false }) + "\n");
  } finally { clearTimeout(timer); }
}

const options = (more = {}) => ({ prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }], ...more });
const drain = async (stream) => { const parts = []; for await (const part of stream) parts.push(part); return parts; };

await check("export", () => assert(typeof pulse === "function", "no pulse export"));
await check("model-shape", () => {
  const model = pulse(fake());
  equal([model.specificationVersion, model.provider, model.modelId], ["v4", "pulse", "fake"], "shape");
  assert(typeof model.doGenerate === "function" && typeof model.doStream === "function" && typeof model.load === "function" && typeof model.dispose === "function", "methods");
  equal([pulse().modelId, pulse("qwen2.5-0.5b").modelId], ["qwen2.5-0.5b", "qwen2.5-0.5b"], "names");
});
await check("lazy", async () => {
  const ai = fake(), model = pulse(ai);
  pulse("qwen2.5-0.5b"); pulse("hf:owner/repo");
  await sleep(20);
  equal(ai.calls.length, 0, "calls");
  assert(await model.load() === ai, "load() gives the model back");
});
await check("no-webgpu", async () => {
  const error = await rejects(generateText({ model: pulse("qwen2.5-0.5b"), prompt: "hi", maxRetries: 0 }));
  assert(/webgpu/i.test(error.message), error.message);
});
await check("generate", async () => {
  const r = await generateText({ model: pulse(fake()), prompt: "hi" });
  equal([r.text, r.finishReason], ["Hello there", "stop"], "result");
});
await check("length", async () => {
  const r = await generateText({ model: pulse(fake({ finishReason: "length" })), prompt: "hi" });
  equal(r.finishReason, "length", "generate");
  const s = streamText({ model: pulse(fake({ finishReason: "length" })), prompt: "hi" });
  equal(await s.finishReason, "length", "stream");
});
await check("stream", async () => {
  const s = streamText({ model: pulse(fake({ delay: 10 })), prompt: "hi" });
  const got = [];
  for await (const piece of s.textStream) got.push(piece);
  assert(got.length >= 2, "arrived in one piece");
  equal([got.join(""), await s.text, await s.finishReason], ["Hello there", "Hello there", "stop"], "result");
});
await check("usage", async () => {
  for (const r of [await generateText({ model: pulse(fake()), prompt: "hi" }), await (async () => {
    const s = streamText({ model: pulse(fake()), prompt: "hi" });
    return { usage: await s.usage };
  })()]) {
    const u = r.usage;
    equal([u.inputTokens, u.inputTokenDetails.cacheReadTokens, u.inputTokenDetails.noCacheTokens, u.outputTokens, u.totalTokens], [7, 3, 4, 3, 10], "usage");
  }
});
await check("metadata", async () => {
  const r = await generateText({ model: pulse(fake()), prompt: "hi" });
  equal([r.providerMetadata.pulse.newTokens, r.providerMetadata.pulse.ttftMs], [3, 3], "generate");
  const s = streamText({ model: pulse(fake()), prompt: "hi" });
  equal((await s.providerMetadata).pulse.newTokens, 3, "stream");
});
await check("part-order", async () => {
  const { stream } = await pulse(fake()).doStream(options({ presencePenalty: 1 }));
  const parts = await drain(stream);
  const types = parts.map((p) => p.type).filter((t) => t !== "response-metadata");
  equal([types[0], types[1], types.at(-2), types.at(-1)], ["stream-start", "text-start", "text-end", "finish"], "order");
  assert(types.slice(2, -2).every((t) => t === "text-delta") && types.length >= 5, types.join());
  equal(parts[0].warnings.length, 1, "warnings in stream-start");
  equal(parts.filter((p) => p.type === "text-delta").map((p) => p.delta).join(""), "Hello there", "deltas");
  assert(new Set(parts.filter((p) => p.type.startsWith("text-")).map((p) => p.id)).size === 1, "one text id");
});
await check("settings", async () => {
  const ai = fake();
  await generateText({ model: pulse(ai), prompt: "hi", maxOutputTokens: 11, temperature: 0.5, topP: 0.9, topK: 12, seed: 99 });
  const s = streamText({ model: pulse(ai), prompt: "hi", maxOutputTokens: 11, temperature: 0.5, topP: 0.9, topK: 12, seed: 99 });
  await s.text;
  for (const { options } of ai.calls) equal([options.maxTokens, options.temperature, options.topP, options.topK, options.seed], [11, 0.5, 0.9, 12, 99], "passed on");
});
await check("defaults", async () => {
  const ai = fake();
  const r = await generateText({ model: pulse(ai), prompt: "hi" });
  equal(r.warnings, [], "warnings");
  const o = ai.calls[0].options;
  assert(!o.temperature && [undefined, 512].includes(o.maxTokens), JSON.stringify(o));
});
await check("warnings", async () => {
  const one = async (more) => (await generateText({ model: pulse(fake()), prompt: "hi", ...more })).warnings;
  for (const [feature, more] of [
    ["presencePenalty", { presencePenalty: 0.5 }], ["frequencyPenalty", { frequencyPenalty: 0.5 }], ["stopSequences", { stopSequences: ["x"] }],
    ["tools", { tools: { t: tool({ inputSchema: jsonSchema({ type: "object", properties: {} }) }) } }],
  ]) {
    const warnings = await one(more);
    equal(warnings.map((w) => w.type), ["unsupported"], feature);
    assert(warnings[0].feature.toLowerCase().includes(feature.toLowerCase()), `${feature}: ${warnings[0].feature}`);
  }
  const s = streamText({ model: pulse(fake()), prompt: "hi", frequencyPenalty: 1, presencePenalty: 1 });
  equal((await s.warnings).length, 2, "stream");
});
await check("reasoning", async () => {
  const run = async (reasoning) => (await pulse(fake()).doGenerate(options({ reasoning }))).warnings.length;
  equal([await run("high"), await run("none"), await run("provider-default")], [1, 0, 0], "reasoning");
});
await check("messages", async () => {
  const ai = fake();
  await generateText({
    model: pulse(ai), system: "be brief",
    messages: [
      { role: "user", content: [{ type: "text", text: "a " }, { type: "text", text: "b" }] },
      { role: "assistant", content: [{ type: "reasoning", text: "hidden" }, { type: "text", text: "c" }] },
      { role: "user", content: "d" },
    ],
  });
  equal(ai.calls[0].messages, [
    { role: "system", content: "be brief" }, { role: "user", content: "a b" }, { role: "assistant", content: "c" }, { role: "user", content: "d" },
  ], "messages");
});
await check("unsupported-parts", async () => {
  const ai = fake(), model = pulse(ai);
  const png = new Uint8Array([137, 80, 78, 71]);
  for (const prompt of [
    [{ role: "user", content: [{ type: "file", mediaType: "image/png", data: { type: "data", data: png } }] }],
    [{ role: "assistant", content: [{ type: "tool-call", toolCallId: "1", toolName: "t", input: {} }] }],
    [{ role: "tool", content: [{ type: "tool-result", toolCallId: "1", toolName: "t", output: { type: "text", value: "x" } }] }],
  ]) {
    for (const run of [() => model.doGenerate({ prompt }), () => model.doStream({ prompt }).then((r) => drain(r.stream))]) {
      const error = await rejects(run());
      equal(error.name, "AI_UnsupportedFunctionalityError", "error name");
    }
  }
  equal(ai.calls.length, 0, "the engine was not called");
});
await check("abort-stream", async () => {
  const ai = fake({ delay: 20, pieces: Array(50).fill("x") }), controller = new AbortController();
  const s = streamText({ model: pulse(ai), prompt: "hi", abortSignal: controller.signal, onError() {} });
  const types = [];
  for await (const part of s.fullStream) { types.push(part.type); if (part.type === "text-delta") controller.abort(); }
  assert(types.includes("abort") && !types.includes("error"), types.join());
  await sleep(60);
  equal(ai.calls[0].aborted, true, "engine stopped");
});
await check("abort-generate", async () => {
  const ai = fake({ delay: 20, pieces: Array(50).fill("x") }), controller = new AbortController();
  const p = pulse(ai).doGenerate(options({ abortSignal: controller.signal }));
  setTimeout(() => controller.abort(), 60);
  equal((await rejects(p)).name, "AbortError", "error");
  await sleep(40);
  equal(ai.calls[0].aborted, true, "engine stopped");
});
await check("abort-before", async () => {
  const ai = fake(), controller = new AbortController();
  controller.abort();
  equal((await rejects(pulse(ai).doGenerate(options({ abortSignal: controller.signal })))).name, "AbortError", "generate");
  equal((await rejects(pulse(ai).doStream(options({ abortSignal: controller.signal })).then((r) => drain(r.stream)))).name, "AbortError", "stream");
  equal(ai.calls.length, 0, "the engine was not called");
});
await check("cancel-stream", async () => {
  const ai = fake({ delay: 20, pieces: Array(50).fill("x") });
  const { stream } = await pulse(ai).doStream(options());
  const reader = stream.getReader();
  for (;;) if ((await reader.read()).value.type === "text-delta") break;
  await reader.cancel();
  await sleep(60);
  equal(ai.calls[0].aborted, true, "engine stopped");
});
await check("errors", async () => {
  const error = await rejects(generateText({ model: pulse(fake({ fail: 1 })), prompt: "hi", maxRetries: 0 }));
  assert(/engine exploded/.test(error.message), error.message);
  const s = streamText({ model: pulse(fake({ fail: 1 })), prompt: "hi", maxRetries: 0, onError() {} });
  const parts = await drain(s.fullStream);
  assert(parts.some((p) => p.type === "error" && /engine exploded/.test(p.error.message)), parts.map((p) => p.type).join());
});
await check("queue", async () => {
  const ai = fake({ delay: 10 });
  // Two provider objects for one engine must take turns too.
  const a = streamText({ model: pulse(ai), prompt: "one" }), b = generateText({ model: pulse(ai), prompt: "two" }), c = streamText({ model: pulse(ai), prompt: "three" });
  equal([await a.text, (await b).text, await c.text], ["Hello there", "Hello there", "Hello there"], "texts");
  equal(ai.calls.length, 3, "calls");
});
await check("queue-abort", async () => {
  const ai = fake({ delay: 30 }), model = pulse(ai), controller = new AbortController();
  const first = generateText({ model, prompt: "one" });
  await sleep(10);
  const second = model.doGenerate(options({ abortSignal: controller.signal }));
  const started = performance.now();
  setTimeout(() => controller.abort(), 10);
  equal((await rejects(second)).name, "AbortError", "queued call");
  assert(performance.now() - started < 80, "the abort waited for the running call");
  equal((await first).text, "Hello there", "running call");
  equal([ai.calls.length, ai.calls[0].aborted], [1, false], "engine");
  equal((await generateText({ model, prompt: "three" })).text, "Hello there", "next call");
});
await check("queue-after-error", async () => {
  const model = pulse(fake({ fail: 1 }));
  const first = model.doGenerate(options()), second = model.doGenerate(options());
  await rejects(first);
  equal((await second).content.map((p) => p.text).join(""), "Hello there", "second");
});
await check("direct-chat", async () => {
  const transport = new DirectChatTransport({ agent: new ToolLoopAgent({ model: pulse(fake()) }) });
  const chunks = await drain(await transport.sendMessages({ messages: [{ id: "1", role: "user", parts: [{ type: "text", text: "yo" }] }], trigger: "submit-message", chatId: "c" }));
  equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Hello there", "deltas");
  assert(chunks.at(-1).type === "finish" && !chunks.some((c) => c.type === "error"), chunks.map((c) => c.type).join());
});
process.exit(0);

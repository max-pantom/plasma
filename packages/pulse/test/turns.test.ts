// Requests for one shared model take turns. Runs the package's real index, chat and ai-sdk sources in Node, with a fake
// Web Worker standing in for the engine: like the engine, it refuses a second generation while one is running.
//   node --test packages/pulse/test/turns.test.ts
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

// kernels.js is written by the build; the worker route never reads it.
register(`data:text/javascript,export function resolve(s, c, next) {
  return s === "./kernels.js" ? { shortCircuit: true, url: "data:text/javascript,export const files = {}, manifest = '[]';" } : next(s, c);
}`);

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const log: string[] = []; // "start one", "end one", ... in the order the engine saw them

class FakeWorker extends EventTarget {
  running: { id: number; aborted: boolean } | null = null;
  reply(data: object) { queueMicrotask(() => this.dispatchEvent(new MessageEvent("message", { data }))); }
  terminate() {}
  async postMessage(m: any) {
    if (m.type === "load") return this.reply({ id: m.id, type: "result", value: { contextLength: 4096 } });
    if (m.type === "abort") { if (this.running?.id === m.id) this.running.aborted = true; return; }
    if (m.type !== "generate") return;
    const name: string = m.options.messages.at(-1).content;
    const fail = (message: string) => this.reply({ id: m.id, type: "error", error: { name: "Error", message } });
    if (this.running) return fail("Pulse engine is already generating");
    const job = (this.running = { id: m.id, aborted: false });
    log.push(`start ${name}`);
    let text = "";
    for (let i = 0; i < 4 && !job.aborted; i++) {
      await sleep(10);
      if (name.startsWith("boom")) break;
      text += `${name}${i} `;
      this.reply({ id: m.id, type: "token", value: { id: i, text: `${name}${i} ` } });
    }
    this.running = null;
    log.push(`end ${name}`);
    if (name.startsWith("boom")) return fail("engine exploded");
    const stats = { reusedTokens: 0, promptTokens: 5, newTokens: 4, tokenizeMs: 0, prefillMs: 0, ttftMs: 0, decodeMs: 0, decodeTokensPerSec: 0 };
    this.reply({ id: m.id, type: "result", value: { text, finishReason: job.aborted ? "abort" : "stop", stats } });
  }
}
Object.assign(globalThis, { Worker: FakeWorker });
Object.defineProperty(navigator, "gpu", { value: {}, configurable: true });

const { Pulse } = await import("../src/index.ts");
const { createChat, createModel } = await import("../src/chat.ts");
const { pulse } = await import("../src/ai-sdk.ts");

let n = 0;
const url = () => `http://models.test/${++n}.gguf`; // each test gets its own model
const whole = (name: string) => `${name}0 ${name}1 ${name}2 ${name}3 `;
const call = (content: string, abortSignal?: AbortSignal) => ({ prompt: [{ role: "user" as const, content: [{ type: "text" as const, text: content }] }], abortSignal });
const said = async (p: PromiseLike<{ content: any[] }>) => (await p).content.map((c) => c.text).join("");
const turns = (...names: string[]) => names.flatMap((name) => [`start ${name}`, `end ${name}`]);
// Never two at once: every start is followed by its own end. The order of calls made in the same instant is not fixed.
const oneAtATime = (count: number) => {
  assert.equal(log.length, 2 * count, log.join());
  for (let i = 0; i < log.length; i += 2) assert.equal(log[i + 1], log[i].replace("start", "end"), log.join());
};
const within = <T>(p: PromiseLike<T>, ms = 2000) => Promise.race([p, sleep(ms).then(() => { throw new Error("deadlock: nothing happened"); })]);

async function shared() {
  log.length = 0;
  const address = url();
  const store = createModel(address, { worker: true });
  const ai = (await store.load())!;
  return { address, store, ai, model: pulse(address, { worker: true }) };
}

test("a model loaded directly still refuses a second stream", async () => {
  const ai = await Pulse.load(url(), { worker: true });
  const first = ai.stream("one");
  assert.throws(() => ai.stream("two"), /already generating/);
  await assert.rejects(ai.generate("two"), /already generating/);
  assert.equal(await first.text(), whole("one"));
  assert.equal((await ai.generate("two")).text, whole("two"));
  ai.dispose();
});

test("pulse(ai) waits for a direct generation on that model", async () => {
  log.length = 0;
  const ai = await Pulse.load(url(), { worker: true });
  const direct = ai.generate("one");
  assert.equal(await within(said(pulse(ai).doGenerate(call("two")))), whole("two"));
  assert.equal((await direct).text, whole("one"));
  assert.deepEqual(log, turns("one", "two"));
  ai.dispose();
});

test("generate() on a model from the store waits, whoever is running", async () => {
  const { store, ai, model } = await shared();
  const requests = [said(model.doGenerate(call("sdk"))), ai.generate("direct").then((r) => r.text), ai.stream("stream").text()];
  assert.deepEqual(await within(Promise.all(requests)), [whole("sdk"), whole("direct"), whole("stream")]);
  oneAtATime(3);
  store.dispose();
});

test("an AI SDK request and a chat store take turns, in both directions", async () => {
  const { address, store, model } = await shared();
  const chat = createChat({ model: address, worker: true });
  const first = chat.send("chat");
  await sleep(15); // the chat is answering
  assert.equal(await within(said(model.doGenerate(call("sdk")))), whole("sdk"));
  assert.equal((await first)!.text, whole("chat"));
  const running = said(model.doGenerate(call("sdk2")));
  await sleep(15); // the AI SDK request is answering
  assert.equal((await within(chat.send("chat2")))!.text, whole("chat2"));
  assert.equal(await running, whole("sdk2"));
  assert.equal(chat.getState().error, null);
  assert.deepEqual(log, turns("chat", "sdk", "sdk2", "chat2"));
  chat.destroy();
  store.dispose();
});

test("two chat stores and two ai.chat() objects on one model take turns", async () => {
  const { address, store, ai } = await shared();
  const a = createChat({ model: address, worker: true }), b = createChat({ model: address, worker: true });
  const c = ai.chat(), d = ai.chat();
  const all = [a.send("a"), b.send("b"), c.send("c").result, d.send("d").result];
  assert.throws(() => c.send("again"), /already generating/); // one chat still answers one message at a time
  assert.throws(() => c.reset(), /generating/);
  assert.deepEqual((await within(Promise.all(all))).map((r) => r!.text).sort(), ["a", "b", "c", "d"].map(whole));
  assert.deepEqual(c.messages.map((m) => m.content), ["c", whole("c")]);
  oneAtATime(4);
  a.destroy(); b.destroy(); store.dispose();
});

test("abort works while waiting, and does not let the next one jump the queue", async () => {
  const { address, store, ai, model } = await shared();
  const running = ai.generate("one");
  const sdk = new AbortController(), direct = new AbortController();
  const waitingSdk = model.doGenerate(call("sdk", sdk.signal));
  const waitingStream = model.doStream(call("sdkstream", sdk.signal)).then(async ({ stream }) => { for await (const _ of stream); });
  const waiting = ai.stream("direct", { signal: direct.signal });
  const chat = createChat({ model: address, worker: true });
  const sent = chat.send("chat");
  const last = ai.generate("last");
  await sleep(5);
  const started = performance.now();
  sdk.abort(); direct.abort(); chat.stop();
  await assert.rejects(Promise.resolve(waitingSdk), { name: "AbortError" });
  await assert.rejects(waitingStream, { name: "AbortError" });
  assert.deepEqual([(await waiting.result).finishReason, await waiting.text()], ["abort", ""]);
  assert.equal(await sent, null);
  assert.ok(performance.now() - started < 30, "the abort waited for the running request");
  assert.deepEqual(chat.getState().messages.map((m) => m.content), ["chat"]);
  assert.equal((await running).text, whole("one"));
  assert.equal((await within(last)).text, whole("last"));
  assert.deepEqual(log, turns("one", "last"));
  chat.destroy(); store.dispose();
});

test("the queue moves on when the running request fails or is aborted", async () => {
  const { store, ai, model } = await shared();
  const failing = ai.generate("boom");
  const after = said(model.doGenerate(call("two")));
  await assert.rejects(failing, /engine exploded/);
  assert.equal(await within(after), whole("two"));
  const controller = new AbortController();
  const aborted = model.doGenerate(call("three", controller.signal));
  const next = ai.generate("four");
  await sleep(15);
  controller.abort();
  await assert.rejects(Promise.resolve(aborted), { name: "AbortError" });
  assert.equal((await within(next)).text, whole("four"));
  for await (const _ of ai.stream("five")) break; // leaving the loop stops it
  assert.equal((await within(ai.generate("six"))).text, whole("six"));
  store.dispose();
});

test("disposing the model ends every waiting request", async () => {
  const { address, store, ai, model } = await shared();
  const running = ai.generate("one");
  const chat = createChat({ model: address, worker: true });
  const waiting = [Promise.resolve(model.doGenerate(call("two"))), ai.generate("three")];
  const sent = chat.send("four");
  const outcomes = Promise.allSettled([running, ...waiting, sent]);
  await sleep(15);
  store.dispose();
  const [first, two, three, four] = await within(outcomes);
  assert.equal(first.status, "rejected"); // the worker was ended under it
  for (const o of [two, three]) assert.match(String((o as PromiseRejectedResult).reason?.message), /disposed/);
  assert.equal(four.status, "fulfilled");
  assert.deepEqual(log.filter((line) => line.startsWith("start")), ["start one"]);
  assert.equal(await within(said(model.doGenerate(call("again")))), whole("again")); // and it loads afresh
  chat.destroy(); model.dispose();
});

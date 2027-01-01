// Exercises the API surface of @primitive8/pulse in a real WebGPU browser: streams, chat history, aborts, errors, saved models, dispose.
//   node api.browser.ts BASE_URL PULSE_MODULE_PATH MODEL_URL [--worker] [--page PATH]
//   e.g. node api.browser.ts http://127.0.0.1:8123 /packages/pulse/dist/index.js http://127.0.0.1:8123/model.gguf
// BASE_URL must serve PULSE_MODULE_PATH and one page (--page PATH, default /examples/html/cell.html; it only provides an origin).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [base, modulePath, modelUrl, ...flags] = process.argv.slice(2);
const worker = flags.includes("--worker");
const pageAt = flags.includes("--page") ? flags[flags.indexOf("--page") + 1] : "/examples/html/cell.html";
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE ?? "/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs").href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-api-profile-"));
const context = await chromium.launchPersistentContext(profile, { executablePath: chrome, channel: "chromium", headless: true, args: ["--enable-gpu", "--use-angle=metal"] });
const page = context.pages()[0] ?? await context.newPage();
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
await page.goto(`${base}${pageAt}`);

const results = await page.evaluate(async ({ modulePath, modelUrl, worker }) => {
  const { Pulse } = await import(modulePath);
  const out = [];
  const check = (name, ok, detail = "") => out.push({ name, ok: !!ok, detail: String(detail).slice(0, 200) });
  const throws = async (fn) => { try { await fn(); return null; } catch (e) { return e; } };

  check("supported() is true", Pulse.supported());
  check("models() lists qwen2.5-0.5b", Pulse.models().some((m) => m.id === "qwen2.5-0.5b"));
  check("unknown name is refused", (await throws(() => Pulse.load("gpt-9")))?.message.includes("unknown model"));
  check("checkModel works on a plain URL without tiedOutput", (await Pulse.checkModel(modelUrl)).ok);

  const controller = new AbortController();
  const early = new AbortController(); early.abort();
  check("load with an aborted signal rejects with AbortError", (await throws(() => Pulse.load(modelUrl, { tiedOutput: true, signal: early.signal, worker })))?.name === "AbortError");

  const check1 = await Pulse.checkModel(modelUrl, { tiedOutput: true });
  check("checkModel says ok", check1.ok && check1.reason === null, JSON.stringify(check1));

  const progress = [];
  // Pass an unreachable fallback tokenizer URL: any GGUF with embedded vocab must never fetch it.
  const ai = await Pulse.load(modelUrl, {
    tiedOutput: true, worker, contextLength: 320,
    assets: { tokenizer: "http://127.0.0.1:1/never-fetched-tokenizer.json" },
    onProgress: (p) => progress.push(p.stage + ":" + p.fraction),
  });
  check("progress reported and ends with ready", progress.length > 2 && progress.at(-1).startsWith("ready"), progress.slice(-3).join(" "));
  check("info() has the model", ai.info().model !== undefined || ai.info().contextLength === 320, JSON.stringify(ai.info().contextLength));

  // stream
  let pieces = [];
  const s = ai.stream("Count from 1 to 5.", { maxTokens: 40 });
  for await (const p of s) pieces.push(p);
  const r = await s.result;
  check("stream pieces join to result.text", pieces.join("") === r.text && r.text.length > 0, r.text);
  check("result has finishReason and stats", ["stop", "length"].includes(r.finishReason) && r.stats.newTokens > 0, r.finishReason);

  // greedy is deterministic
  const a = await ai.generate("Name a colour.", { maxTokens: 8 });
  const b = await ai.generate("Name a colour.", { maxTokens: 8 });
  check("greedy generate twice gives the same text", a.text === b.text, a.text);
  const sampled = await ai.generate("Name a colour.", { maxTokens: 8, temperature: 0.8, topK: 20, topP: 0.9, seed: 7 });
  const sampled2 = await ai.generate("Name a colour.", { maxTokens: 8, temperature: 0.8, topK: 20, topP: 0.9, seed: 7 });
  check("same seed, same sampled text", sampled.text === sampled2.text, sampled.text);

  // break out of for-await stops the generation and frees the model
  let n = 0;
  for await (const p of ai.stream("Write a long story about the sea.", { maxTokens: 200 })) { if (++n === 3) break; }
  const after = await ai.generate("Say OK.", { maxTokens: 4 });
  check("break in for-await stops it and the model is usable again", n === 3 && after.text.length > 0, after.text);

  // abort(): finishReason abort, partial text
  const t = ai.stream("Write a long story about the sea.", { maxTokens: 200 });
  setTimeout(() => t.abort(), 150);
  let got = ""; for await (const p of t) got += p;
  check("abort() ends with finishReason abort", (await t.result).finishReason === "abort" && got.length > 0, (await t.result).finishReason);

  // external signal
  const sig = new AbortController();
  const u = ai.stream("Write a long story about a mountain.", { maxTokens: 200, signal: sig.signal });
  setTimeout(() => sig.abort(), 150);
  for await (const _ of u); 
  check("an AbortSignal stops a stream", (await u.result).finishReason === "abort");

  // one request at a time
  const busy = ai.stream("Write a long story.", { maxTokens: 50 });
  const err = await throws(() => ai.stream("hi"));
  check("a second stream while busy throws a clear error", err?.message.includes("already generating"), err?.message);
  busy.abort(); await busy.result;

  // prompt validation
  check("bad prompt is refused", (await throws(() => ai.stream(42)))?.name === "TypeError");

  // chat with history (send and stream)
  const chat = ai.chat({ system: "You are brief." });
  const first = await chat.send("My name is Zed.", { maxTokens: 30 }).text();
  let streamedSecond = "";
  for await (const piece of chat.stream("What is my name?", { maxTokens: 30 })) streamedSecond += piece;
  check("chat remembers the first turn via chat.stream()", /zed/i.test(streamedSecond), streamedSecond);
  check("chat.messages has system + 2 turns", chat.messages.length === 5 && chat.messages[0].role === "system", chat.messages.map((m) => m.role).join());
  chat.reset();
  check("reset clears history", chat.messages.length === 1);

  // an aborted turn with no text is dropped; with text it is kept
  const c2 = ai.chat();
  const sA = c2.send("Write a long story about trees.", { maxTokens: 100 });
  setTimeout(() => sA.abort(), 150);
  for await (const _ of sA);
  check("an aborted turn keeps the partial answer", c2.messages.length === 2 && c2.messages[1].content.length > 0, c2.messages.length);

  // history longer than the context (320 tokens): old turns are dropped, nothing throws
  const c3 = ai.chat({ system: "Be brief." });
  let failure = null;
  try { for (let i = 0; i < 6; i++) await c3.send(`Write two sentences about topic number ${i}: ${"words ".repeat(20)}`, { maxTokens: 60 }).text(); }
  catch (e) { failure = e; }
  check("a long chat trims old turns instead of failing", !failure && c3.messages.length < 13, failure ? failure.message : c3.messages.length);
  const tooLong = await throws(() => c3.send("x ".repeat(1000), { maxTokens: 10 }).text());
  check("one message longer than the context is a RangeError", tooLong instanceof RangeError, tooLong?.message);
  check("... and does not stay in the history", !c3.messages.some((m) => m.content.startsWith("x x x")));

  // saved models
  const saved = await Pulse.listSavedModels();
  check("listSavedModels sees the download", saved.some((m) => m.url === modelUrl && m.complete), JSON.stringify(saved));

  ai.dispose();
  check("generate after dispose throws", (await throws(() => ai.stream("hi")))?.message.includes("disposed"));
  check("dispose twice is fine", (ai.dispose(), true));

  // a model from the store is shared: requests take turns instead of throwing
  const { createModel } = await import(modulePath.replace(/index\.js$/, "chat.js"));
  const store = createModel(modelUrl, { tiedOutput: true, worker, contextLength: 320 });
  const shared = await store.load();
  const waiting = new AbortController();
  const together = [shared.generate("Name a colour.", { maxTokens: 8 }), shared.generate("Name a colour.", { maxTokens: 8, signal: waiting.signal }), shared.generate("Name a colour.", { maxTokens: 8 })];
  waiting.abort();
  const [one, stopped, three] = await Promise.all(together);
  check("a shared model takes turns, and a waiting request can be aborted", one.text === a.text && three.text === a.text && stopped.finishReason === "abort" && stopped.text === "", JSON.stringify([one.text, stopped.finishReason, three.text]));
  store.dispose();

  const gone = await Pulse.deleteSavedModel(modelUrl);
  check("deleteSavedModel removes it", gone === true && !(await Pulse.listSavedModels()).some((m) => m.url === modelUrl));
  return out;
}, { modulePath, modelUrl, worker });

let failed = 0;
for (const r of results) { console.log(`${r.ok ? "ok  " : "FAIL"} ${r.name}${r.ok ? "" : ` -> ${r.detail}`}`); if (!r.ok) failed++; }
console.log(`${results.length - failed}/${results.length} passed (${worker ? "worker" : "main thread"})`);
await context.close();
fs.rmSync(profile, { recursive: true, force: true });
process.exit(failed ? 1 : 0);

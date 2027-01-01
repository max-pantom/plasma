// Checks usePulse and usePulseChat in a real Chromium with WebGPU.
//   node react.browser.ts PAGE_URL      (a build of react.fixture.tsx, served by serve.ts with the model at /model.gguf)
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

// Values the checks below share with the page.
declare global { interface Window { [name: string]: any } }
declare const is: (value: unknown, what: string) => void, until: (test: () => unknown, what: string, ms?: number) => Promise<void>, last: (chat: any) => any;
declare const ssr: string, renders: any, finished: any, show: any, a: any, b: any, plain: any;

const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE ?? "/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs").href);
const executablePath = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-react-"));
process.on("exit", () => fs.rmSync(profile, { recursive: true, force: true })); // it holds a copy of the model
const context = await chromium.launchPersistentContext(profile, {
  executablePath, channel: "chromium", headless: true,
  args: ["--enable-gpu", "--use-angle=metal", "--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
});
const page = context.pages()[0];
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error" && !/favicon|404/.test(m.text())) errors.push(m.text()); });
const check = async (name: string, body: (arg?: any) => unknown, arg?: unknown) => {
  const t = Date.now();
  await page.evaluate(body, arg).then(() => console.log(`ok   ${name} (${Date.now() - t} ms)`), (e) => { console.log(`FAIL ${name}: ${e.message.split("\n")[0]}`); process.exitCode = 1; });
};

await page.goto(process.argv[2]);
await page.waitForFunction(() => window.a && window.b && window.plain);
await page.evaluate(() => {
  window.is = (value, what) => { if (!value) throw new Error(what); };
  window.until = async (test, what, ms = 90_000) => { const end = Date.now() + ms; while (!test()) { if (Date.now() > end) throw new Error(`timed out: ${what}`); await new Promise((r) => setTimeout(r, 5)); } };
  window.last = (chat) => chat.messages.at(-1);
});

await check("renders on a server, and nothing loads by itself", () => {
  is(/idle/.test(ssr), ssr); is(a.status === "idle" && plain.status === "idle", a.status);
});
await check("stop() during the load answers at once, and the load carries on", async () => {
  const sent = a.send("Say hi.");
  await until(() => a.status === "loading", "loading");
  const t = performance.now(); a.stop();
  is(await sent === null, "send resolves with null"); is(performance.now() - t < 500, "stop was slow");
  await until(() => !a.isBusy, "not busy"); is(a.messages.length === 1 && !a.error, "kept the question, no error");
  await until(() => a.status === "ready", "ready");
});
await check("every component shares one model", () => { is(a.ai && a.ai === b.ai && a.ai === plain.ai, "different models"); });
await check("send, stream, follow-up", async () => {
  a.clear(); await until(() => !a.messages.length, "clear");
  const seen = new Set(); const before = renders;
  const sent = a.send("My name is Zed. Say hello to me by name.");
  await until(() => { seen.add(a.status); return a.status === "writing"; }, "writing");
  const r = await sent; await until(() => !a.isBusy, "done");
  is(seen.has("thinking"), [...seen].join()); is(/zed/i.test(last(a).content) && last(a).content === r.text, last(a).content);
  is(a.stats.newTokens > 0, "stats"); is(finished.at(-1)[1] === r.text, "onFinish");
  is(renders - before < 4 * r.stats.newTokens + 20, "too many renders");
  await a.send("What is my name?"); await until(() => !a.isBusy, "done 2");
  is(/zed/i.test(last(a).content) && a.messages.length === 4, last(a).content);
  is(new Set(a.messages.map((m) => m.id)).size === 4, "ids");
});
await check("retry answers the same question again", async () => {
  await a.retry(); await until(() => !a.isBusy, "done"); is(a.messages.length === 4 && /zed/i.test(last(a).content), last(a).content);
});
await check("two chats at once take turns", async () => {
  const [x, y] = await Promise.all([a.send("Count from 1 to 5."), b.send("What is the capital of France?")]);
  await until(() => !a.isBusy && !b.isBusy, "done");
  is(x && y && !a.error && !b.error, String(a.error ?? b.error)); is(/paris/i.test(last(b).content), last(b).content);
});
await check("stop() keeps the text so far; a second send while busy is ignored", async () => {
  a.clear(); const sent = a.send("Write a long story about a dragon.");
  is(await a.send("ignored") === null, "ignored"); await until(() => a.status === "writing" && last(a).content, "writing");
  a.stop(); const r = await sent; await until(() => !a.isBusy, "done");
  is(r.finishReason === "abort" && last(a).role === "assistant" && last(a).content === r.text && a.status === "ready", a.status);
  await a.send("What is 2 + 2?"); await until(() => !a.isBusy, "done"); is(!a.error, String(a.error));
});
await check("clear() while writing", async () => {
  const sent = a.send("Write a long poem."); await until(() => a.status === "writing", "writing");
  a.clear(); await sent; await new Promise((r) => setTimeout(r, 100)); is(a.messages.length === 0 && !a.isBusy, JSON.stringify(a.messages));
  await a.send("Say hi."); await until(() => !a.isBusy, "done"); is(last(a).role === "assistant" && !a.error, String(a.error));
});
await check("freed only when the last component unmounts", async () => {
  const ai = a.ai;
  show({ a: false, b: true, plain: false }); await new Promise((r) => setTimeout(r, 100)); is(!ai.disposed, "freed too early");
  show({ a: false, b: false, plain: false }); await until(() => ai.disposed, "not freed", 3000);
  show({ a: true, b: false, plain: false }); await until(() => window.a.status === "idle", "idle again");
  await window.a.send("Say hi."); await until(() => !window.a.isBusy, "done"); is(last(window.a).role === "assistant", String(window.a.error));
});
await check("dispose() and load()", async () => {
  a.dispose(); await until(() => a.status === "idle", "idle"); is(a.messages.length === 2, "messages kept");
  is(await a.load(), "load returns the model"); await until(() => a.status === "ready", "ready");
});
assert.deepEqual(errors, [], "page errors");
await context.close();

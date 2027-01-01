// Drives a page in a real Chromium with WebGPU and checks that it can load the model and generate text.
//   node browser.ts PAGE_URL [--expect "regex"] [--prompt "text"] [--stop] [--reload] [--followup "text" --followup-expect regex]
// Expects the page to follow examples/html/pulse.html or examples/vite: #load, #status, #prompt, #send, #stats, and the answer in #answer or #transcript.
// Needs playwright-core (PLAYWRIGHT_CORE=/path/to/playwright-core/index.mjs) and Chrome (PLASMA_CHROME).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [pageUrl, ...flags] = process.argv.slice(2);
const flag = (name) => flags.includes(name);
const value = (name) => { const i = flags.indexOf(name); return i >= 0 ? flags[i + 1] : undefined; };
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE ?? "/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs").href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-pkg-profile-"));
const context = await chromium.launchPersistentContext(profile, {
  executablePath: chrome, channel: "chromium", headless: true,
  args: ["--enable-gpu", "--use-angle=metal", "--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
});
const page = context.pages()[0] ?? await context.newPage();
const problems = [];
page.on("console", (m) => { if (["error", "warning"].includes(m.type())) console.log(`[console ${m.type()}]`, m.text()); });
page.on("pageerror", (e) => { problems.push(`page error: ${e.message}`); console.log("[pageerror]", e.message); });
page.on("requestfailed", (r) => console.log("[requestfailed]", r.url(), r.failure()?.errorText));

async function run(label) {
  const t0 = Date.now();
  await page.goto(pageUrl);
  const gpu = await page.evaluate(async () => {
    const a = navigator.gpu && await navigator.gpu.requestAdapter();
    return a ? `${a.info?.vendor} ${a.info?.architecture} ${a.info?.description ?? ""}` : null;
  });
  if (!gpu) throw new Error("no WebGPU adapter in this browser");
  console.log(`${label}: GPU ${gpu}`);
  await page.click("#load");
  await page.waitForFunction(() => /^Ready/.test(document.querySelector("#status")?.textContent ?? "") || /Error|Could not/.test(document.querySelector("#status")?.textContent ?? ""), null, { timeout: 600_000 });
  const status = await page.textContent("#status");
  if (!/^Ready/.test(status)) throw new Error(status);
  console.log(`${label}: ${status} after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  if (await page.$("#count")) { // examples/vite shows a live token count made with @primitive8/cell
    await page.fill("#prompt", "Hello, world!");
    await page.waitForFunction(() => document.querySelector("#count").textContent === "4 tokens", null, { timeout: 60_000 });
    console.log(`${label}: Cell in the page counts "Hello, world!" as 4 tokens (Qwen 2.5 reference ids: 9707, 11, 1879, 0)`);
  }
  await page.fill("#prompt", value("--prompt") ?? "What is the capital of France? Answer in one short sentence.");
  await page.click("#send");
  if (flag("--stop")) {
    await page.waitForFunction(() => ((document.querySelector("#answer") ?? document.querySelector("#transcript .assistant:last-child"))?.textContent.length ?? 0) > 40, null, { timeout: 120_000 });
    await page.click("#stop");
  }
  await page.waitForFunction(() => document.querySelector("#stats").textContent.trim().length > 0, null, { timeout: 300_000 });
  const answer = (await page.evaluate(() => (document.querySelector("#answer") ?? document.querySelector("#transcript .assistant:last-child"))?.textContent ?? "")).replace(/^assistant:\s*/, "").trim();
  const stats = await page.textContent("#stats");
  console.log(`${label}: answer ${JSON.stringify(answer)}\n${label}: ${stats}`);
  if (!answer) throw new Error("empty answer");
  const expect = value("--expect");
  if (expect && !new RegExp(expect, "i").test(answer)) throw new Error(`answer does not match /${expect}/`);
  if (/Failed/.test(stats)) throw new Error(stats);
  // A second turn in the same chat (pages that use ai.chat(), such as examples/vite): the model must remember the first turn.
  if (value("--followup")) {
    await page.fill("#prompt", value("--followup"));
    await page.click("#send");
    await page.waitForFunction(() => document.querySelectorAll("#transcript .assistant").length === 2 && !document.querySelector<HTMLButtonElement>("#send")!.disabled
      && document.querySelector("#transcript .assistant:last-child").textContent.length > 12, null, { timeout: 300_000 });
    await page.waitForTimeout(500);
    const second = (await page.evaluate(() => document.querySelector("#transcript .assistant:last-child").textContent)).replace(/^assistant:\s*/, "").trim();
    console.log(`${label}: follow-up answer ${JSON.stringify(second)}`);
    if (value("--followup-expect") && !new RegExp(value("--followup-expect"), "i").test(second)) throw new Error("the follow-up answer does not show the model remembered the first turn");
  }
  return { answer, stats };
}

let failed = false;
try {
  await run("run 1");
  if (flag("--reload")) await run("run 2 (after reload, weights from the browser's storage)");
} catch (error) {
  failed = true;
  console.log("FAILED:", error.message);
}
if (problems.length) { failed = true; console.log("page errors:", problems); }
await context.close();
fs.rmSync(profile, { recursive: true, force: true });
process.exit(failed ? 1 : 0);

// Chats with a built starter app (create-pulse templates) in a real Chromium with WebGPU.
//   node starter.browser.ts PAGE_URL...      (built with MODEL = "/model.gguf", served by serve.ts)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE ?? "/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs").href);
const executablePath = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-starter-"));
process.on("exit", () => fs.rmSync(profile, { recursive: true, force: true })); // it holds a copy of the model
const context = await chromium.launchPersistentContext(profile, {
  executablePath, channel: "chromium", headless: true, args: ["--enable-gpu", "--use-angle=metal", "--disable-renderer-backgrounding"],
});
for (const url of process.argv.slice(2)) {
  const page = await context.newPage();
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  const ask = async (text) => {
    await page.fill("form input", text);
    await page.click("form button");
    await page.waitForFunction((t) => document.querySelector("form button")?.textContent === "Send" && document.querySelector("section p:last-child")?.className.includes("assistant") && document.querySelector("section").textContent.includes(t), text, { timeout: 90_000 });
    return page.textContent("section p.assistant:last-of-type");
  };
  const first = await ask("My name is Zed. Say hello to me by name.");
  const second = await ask("What is my name?");
  await page.fill("form input", "Write a long story about a dragon.");
  await page.click("form button");
  await page.waitForFunction(() => document.querySelectorAll("section p.assistant")[2]?.textContent.length > 20, null, { timeout: 30_000 });
  await page.click("form button"); // Stop
  await page.waitForFunction(() => document.querySelector("form button").textContent === "Send", null, { timeout: 5_000 });
  await page.click("header button"); // New chat
  await page.waitForFunction(() => !document.querySelector("section p.assistant"), null, { timeout: 5_000 });
  const ok = /zed/i.test(first) && /zed/i.test(second) && !errors.length;
  console.log(`${ok ? "ok  " : "FAIL"} ${url}: ${JSON.stringify([first, second, ...errors])}`);
  if (!ok) process.exitCode = 1;
  await page.close();
}
await context.close();

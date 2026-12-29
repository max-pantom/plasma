// Loads examples/html/cell.html (or a page with the same ids) in Chromium and checks Cell against known Qwen 2.5 token ids.
//   node browser.mjs PAGE_URL
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
const [pageUrl] = process.argv.slice(2);
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE ?? "/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs").href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "cell-pkg-profile-"));
const context = await chromium.launchPersistentContext(profile, { executablePath: chrome, channel: "chromium", headless: true });
const page = context.pages()[0] ?? await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
let failed = false;
try {
  await page.goto(pageUrl);
  await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("Ready"), null, { timeout: 60_000 });
  const reference = JSON.parse(fs.readFileSync(new URL("reference-ids.json", import.meta.url), "utf8"))["qwen2.5"];
  for (const [text, ids] of reference) {
    if (text.includes("<|")) continue; // special-token text is covered by the Node tests
    await page.fill("#text", text);
    const got = await page.textContent("#ids");
    const back = await page.textContent("#back");
    const ok = got === ids.join(", ") && back === JSON.stringify(text);
    console.log(`${ok ? "ok  " : "FAIL"} ${JSON.stringify(text).slice(0, 50)} -> ${got.slice(0, 60)}`);
    if (!ok) failed = true;
  }
} catch (error) { failed = true; console.log("FAILED:", error.message); }
if (errors.length) { failed = true; console.log("page errors:", errors); }
await context.close();
fs.rmSync(profile, { recursive: true, force: true });
process.exit(failed ? 1 : 0);

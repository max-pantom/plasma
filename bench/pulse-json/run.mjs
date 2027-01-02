// node run.mjs WORK_DIR MODEL BASELINE record|check SERVE_SCRIPT
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [work, model, baselineFile, mode, serve] = process.argv.slice(2);
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE).href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const server = spawn("node", [serve, work, model, "0"]);
const base = await new Promise((resolve) => server.stdout.once("data", (d) => resolve(String(d).trim())));
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-json-bench-profile-"));
let context, line = "metric=NA equivalence=FAIL error=incomplete", code = 1;
try {
  context = await chromium.launchPersistentContext(profile, { executablePath: chrome, channel: "chromium", headless: true, args: ["--enable-gpu", "--use-angle=metal"] });
  const page = context.pages()[0];
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await page.goto(`${base}/index.html`);
  await page.waitForFunction(() => window.run, null, { timeout: 20_000 });
  const { ids, rounds } = await page.evaluate((url) => window.run(url), `${base}/model.gguf`);
  if (mode === "record") fs.writeFileSync(baselineFile, JSON.stringify(ids.old) + "\n");
  const baseline = JSON.parse(fs.readFileSync(baselineFile, "utf8"));
  const same = baseline.length === ids.new.length && [ids.old, ids.new].every((side) => JSON.stringify(side) === JSON.stringify(baseline));
  const median = (values) => [...values].sort((a, b) => a - b)[values.length >> 1];
  const decode = median(rounds.map((r) => r.new.decode / r.old.decode));
  const ttft = median(rounds.map((r) => r.old.ttft / r.new.ttft));
  console.log(`old decode ${median(rounds.map((r) => r.old.decode)).toFixed(1)} tok/s, ttft ${median(rounds.map((r) => r.old.ttft)).toFixed(1)} ms; new decode ${median(rounds.map((r) => r.new.decode)).toFixed(1)} tok/s, ttft ${median(rounds.map((r) => r.new.ttft)).toFixed(1)} ms`);
  line = `metric=decode:${decode.toFixed(3)},ttft:${ttft.toFixed(3)} equivalence=${same ? "PASS" : "FAIL"}`;
  code = same && decode >= 0.97 && ttft >= 0.97 ? 0 : 1;
} catch (error) {
  console.log(error.message);
} finally {
  await context?.close();
  server.kill();
  fs.rmSync(profile, { recursive: true, force: true });
}
console.log(line);
process.exit(code);

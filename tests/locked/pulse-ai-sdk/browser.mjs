// The GPU part of the proof: node browser.mjs WORK_DIR MODEL BASELINE RESULTS record|check
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [work, model, baselineFile, results, mode] = process.argv.slice(2);
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE).href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const server = spawn("node", [path.join(work, "serve.ts"), work, model, "0"]);
const base = await new Promise((resolve) => server.stdout.once("data", (d) => resolve(String(d).trim())));
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-ai-sdk-profile-"));
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `: ${String(detail).slice(0, 300)}`}`);
  fs.appendFileSync(results, JSON.stringify({ name, ok: !!ok }) + "\n");
};
let context, failed = false;
const deadline = setTimeout(() => { console.log("FAIL browser run timed out"); context?.close(); server.kill(); process.exit(1); }, 420_000);
try {
  context = await chromium.launchPersistentContext(profile, { executablePath: chrome, channel: "chromium", headless: true, args: ["--enable-gpu", "--use-angle=metal"] });
  const requests = [];
  context.on("request", (r) => requests.push(r.url()));
  const open = async (dir, name) => {
    const page = await context.newPage();
    page.on("pageerror", (e) => console.log("[pageerror]", e.message));
    await page.goto(`${base}/dist-${dir}/${name}.html`);
    return page;
  };
  const modelUrl = `${base}/model.gguf`;
  const eq = await open("eq", "eq");
  await eq.waitForFunction(() => window.run, null, { timeout: 20_000 });
  const got = await eq.evaluate((url) => window.run(url), modelUrl);
  await eq.close();
  if (mode === "record") {
    const again = await (await open("eq", "eq")).evaluate((url) => window.run(url), modelUrl);
    if (JSON.stringify(got) !== JSON.stringify(again)) throw new Error("the baseline is not repeatable");
    fs.writeFileSync(baselineFile, JSON.stringify(got, null, 1) + "\n");
    console.log(`recorded ${got.length} cases`);
  } else {
    const baseline = JSON.parse(fs.readFileSync(baselineFile, "utf8"));
    const differ = baseline.flatMap((b, i) => (JSON.stringify(b) === JSON.stringify(got[i]) ? [] : [i]));
    check("equivalence", differ.length === 0 && got.length === baseline.length, `cases ${differ.join(",")} differ from baseline`);

    try {
      const page = await open("app", "app");
      await page.waitForFunction(() => window.api, null, { timeout: 10_000 });
      const r = await page.evaluate((url) => window.api(url), modelUrl);
      check("gpu-generate", r.generated.text === r.plain.text && r.plain.text.length > 0, JSON.stringify(r.generated));
      check("gpu-stream", r.streamed.text === r.plain.text && r.streamed.pieces > 3 && r.streamed.finishReason === r.generated.finishReason, JSON.stringify(r.streamed));
      check("gpu-usage", r.generated.usage.inputTokens === r.plain.stats.promptTokens && r.generated.usage.outputTokens === r.plain.stats.newTokens, JSON.stringify(r.generated.usage));
      // 300 tokens take seconds; an abort that did not reach the engine would leave the next call waiting for them.
      check("gpu-abort", r.abort.types.includes("abort") && r.abort.deltas < 12 && r.abort.after.length > 0 && r.abort.afterMs < 1500, JSON.stringify(r.abort));
      check("gpu-worker", r.worker === r.plain.text, r.worker);
      await page.close();
    } catch (error) {
      for (const name of ["gpu-generate", "gpu-stream", "gpu-usage", "gpu-abort", "gpu-worker"]) check(name, false, error.message);
    }

    try {
      requests.length = 0;
      const page = await open("app", "app");
      await page.waitForFunction(() => window.chat, null, { timeout: 10_000 });
      await page.evaluate((url) => window.chat(url), modelUrl);
      await page.waitForFunction(() => window.state && window.send, null, { timeout: 10_000 });
      const turn = async (text, count) => {
        await page.evaluate((t) => { window.send(t); }, text);
        await page.waitForFunction((n) => (window.state.status === "ready" && window.state.messages.length === n) || window.state.error, count, { timeout: 90_000 });
        return page.evaluate(() => window.state);
      };
      const first = await turn("My name is Zed. Say hello to me by name.", 2);
      check("gpu-usechat", !first.error && /zed/i.test(first.messages[1]?.text ?? ""), JSON.stringify(first));
      const second = await turn("What is my name?", 4);
      check("gpu-followup", !second.error && /zed/i.test(second.messages[3]?.text ?? ""), JSON.stringify(second));
      const outside = requests.filter((url) => !url.startsWith(base) && !url.startsWith("blob:") && !url.startsWith("data:"));
      const posts = requests.filter((url) => url.includes("/api/"));
      check("gpu-no-server", !first.error && first.messages.length === 2 && outside.length === 0 && posts.length === 0, [...outside, ...posts].join(" "));
      await page.close();
    } catch (error) {
      for (const name of ["gpu-usechat", "gpu-followup", "gpu-no-server"]) check(name, false, error.message);
    }
  }
} catch (error) {
  failed = true;
  console.log(`browser part failed: ${error.message}`);
} finally {
  clearTimeout(deadline);
  await context?.close();
  server.kill();
  fs.rmSync(profile, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);

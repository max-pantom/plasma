// The GPU part of the proof: node browser.mjs WORK_DIR MODEL BASELINE RESULTS record|check
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { dev } from "./dev.mjs";
import { heldback } from "./heldback.mjs";

const [work, model, baselineFile, results, mode] = process.argv.slice(2);
const Ajv = createRequire(path.join(work, "package.json"))("ajv");
const ajv = new Ajv({ strict: false, allowUnionTypes: true, validateSchema: false });
const validator = (schema) => ajv.compile(structuredClone({ ...schema, $schema: undefined }));
const { chromium } = await import(pathToFileURL(process.env.PLAYWRIGHT_CORE).href);
const chrome = process.env.PLASMA_CHROME ?? path.join(os.homedir(), "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");
const server = spawn("node", [path.join(work, "serve.ts"), work, model, "0"]);
const base = await new Promise((resolve) => server.stdout.once("data", (d) => resolve(String(d).trim())));
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pulse-json-profile-"));
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `: ${String(detail).slice(0, 300)}`}`);
  fs.appendFileSync(results, JSON.stringify({ name, ok: !!ok }) + "\n");
};
const valid = (schema, out) => {
  if (!out || out.error || out.finishReason !== "stop") return false;
  try {
    const value = JSON.parse(out.text);
    return validator(schema)(value) && JSON.stringify(value) === JSON.stringify(out.object);
  } catch { return false; }
};
let context, failed = false;
const deadline = setTimeout(() => { console.log("FAIL browser run timed out"); context?.close(); server.kill(); process.exit(1); }, 420_000);
try {
  context = await chromium.launchPersistentContext(profile, { executablePath: chrome, channel: "chromium", headless: true, args: ["--enable-gpu", "--use-angle=metal"] });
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
  if (mode === "record") {
    const again = await eq.evaluate((url) => window.run(url), modelUrl);
    if (JSON.stringify(got) !== JSON.stringify(again)) throw new Error("the baseline is not repeatable");
    fs.writeFileSync(baselineFile, JSON.stringify(got, null, 1) + "\n");
    console.log(`recorded ${got.length} cases`);
  } else {
    await eq.close();
    const baseline = JSON.parse(fs.readFileSync(baselineFile, "utf8"));
    const differ = baseline.flatMap((b, i) => (JSON.stringify(b) === JSON.stringify(got[i]) ? [] : [i]));
    check("equivalence", differ.length === 0 && got.length === baseline.length, `cases ${differ.join(",")} differ from baseline`);

    const names = ["valid-dev", "valid-heldback", "object", "truncated", "truncated-stream", "stream", "sampled", "no-prompt", "unsupported-early", "abort", "chat", "sdk-object", "sdk-stream", "sdk-json", "sdk-length", "worker"];
    const done = new Set();
    const gpu = (name, ok, detail) => { done.add(name); check(`gpu-${name}`, ok, detail); };
    try {
      const page = await open("app", "app");
      await page.waitForFunction(() => window.load, null, { timeout: 10_000 });
      await page.evaluate((url) => window.load(url), modelUrl);
      for (const [name, set, total] of [["valid-dev", dev, true], ["valid-heldback", heldback, false]]) {
        const out = await page.evaluate((list) => window.cases(list), set);
        const bad = set.flatMap(([, schema], i) => (valid(schema, out[i]) ? [] : [i]));
        console.log(`${total ? "valid" : "heldback"}=${set.length - bad.length}/${set.length}`);
        // Held-back cases are reported as a total only.
        gpu(name, bad.length === 0, total ? bad.map((i) => `${i}:${out[i].error?.message ?? out[i].text}`).join(" | ") : `${bad.length} failed`);
      }
      const person = { type: "object", properties: { name: { type: "string" }, age: { type: "integer" } }, required: ["name", "age"], additionalProperties: false };
      const plan = { type: "object", properties: { days: { type: "array", minItems: 20, items: { type: "string" } } }, required: ["days"] };
      const r = await page.evaluate(([url, person, plan]) => window.features(url, person, plan), [modelUrl, person, plan]);
      const ok = validator(person);
      const good = (text) => { try { return ok(JSON.parse(text)); } catch { return false; } };
      gpu("object", good(r.first.text) && r.first.object?.name !== undefined && r.first.finishReason === "stop", JSON.stringify(r.first));
      const cut = (x) => x?.error?.name === "PulseJsonError" && x.error.finishReason === "length" && typeof x.error.text === "string" && x.error.text.length > 0 && r.first.text.startsWith(x.error.text);
      gpu("truncated", cut(r.truncated) && !r.truncated.returned, JSON.stringify(r.truncated));
      gpu("truncated-stream", cut(r.truncatedStream) && r.truncatedStream.pieces === r.truncatedStream.error.text, JSON.stringify(r.truncatedStream));
      gpu("stream", r.stream.pieces > 3 && r.stream.joined === r.stream.text && r.stream.text === r.first.text && good(r.stream.text) && r.stream.object?.name !== undefined, JSON.stringify(r.stream));
      gpu("sampled", r.sampled.out?.every(good) && r.sampled.out[0] === r.sampled.out[6] && new Set(r.sampled.out).size > 2, JSON.stringify(r.sampled));
      gpu("no-prompt", good(r.noPrompt.text) && r.noPrompt.promptTokens < r.first.promptTokens - 20 && r.noPrompt.object !== undefined, JSON.stringify(r.noPrompt));
      gpu("unsupported-early", r.unsupported.error?.name === "PulseSchemaError" && r.unsupported.error.message.includes('"pattern"') && r.unsupported.error.message.includes("$.email") && r.afterError.text?.length > 0, JSON.stringify([r.unsupported, r.afterError]));
      gpu("abort", r.abort.finishReason === "abort" && r.abort.object === undefined && r.abort.text.startsWith('{"days":['), JSON.stringify(r.abort));
      gpu("chat", good(r.chat.text) && r.chat.messages === 2 && r.chat.last === r.chat.text && r.chat.object?.name !== undefined, JSON.stringify(r.chat));
      gpu("sdk-object", ok(r.sdkObject.object ?? null) && r.sdkObject.warnings === 0 && r.sdkObject.text === r.first.text, JSON.stringify(r.sdkObject));
      gpu("sdk-stream", ok(r.sdkStream.object ?? null) && r.sdkStream.partials > 1, JSON.stringify(r.sdkStream));
      gpu("sdk-json", r.sdkJson.object !== undefined && typeof r.sdkJson.object === "object", JSON.stringify(r.sdkJson));
      gpu("sdk-length", r.sdkLength.error?.name === "AI_NoObjectGeneratedError" && r.sdkLength.returned === undefined, JSON.stringify(r.sdkLength));
      gpu("worker", good(r.worker.text) && r.worker.text === r.first.text && r.worker.bad?.error?.name === "PulseSchemaError" && r.worker.cut?.error?.name === "PulseJsonError", JSON.stringify(r.worker));
      await page.close();
    } catch (error) {
      for (const name of names) if (!done.has(name)) gpu(name, false, error.message);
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

import fs from "node:fs";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import assert from "node:assert/strict";
import { checkHeaders, regression, speed, verify } from "./browser.mjs";
import { resolveHfModel } from "../../../packages/pulse/src/hf.ts";

const dir = process.env.DX_DIR,
  fixtures = dir + "/fixtures",
  proof = import.meta.dirname;
const data = (process.env.PULSE_DATA || "/Users/mac/Desktop/code/plasma/data") + "/models/";
const legacy = data + "qwen2.5-0.5b-instruct-q4_0.gguf";
const deps = fs.existsSync("bench/step2/node_modules/playwright-core")
  ? process.cwd()
  : "/Users/mac/Desktop/code/plasma";
const { launch, adapterInfo } = await import(deps + "/bench/step2/lib/browser.mjs");
const { default: ts } = await import(deps + "/node_modules/typescript/lib/typescript.js");
const json = (f) => JSON.parse(fs.readFileSync(proof + "/" + f));
const jobs = json("headers.json"),
  cases = json("../step2/golden/reference.json").cases,
  tol = json("../step2/tolerance.json");
const hash = (b) => createHash("sha256").update(b).digest("hex");
const lock = "/tmp/plasma-heavy.lock";
const headers = jobs.map(([repo, rev, file, , , len, sha], i) => {
  let p = [0, 1, 5, 6].includes(i) ? dir + "/" + i + ".hdr" : dir + "/" + file + ".hdr";
  if (!fs.existsSync(p))
    execFileSync("curl", [
      "-fsSL",
      "--max-filesize",
      String(len),
      "-r",
      "0-" + (len - 1),
      "https://huggingface.co/" + repo + "/resolve/" + rev + "/" + file,
      "-o",
      p,
    ]);
  assert.equal(hash(fs.readFileSync(p)), sha);
  return p;
});
async function gpu(fn, args, file) {
  while (true) {
    try {
      fs.mkdirSync(lock);
      break;
    } catch (e) {
      if (e.code !== "EEXIST") throw e;
      await delay(1000);
    }
  }
  let browser;
  try {
    fs.writeFileSync(lock + "/owner", "Pulse-dx " + process.pid + "\n");
    browser = await launch();
    const p = browser.page;
    await p.route("**/*", async (route) => {
      const f = new URL(route.request().url()).pathname.slice(1);
      if (!f) return route.fulfill({ contentType: "text/html", body: "<input type=file>" });
      if (f.startsWith("header/")) return route.fulfill({ path: headers[Number(f.slice(7))] });
      if (f.startsWith("reference/")) return route.fulfill({ path: fixtures + "/" + f.slice(10) });
      if (f.endsWith(".wasm")) return route.fulfill({ path: dir + "/" + f });
      const src = f.startsWith("base/") ? dir + "/" + f : f.slice("candidate/".length);
      if (f.endsWith(".ts"))
        return route.fulfill({
          contentType: "application/javascript",
          body: ts.transpileModule(fs.readFileSync(src, "utf8"), { compilerOptions: { target: 99, module: 99 } })
            .outputText,
        });
      return route.fulfill({ path: src });
    });
    await p.goto("https://localhost/");
    await adapterInfo(p);
    if (file) await p.locator("input").setInputFiles(file);
    return await p.evaluate(fn, args);
  } finally {
    try {
      await browser?.close();
    } finally {
      fs.unlinkSync(lock + "/owner");
      fs.rmdirSync(lock);
      await delay(1100);
    }
  }
}
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
async function run() {
  assert.equal(cases.length, 20);
  assert.equal(cases.filter((c) => c.split === "heldout").length, 7);
  for (const [file, sha] of [
    [legacy, jobs[0][4]],
    [fixtures + "/tied.gguf", "4663fb154cb8d4f7fe6739c19106b93ddce4619d3d99da62ea22e81b7abe9b7d"],
    [fixtures + "/separate.gguf", "eeac84f264d9a9a3836dbc1baaa1436d3c82d8bdb8b8dc5208f68745ddc532e4"],
  ]) {
    const h = createHash("sha256");
    for await (const chunk of fs.createReadStream(file)) h.update(chunk);
    assert.equal(h.digest("hex"), sha);
  }
  const flags = await gpu(checkHeaders, jobs);
  console.error("Header flags", flags.map(Number).join(""));
  assert(flags[0] && flags[5] && [2, 3, 4, 7].every((i) => !flags[i]));
  const hf = (file, preferQuant, only = false) =>
    resolveHfModel("hf:local/test" + (file ? "/" + file : ""), {
      preferQuant,
      fetchImpl: async () => ({
        ok: true,
        json: async () => ({
          sha: "abc",
          siblings: (only ? ["m-Q4_K_M.gguf"] : ["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-Q4_0.gguf"]).map((rfilename) => ({
            rfilename,
            size: 100,
          })),
        }),
      }),
    });
  assert.equal((await hf()).quant, "Q4_0");
  await assert.rejects(hf(null, null, true));
  if (flags[1] || flags[6]) {
    assert.equal((await hf("m-Q4_K_M.gguf")).quant, "Q4_K_M");
    assert.equal((await hf(null, "Q4_K_M")).quant, "Q4_K_M");
  }
  const anchors = [];
  for (let i = 0; i < 20; i += 5)
    anchors.push(
      hash(
        await gpu(regression, { cases: cases.slice(i, i + 5), corrupt: process.argv.includes("--corrupt") }, legacy),
      ),
    );
  console.error("Legacy SHA-256", anchors.join(" "));
  assert.deepEqual(anchors, json("legacy.json"));
  const stats = [];
  for (let trial = 0; trial < 3; trial++) {
    stats.push(...(await gpu(speed, null, legacy)));
    const ratios = [0, 1, 2].map((i) => median(stats.map(([a, b]) => b[i] / a[i])));
    const med = [0, 1].map((k) => [0, 1, 2].map((i) => median(stats.map((pair) => pair[k][i]))));
    console.error("ms [fresh, decode/token, repeat]", JSON.stringify(med), "paired ratios", ratios);
    if (trial === 2) {
      console.error(
        "paired min/max",
        [0, 1, 2].map((i) => {
          const values = stats.map(([a, b]) => b[i] / a[i]);
          return [Math.min(...values), Math.max(...values)];
        }),
      );
      if (!ratios.every((r) => r <= 1.05)) throw Error("speed regression");
    }
  }
  let passed = 0;
  for (const variant of ["separate", "tied", "default"]) {
    const file = fixtures + "/" + (variant === "tied" ? "tied" : "separate") + ".gguf";
    const refs = fs
      .readFileSync(fixtures + "/" + variant + "/ref.jsonl", "utf8")
      .trim()
      .split("\n")
      .map((x) => JSON.parse(x));
    assert.equal(refs.length, 20);
    const digest = createHash("sha256");
    const rows = cases.map((c, i) => {
      const ref = refs[i];
      assert.equal(ref.name, c.name);
      assert.equal(ref.promptTokens, c.promptIds.length);
      digest.update(JSON.stringify([ref.ids, ref.top, ref.finishReason]));
      digest.update(fs.readFileSync(fixtures + "/" + variant + "/" + c.name + ".f32"));
      return { ...c, ref };
    });
    assert.equal(digest.digest("hex"), json("golden.json")[variant]);
    const results = [];
    for (let i = 0; i < 20; i += 4) {
      const batch = await gpu(verify, { variant, cases: rows.slice(i, i + 4), tol }, file);
      if (batch.unsupported) {
        console.error(variant, batch.unsupported);
        break;
      }
      results.push(...batch.metrics);
    }
    if (results.length === 0) {
      assert(!flags[variant === "tied" ? 6 : 1]);
      continue;
    }
    assert.equal(results.length, 20);
    const ties = results.reduce((n, r) => n + r.ties, 0);
    assert(ties <= tol.greedy.maxTiesTotal);
    console.error(variant, "dev=13 heldout=7", {
      ties,
      max: Math.max(...results.map((r) => r.max)),
      rmse: Math.max(...results.map((r) => r.rmse)),
      corr: Math.min(...results.map((r) => r.corr)),
    });
    passed++;
  }
  const count = flags.filter(Boolean).length;
  if (process.argv.includes("--final")) assert(count === 4 && passed === 3);
  console.log("metric=" + count + "/8 generation=" + passed + "/3 equivalence=PASS speed=PASS");
}
run().catch((e) => {
  console.error(e);
  console.log("metric=NA equivalence=FAIL");
  process.exitCode = 1;
});

// Tests all four (f16Activations, subgroupMatrix) load-option combinations across:
//   - pulse-wasm/js/pulse.js load()
//   - @primitive8/pulse Pulse.load() (direct and worker: true)
//   - Standard Chromium (silent fallback for subgroupMatrix) and --enable-unsafe-webgpu (active subgroupMatrix)
// Run under /tmp/plasma-heavy.lock after `node scripts/build-ts.ts`, `sh bench/step2/build-wasm.sh`,
// and `scripts/build-packages.sh --no-pack`.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "../../../bench/step2/node_modules/playwright-core/index.mjs";
import { CHROME } from "../../../bench/step2/lib/browser.mjs";
import { startServer } from "../../../bench/step2/lib/server.mjs";

async function withBrowser(origin, extraArgs, fn) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-switches-test-"));
  let context;
  try {
    context = await chromium.launchPersistentContext(profile, {
      executablePath: CHROME,
      headless: true,
      channel: "chromium",
      args: [
        "--enable-gpu",
        "--use-angle=metal",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows",
        ...extraArgs,
      ],
    });
    const page = context.pages()[0] || (await context.newPage());
    page.on("pageerror", (e) => console.error("[pageerror]", e));
    await page.goto(origin + "/repo/bench/step2/web/blank.html");
    return await fn(page);
  } finally {
    await context?.close().catch(() => {});
    fs.rmSync(profile, { recursive: true, force: true });
  }
}

function diffLogits(a, b) {
  assert.equal(a.length, b.length, "logits length mismatch");
  let maxAbs = 0, topA = 0, topB = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] > a[topA]) topA = i;
    if (b[i] > b[topB]) topB = i;
    const d = Math.abs(a[i] - b[i]);
    if (d > maxAbs) maxAbs = d;
  }
  return { maxAbs, topA, topB };
}

async function runModeSuite(page, expectSubgroupMatrix) {
  return page.evaluate(async ({ expectSubgroupMatrix }) => {
    const pulse = await import("/repo/pulse-wasm/js/pulse.js");
    const { Pulse } = await import("/repo/packages/pulse/dist/index.js");

    const baseOpts = {
      wasmUrl: "/repo/build/step2/pulse.wasm",
      modelUrl: "/models/qwen2.5-0.5b-instruct-q4_0.gguf",
      tokenizerUrl: "/vocab/qwen2.5.tokenizer.json",
      kernelsUrl: "/repo/vein/kernels/manifest.json",
      cacheWeights: false,
      contextLength: 512,
    };
    const promptMessages = [
      { role: "system", content: "You are a helpful assistant." },
      { role: "user", content: "What is the capital of France? Answer in one short sentence." },
    ];
    // Use a prompt longer than 80 tokens to exercise the full prefill tile path (batch=128).
    const longMessages = [
      { role: "system", content: "You are a concise assistant." },
      {
        role: "user",
        content:
          "Read the following short passage carefully and answer the question at the end. " +
          "Paris is the capital and most populous city of France. It is located in the north-central part of the country " +
          "along the Seine River, known for landmarks such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral. " +
          "Over centuries it has been a major center of science, art, gastronomy, and diplomacy in Europe. " +
          "Question: What is the capital of France?",
      },
    ];

    async function runEngine(extra) {
      const engine = await pulse.load({ ...baseOpts, ...extra });
      try {
        const info = engine.info();
        const gen = await engine.generate({ messages: longMessages, maxTokens: 16, temperature: 0 });
        const logits = await engine.logits(gen.promptIds);
        return {
          info,
          promptLen: gen.promptIds.length,
          text: gen.text,
          ids: Array.from(gen.ids),
          logits: Array.from(logits),
        };
      } finally {
        engine.unload();
      }
    }

    const results = {};
    results.omitted = await runEngine({});
    results.ff = await runEngine({ f16Activations: false, subgroupMatrix: false });
    results.tf = await runEngine({ f16Activations: true, subgroupMatrix: false });
    results.ft = await runEngine({ f16Activations: false, subgroupMatrix: true });
    results.tt = await runEngine({ f16Activations: true, subgroupMatrix: true });
    results.noSubgroups = await runEngine({ subgroups: false, f16Activations: true, subgroupMatrix: true });

    // Public Pulse.load() direct + worker mode
    const publicAssets = {
      wasm: new URL("/repo/build/step2/pulse.wasm", location.href).href,
      tokenizer: new URL("/vocab/qwen2.5.tokenizer.json", location.href).href,
      kernels: new URL("/repo/vein/kernels/manifest.json", location.href).href,
    };
    const modelHref = new URL("/models/qwen2.5-0.5b-instruct-q4_0.gguf", location.href).href;

    async function runPublic(opts) {
      const ai = await Pulse.load(modelHref, {
        tiedOutput: true,
        contextLength: 512,
        assets: publicAssets,
        ...opts,
      });
      try {
        const info = ai.info();
        const out = await ai.generate(promptMessages, { maxTokens: 16, temperature: 0 });
        return { info, text: out.text };
      } finally {
        ai.dispose();
      }
    }

    results.publicDirect = await runPublic({ worker: false, f16Activations: true, subgroupMatrix: true });
    results.publicWorkerTT = await runPublic({ worker: true, f16Activations: true, subgroupMatrix: true });
    results.publicWorkerFT = await runPublic({ worker: true, f16Activations: false, subgroupMatrix: true });
    results.publicWorkerDefault = await runPublic({ worker: true });

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    return {
      expectSubgroupMatrix,
      hasSmFeature: adapter.features.has("chromium-experimental-subgroup-matrix"),
      results,
    };
  }, { expectSubgroupMatrix });
}

const server = await startServer();
try {
  console.log("=== Phase 1: Standard Chromium (no --enable-unsafe-webgpu) ===");
  const std = await withBrowser(server.origin, [], (page) => runModeSuite(page, false));
  assert.equal(std.hasSmFeature, false, "Standard Chromium unexpectedly exposed chromium-experimental-subgroup-matrix");

  const r = std.results;
  assert.ok(r.omitted.promptLen >= 90, `Expected prompt >= 90 tokens, got ${r.omitted.promptLen}`);
  assert.equal(r.omitted.info.f16Activations, false);
  assert.equal(r.omitted.info.subgroupMatrix, false);
  assert.equal(r.omitted.info.prefillPath, "f32-subgroups");

  assert.equal(r.ff.info.f16Activations, false);
  assert.equal(r.ff.info.subgroupMatrix, false);
  assert.equal(r.ff.info.prefillPath, "f32-subgroups");
  const dOmittedFF = diffLogits(r.omitted.logits, r.ff.logits);
  assert.equal(dOmittedFF.maxAbs, 0, `Default vs (false,false) differed by ${dOmittedFF.maxAbs}`);
  assert.deepEqual(r.omitted.ids, r.ff.ids);

  assert.equal(r.tf.info.f16Activations, true);
  assert.equal(r.tf.info.subgroupMatrix, false);
  assert.equal(r.tf.info.prefillPath, "f16-activations-subgroups");
  const dTF = diffLogits(r.ff.logits, r.tf.logits);
  assert.equal(dTF.topA, dTF.topB, `f16Activations changed top-1 token: ${dTF.topA} vs ${dTF.topB}`);
  assert.match(r.tf.text, /Paris/);

  // Silent fallback when subgroupMatrix: true without --enable-unsafe-webgpu
  assert.equal(r.ft.info.f16Activations, false);
  assert.equal(r.ft.info.subgroupMatrix, false);
  assert.equal(r.ft.info.prefillPath, "f32-subgroups");
  assert.equal(diffLogits(r.ff.logits, r.ft.logits).maxAbs, 0, "(false,true) fallback must match (false,false) exactly");

  assert.equal(r.tt.info.f16Activations, true);
  assert.equal(r.tt.info.subgroupMatrix, false);
  assert.equal(r.tt.info.prefillPath, "f16-activations-subgroups");
  assert.equal(diffLogits(r.tf.logits, r.tt.logits).maxAbs, 0, "(true,true) fallback must match (true,false) exactly");

  assert.equal(r.noSubgroups.info.f16Activations, true);
  assert.equal(r.noSubgroups.info.subgroupMatrix, false);
  assert.equal(r.noSubgroups.info.prefillPath, "f16-activations");

  // Public Pulse.load() direct + worker
  assert.equal(r.publicDirect.info.f16Activations, true);
  assert.equal(r.publicDirect.info.subgroupMatrix, false);
  assert.equal(r.publicDirect.info.prefillPath, "f16-activations-subgroups");
  assert.match(r.publicDirect.text, /Paris/);

  assert.equal(r.publicWorkerTT.info.f16Activations, true);
  assert.equal(r.publicWorkerTT.info.subgroupMatrix, false);
  assert.equal(r.publicWorkerTT.info.prefillPath, "f16-activations-subgroups");
  assert.match(r.publicWorkerTT.text, /Paris/);

  assert.equal(r.publicWorkerFT.info.f16Activations, false);
  assert.equal(r.publicWorkerFT.info.subgroupMatrix, false);
  assert.equal(r.publicWorkerFT.info.prefillPath, "f32-subgroups");
  assert.match(r.publicWorkerFT.text, /Paris/);

  assert.equal(r.publicWorkerDefault.info.f16Activations, false);
  assert.equal(r.publicWorkerDefault.info.subgroupMatrix, false);
  assert.equal(r.publicWorkerDefault.info.prefillPath, "f32-subgroups");
  assert.match(r.publicWorkerDefault.text, /Paris/);

  console.log(`PASS standard Chromium: (true,false) maxAbsLogitDiff=${dTF.maxAbs.toExponential(3)}, all 4 combos + Pulse.load direct/worker verified.`);

  console.log("=== Phase 2: Experimental Chromium (--enable-unsafe-webgpu) ===");
  const exp = await withBrowser(server.origin, ["--enable-unsafe-webgpu"], (page) => runModeSuite(page, true));
  assert.equal(exp.hasSmFeature, true, "Expected chromium-experimental-subgroup-matrix with --enable-unsafe-webgpu");

  const e = exp.results;
  assert.equal(e.ff.info.prefillPath, "f32-subgroups");
  assert.equal(e.tf.info.prefillPath, "f16-activations-subgroups");

  assert.equal(e.ft.info.f16Activations, false);
  assert.equal(e.ft.info.subgroupMatrix, true);
  assert.equal(e.ft.info.prefillPath, "subgroup-matrix-f32");
  const dSmF32 = diffLogits(e.ff.logits, e.ft.logits);
  assert.ok(dSmF32.maxAbs < 0.02, `subgroup-matrix-f32 maxAbsDiff=${dSmF32.maxAbs} exceeded 0.02`);
  assert.equal(dSmF32.topA, dSmF32.topB);
  assert.match(e.ft.text, /Paris/);

  assert.equal(e.tt.info.f16Activations, true);
  assert.equal(e.tt.info.subgroupMatrix, true);
  assert.equal(e.tt.info.prefillPath, "subgroup-matrix-f16");
  const dSmF16VsF32 = diffLogits(e.ff.logits, e.tt.logits);
  const dSmF16VsF16 = diffLogits(e.tf.logits, e.tt.logits);
  assert.equal(dSmF16VsF32.topA, dSmF16VsF32.topB);
  assert.match(e.tt.text, /Paris/);

  assert.equal(e.noSubgroups.info.f16Activations, true);
  assert.equal(e.noSubgroups.info.subgroupMatrix, false);
  assert.equal(e.noSubgroups.info.prefillPath, "f16-activations");

  assert.equal(e.publicDirect.info.f16Activations, true);
  assert.equal(e.publicDirect.info.subgroupMatrix, true);
  assert.equal(e.publicDirect.info.prefillPath, "subgroup-matrix-f16");
  assert.match(e.publicDirect.text, /Paris/);

  assert.equal(e.publicWorkerTT.info.f16Activations, true);
  assert.equal(e.publicWorkerTT.info.subgroupMatrix, true);
  assert.equal(e.publicWorkerTT.info.prefillPath, "subgroup-matrix-f16");
  assert.match(e.publicWorkerTT.text, /Paris/);

  assert.equal(e.publicWorkerFT.info.f16Activations, false);
  assert.equal(e.publicWorkerFT.info.subgroupMatrix, true);
  assert.equal(e.publicWorkerFT.info.prefillPath, "subgroup-matrix-f32");
  assert.match(e.publicWorkerFT.text, /Paris/);

  assert.equal(e.publicWorkerDefault.info.f16Activations, false);
  assert.equal(e.publicWorkerDefault.info.subgroupMatrix, false);
  assert.equal(e.publicWorkerDefault.info.prefillPath, "f32-subgroups");

  console.log(
    `PASS experimental Chromium: sm-f32 maxAbsDiff=${dSmF32.maxAbs.toExponential(3)}, ` +
    `sm-f16 vs f32 maxAbsDiff=${dSmF16VsF32.maxAbs.toExponential(3)}, ` +
    `sm-f16 vs f16act maxAbsDiff=${dSmF16VsF16.maxAbs.toExponential(3)}; all 4 combos + Pulse.load direct/worker verified.`
  );
} finally {
  server.close();
}

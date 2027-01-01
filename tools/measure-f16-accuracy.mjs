// Measures output accuracy of all four (f16Activations, subgroupMatrix) prefill modes
// against the default (false, false) baseline on existing prompts (tests/locked/step2/prompts.json
// and bench/step2/workloads.json): logit differences (all-vocab max abs, top-50 max abs, RMSE, Pearson),
// top-1 agreement, and greedy token/text comparison.
// Uses --enable-unsafe-webgpu so subgroup-matrix modes can be evaluated alongside f16Activations.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "../bench/step2/node_modules/playwright-core/index.mjs";
import { CHROME } from "../bench/step2/lib/browser.mjs";
import { startServer } from "../bench/step2/lib/server.mjs";

const MODES = [
  { key: "f32", label: "(false, false) baseline", opts: { f16Activations: false, subgroupMatrix: false } },
  { key: "f16act", label: "(true, false) f16Activations", opts: { f16Activations: true, subgroupMatrix: false } },
  { key: "sm_f32", label: "(false, true) subgroupMatrix f32", opts: { f16Activations: false, subgroupMatrix: true } },
  { key: "sm_f16", label: "(true, true) f16Act + subgroupMatrix", opts: { f16Activations: true, subgroupMatrix: true } },
];

function compareLogits(base, test) {
  const n = base.length;
  let maxAbs = 0, se = 0, ma = 0, mb = 0;
  let topBase = 0, topTest = 0;
  for (let i = 0; i < n; i++) {
    const a = base[i], b = test[i];
    if (a > base[topBase]) topBase = i;
    if (b > test[topTest]) topTest = i;
    const d = Math.abs(a - b);
    if (d > maxAbs) maxAbs = d;
    se += d * d;
    ma += a;
    mb += b;
  }
  ma /= n;
  mb /= n;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < n; i++) {
    const x = base[i] - ma, y = test[i] - mb;
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  // Top-50 by baseline logit
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => base[b] - base[a]).slice(0, 50);
  let top50MaxAbs = 0;
  for (const i of idx) top50MaxAbs = Math.max(top50MaxAbs, Math.abs(base[i] - test[i]));
  return {
    maxAbs,
    top50MaxAbs,
    rmse: Math.sqrt(se / n),
    pearson: ab / Math.sqrt(aa * bb),
    top1Match: topBase === topTest,
    topBase,
    topTest,
    top1Margin: base[topBase] - base[idx[1]],
    regret: base[topBase] - base[topTest],
  };
}

const server = await startServer();
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-f16-acc-"));
let context;
try {
  context = await chromium.launchPersistentContext(profile, {
    executablePath: CHROME,
    headless: true,
    channel: "chromium",
    args: [
      "--enable-gpu",
      "--use-angle=metal",
      "--enable-unsafe-webgpu",
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
    ],
  });
  const page = context.pages()[0] || (await context.newPage());
  await page.goto(server.origin + "/repo/bench/step2/web/blank.html");

  const data = await page.evaluate(async ({ modes }) => {
    const pulse = await import("/repo/pulse-wasm/js/pulse.js");
    const devPrompts = await (await fetch("/repo/tests/locked/step2/prompts.json")).json();
    const workloads = await (await fetch("/repo/bench/step2/workloads.json")).json();
    const cases = [
      ...devPrompts.map((p) => ({
        name: p.name,
        messages: p.messages,
        maxTokens: p.maxTokens ?? 48,
        ignoreEos: p.ignoreEos ?? true,
      })),
      ...workloads.filter((w) => w.name === "p128" || w.name === "p512").map((w) => ({
        name: `bench-${w.name}`,
        messages: w.messages,
        maxTokens: 48,
        ignoreEos: true,
      })),
    ];

    const baseOpts = {
      wasmUrl: "/repo/build/step2/pulse.wasm",
      modelUrl: "/models/qwen2.5-0.5b-instruct-q4_0.gguf",
      tokenizerUrl: "/vocab/qwen2.5.tokenizer.json",
      kernelsUrl: "/repo/vein/kernels/manifest.json",
      cacheWeights: false,
      reuseKv: false,
    };

    const byMode = {};
    for (const m of modes) {
      const engine = await pulse.load({ ...baseOpts, ...m.opts });
      const info = engine.info();
      const runs = [];
      for (const c of cases) {
        const gen = await engine.generate({
          messages: c.messages,
          maxTokens: c.maxTokens,
          temperature: 0,
          ignoreEos: c.ignoreEos,
        });
        const logits = await engine.logits(gen.promptIds);
        runs.push({
          name: c.name,
          promptTokens: gen.promptIds.length,
          ids: Array.from(gen.ids),
          text: gen.text,
          logits: Array.from(logits),
        });
      }
      engine.unload();
      byMode[m.key] = { info, runs };
    }
    return { caseNames: cases.map((c) => c.name), byMode };
  }, { modes: MODES });

  const base = data.byMode.f32;
  console.log(`Measured ${data.caseNames.length} prompts (dev prompts + bench p128/p512):`);
  for (const m of MODES.slice(1)) {
    const cur = data.byMode[m.key];
    console.log(`\n=== ${m.label} (prefillPath=${cur.info.prefillPath}) ===`);
    let worstMaxAbs = 0, worstTop50 = 0, worstRmse = 0, minPearson = 1;
    let top1Agreed = 0, exactGreedy = 0, totalTokens = 0, matchingPrefixSum = 0;
    const textDiffs = [];
    for (let i = 0; i < base.runs.length; i++) {
      const b = base.runs[i], c = cur.runs[i];
      const d = compareLogits(b.logits, c.logits);
      worstMaxAbs = Math.max(worstMaxAbs, d.maxAbs);
      worstTop50 = Math.max(worstTop50, d.top50MaxAbs);
      worstRmse = Math.max(worstRmse, d.rmse);
      minPearson = Math.min(minPearson, d.pearson);
      if (d.top1Match) top1Agreed++;
      let firstDiff = -1;
      for (let t = 0; t < b.ids.length; t++) {
        if (b.ids[t] !== c.ids[t]) { firstDiff = t; break; }
      }
      totalTokens += b.ids.length;
      if (firstDiff === -1) {
        exactGreedy++;
        matchingPrefixSum += b.ids.length;
      } else {
        matchingPrefixSum += firstDiff;
        textDiffs.push({
          name: b.name,
          promptTokens: b.promptTokens,
          firstDiff,
          baseText: b.text,
          curText: c.text,
        });
      }
      console.log(
        `  ${b.name.padEnd(18)} T=${String(b.promptTokens).padStart(3)} ` +
        `maxAbs=${d.maxAbs.toFixed(4)} top50=${d.top50MaxAbs.toFixed(4)} rmse=${d.rmse.toFixed(5)} ` +
        `r=${d.pearson.toFixed(6)} top1=${d.top1Match ? "SAME" : `DIFF(regret=${d.regret.toFixed(4)})`} ` +
        `greedy=${firstDiff === -1 ? "EXACT" : `diff@${firstDiff}/${b.ids.length}`}`
      );
    }
    console.log(
      `Summary [${m.key}]: top1=${top1Agreed}/${base.runs.length}, exactGreedy=${exactGreedy}/${base.runs.length}, ` +
      `matchingPrefixTokens=${matchingPrefixSum}/${totalTokens}, ` +
      `worstMaxAbs=${worstMaxAbs.toFixed(4)}, worstTop50=${worstTop50.toFixed(4)}, ` +
      `worstRmse=${worstRmse.toFixed(5)}, minPearson=${minPearson.toFixed(6)}`
    );
    for (const td of textDiffs) {
      console.log(`  TEXT DIFF [${td.name} @ token ${td.firstDiff}]:`);
      console.log(`    base: ${JSON.stringify(td.baseText.slice(0, 140))}`);
      console.log(`    curr: ${JSON.stringify(td.curText.slice(0, 140))}`);
    }
  }
} finally {
  await context?.close().catch(() => {});
  fs.rmSync(profile, { recursive: true, force: true });
  server.close();
}

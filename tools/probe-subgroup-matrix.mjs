// Probe Chromium's WebGPU features and subgroup-matrix support, with and without --enable-unsafe-webgpu.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "../bench/step2/node_modules/playwright-core/index.mjs";
import { CHROME } from "../bench/step2/lib/browser.mjs";
import { startServer } from "../bench/step2/lib/server.mjs";

async function probe(origin, extraArgs = []) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-sm-probe-"));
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
    await page.goto(origin + "/repo/tests/unit/vein/index.html");
    const version = context.browser()?.version() ?? "unknown";
    const result = await page.evaluate(async () => {
      if (!navigator.gpu) return { error: "no navigator.gpu" };
      const wgslLanguageFeatures = [...(navigator.gpu.wgslLanguageFeatures ?? [])];
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return { error: "no adapter", wgslLanguageFeatures };
      const info = adapter.info || {};
      const features = [...adapter.features].sort();
      const smConfigs = info.subgroupMatrixConfigs
        ? [...info.subgroupMatrixConfigs].map((c) => ({
            componentType: c.componentType,
            resultComponentType: c.resultComponentType,
            M: c.M,
            N: c.N,
            K: c.K,
            minSubgroupSize: c.minSubgroupSize,
            maxSubgroupSize: c.maxSubgroupSize,
          }))
        : null;
      const smFeature = features.find((f) => f.includes("subgroup-matrix") || f.includes("subgroup_matrix")) ?? null;
      let compileTest = null;
      if (smFeature) {
        try {
          const req = [smFeature, ...["subgroups", "shader-f16"].filter((f) => adapter.features.has(f))];
          const device = await adapter.requestDevice({ requiredFeatures: req });
          const tests = [
            { name: "f32_8x8x8", directive: "chromium_experimental_subgroup_matrix", type: "f32", outType: "f32" },
            { name: "f16_8x8x8", directive: "chromium_experimental_subgroup_matrix", type: "f16", outType: "f16" },
            { name: "f16_f32_8x8x8", directive: "chromium_experimental_subgroup_matrix", type: "f16", outType: "f32" },
          ];
          compileTest = {};
          for (const t of tests) {
            const code = `
              enable ${t.directive};
              ${t.type === "f16" || t.outType === "f16" ? "enable f16;" : ""}
              @group(0) @binding(0) var<storage, read> a: array<${t.type}>;
              @group(0) @binding(1) var<storage, read> b: array<${t.type}>;
              @group(0) @binding(2) var<storage, read_write> c: array<${t.outType}>;
              @compute @workgroup_size(32, 1, 1)
              fn main() {
                let lhs = subgroupMatrixLoad<subgroup_matrix_left<${t.type}, 8, 8>>(&a, 0u, false, 8u);
                let rhs = subgroupMatrixLoad<subgroup_matrix_right<${t.type}, 8, 8>>(&b, 0u, false, 8u);
                var acc = subgroup_matrix_result<${t.outType}, 8, 8>(0);
                acc = subgroupMatrixMultiplyAccumulate(lhs, rhs, acc);
                subgroupMatrixStore(&c, 0u, acc, false, 8u);
              }
            `;
            device.pushErrorScope("validation");
            const mod = device.createShaderModule({ code });
            const infoMsgs = (await mod.getCompilationInfo()).messages.map((m) => `${m.type}:${m.lineNum}:${m.message}`);
            const modErr = await device.popErrorScope();
            let pipeErr = null;
            if (!modErr) {
              try {
                await device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
              } catch (e) {
                pipeErr = String(e.message || e);
              }
            }
            compileTest[t.name] = { modErr: modErr?.message ?? null, pipeErr, infoMsgs };
          }
          device.destroy();
        } catch (e) {
          compileTest = { error: String(e.message || e) };
        }
      }
      return {
        adapter: {
          vendor: info.vendor,
          architecture: info.architecture,
          device: info.device,
          description: info.description,
          subgroupMinSize: info.subgroupMinSize,
          subgroupMaxSize: info.subgroupMaxSize,
        },
        features,
        wgslLanguageFeatures,
        smFeature,
        smConfigs,
        compileTest,
      };
    });
    return { version, extraArgs, ...result };
  } finally {
    await context?.close();
    fs.rmSync(profile, { recursive: true, force: true });
  }
}

const server = await startServer();
try {
  console.log(JSON.stringify({
    defaultFlags: await probe(server.origin, []),
    unsafeWebGPU: await probe(server.origin, ["--enable-unsafe-webgpu"]),
  }, null, 2));
} finally {
  server.close();
}

// Full Chromium build (not the headless shell) on the real Apple GPU. Refuses a software adapter.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "../node_modules/playwright-core/index.mjs";

export const CHROME = process.env.PLASMA_CHROME || path.join(os.homedir(),
  "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");

export async function launch() {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "plasma-d-profile-"));
  const context = await chromium.launchPersistentContext(profile, {
    executablePath: CHROME,
    headless: process.env.PLASMA_HEADED !== "1",
    // new headless mode of the full browser: same GPU process and Metal backend as a window
    channel: "chromium",
    args: ["--enable-gpu", "--use-angle=metal", "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"],
  });
  const page = context.pages()[0] || (await context.newPage());
  return {
    context, page, profile,
    version: context.browser()?.version() ?? "unknown",
    async close() {
      await context.close();
      fs.rmSync(profile, { recursive: true, force: true });
    },
  };
}

export async function adapterInfo(page) {
  const info = await page.evaluate(async () => {
    const a = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }));
    if (!a) return null;
    const i = a.info || {};
    return { vendor: i.vendor, architecture: i.architecture, description: i.description, fallback: !!(i.isFallbackAdapter ?? a.isFallbackAdapter),
      shaderF16: a.features.has("shader-f16"), maxBufferSize: a.limits.maxBufferSize,
      maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, userAgent: navigator.userAgent };
  });
  if (!info || info.fallback || !/apple/i.test(info.vendor || ""))
    throw new Error("WebGPU adapter is not the Apple GPU: " + JSON.stringify(info));
  return info;
}

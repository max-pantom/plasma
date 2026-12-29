// Draws demo-pulse/og.png (1200x630) and apple-touch-icon.png from code, with the numbers read from
// demo-pulse/data/benchmarks.json. Run after changing either: node scripts/make-pulse-og.mjs
// Needs Playwright's Chromium (npm ci in bench/step2).
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dirname, "..");
const { chromium } = createRequire(join(root, "bench/step2/package.json"))("playwright-core");
const data = JSON.parse(await readFile(join(root, "demo-pulse/data/benchmarks.json"), "utf8"));
const metric = (id) => Object.values(data.groups).flatMap((g) => g.metrics).find((m) => m.id === id);
const font = async (name) => (await readFile(join(root, "demo-pulse/fonts", name))).toString("base64");

const C = Math.cos(Math.PI / 6);
const p = (x, y, z) => `${((x - y) * C).toFixed(1)},${((x + y) * 0.5 - z).toFixed(1)}`;
let plates = "";
for (let i = 0; i < 14; i++) {
  const z = i * 17, w = 170, h = 11;
  const face = (points, fill) => `<polygon points="${points.join(" ")}" fill="${fill}" stroke="#fff1ee" stroke-width="1.2" stroke-linejoin="round"/>`;
  plates += face([p(0, w, z), p(w, w, z), p(w, w, z + h), p(0, w, z + h)], "#8f0a22") +
    face([p(w, 0, z), p(w, w, z), p(w, w, z + h), p(w, 0, z + h)], "#5e0314") +
    face([p(0, 0, z + h), p(w, 0, z + h), p(w, w, z + h), p(0, w, z + h)], "#a80f2a");
}
const figures = [
  [metric("pulse.decode.p512").display.ratio, "faster writing than WebLLM"],
  [metric("kv.repeat2000").display.speedup, "faster repeated prompts"],
  [metric("pulse.engine").display.plasma, "engine, gzipped"],
];
const html = `<style>
@font-face { font-family: G; src: url(data:font/woff2;base64,${await font("geist-sans-latin-500-normal.woff2")}); }
@font-face { font-family: M; src: url(data:font/woff2;base64,${await font("commit-mono-latin-400-normal.woff2")}); }
body { margin: 0; width: 1200px; height: 630px; background: #d61c3a; color: #fff7f5; font-family: G; position: relative; overflow: hidden; }
h1 { position: absolute; left: 64px; top: 36px; margin: 0; font-size: 150px; letter-spacing: -0.05em; line-height: 1; }
h2 { position: absolute; left: 68px; top: 206px; margin: 0; font-size: 46px; letter-spacing: -0.02em; font-weight: 500; }
ul { position: absolute; left: 68px; bottom: 56px; margin: 0; padding: 0; list-style: none; display: flex; gap: 40px; }
li { border-top: 2px solid #fff1ee; padding-top: 14px; width: 250px; }
b { display: block; font-size: 46px; letter-spacing: -0.04em; font-weight: 500; white-space: nowrap; }
span { font: 18px M; }
svg { position: absolute; right: 70px; top: 70px; }
</style>
<h1>Plasma</h1><h2>written in Blood 🩸</h2>
<svg width="310" height="410" viewBox="-160 -240 320 420">${plates}</svg>
<ul>${figures.map(([n, label]) => `<li><b>${n}</b><span>${label}</span></li>`).join("")}</ul>`;

const browser = await chromium.launch({ executablePath: process.env.PULSE_CHROMIUM ?? join(homedir(),
  "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing") });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: join(root, "demo-pulse/og.png") });
await page.setViewportSize({ width: 180, height: 180 });
const icon = await readFile(join(root, "demo-pulse/favicon.svg"), "utf8");
await page.setContent(`<style>body{margin:0}svg{display:block;width:180px;height:180px}</style>${icon}`);
await page.screenshot({ path: join(root, "demo-pulse/apple-touch-icon.png") });
await browser.close();

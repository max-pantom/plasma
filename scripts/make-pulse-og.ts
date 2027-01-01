// Draws demo-pulse/og.png (1200x630) and apple-touch-icon.png from code, with the numbers read from
// demo-pulse/data/benchmarks.json. Run after changing either: node scripts/make-pulse-og.ts
// Needs Playwright's Chromium (npm ci in bench/step2).
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dirname, "..");
const { chromium } = createRequire(join(root, "bench/step2/package.json"))("playwright-core");
type Metric = { id: string; [key: string]: any };
const data: { groups: Record<string, { metrics: Metric[] }>; [key: string]: any } = JSON.parse(await readFile(join(root, "demo-pulse/data/benchmarks.json"), "utf8"));
const metric = (id: string) => Object.values(data.groups).flatMap((g) => g.metrics).find((m) => m.id === id)!;
const font = async (name: string) => (await readFile(join(root, "demo-pulse/fonts", name))).toString("base64");

// Four isometric plates, one for each part, with their names.
const C = Math.cos(Math.PI / 6);
const p = (x: number, y: number, z: number) => `${((x - y) * C).toFixed(1)},${((x + y) * 0.5 - z).toFixed(1)}`;
const face = (points: string[], fill: string) => `<polygon points="${points.join(" ")}" fill="${fill}" stroke="#fff1ee" stroke-width="1.5" stroke-linejoin="round"/>`;
let plates = "";
["Vein", "Capillary", "Pulse", "Cell"].forEach((name, i) => {
  const z = i * 92, w = 120, h = 22;
  plates += face([p(0, w, z), p(w, w, z), p(w, w, z + h), p(0, w, z + h)], "#8f0a22") +
    face([p(w, 0, z), p(w, w, z), p(w, w, z + h), p(w, 0, z + h)], "#5e0314") +
    face([p(0, 0, z + h), p(w, 0, z + h), p(w, w, z + h), p(0, w, z + h)], "#a80f2a") +
    `<text x="130" y="${60 - z}" fill="#fff7f5" font-family="M" font-size="24">${name}</text>`;
});
const speed = metric("cell.wasmSpeed").ratio;
const figures = [
  [`${speed.min}–${speed.max}×`, "Cell (WASM) vs JS tokenizers, Node 22"],
  [`${metric("pulse.decode.p128").ratio.value}–${metric("pulse.decode.p512").ratio.value}×`, "Pulse generation speed vs WebLLM"],
  [metric("pulse.memory").display.ratio, "peak memory vs WebLLM"],
];
const html = `<style>
@font-face { font-family: G; src: url(data:font/woff2;base64,${await font("geist-sans-latin-500-normal.woff2")}); }
@font-face { font-family: M; src: url(data:font/woff2;base64,${await font("commit-mono-latin-400-normal.woff2")}); }
body { margin: 0; width: 1200px; height: 630px; background: #d61c3a; color: #fff7f5; font-family: G; position: relative; overflow: hidden; }
h1 { position: absolute; left: 64px; top: 64px; margin: 0; width: 640px; font-size: 62px; letter-spacing: -0.035em; line-height: 1.08; font-weight: 500; }
h2 { position: absolute; left: 66px; top: 224px; margin: 0; font: 22px M; }
ul { position: absolute; left: 68px; bottom: 56px; margin: 0; padding: 0; list-style: none; display: grid; gap: 22px; }
li { display: flex; align-items: baseline; gap: 20px; }
b { width: 270px; font-size: 40px; letter-spacing: -0.035em; font-weight: 500; white-space: nowrap; }
span { font: 18px M; }
svg { position: absolute; right: 20px; top: 90px; }
</style>
<h1>Run a language model in your browser</h1><h2>Plasma · pulse.primitive8.cc</h2>
<svg width="420" height="440" viewBox="-115 -320 390 410">${plates}</svg>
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

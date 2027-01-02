// Draws demo-pulse/og.png (1200x630) and apple-touch-icon.png from the site's own logo, icons and fonts.
// Run after changing any of them: node scripts/make-pulse-og.ts
// Needs Playwright's Chromium (npm ci in bench/step2).
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dirname, "..");
const site = join(root, "demo-pulse");
const { chromium } = createRequire(join(root, "bench/step2/package.json"))("playwright-core");
const font = async (name: string) => (await readFile(join(site, "fonts", name))).toString("base64");
const wordmark = await readFile(join(site, "pulse-wordmark.svg"), "utf8");

// The four icons, taken from the top of the family page.
const family = await readFile(join(site, "family.html"), "utf8");
const marks = family.slice(family.indexOf('<div class="marks">'), family.indexOf("<h1>"));
const icons = [...marks.matchAll(/--part:var\(--(\w+)\)">(<svg.*?<\/svg>)/g)];
if (icons.length !== 4) throw new Error(`Expected 4 icons in family.html, found ${icons.length}`);
const css = await readFile(join(site, "pulse.css"), "utf8");
const colour = (name: string) => css.match(new RegExp(`--${name}:(#[0-9a-f]{3,6})`, "i"))![1];

// Lines spreading out from behind the tiles, like the ones behind the site. They stay above the headline.
const C = [885, 315];
const ends = [[-40, -60], [-40, 150], [-40, 300], [330, -40]];
const rays = ends.map(([x, y]) => `<path d="M${C}L${x} ${y}"/>`).join("") +
  [[1, 0.55], [2, 0.78], [3, 0.72]].map(([i, t]) => `<rect x="${C[0] + (ends[i][0] - C[0]) * t - 4}" y="${C[1] + (ends[i][1] - C[1]) * t - 4}" width="8" height="8"/>`).join("");

const html = `<style>
@font-face { font-family: G; src: url(data:font/woff2;base64,${await font("Geist-Variable.woff2")}); font-weight: 100 900; }
body { margin: 0; width: 1200px; height: 630px; background: #080808; color: #fff; font-family: G; position: relative; overflow: hidden; }
.rays { position: absolute; inset: 0; stroke: #2a2a2a; stroke-width: 1.5; }
.rays rect { fill: ${colour("pulse")}; stroke: none; }
.mark { position: absolute; left: 56px; top: 56px; }
.mark svg { display: block; width: 264px; height: 96px; }
h1 { position: absolute; left: 56px; bottom: 50px; margin: 0; width: 490px; font-size: 76px; line-height: 80px; letter-spacing: -0.03em; font-weight: 500; }
.tiles { position: absolute; right: 0; top: 0; width: 630px; height: 630px; display: grid; grid-template: 1fr 1fr / 1fr 1fr; }
.tiles div { display: grid; place-items: center; }
.tiles svg { width: 230px; height: 230px; fill: #080808; }
.k-neck { display: none; } /* only seen while the Cell icon moves */
</style>
<svg class="rays" width="1200" height="630">${rays}</svg>
<div class="mark">${wordmark}</div>
<h1>Run AI models in your browser</h1>
<div class="tiles">${icons.map(([, name, svg]) => `<div style="background:${colour(name)}">${svg}</div>`).join("")}</div>`;

const browser = await chromium.launch({ executablePath: process.env.PULSE_CHROMIUM ?? join(homedir(),
  "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing") });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: join(site, "og.png") });
await page.setViewportSize({ width: 180, height: 180 });
const icon = await readFile(join(site, "favicon.svg"), "utf8");
await page.setContent(`<style>body{margin:0}svg{display:block;width:180px;height:180px}</style>${icon}`);
await page.screenshot({ path: join(site, "apple-touch-icon.png") });
await browser.close();

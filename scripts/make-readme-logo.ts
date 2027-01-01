// Draws docs/pulse-logo.gif, the moving logo at the top of README.md, by running the site's own demo-pulse/logo.js one frame at a time.
// Run after changing the logo or its animation: node scripts/make-readme-logo.ts
// Needs ffmpeg and Playwright's Chromium (npm ci in bench/step2).
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";

const root = join(import.meta.dirname, "..");
const site = join(root, "demo-pulse");
const { chromium } = createRequire(join(root, "bench/step2/package.json"))("playwright-core");
const script = await readFile(join(site, "logo.js"), "utf8");
const wordmark = await readFile(join(site, "pulse-wordmark.svg"), "utf8");
const [, , W, H] = wordmark.match(/viewBox="([^"]+)"/)![1].split(" ").map(Number);

const FPS = 50, SCALE = 6, REST = 1.6; // GIFs cannot play 60 frames a second; 50 is the fastest browsers keep to.
const num = (name: string) => Number(script.match(new RegExp(`${name} = (\\d+)`))![1]);
const moving = num("FILL") + 2 * num("BEAT"); // one fill, two pulses, then a rest on the still logo

const out = await mkdtemp(join(tmpdir(), "pulse-logo-"));
const browser = await chromium.launch({ executablePath: process.env.PULSE_CHROMIUM ?? join(homedir(),
  "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing") });
try {
  const page = await browser.newPage({ viewport: { width: Math.ceil(W), height: Math.ceil(H) }, deviceScaleFactor: SCALE });
  await page.setContent(`<style>body{margin:0}svg{display:block}</style><a class="mark"><img alt="Pulse" src="data:image/svg+xml;base64,${Buffer.from(wordmark).toString("base64")}"></a>`);
  // A clock this script moves by hand, so every frame is exact.
  await page.evaluate(async (code: string) => {
    const w = window as any;
    w.now = 0;
    performance.now = () => w.now;
    window.requestAnimationFrame = (f) => { w.next = f; return 1; };
    const { logo } = await import(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
    await logo();
    document.querySelector(".mark")!.dispatchEvent(new Event("pointerenter")); // keeps the pulses going
  }, script);
  const frames = Math.round((moving / 1000) * FPS);
  for (let i = 0; i < frames; i++) {
    await page.evaluate((t: number) => { const w = window as any; w.now = t; w.next(t); }, (i * 1000) / FPS);
    await page.screenshot({ path: join(out, `${String(i).padStart(4, "0")}.png`) });
  }
  execFileSync("ffmpeg", ["-v", "error", "-y", "-framerate", String(FPS), "-i", join(out, "%04d.png"), "-filter_complex",
    `tpad=stop_mode=clone:stop_duration=${REST},split[a][b];[a]palettegen=max_colors=64:reserve_transparent=0[p];[b][p]paletteuse=dither=none:diff_mode=rectangle`,
    "-loop", "0", join(root, "docs/pulse-logo.gif")]);
} finally {
  await browser.close();
  await rm(out, { recursive: true, force: true });
}

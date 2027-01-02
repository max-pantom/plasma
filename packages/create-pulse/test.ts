// Run: node --test packages/create-pulse/test.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";

const bin = join(import.meta.dirname, "bin.ts");
const create = (cwd: string, args: string[], agent = "") =>
  execFileSync(process.execPath, [bin, ...args], { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, npm_config_user_agent: agent } });

test("every template makes a named project that git can use", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "create-pulse-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const template of ["react", "vue", "svelte", "vanilla"]) {
    const out = create(dir, [`My ${template}`, "--template", template]);
    const app = join(dir, `My ${template}`);
    assert.match(out, /npm install\n {2}npm run dev/);
    const pkg = JSON.parse(readFileSync(join(app, "package.json"), "utf8"));
    assert.equal(pkg.name, `my-${template}`);
    const { version } = JSON.parse(readFileSync(join(import.meta.dirname, "../pulse/package.json"), "utf8"));
    assert.equal(pkg.dependencies["@primitive8/pulse"], `^${version}`);
    assert.match(readFileSync(join(app, ".gitignore"), "utf8"), /^node_modules$/m);
    assert.ok(existsSync(join(app, "index.html")));
    for (const file of [...SHARED, ...OWN[template]]) assert.ok(existsSync(join(app, file)), `${template} is missing ${file}`);
    checkSelfContained(app, template);
  }
});

const SHARED = [
  "public/fonts/Geist-Variable.woff2", "public/fonts/GeistMono-Variable.woff2", "public/fonts/GeistPixel-Square.woff2", "public/fonts/LICENSE-geist.txt",
  "public/favicon.svg", "src/assets/pulse-wordmark.svg", "src/styles/chat.css", "src/config.ts",
  "src/core/controller.ts", "src/core/view.ts", "src/core/markdown.ts", "src/core/rays.ts", "src/core/art.ts",
];
const parts = (ext: string) => ["Toolbar", "Alerts", "Stage", "Transcript", "Turn", "Composer", "Settings", "Models", "StatusBar", "Confirm", "Icon"].map((name) => `src/components/${name}.${ext}`);
const OWN: Record<string, string[]> = {
  react: ["src/main.tsx", "src/App.tsx", "src/useChat.ts", ...parts("tsx")],
  vue: ["src/main.ts", "src/App.vue", "src/useChat.ts", "src/components/Empty.vue", ...parts("vue")],
  svelte: ["src/main.ts", "src/App.svelte", "svelte.config.js", "src/components/Empty.svelte", ...parts("svelte")],
  vanilla: ["src/main.ts", ...["toolbar", "stage", "transcript", "composer", "settings", "models", "statusBar", "confirm", "h"].map((name) => `src/ui/${name}.ts`)],
};

// A created project stands alone: every relative import is inside it, and nothing points back at the shared folder
// or sends anything to an analytics host.
function checkSelfContained(app: string, template: string) {
  for (const name of readdirSync(app, { recursive: true, encoding: "utf8" })) {
    const path = join(app, name);
    if (!statSync(path).isFile() || !/\.(tsx?|vue|svelte|css|html|json|js|svg)$/.test(name)) continue;
    const text = readFileSync(path, "utf8");
    assert.doesNotMatch(text, /_shared/, `${template}/${name} points at the shared folder`);
    assert.doesNotMatch(text, /signal\.primitive8|\/t\/pulse\.js|window\.signal|googletagmanager|google-analytics|sendBeacon/, `${template}/${name} has analytics`);
    for (const [, from] of text.matchAll(/(?:from |import )"(\.[^"]*)"/g)) {
      const target = resolve(dirname(path), from);
      assert.ok(target.startsWith(app) && ["", ".ts", ".tsx"].some((ext) => existsSync(target + ext)), `${template}/${name} imports ${from}, which is not there`);
    }
    for (const [, url] of text.matchAll(/url\((\/[^)]+)\)/g)) assert.ok(existsSync(join(app, "public", url)), `${template}/${name} links ${url}, which is not there`);
  }
}

test("the next steps use the package manager that ran it, and a full folder is refused", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "create-pulse-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  assert.match(create(dir, ["app"], "pnpm/10.0.0 npm/? node/v22"), /pnpm install\n {2}pnpm run dev/);
  assert.throws(() => create(dir, ["app"]), /not empty/);
  assert.throws(() => create(dir, ["other", "--template", "angular"]), /unknown template/);
});

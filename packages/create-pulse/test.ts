// Run: node --test packages/create-pulse/test.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
  }
});

test("the next steps use the package manager that ran it, and a full folder is refused", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "create-pulse-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  assert.match(create(dir, ["app"], "pnpm/10.0.0 npm/? node/v22"), /pnpm install\n {2}pnpm run dev/);
  assert.throws(() => create(dir, ["app"]), /not empty/);
  assert.throws(() => create(dir, ["other", "--template", "angular"]), /unknown template/);
});

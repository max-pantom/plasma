#!/usr/bin/env node
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const force = args.includes("--force") || args.includes("-f");
const help = args.includes("--help") || args.includes("-h");
const TEMPLATES = ["react", "vue", "svelte", "vanilla"];
let template: string | undefined;
const positional: string[] = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--template" || args[i] === "-t") template = args[++i] ?? "";
  else if (args[i].startsWith("--template=")) template = args[i].slice("--template=".length);
  else if (!args[i].startsWith("-")) positional.push(args[i]);
}

if (help) {
  console.log("Usage: npm create @primitive8/pulse@latest [directory] -- [--template react|vue|svelte|vanilla] [--force]");
  process.exit(0);
}

if (template !== undefined && !TEMPLATES.includes(template)) {
  console.error(`Error: unknown template "${template}". Use ${TEMPLATES.join(", ")}.`);
  process.exit(1);
}

let dirArg = positional[0];
if (!dirArg) {
  if (process.stdin.isTTY) {
    const rl = createInterface({ input: process.stdin, output: process.stdout });
    const answer = (await rl.question("Project directory (pulse-chat): ")).trim();
    rl.close();
    dirArg = answer || "pulse-chat";
  } else {
    dirArg = "pulse-chat";
  }
}

const target = resolve(process.cwd(), dirArg);
if (existsSync(target) && readdirSync(target).length > 0 && !force) {
  console.error(`Error: ${dirArg} is not empty. Pass --force to overwrite.`);
  process.exit(1);
}

if (!template) {
  template = "react";
  if (process.stdin.isTTY) {
    const rl = createInterface({ input: process.stdin, output: process.stdout });
    const answer = (await rl.question("Template: react, vue, svelte or vanilla (react): ")).trim().toLowerCase();
    rl.close();
    if (TEMPLATES.includes(answer)) template = answer;
  }
}

const here = dirname(fileURLToPath(import.meta.url));
mkdirSync(target, { recursive: true });
// What every template shares (the chat itself, styles, fonts, settings), then the framework's own files.
for (const part of ["_shared", template]) cpSync(resolve(here, "templates", part), target, { recursive: true });

const pkgPath = resolve(target, "package.json");
const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
const slug = basename(target)
  .toLowerCase()
  .replace(/[^a-z0-9._-]+/g, "-")
  .replace(/^[-._]+|[-._]+$/g, "") || "pulse-chat";
pkg.name = slug;
writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + "\n");
// Written here because npm leaves .gitignore files out of published packages.
const ignorePath = resolve(target, ".gitignore");
if (!existsSync(ignorePath)) writeFileSync(ignorePath, "node_modules\ndist\n*.local\n.DS_Store\n");

// npm, pnpm, yarn and bun all say who they are when they run a create command.
const manager = /^(pnpm|yarn|bun)\//.exec(process.env.npm_config_user_agent ?? "")?.[1] ?? "npm";

console.log(`Created a Pulse chat app (${template}, TypeScript) in ${dirArg}\n`);
console.log("Next steps:");
if (dirArg !== ".") console.log(`  cd ${dirArg}`);
console.log(`  ${manager} install`);
console.log(`  ${manager} run dev`);
console.log("\nThen open http://localhost:5173 (WebGPU works on localhost without HTTPS).");

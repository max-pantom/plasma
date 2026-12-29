#!/usr/bin/env node
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const force = args.includes("--force") || args.includes("-f");
const help = args.includes("--help") || args.includes("-h");
const positional = args.filter(a => !a.startsWith("-"));

if (help) {
  console.log("Usage: npm create @primitive8/pulse@latest [directory] [--force]");
  process.exit(0);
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

const here = dirname(fileURLToPath(import.meta.url));
const template = resolve(here, "template");
mkdirSync(target, { recursive: true });
cpSync(template, target, { recursive: true });

const pkgPath = resolve(target, "package.json");
const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
const slug = basename(target)
  .toLowerCase()
  .replace(/[^a-z0-9._-]+/g, "-")
  .replace(/^[-._]+|[-._]+$/g, "") || "pulse-chat";
pkg.name = slug;
writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + "\n");

console.log(`Created Pulse chat app in ${dirArg}\n`);
console.log("Next steps:");
if (dirArg !== ".") console.log(`  cd ${dirArg}`);
console.log("  npm install");
console.log("  npm run dev");
console.log("\nThen open http://localhost:5173 (WebGPU works on localhost without HTTPS).");

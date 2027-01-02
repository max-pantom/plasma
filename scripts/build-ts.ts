// Writes the browser JavaScript of the three engine files next to their TypeScript source: pulse-wasm/js/{pulse,kv}.js,
// vein/js/capillary.js and plasma-tok-wasm/js/plasma-tok.js. They are ignored by git. The locked benchmarks and tests, the demos
// and the deploy scripts load the engine from those paths, and a browser cannot run TypeScript.
//   node scripts/build-ts.ts        (Node 22.18 or newer runs .ts files directly)
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const ENGINE = ["pulse-wasm/js/pulse.ts", "pulse-wasm/js/kv.ts", "pulse-wasm/js/json.ts", "vein/js/capillary.ts", "plasma-tok-wasm/js/plasma-tok.ts"];

export function toJs(path: string): string {
  return ts.transpileModule(readFileSync(path, "utf8"), {
    fileName: path,
    compilerOptions: { target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext, verbatimModuleSyntax: true, rewriteRelativeImportExtensions: true },
  }).outputText;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  for (const file of ENGINE) writeFileSync(join(root, file.replace(/\.ts$/, ".js")), toJs(join(root, file)));
  console.log(`wrote ${ENGINE.length} engine files`);
}

// Gives every script and stylesheet of a built site an address that changes with each release, so a browser
// never mixes a new page with an old file it kept. Run by deploy-pulse-demo.sh: node scripts/stamp-site.ts <dist>
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const dist = process.argv[2];
if (!dist) throw new Error("usage: stamp-site.ts <dist>");
const files = (readdirSync(dist, { recursive: true }) as string[]).sort();
const hash = createHash("sha256");
for (const f of files) if (/\.(js|css|wasm|wgsl|svg)$/.test(f)) hash.update(f).update(readFileSync(join(dist, f)));
const v = hash.digest("hex").slice(0, 10);
let count = 0;
const stamp = (file: string, pattern: RegExp) => {
  const path = join(dist, file), before = readFileSync(path, "utf8");
  const after = before.replace(pattern, (_, start, url, end) => { count++; return `${start}${url}?v=${v}${end}`; });
  if (after !== before) writeFileSync(path, after);
};
for (const f of files) {
  if (f.endsWith(".html")) stamp(f, /((?:src|href)=")((?!https?:)[^"?#:]+\.(?:js|css|svg))(")/g);
  // Every relative path to a script, the engine or the kernel list. One address per file, or it would load twice.
  else if (f.endsWith(".js") && f !== "torph.js") stamp(f, /(["'])(\.\.?\/[^"'?\s]+(?:\.js|\.wasm|\/manifest\.json))(["'])/g);
}
if (!count) throw new Error("stamp-site: nothing to stamp");
console.log(`stamped ${count} addresses with ?v=${v}`);

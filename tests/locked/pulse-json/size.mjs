// Card limits: the schema checker, the main entry and the packed package. node size.mjs PACKAGE_DIR TARBALL RESULTS
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
const [pkg, tarball, results] = process.argv.slice(2);
const read = (file) => fs.readFileSync(path.join(pkg, "dist", file));
const gz = (...files) => zlib.gzipSync(Buffer.concat(files.map(read)), { level: 9 }).length;
let ok = false, detail;
try {
  const checker = gz("engine/pulse-wasm/js/json.js"), main = gz("index.js", "turns.js"), packed = fs.statSync(tarball).size;
  // At the lock: main entry 5151 bytes, packed 2281724 bytes.
  ok = checker <= 8192 && main <= 5151 + 512 && packed <= 2281724 + 25600 && !/import\s[^;]*json\.js|from\s*"[^"]*json\.js"/.test(read("index.js") + read("engine/pulse-wasm/js/pulse.js"));
  detail = `checker ${checker}/8192, main entry ${main}/${5151 + 512}, packed ${packed}/${2281724 + 25600}`;
} catch (error) { detail = error.message; }
console.log(`${ok ? "ok  " : "FAIL"} size: ${detail}`);
fs.appendFileSync(results, JSON.stringify({ name: "size", ok }) + "\n");

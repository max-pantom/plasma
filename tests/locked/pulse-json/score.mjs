// Adds up the results. Every name in names.json must have passed; a check that never ran counts as failed.
import fs from "node:fs";
const [results, names] = process.argv.slice(2);
const seen = new Map();
for (const line of fs.readFileSync(results, "utf8").split("\n").filter(Boolean)) {
  const { name, ok } = JSON.parse(line);
  seen.set(name, (seen.get(name) ?? true) && ok);
}
const { checks, equivalence } = JSON.parse(fs.readFileSync(names, "utf8"));
const passed = checks.filter((name) => seen.get(name) === true).length;
const same = equivalence.every((name) => seen.get(name) === true);
console.log(`metric=${passed}/${checks.length} equivalence=${same ? "PASS" : "FAIL"}`);
process.exit(passed === checks.length && same ? 0 : 1);

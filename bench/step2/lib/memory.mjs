import { spawn, execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const script = path.join(path.dirname(fileURLToPath(import.meta.url)), "footprint.py");

// The browser process is the one started with this profile folder; renderers and the GPU process are its children.
export function browserPid(profile) {
  const rows = execFileSync("ps", ["-axww", "-o", "pid=,command="], { encoding: "utf8" }).split("\n");
  const row = rows.find((r) => r.includes(profile) && !r.includes("--type="));
  if (!row) throw new Error("browser process not found");
  return Number(row.trim().split(/\s+/)[0]);
}

export function sampleMemory(pid) {
  const child = spawn("python3", ["-I", script, String(pid)], { stdio: ["pipe", "pipe", "inherit"] });
  let out = "";
  child.stdout.on("data", (d) => (out += d));
  const done = new Promise((ok) => child.on("exit", () => ok(JSON.parse(out))));
  return { stop: () => (child.stdin.end(), done) };
}

// node tools/quality/webllm-run.mjs score|speed   (run under tools/quality/heavy.sh)
// Reads the shared quality inputs from $QUALITY_REF (read-only), writes build/webllm-quality/.
// score resumes where it stopped and exits 75 after SLICE seconds so the lock is released.
import fs from "node:fs";
import path from "node:path";
import { startServer, REPO } from "../../bench/step2/lib/server.mjs";
import { launch, adapterInfo } from "../../bench/step2/lib/browser.mjs";

const mode = process.argv[2];
const out = path.join(REPO, "build/webllm-quality");
const ref = path.join(out, "ref"); // symlink to the shared build/quality
fs.mkdirSync(out, { recursive: true });
if (!fs.existsSync(ref)) fs.symlinkSync(process.env.QUALITY_REF, ref);
const read = (name) => fs.readFileSync(path.join(ref, name), "utf8");
const inputs = JSON.parse(read("inputs.json"));
const requests = (name) => read(`${name}.req`).trim().split("\n").map((line) => {
  const [type, n, ...rest] = line.split(" ");
  const nums = rest.map(Number), ids = nums.slice(0, Number(n)), tail = nums.slice(Number(n));
  return { type, ids, labels: tail.slice(1) };
});
const prompts = JSON.parse(fs.readFileSync(path.join(REPO, "tools/quality/prompts.json")));
const chatText = (t) => "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant." +
  `<|im_end|>\n<|im_start|>user\n${t}<|im_end|>\n<|im_start|>assistant\n`;

const server = await startServer();
const browser = await launch();
let code = 0;
try {
  const page = browser.page;
  page.on("pageerror", (e) => console.error(String(e)));
  await page.goto(`${server.origin}/repo/tools/quality/webllm.html`);
  await page.waitForFunction(() => window.q);
  const info = await adapterInfo(page);
  await page.evaluate((score) => window.q.load(score), mode === "score");
  const meta = { browser: browser.version, adapter: info.architecture, shaderF16: info.shaderF16 };
  if (mode === "score") await score(page, meta);
  else if (mode === "speed") await speed(page, meta);
  else throw new Error("mode: score|speed");
} finally {
  await browser.close();
  server.close();
}
process.exit(code);

async function score(page, meta) {
  const file = path.join(out, "score.json");
  const done = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file)) : { meta, text: {}, arc: {}, chat: {} };
  const deadline = Date.now() + 1000 * Number(process.env.SLICE || 180);
  const jobs = [];
  for (let i = 0; i < 20; i++) jobs.push(["chat", i, async () => {
    const r = requests(`chat-${Math.floor(i / 5)}`)[i % 5];
    return page.evaluate(([t, ids]) => window.q.chat(t, ids), [chatText(prompts[i][1]), r.ids]);
  }]);
  for (let i = 0; i < inputs.arc_gold.length; i++) jobs.push(["arc", i, async () => {
    const r = requests(`arc-${Math.floor(i / 50)}`)[i % 50];
    return page.evaluate(([ids, l]) => window.q.choice(ids, l), [r.ids, r.labels]);
  }]);
  for (const [name, target] of Object.entries(inputs.targets)) target.tokens.forEach((gold, i) => jobs.push(["text", `${name}-${i}`, async () => {
    const chunk = `${name}-${Math.floor(i / 4)}`;
    const r = requests(chunk)[i % 4];
    if (r.ids.slice(128).join() !== gold.join()) throw new Error("targets differ from request " + chunk);
    return page.evaluate(([ids, url, o]) => window.q.textBlock(ids, url, o),
      [r.ids, `/repo/build/webllm-quality/ref/metal/A-${chunk}.f32`, (i % 4) * 128]);
  }]));
  for (const [kind, key, job] of jobs) {
    if (key in done[kind]) continue;
    if (Date.now() > deadline) { code = 75; break; }
    done[kind][key] = await job();
    if (kind === "text") console.log(key, "cut", done[kind][key].cut, "ppl", Math.exp(done[kind][key].rows.reduce((s, x) => s + x[0], 0) / 128).toFixed(2),
      "A", Math.exp(done[kind][key].rows.reduce((s, x) => s + x[3], 0) / 128).toFixed(2));
    fs.writeFileSync(file, JSON.stringify(done));
  }
  console.log("done", Object.keys(done.chat).length, "chat", Object.keys(done.arc).length, "arc", Object.keys(done.text).length, "blocks");
}

async function speed(page, meta) {
  const all = JSON.parse(fs.readFileSync(path.join(REPO, "bench/step2/workloads.json")));
  const loads = all.filter((w) => w.name === "p128" || w.name === "p512");
  const variants = { default: null, rp1: 1 };
  const one = (w, v) => page.evaluate(([w, p]) => window.q.speed(w, p), [w, variants[v]]);
  for (const w of loads) for (const v in variants) await one(w, v); // warm-up
  const samples = [];
  for (let i = 0; i < Number(process.env.RUNS || 10); i++) for (const w of loads)
    for (const v of i % 2 ? ["rp1", "default"] : ["default", "rp1"]) {
      samples.push({ round: i, workload: w.name, variant: v, ...(await one(w, v)) });
      console.log(i, w.name, v, samples.at(-1).selfTps.toFixed(1), samples.at(-1).wallTps.toFixed(1));
    }
  fs.writeFileSync(path.join(out, "speed.json"), JSON.stringify({ meta, samples }));
}

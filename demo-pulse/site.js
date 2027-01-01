// Shared by every page: display preferences, copy buttons, figures, charts and data values.
import { ICONS } from "./src/icons.js";
import { SOURCE_URL } from "./models.js";
import { FIGS } from "./figs.js";
import { drawCharts } from "./charts.js";
import { swap } from "./morph.js";

const root = document.documentElement;
const all = (sel, from = document) => [...from.querySelectorAll(sel)];
const store = { set(key, value) { try { localStorage.setItem(key, value); } catch {} } };
const reduce = matchMedia("(prefers-reduced-motion: reduce)");
const moving = () => root.dataset.motion !== "off" && !reduce.matches;
export const say = (text) => { const sr = document.getElementById("sr"); if (sr) { sr.textContent = ""; sr.textContent = text; } };

for (const node of all("[data-icon]")) node.innerHTML = ICONS[node.dataset.icon] || "";

/* ---------------------------------------------------------------- code: highlighting and a copy button on every block */
const TOKENS = /((?<!:)\/\/.*|\{\/\*.*?\*\/\}|(?<=\s|^)#\s.*)|("(?:[^"\\\n]|\\.)*"|`[^`\n]*`)|(@\w+|\b(?:pub|fn|let|mut|if|else|for|in|return|try|catch|true|false|struct|var|const|await|import|from|export|function|default)\b)|\b(\d[\d._]*u?)\b/gm;
function highlight(code) {
  const source = code.textContent, parts = [];
  let last = 0;
  for (const m of source.matchAll(TOKENS)) {
    const kind = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "n";
    parts.push(source.slice(last, m.index), Object.assign(document.createElement("span"), { className: "t-" + kind, textContent: m[0] }));
    last = m.index + m[0].length;
  }
  parts.push(source.slice(last));
  // One block per line, so a long line wraps under its own indent and nothing scrolls sideways.
  const lines = [];
  let line;
  const next = () => { line = document.createElement("span"); line.className = "ln"; lines.push(line); };
  next();
  for (const part of parts) {
    if (typeof part !== "string") { line.append(part); continue; }
    part.split("\n").forEach((text, i) => { if (i) { line.append("\n"); next(); } line.append(text); });
  }
  for (const l of lines) l.style.setProperty("--i", l.textContent.match(/^ */)[0].length);
  code.replaceChildren(...lines);
}
function copyButton(pre) {
  const wrap = document.createElement("div");
  wrap.className = "code-block";
  // A pasted "# comment" is an error in the Mac terminal, so commands are copied without them.
  const shell = pre.querySelector("[data-lang=Shell]");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "tag copy-code";
  button.innerHTML = `<span class="label">Copy</span>`;
  const label = button.querySelector(".label");
  let timer = 0;
  const tell = (text) => { swap(label, text); clearTimeout(timer); timer = setTimeout(() => { swap(label, "Copy"); button.classList.remove("no"); }, 1600); };
  // Code for a package that is not published yet cannot be copied, by the button or by hand.
  const early = pre.closest("[data-unready]");
  const refuse = () => { button.classList.add("no"); tell("Not ready yet"); say("Not ready yet. This package is not published."); };
  if (early) pre.addEventListener("copy", (e) => { e.preventDefault(); refuse(); });
  button.addEventListener("click", async () => {
    if (early) return refuse();
    try { await navigator.clipboard.writeText(shell ? pre.textContent.replace(/^#.*\n/gm, "") : pre.textContent); tell("Copied"); say("Copied."); window.signal?.("code_copied"); }
    catch { tell("Blocked"); say("The browser blocked clipboard access."); }
  });
  pre.before(wrap);
  wrap.append(button, pre);
}

/* ---------------------------------------------------------------- header: once the page moves, it closes in to the width of the content */
const scrolled = () => root.classList.toggle("scrolled", scrollY > 40);
addEventListener("scroll", scrolled, { passive: true });
scrolled();

/* ---------------------------------------------------------------- icon motion: plays while pointed at, then finishes its loop and rests */
for (const glyph of all(".glyph")) {
  const host = glyph.closest(".tile, .sec-head, .drop a, .marks a") || glyph;
  let over = false;
  const start = () => { over = true; if (moving()) { for (const p of glyph.children) p.style.animation = ""; glyph.classList.add("play"); } };
  const end = () => { over = false; };
  host.addEventListener("pointerenter", start); host.addEventListener("focus", start);
  host.addEventListener("pointerleave", end); host.addEventListener("blur", end);
  glyph.addEventListener("animationiteration", (e) => {
    if (over) return;
    e.target.style.animation = "none";
    if (all("[class]", glyph).every((p) => p.style.animation)) { glyph.classList.remove("play"); for (const p of glyph.children) p.style.animation = ""; }
  });
}

/* ---------------------------------------------------------------- figures: draw in once, move only while on screen */
const hosts = all("[data-fig]");
const onScreen = new Set();
function play() {
  for (const host of hosts) {
    const svg = host.querySelector("svg");
    if (!svg) continue;
    const run = moving() && onScreen.has(host) && !document.hidden;
    host.dataset.run = run;
    if (run) svg.unpauseAnimations();
    else svg.pauseAnimations();
    if (!moving()) delete host.dataset.draw;
  }
}
const watch = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (e.isIntersecting) { onScreen.add(e.target); delete e.target.dataset.draw; }
    else onScreen.delete(e.target);
  }
  play();
}, { threshold: 0.12 });
reduce.addEventListener("change", play);
document.addEventListener("visibilitychange", play);

function mountFigures(data) {
  for (const host of hosts) {
    try { host.innerHTML = FIGS[host.dataset.fig](data); }
    catch (error) { console.warn("figure", host.dataset.fig, error); continue; }
    for (const edge of all(".e", host)) edge.setAttribute("pathLength", "1");
    host.querySelector("svg").pauseAnimations();
    if (moving()) host.dataset.draw = "pre";
    // Touch has no hover: a tap pulls the parts apart, a second tap puts them back.
    host.addEventListener("click", (e) => { if (!e.target.closest("a") && !matchMedia("(hover: hover)").matches) host.classList.toggle("open"); });
    watch.observe(host);
  }
}

/* ---------------------------------------------------------------- numbers from the data file */
function values(data) {
  const M = data.metrics;
  const n = (v) => v.toLocaleString("en-US");
  const speedup = M.get("cell.wasmSpeed").ratio;
  const [a, b] = [M.get("pulse.decode.p128"), M.get("pulse.decode.p512")];
  return {
    "cell.speedup": `${speedup.min}–${speedup.max}×`,
    "cell.memory": M.get("cell.memory").display.ratio,
    "cell.size": M.get("cell.wasmGzip").display.value,
    "cell.load": `${M.get("cell.load").ratio.min}–${M.get("cell.load").ratio.max}×`,
    "cell.native1T": `${M.get("cell.native1T").ratio.min}–${M.get("cell.native1T").ratio.max}×`,
    "cell.wasmVsNative": `${M.get("cell.wasmVsNative").ratio.min}–${M.get("cell.wasmVsNative").ratio.max}×`,
    "pulse.speed": `${a.ratio.value}–${b.ratio.value}×`,
    "pulse.memory": M.get("pulse.memory").display.ratio,
    "pulse.engine": M.get("pulse.engine").display.plasma,
    "kv.before": n(M.get("kv.repeat2000").before),
    "kv.after": n(M.get("kv.repeat2000").after),
    "kv.bytes": n(M.get("kv.bytesPerToken").value),
    "vein.kernels": M.get("vein.kernelCount").value,
    "capillary.gzip": (M.get("vein.capillary").gzip / 1000).toFixed(1) + " KB",
    "pulse.header": (M.get("pulse.tied").headerBytes / 1e6).toFixed(1) + " MB",
  };
}

function installLines(data) {
  for (const node of all("[data-install]")) {
    const name = data.site.packages[node.dataset.install];
    const pre = document.createElement("pre");
    pre.append(Object.assign(document.createElement("code"), { textContent: `npm install ${name}` }));
    node.replaceChildren(pre);
    copyButton(pre);
  }
}

/** Resolves with the data file once the page's numbers, charts and figures are filled. */
export const ready = (async () => {
  for (const code of all("code[data-lang]")) highlight(code);
  for (const pre of all(".sec pre")) copyButton(pre);
  for (const node of all("[data-source]")) {
    node.hidden = !SOURCE_URL;
    if (SOURCE_URL && node.tagName === "A") node.href = SOURCE_URL + node.dataset.source;
  }
  try {
    const data = await (await fetch("/data/benchmarks.json", { cache: "no-cache" })).json();
    data.metrics = new Map(Object.values(data.groups).flatMap((g) => g.metrics).map((m) => [m.id, m]));
    const v = values(data);
    for (const node of all("[data-v]")) node.textContent = v[node.dataset.v] ?? "—";
    drawCharts(data.metrics);
    installLines(data);
    mountFigures(data);
    // A link straight to a section was followed before there was anything in it.
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
    return data;
  } catch (error) {
    console.warn("data/benchmarks.json could not be read", error);
    return null;
  }
})();

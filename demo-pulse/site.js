// Shared by every page: display preferences, copy buttons, figures, charts and data values.
import { ICONS } from "./src/icons.js";
import { SOURCE_URL } from "./models.js";
import { FIGS } from "./figs.js";
import { drawCharts } from "./charts.js";

const root = document.documentElement;
const all = (sel, from = document) => [...from.querySelectorAll(sel)];
const store = { set(key, value) { try { localStorage.setItem(key, value); } catch {} } };
const reduce = matchMedia("(prefers-reduced-motion: reduce)");
const moving = () => root.dataset.motion !== "off" && !reduce.matches;
export const say = (text) => { const sr = document.getElementById("sr"); if (sr) { sr.textContent = ""; sr.textContent = text; } };

for (const node of all("[data-icon]")) node.innerHTML = ICONS[node.dataset.icon] || "";

/* ---------------------------------------------------------------- display preferences */
const THEMES = { blood: "Blood", light: "Light", dark: "Dark", flame: "Flame" };
const themeNow = () => (root.dataset.theme in THEMES ? root.dataset.theme : "blood");
const names = Object.keys(THEMES);
const nextTheme = () => names[(names.indexOf(themeNow()) + 1) % names.length];
function paintTheme() {
  const now = themeNow(), button = document.getElementById("theme");
  button.querySelector(".label").textContent = THEMES[now];
  button.setAttribute("aria-label", `Theme: ${THEMES[now]}. Switch to ${THEMES[nextTheme()]}`);
  for (const radio of all('[name="pref-theme"]')) radio.checked = radio.value === now;
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue("--p8-color-canvas").trim();
}
function setTheme(name) { root.dataset.theme = name; store.set("theme", name); paintTheme(); }
document.getElementById("theme").addEventListener("click", () => setTheme(nextTheme()));
for (const radio of all('[name="pref-theme"]')) radio.addEventListener("change", () => setTheme(radio.value));
paintTheme();

function pref(id, attr, value, key) {
  const input = document.getElementById(id);
  input.checked = root.dataset[attr] === value;
  input.addEventListener("change", () => {
    if (input.checked) root.dataset[attr] = value;
    else delete root.dataset[attr];
    store.set(key, input.checked ? value : "");
    play();
  });
}
pref("pref-motion", "motion", "off", "pulse-motion");
pref("pref-font", "font", "mono", "pulse-font");
for (const radio of all('[name="pref-text"]')) {
  radio.checked = radio.value === (root.dataset.text || "0");
  radio.addEventListener("change", () => { root.dataset.text = radio.value; store.set("pulse-text", radio.value); });
}
for (const a of all("#sections a")) a.addEventListener("click", () => document.getElementById("sections").hidePopover?.());

/* ---------------------------------------------------------------- contents rail */
const rail = all(".rail a");
if (rail.length) {
  const targets = rail.map((a) => document.querySelector(a.getAttribute("href")));
  let queued = 0;
  const spy = () => {
    queued = 0;
    let current = 0;
    targets.forEach((s, i) => { if (s && s.getBoundingClientRect().top < innerHeight * 0.4) current = i; });
    if (innerHeight + scrollY >= document.body.scrollHeight - 4) current = targets.length - 1;
    rail.forEach((a, i) => a.toggleAttribute("aria-current", i === current));
  };
  addEventListener("scroll", () => { queued ||= requestAnimationFrame(spy); }, { passive: true });
  spy();
}

/* ---------------------------------------------------------------- code: highlighting and a copy button on every block */
const TOKENS = /(\/\/.*|(?<=\s|^)#\s.*)|("(?:[^"\\\n]|\\.)*"|`[^`\n]*`)|(@\w+|\b(?:pub|fn|let|mut|if|else|for|in|return|try|catch|true|false|struct|var|const|await|import|from)\b)|\b(\d[\d._]*u?)\b/gm;
function highlight(code) {
  const source = code.textContent, parts = [];
  let last = 0;
  for (const m of source.matchAll(TOKENS)) {
    const kind = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : "n";
    parts.push(source.slice(last, m.index), Object.assign(document.createElement("span"), { className: "t-" + kind, textContent: m[0] }));
    last = m.index + m[0].length;
  }
  parts.push(source.slice(last));
  code.replaceChildren(...parts);
}
function copyButton(pre) {
  const wrap = document.createElement("div");
  wrap.className = "code-block";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn sm copy-code";
  button.innerHTML = `<span class="ico">${ICONS.copy}</span><span class="label">Copy</span>`;
  button.addEventListener("click", async () => {
    const label = button.querySelector(".label");
    try { await navigator.clipboard.writeText(pre.textContent); label.textContent = "Copied"; say("Copied."); }
    catch { label.textContent = "Blocked"; say("The browser blocked clipboard access."); }
    setTimeout(() => { label.textContent = "Copy"; }, 1400);
  });
  pre.before(wrap);
  wrap.append(button, pre);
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
    if (data.site.packagesPublished) {
      const pre = document.createElement("pre");
      pre.append(Object.assign(document.createElement("code"), { textContent: `npm install ${name}` }));
      node.replaceChildren(pre);
      copyButton(pre);
    } else {
      node.innerHTML = `<p class="unpublished"><code></code> <b>not published yet</b></p>`;
      node.querySelector("code").textContent = name;
    }
  }
}

/** Resolves with the data file once the page's numbers, charts and figures are filled. */
export const ready = (async () => {
  for (const code of all("code[data-lang]")) highlight(code);
  for (const pre of all(".page-body pre")) copyButton(pre);
  for (const node of all("[data-source]")) {
    node.hidden = !SOURCE_URL;
    if (SOURCE_URL && node.tagName === "A") node.href = SOURCE_URL + node.dataset.source;
  }
  try {
    const data = await (await fetch("data/benchmarks.json", { cache: "no-cache" })).json();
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

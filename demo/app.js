import { load } from "./plasma-tok.js";
import { ICONS } from "./icons.js";

const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
for (const el of document.querySelectorAll("[data-icon]")) el.innerHTML = ICONS[el.dataset.icon];
const SAMPLES = {
  prose: "The quick brown fox jumps over the lazy dog. Tokenizers turn text into integers, and the same text always gives the same integers. It's a small thing, but everything downstream depends on it.",
  code: "fn encode(bytes: [u8], mut out: Vec<u32>) {\n    for i in 0..bytes.len() {\n        out.push(table[bytes[i].to_u64()])\n    }\n}\n\nconst x = await fetch('/api?q=' + encodeURIComponent(query));",
  multi: "English, Français (café, naïve), Deutsch (Straße), Русский, 中文, 日本語, 한국어, العربية, हिन्दी, ไทย 🚀🎉 e\u0301 vs é",
};

// theme
const root = document.documentElement;
const setTheme = (t) => { root.dataset.theme = t; $("theme").innerHTML = ICONS[t === "dark" ? "sun" : "moon"]; };
setTheme(localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () => { const t = root.dataset.theme === "dark" ? "light" : "dark"; localStorage.setItem("theme", t); setTheme(t); });

let tok = null, busy = false, localVocab = null, loadErr = "";
const showError = (m) => { const e = $("error"); e.textContent = m || ""; e.hidden = !m; };

async function loadVocab() {
  if (!tok) return;
  const sel = $("vocab").value;
  $("localwrap").hidden = sel !== "local";
  let bytes, name;
  if (sel === "local") {
    if (!localVocab) { showError(""); return; }
    ({ bytes, name } = localVocab);
  } else {
    const [url, n] = sel.split("|"); name = n;
    const res = await fetch(url); if (!res.ok) throw new Error("could not fetch " + url);
    bytes = new Uint8Array(await res.arrayBuffer());
  }
  $("note").textContent = "loading vocabulary…";
  await new Promise((r) => setTimeout(r, 20));
  try {
    tok.loadVocab(bytes, { name });
  } catch (e) {
    // a failed load leaves the previously loaded vocabulary in place; say so, and keep the message visible while the user types
    $("note").textContent = "";
    loadErr = `Could not load "${name}": ${e.message || e}. The previously loaded vocabulary is still in use.`;
    throw new Error(loadErr);
  }
  loadErr = "";
  $("note").textContent = "";
  tok.setOptions({ special: $("special").value, addSpecial: false });
}

const enc = new TextEncoder(), dec = new TextDecoder(), strict = new TextDecoder("utf-8", { fatal: true });
const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join(" ");
function render() {
  if (!tok) return;
  showError(loadErr);
  const text = $("text").value;
  const data = enc.encode(text);
  let ids, ms;
  try {
    tok.setOptions({ special: $("special").value, addSpecial: false });
    const t0 = performance.now(); ids = tok.encodeBytes(data); ms = performance.now() - t0;
  } catch (e) { showError(String(e.message || e)); return; }
  // timing for tiny inputs is dominated by call overhead and timer resolution: repeat to get a stable number
  let reps = 1, total = ms;
  if (ms < 5) { reps = Math.max(2, Math.min(200, Math.ceil(20 / Math.max(ms, 0.05)))); const t0 = performance.now(); for (let i = 0; i < reps; i++) tok.encodeBytes(data, { view: true }); total = (performance.now() - t0) / reps; }
  $("s-tokens").textContent = fmt(ids.length);
  $("s-chars").textContent = fmt([...text].length);
  $("s-bytes").textContent = fmt(data.length);
  $("s-time").textContent = total < 1 ? (total * 1000).toFixed(0) + " µs" : total.toFixed(1) + " ms";
  $("s-mbps").textContent = data.length >= 4096 ? (data.length / 1e6 / (total / 1000)).toFixed(1) + " MB/s" : "press Measure speed";
  const MAX = 1500, shown = Math.min(ids.length, MAX);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < shown; i++) {
    const s = document.createElement("span");
    s.className = "chip"; s.dataset.c = String(i % 6);
    const tb = tok.decodeBytes([ids[i]]);
    try { s.textContent = strict.decode(tb); } catch { s.textContent = "‹" + hex(tb) + "›"; s.title = "partial UTF-8 character (bytes shown in hex)"; s.classList.add("sp"); }
    frag.appendChild(s);
  }
  $("chips").replaceChildren(frag);
  $("note").textContent = ids.length > MAX ? `showing the first ${fmt(MAX)} of ${fmt(ids.length)} tokens` : "";
  $("ids").textContent = Array.from(ids).join(" ");
}

let timer = 0;
const later = () => { clearTimeout(timer); timer = setTimeout(render, 60); };
$("text").addEventListener("input", later);
$("special").addEventListener("change", render);
$("vocab").addEventListener("change", async () => { try { await loadVocab(); render(); } catch (e) { showError(String(e.message || e)); } });
$("localfile").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  localVocab = { bytes: new Uint8Array(await f.arrayBuffer()), name: f.name };
  try { await loadVocab(); render(); } catch (e) { showError(String(e.message || e)); }
});
for (const b of document.querySelectorAll("[data-sample]")) b.addEventListener("click", () => { $("text").value = SAMPLES[b.dataset.sample]; render(); });
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("ids").textContent); const b = $("copy"); b.querySelector(".ico").innerHTML = ICONS.check; setTimeout(() => (b.querySelector(".ico").innerHTML = ICONS.copy), 1200); } catch { showError("Could not copy: the browser blocked clipboard access."); }
});
$("bench").addEventListener("click", async () => {
  if (!tok || busy) return;
  busy = true; $("bench").disabled = true; showError(loadErr);
  await new Promise((r) => setTimeout(r, 30));
  const base = enc.encode($("text").value || SAMPLES.prose);
  const size = 256 * 1024; const buf = new Uint8Array(size); let off = 0;
  while (off < size) { const n = Math.min(base.length, size - off); buf.set(base.subarray(0, n), off); off += n; }
  tok.setOptions({ special: "text", addSpecial: false });
  tok.encodeBytes(buf, { view: true }); // warm-up
  const runs = []; let toks = 0;
  const end = performance.now() + 1500;
  while (performance.now() < end || runs.length < 3) { const t0 = performance.now(); toks = tok.encodeBytes(buf, { view: true }).length; runs.push(performance.now() - t0); }
  runs.sort((a, b) => a - b); const med = runs[runs.length >> 1];
  $("s-mbps").textContent = (size / 1e6 / (med / 1000)).toFixed(1) + " MB/s";
  $("s-time").textContent = med.toFixed(1) + " ms / 256 KiB";
  $("note").textContent = `measured: median of ${runs.length} runs of 256 KiB (your text repeated), ${fmt(toks)} tokens each, one thread`;
  tok.setOptions({ special: $("special").value, addSpecial: false });
  busy = false; $("bench").disabled = false;
});

(async () => {
  if (typeof WebAssembly !== "object") { $("unsupported").hidden = false; for (const id of ["text", "vocab", "special", "bench"]) $(id).disabled = true; return; }
  try {
    const res = await fetch("plasma_tok.wasm");
    const bytes = await res.arrayBuffer();
    tok = await load(bytes);
    $("s-wasm").textContent = (bytes.byteLength / 1024).toFixed(0) + " KB";
    await loadVocab(); render();
  } catch (e) { showError("Could not start the tokenizer: " + (e.message || e)); }
})();

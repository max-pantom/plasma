import { ICONS } from "./src/icons.js";
import { MODELS, SOURCE_URL } from "./models.js";
import { loadBench, fill, drawCharts } from "./bench.js";
import { drawDiagrams, playStep } from "./diagrams.js";
import { renderMarkdown } from "./markdown.js";
import { mountFigures, slab, stackSlab, fillStack, coreMark } from "./figures.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const USE_MOCK = params.get("mock") === "1";
const SIMULATE = new Set((params.get("simulate") || "").split(",").filter(Boolean));
const root = document.documentElement;
const phone = matchMedia("(pointer: coarse)");
const narrow = matchMedia("(max-width: 56rem)");

const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch {} },
};

for (const node of document.querySelectorAll("[data-icon]")) node.innerHTML = ICONS[node.dataset.icon] || "";

// Offered models. ?simulate=big (mock only) also offers the untested large ones, to show their warnings.
let shownModels = null; // from data/benchmarks.json
const offered = (m) => Boolean(m.modelUrl) && ((shownModels ? shownModels.has(m.id) : m.status === "ready") || (USE_MOCK && SIMULATE.has("big") && m.size === "7B"));

const EXAMPLES = [
  "Explain how a GPU works, simply.",
  "Write a haiku about rain.",
  "Write a JavaScript function that reverses a string.",
  "Draft a short email asking for a later deadline.",
];

// ------------------------------------------------------------------ formatting
const fmtBytes = (n) => {
  if (!Number.isFinite(n) || n <= 0) return "–";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n >= 1e6) return n >= 1e8 && n % 1e6 === 0 ? n / 1e6 + " MB" : (n / 1e6).toFixed(1) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
};
const fmtShort = (n) => (n >= 1e9 ? (n / 1e9).toFixed(1) + " GB" : Math.round(n / 1e6) + " MB");
const fmtMs = (ms) => (!Number.isFinite(ms) || ms <= 0 ? "–" : ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : ms.toFixed(0) + " ms");
const fmtLeft = (s) => (s < 60 ? `${Math.max(1, Math.round(s))} s left` : s < 3600 ? `${Math.round(s / 60)} min left` : `${(s / 3600).toFixed(1)} h left`);

// ------------------------------------------------------------------ state
const state = {
  gpu: null,            // null while checking, then { ok, detail }
  api: null,            // the engine module
  saved: new Map(),     // model url -> { bytes, complete }
  selected: MODELS.find((m) => m.id === store.get("pulse-model") && offered(m)) || MODELS.find(offered),
  engine: null,
  engineModel: null,
  loading: null,        // { model, ctrl, bytes, total, samples, stage }
  problem: null,        // { title, text, alt } for the selected model
  generating: null,     // AbortController
  messages: [],         // { role, content, note, node }
};

const say = (text) => { $("sr").textContent = ""; $("sr").textContent = text; };

function showError(text) {
  $("error").textContent = text || "";
  $("error-box").hidden = !text;
}
$("error-close").addEventListener("click", () => showError(""));

const isDeviceLost = (error) => /device\s*(was\s*)?lost|lost\s+context/i.test(String(error?.message || error));
const newApi = () => typeof state.api?.checkModel === "function";

// ------------------------------------------------------------------ engine and saved files
async function engineApi() {
  if (!state.api) state.api = await import(USE_MOCK ? "./mock-engine.js" : "./pulse-wasm/js/pulse.js");
  return state.api;
}

const plainUrl = (url) => {
  const u = new URL(url, location.href);
  u.searchParams.delete("pulse-weights");
  return u.href;
};

async function refreshSaved() {
  const api = state.api;
  const saved = new Map();
  try {
    if (api?.listSavedModels) {
      for (const entry of await api.listSavedModels()) {
        const url = plainUrl(entry.url);
        const old = saved.get(url);
        if (!old || entry.complete) saved.set(url, { bytes: entry.bytes, complete: entry.complete });
      }
    } else if (api?.isWeightsCached) {
      for (const m of MODELS.filter(offered)) {
        if (await api.isWeightsCached(m.modelUrl, { tiedOutput: m.tiedOutput })) saved.set(plainUrl(m.modelUrl), { bytes: m.downloadBytes, complete: true });
      }
    }
  } catch { /* storage blocked: treat as nothing saved */ }
  state.saved = saved;
}
const savedFor = (m) => (m.modelUrl ? state.saved.get(plainUrl(m.modelUrl)) : undefined);

async function checkWebGpu() {
  if (SIMULATE.has("no-webgpu")) return { ok: false, detail: "Simulated with ?simulate=no-webgpu." };
  if (USE_MOCK) return { ok: true };
  if (!navigator.gpu) {
    return { ok: false, detail: isSecureContext ? "This browser does not offer WebGPU." : "WebGPU only works over HTTPS or on localhost." };
  }
  try {
    if (await navigator.gpu.requestAdapter()) return { ok: true };
    return { ok: false, detail: "WebGPU is here, but it found no usable graphics chip. Check that hardware acceleration is on." };
  } catch (error) {
    return { ok: false, detail: `WebGPU failed to start: ${error?.message || error}` };
  }
}

// ------------------------------------------------------------------ device notes
function deviceNotes(model) {
  const notes = [];
  const link = navigator.connection;
  const metered = Boolean(link?.saveData || link?.type === "cellular" || /(^|-)2g|3g/.test(link?.effectiveType || ""));
  const big = model.downloadBytes >= 2e9;
  const isPhone = phone.matches && Math.min(screen.width, screen.height) < 600;
  if (big) notes.push(`This is a large model: ${fmtBytes(model.downloadBytes)} to download and about ${fmtBytes(model.gpuBytes)} of graphics memory.`);
  if (big && isPhone) notes.push("Most phones cannot hold a model this size. The browser may close the tab part way. A computer is a much better bet.");
  else if (isPhone) notes.push("On a phone this uses a lot of memory and battery.");
  if (metered) notes.push(`Your connection looks metered or slow. The download is ${fmtBytes(model.downloadBytes)}.`);
  if (navigator.deviceMemory && model.gpuBytes > navigator.deviceMemory * 1e9 * 0.6) notes.push("This device reports little memory for a model of this size.");
  return { notes, big, metered };
}

const REASONS = {
  "no-webgpu": ["This browser can't use your GPU", "WebGPU is not available here. Try a current Chrome or Edge on a computer."],
  "gpu-limits": ["Your graphics chip is too small for this model", "It cannot hold buffers this large. A smaller model, or a computer with a stronger GPU, should work."],
  storage: ["Not enough space to save the model", "The browser will not give this site enough storage. Free some disk space, leave private browsing, or use it once without saving."],
  "unsupported-model": ["Pulse can't run this model yet", "The file's header describes something the engine does not support."],
  network: ["Couldn't reach Hugging Face", "Check your connection and try again. Nothing was downloaded."],
};

// ------------------------------------------------------------------ render: shelf, stage, controls
function select(model) {
  if (state.loading && state.loading.model !== model) return;
  state.selected = model;
  state.problem = null;
  store.set("pulse-model", model.id);
  showError("");
  setShelf(false);
  render();
}

function renderShelf() {
  const list = $("model-list");
  const keep = document.activeElement?.closest?.("#model-list") ? document.activeElement.dataset.key : null;
  list.replaceChildren(...MODELS.filter(offered).map((m) => {
    const li = document.createElement("li");
    const saved = savedFor(m);
    const loaded = state.engineModel === m && state.engine;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "model";
    button.dataset.key = m.id;
    button.disabled = Boolean(state.loading && state.loading.model !== m);
    button.setAttribute("aria-pressed", String(state.selected === m));
    const tag = loaded ? "Running" : saved?.complete ? "Saved" : saved ? `Partly saved, ${fmtShort(saved.bytes)}` : "";
    button.innerHTML = `${slab(m.downloadBytes)}<span class="model-text"><span class="model-name"></span><span class="model-use"></span><span class="model-meta"></span></span>`;
    button.querySelector(".model-name").textContent = m.name;
    button.querySelector(".model-use").textContent = m.use;
    const meta = button.querySelector(".model-meta");
    const column = (label, value) => {
      const cell = document.createElement("span");
      cell.append(Object.assign(document.createElement("span"), { className: "meta-label", textContent: label }), " ", value);
      return cell;
    };
    meta.append(
      column("Download", `${m.status === "ready" ? "" : "about "}${fmtShort(m.downloadBytes)}`), " ",
      column("GPU memory", `about ${fmtShort(m.gpuBytes)}`),
    );
    if (tag) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = tag;
      meta.after(chip);
    }
    button.addEventListener("click", () => select(m));
    li.append(button);
    if (saved) {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn sm delete";
      del.dataset.key = m.id + "-delete";
      del.disabled = Boolean(state.loading);
      del.innerHTML = `<span class="ico">${ICONS.trash}</span>`;
      del.append(saved.complete ? "Delete download" : "Delete partial download");
      del.setAttribute("aria-label", `${del.textContent}: ${m.name}`);
      del.addEventListener("click", () => deleteModel(m));
      li.append(del);
    }
    return li;
  }));
  if (keep) list.querySelector(`[data-key="${keep}"]`)?.focus();
  const used = [...state.saved.values()].reduce((n, s) => n + s.bytes, 0);
  $("storage-line").textContent = used ? `${fmtBytes(used)} of models saved in this browser.` : "No models saved in this browser yet.";
  $("model-button-name").textContent = state.selected.name;
}

function fact(label, value) {
  const div = document.createElement("div");
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = label;
  dd.textContent = value;
  div.append(dt, dd);
  return div;
}

// The block on the stage: one plate per model layer, filled by the bytes that have really arrived.
function renderArt() {
  const m = state.selected;
  const load = state.loading;
  const saved = savedFor(m);
  const host = $("stage-art");
  if (host.dataset.key !== m.id) {
    host.dataset.key = m.id;
    host.innerHTML = stackSlab(m.downloadBytes, m.layers);
  }
  const arrived = load && (load.stage === "gpu" || load.stage === "tokenizer") ? 1
    : load ? (load.total ? load.bytes / load.total : 0)
    : saved ? (saved.complete ? 1 : saved.bytes / m.downloadBytes) : 0;
  fillStack(host.firstElementChild, arrived);
}

function renderStage() {
  const m = state.selected;
  const saved = savedFor(m);
  const load = state.loading;
  const title = $("stage-title"), text = $("stage-text"), main = $("load-btn"), alt = $("alt-btn");
  const notes = [];
  main.hidden = alt.hidden = true;
  main.disabled = false;
  $("cancel-btn").hidden = !load;
  $("meter").hidden = !load;
  $("stage-facts").replaceChildren(
    fact("Download", saved?.complete ? "done" : saved ? `${fmtShort(Math.max(0, m.downloadBytes - saved.bytes))} to go` : fmtBytes(m.downloadBytes)),
    fact("GPU memory", "about " + fmtShort(m.gpuBytes)),
    fact("Saved", saved?.complete ? "yes" : saved ? "partly" : "no"),
  );
  renderArt();

  if (state.gpu && !state.gpu.ok) {
    title.textContent = "This browser can't run Pulse";
    text.textContent = `${state.gpu.detail} Pulse needs WebGPU: try a current Chrome or Edge on a computer. Nothing has been downloaded.`;
    $("stage-facts").replaceChildren();
    alt.hidden = false;
    alt.textContent = "Preview with a mock engine";
    alt.onclick = () => { location.search = "?mock=1"; };
  } else if (load) {
    title.textContent = load.stage === "download" ? `Downloading ${m.name}` : `Loading ${m.name}`;
    text.textContent = load.stage === "download"
      ? (newApi() ? "You can cancel and pick up later from the same place." : "Keep this tab open until it finishes.")
      : "This takes a moment.";
  } else if (state.problem) {
    title.textContent = state.problem.title;
    text.textContent = state.problem.text;
    main.hidden = false;
    main.textContent = state.problem.retry || "Try again";
    main.onclick = () => startLoad(m);
    if (state.problem.unsaved) {
      alt.hidden = false;
      alt.textContent = "Use once without saving";
      alt.onclick = () => startLoad(m, { save: false });
    }
  } else if (!state.gpu) {
    title.textContent = "Checking this browser…";
    text.textContent = "";
  } else {
    title.textContent = m.name;
    text.textContent = m.use;
    main.hidden = false;
    main.onclick = () => startLoad(m);
    if (saved?.complete) main.innerHTML = `<span class="ico">${ICONS.play}</span>Load model`;
    else if (saved) main.innerHTML = `<span class="ico">${ICONS.download}</span>`, main.append(`Resume download, ${fmtShort(Math.max(0, m.downloadBytes - saved.bytes))} to go`);
    else main.innerHTML = `<span class="ico">${ICONS.download}</span>`, main.append(`Download ${fmtShort(m.downloadBytes)}`);
    if (!saved?.complete) notes.push(...deviceNotes(m).notes, "Nothing downloads until you press the button. It is saved here for next time.");
  }
  $("stage-notes").replaceChildren(...notes.map((n) => Object.assign(document.createElement("li"), { textContent: n })));
}

// A model is running but the picker is on a different one: show that one until it is loaded.
const otherModel = () => Boolean(state.engine) && state.selected !== state.engineModel;

function renderControls() {
  $("core").hidden = !state.engine;
  const ready = Boolean(state.engine) && !state.generating && !otherModel();
  $("send").disabled = !ready;
  $("send").hidden = Boolean(state.generating);
  $("stop").hidden = $("stop").disabled = !state.generating;
  $("clear").disabled = !state.messages.length || Boolean(state.generating);
  $("prompt").placeholder = state.engine ? "Write a message" : state.loading ? "Write while it loads" : "Load a model first";
  for (const b of $("transcript").querySelectorAll("[data-needs-engine]")) b.disabled = !ready;
}

function renderView() {
  const chatting = state.messages.length > 0 || Boolean(state.engine);
  // While a model loads or has a problem, the stage takes over; the chat is kept.
  const stage = !chatting || Boolean(state.loading || state.problem) || otherModel();
  $("stage").hidden = !stage;
  $("transcript").hidden = stage;
  if (stage) $("jump").hidden = true;
  if (!stage && !state.messages.length) renderEmpty();
}

function render() {
  renderShelf();
  renderStage();
  renderView();
  renderControls();
}

// ------------------------------------------------------------------ loading
function confirmBox(title, lines, yes) {
  const dialog = $("confirm");
  $("confirm-title").textContent = title;
  $("confirm-text").replaceChildren(...lines.map((l) => Object.assign(document.createElement("p"), { textContent: l })));
  $("confirm-yes").textContent = yes;
  dialog.returnValue = "no";
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true }));
}

function dropEngine() {
  state.generating?.abort();
  try { state.engine?.unload(); } catch { /* already gone */ }
  state.engine = state.engineModel = null;
}

function onProgress(load, { stage, loaded, total }) {
  if (state.loading !== load) return;
  if (stage === "download" || stage === "cache" || stage === "upload") {
    // Uploading to the GPU overlaps the download; the meter only moves forward.
    if (stage !== "upload" && total) load.total = total;
    if (stage !== "upload") load.bytes = Math.max(load.bytes, loaded);
    if (stage === "download") {
      load.stage = "download";
      const now = performance.now();
      load.samples.push([now, loaded]);
      while (load.samples.length > 2 && now - load.samples[0][0] > 4000) load.samples.shift();
    } else if (load.stage !== "download") load.stage = "cache";
    if (load.total && load.bytes >= load.total) load.stage = "gpu";
  } else if (stage === "tokenizer") load.stage = "tokenizer";

  const pct = load.total ? Math.min(100, Math.floor((load.bytes / load.total) * 100)) : 0;
  const label = { wasm: "Starting the engine", download: "Downloading", cache: "Reading the saved model", gpu: "Preparing the GPU", tokenizer: "Loading the tokenizer" }[load.stage];
  let numbers = "";
  if (load.total && (load.stage === "download" || load.stage === "cache")) {
    numbers = `${fmtBytes(load.bytes)} of ${fmtBytes(load.total)}`;
    const [first, last] = [load.samples[0], load.samples.at(-1)];
    if (load.stage === "download" && first && last[0] - first[0] > 500) {
      const rate = (last[1] - first[1]) / ((last[0] - first[0]) / 1000);
      if (rate > 0) numbers += ` · ${(rate / 1e6).toFixed(1)} MB/s · ${fmtLeft((load.total - load.bytes) / rate)}`;
    }
  }
  const changed = $("load-stage").textContent !== label;
  $("load-stage").textContent = label;
  $("load-numbers").textContent = numbers;
  $("progress-fill").style.transform = `scaleX(${pct / 100})`;
  $("progress-bar").setAttribute("aria-valuenow", String(pct));
  $("progress-bar").setAttribute("aria-valuetext", `${label}, ${pct}%`);
  if (changed) { say(label); renderStage(); }
  else renderArt();
}

async function startLoad(model, { save = true, auto = false } = {}) {
  if (state.loading) return;
  showError("");
  state.problem = null;
  $("device-lost").hidden = true;
  const saved = savedFor(model);
  const complete = Boolean(saved?.complete);
  if (!complete && !auto) {
    const { notes, big } = deviceNotes(model);
    if (big && !(await confirmBox(`Download ${fmtBytes(model.downloadBytes)}?`, [...notes, "You can cancel and resume later."], `Download ${fmtShort(model.downloadBytes)}`))) return;
    if (state.loading) return;
  }
  dropEngine();
  // A saved copy is read again from the start, so the meter and the block count it from zero.
  const load = { model, ctrl: new AbortController(), bytes: complete ? 0 : saved?.bytes || 0, total: model.downloadBytes, samples: [], stage: "wasm" };
  state.loading = load;
  $("load-stage").textContent = "Starting the engine";
  $("load-numbers").textContent = "";
  $("progress-fill").style.transform = "scaleX(0)";
  $("s-load").textContent = $("s-size").textContent = "–";
  $("load-detail").textContent = "";
  render();
  $("cancel-btn").focus({ preventScroll: true });
  const started = performance.now();
  try {
    const api = await engineApi();
    const options = {
      wasmUrl: "pulse.wasm", tokenizerUrl: "vocab/qwen2.5.tokenizer.json", kernelsUrl: "vein/kernels/manifest.json",
      modelUrl: model.modelUrl, tiedOutput: model.tiedOutput, contextLength: model.contextLength,
      cacheWeights: save, signal: load.ctrl.signal, onProgress: (p) => onProgress(load, p),
    };
    if (!complete && save && api.checkModel) {
      $("load-stage").textContent = "Checking this device";
      const check = await api.checkModel({
        modelUrl: model.modelUrl, tiedOutput: model.tiedOutput, contextLength: model.contextLength,
        kernelsUrl: options.kernelsUrl, signal: load.ctrl.signal,
      });
      if (!check.ok) {
        const [title, text] = REASONS[check.reason] || ["This model can't run here", "The engine refused it."];
        const room = check.reason === "storage" && Number.isFinite(check.storageFree)
          ? ` It needs ${fmtBytes(Math.max(0, check.downloadBytes - (check.cachedBytes || 0)))} and ${fmtBytes(check.storageFree)} is free.` : "";
        state.problem = { title, text: text + room, unsaved: check.reason === "storage" };
        return;
      }
    }
    load.ctrl.signal.throwIfAborted();
    const engine = await api.load(options);
    if (load.ctrl.signal.aborted) { engine.unload(); load.ctrl.signal.throwIfAborted(); }
    state.engine = engine;
    state.engineModel = model;
    engine.lost?.then((info) => { if (state.engine === engine) deviceLost(info); });
    const info = engine.info();
    $("s-load").textContent = fmtMs(USE_MOCK ? info.loadMs : performance.now() - started);
    $("s-size").textContent = fmtBytes(info.downloadBytes);
    $("load-detail").textContent = info.cached ? "cached in browser" : info.cacheAvailable ? "saved in browser" : "not saved";
    if (!info.cacheAvailable && save) showError("The model is running, but the browser would not save it. It will download again next visit.");
    say(`${model.name} is ready.`);
    if (SIMULATE.has("device-lost")) engine._simulateDeviceLost?.();
  } catch (error) {
    if (error?.name === "AbortError" || load.ctrl.signal.aborted) {
      say("Cancelled.");
    } else {
      await refreshSaved();
      const kept = savedFor(model);
      const offline = error instanceof TypeError || /download|network|fetch|range|truncated/i.test(error?.message || "");
      const memory = /memory|allocation/i.test(error?.message || "");
      state.problem = offline
        ? { title: "The download stopped", text: kept ? `${fmtBytes(kept.bytes)} is saved, and resuming carries on from there.` : "Check your connection and try again.", retry: kept ? "Resume download" : "Try again" }
        : memory
          ? { title: "Not enough graphics memory", text: "Close other tabs and apps that use the GPU, then try again, or pick a smaller model." }
          : { title: "The model didn't load", text: String(error?.message || error) };
      say(state.problem.title);
      if (isDeviceLost(error)) { state.problem = null; deviceLost(error); }
    }
  } finally {
    await refreshSaved();
    state.loading = null;
    render();
    if (state.engine && !narrow.matches) $("prompt").focus({ preventScroll: true });
    else if (!$("load-btn").hidden && !$("stage").hidden) $("load-btn").focus({ preventScroll: true });
  }
}

$("cancel-btn").addEventListener("click", () => {
  if (!state.loading) return;
  state.loading.ctrl.abort();
  // An engine without the launch API cannot be interrupted; reloading the page stops it.
  if (!USE_MOCK && state.api && !newApi()) location.reload();
  $("load-stage").textContent = "Cancelling";
});

async function deleteModel(model) {
  const saved = savedFor(model);
  if (!saved || !(await confirmBox("Delete download?", [
    `${model.name} takes ${fmtBytes(saved.bytes)} in this browser. You would need to download it again to use it after a reload.`,
  ], "Delete"))) return;
  const api = await engineApi();
  const ok = api.deleteSavedModel ? await api.deleteSavedModel(model.modelUrl) : await api.clearWeightsCache?.();
  await refreshSaved();
  state.problem = null;
  if (!ok) showError("The browser would not delete the file. Clearing this site's data will.");
  $("load-detail").textContent = state.engineModel === model ? "not saved" : "";
  render();
  say("Deleted.");
}

function deviceLost() {
  state.generating?.abort();
  try { state.engine?.unload(); } catch { /* already gone */ }
  state.engine = state.engineModel = null;
  $("device-lost").hidden = false;
  const m = state.selected;
  $("reload-btn").lastChild.textContent = savedFor(m)?.complete ? "Reload model" : `Download again, ${fmtShort(m.downloadBytes)}`;
  $("load-detail").textContent = "GPU lost";
  render();
}
$("reload-btn").addEventListener("click", () => startLoad(state.selected));

// ------------------------------------------------------------------ conversation
async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    const old = button.textContent;
    const target = button.querySelector(".label") || button;
    const before = target.textContent;
    button.style.minWidth = button.offsetWidth + "px";
    target.textContent = "Copied";
    say("Copied.");
    setTimeout(() => { target.textContent = before || old; }, 1400);
  } catch {
    showError("The browser blocked clipboard access.");
  }
}
const markdownOptions = { copy: copyText };

function actionButton(icon, label, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "btn sm";
  b.innerHTML = `<span class="ico">${ICONS[icon]}</span><span class="label"></span>`;
  b.querySelector(".label").textContent = label;
  b.addEventListener("click", () => onClick(b));
  return b;
}

function examples() {
  const wrap = document.createElement("div");
  wrap.className = "examples";
  for (const text of EXAMPLES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn";
    b.textContent = text;
    b.addEventListener("click", () => {
      $("prompt").value = text;
      grow();
      if (state.engine) runGenerate();
      else $("prompt").focus();
    });
    wrap.append(b);
  }
  return wrap;
}

function renderEmpty() {
  const list = $("transcript");
  if (list.querySelector(".empty")) return;
  const empty = document.createElement("div");
  empty.className = "empty";
  const h = document.createElement("h2");
  h.textContent = "Ready. Ask it something.";
  const p = document.createElement("p");
  p.textContent = "It runs on this device, so it keeps working however many times you ask. It is a small model: check anything that matters.";
  const art = document.createElement("div");
  art.className = "empty-art";
  art.setAttribute("aria-hidden", "true");
  art.innerHTML = stackSlab(state.engineModel.downloadBytes, state.engineModel.layers);
  fillStack(art.firstElementChild, 1);
  art.firstElementChild.classList.add("settled");
  empty.append(art, h, p, examples());
  list.replaceChildren(empty);
}

function turnNode(message) {
  const wrap = document.createElement("article");
  wrap.className = `turn ${message.role}`;
  const who = document.createElement("h3");
  who.textContent = message.role === "user" ? "You" : state.engineModel?.name || state.selected.name;
  const body = document.createElement("div");
  body.className = "body";
  if (message.role === "user") body.textContent = message.content;
  else renderMarkdown(body, message.content, markdownOptions);
  wrap.append(who, body);
  message.node = wrap;
  return wrap;
}

// Actions sit under answers; only the last one can be retried.
function decorate() {
  for (const [i, message] of state.messages.entries()) {
    if (message.role !== "assistant" || !message.node) continue;
    message.node.querySelector(".turn-foot")?.remove();
    if (state.generating && i === state.messages.length - 1) continue;
    const foot = document.createElement("div");
    foot.className = "turn-foot";
    if (message.content) foot.append(actionButton("copy", "Copy", (b) => copyText(message.content, b)));
    if (i === state.messages.length - 1) {
      const retry = actionButton("refresh", "Retry", () => retryLast());
      retry.dataset.needsEngine = "";
      retry.disabled = !state.engine;
      foot.append(retry);
    }
    if (message.note) foot.append(Object.assign(document.createElement("span"), { className: "turn-note", textContent: message.note }));
    message.node.append(foot);
  }
}

const atBottom = () => { const t = $("transcript"); return t.scrollHeight - t.scrollTop - t.clientHeight < 40; };
const toBottom = () => { const t = $("transcript"); t.scrollTop = t.scrollHeight; };
$("transcript").addEventListener("scroll", () => { $("jump").hidden = atBottom(); }, { passive: true });
$("jump").addEventListener("click", () => { toBottom(); $("transcript").focus({ preventScroll: true }); });

// ------------------------------------------------------------------ the pulse trace: one spike per token
// Tokens only add to a list here. Drawing waits for the next paint, so it never holds up generation.
let beats = [], traceFrame = 0, lastBeat = 0;
const moving = () => root.dataset.motion !== "off" && !matchMedia("(prefers-reduced-motion: reduce)").matches;
$("core").innerHTML = coreMark() + coreMark();

function drawTrace() {
  traceFrame = 0;
  let d = `M0 13H${96 - beats.length * 6}`;
  for (const [i, v] of beats.entries()) {
    const x = 96 - (beats.length - i) * 6;
    d += `H${x + 2}L${x + 3} ${f1(13 - v * 12)}L${x + 4} 15L${x + 5} 13H${x + 6}`;
  }
  $("trace").firstElementChild.setAttribute("d", d);
  // The block in the status bar beats while tokens arrive: at most three times a second.
  const now = performance.now();
  if (beats.length && moving() && now - lastBeat > 340) {
    lastBeat = now;
    $("core").lastElementChild.animate([{ opacity: 1, transform: "translateY(-2px)" }, { opacity: 0, transform: "none" }], { duration: 320, easing: "ease-out" });
  }
}
function trace(interval) {
  if (interval === null) beats = [];
  else beats.push(Math.max(0.12, Math.min(1, 18 / Math.max(interval, 1))));
  beats = beats.slice(-16);
  if (!traceFrame) traceFrame = requestAnimationFrame(drawTrace);
}
const f1 = (n) => Math.round(n * 10) / 10;

const settingValue = (id, fallback) => { const v = $(id).value.trim(); const n = Number(v); return v && Number.isFinite(n) ? n : fallback; };

async function answer() {
  const engine = state.engine;
  const last = state.messages.at(-1);
  const ctrl = new AbortController();
  state.generating = ctrl;
  const reply = { role: "assistant", content: "", note: "" };
  state.messages.push(reply);
  $("transcript").querySelector(".empty")?.remove();
  $("transcript").append(turnNode(reply));
  const body = reply.node.querySelector(".body");
  body.classList.add("streaming");
  decorate();
  toBottom();
  $("run-note").textContent = "Reading…";
  $("s-tps").textContent = $("s-ttft").textContent = "–";
  trace(null);
  render();
  $("stop").focus({ preventScroll: true });

  const system = $("p-system").value.trim();
  const history = state.messages.slice(0, -1).filter((m) => m.content).map(({ role, content }) => ({ role, content }));
  const pending = system ? [{ role: "system", content: system }, ...history] : history;
  const start = performance.now();
  let first = 0, previous = 0, count = 0, frame = 0;
  const paint = () => {
    frame = 0;
    const follow = atBottom();
    renderMarkdown(body, reply.content, markdownOptions);
    if (follow) toBottom();
    else $("jump").hidden = false;
  };

  try {
    const temperature = Math.max(0, settingValue("p-temp", 0.7));
    const options = {
      messages: pending,
      maxTokens: Math.max(1, Math.floor(settingValue("p-max", 512))),
      temperature,
      topP: Math.min(1, Math.max(0, settingValue("p-topp", 0.8))),
      topK: 20,
      seed: Math.max(0, Math.floor(settingValue("p-seed", Math.floor(Math.random() * 2 ** 31)))),
      signal: ctrl.signal,
      onToken: ({ text }) => {
        const now = performance.now();
        count++;
        if (!first) {
          first = now;
          $("s-ttft").textContent = fmtMs(now - start);
          $("run-note").textContent = "Writing…";
          trace(60);
        } else {
          trace(now - previous);
          if (now > first) $("s-tps").textContent = ((count - 1) / ((now - first) / 1000)).toFixed(1);
        }
        previous = now;
        reply.content += text;
        if (!frame) frame = requestAnimationFrame(paint);
      },
    };
    let dropped = false, result;
    for (;;) {
      try { result = await engine.generate(options); break; }
      catch (error) {
        if (!(error instanceof RangeError) || !/context limit/i.test(error.message)) throw error;
        const oldest = pending.findIndex((m, i) => i < pending.length - 1 && m.role !== "system");
        if (oldest === -1) throw new RangeError("too long");
        pending.splice(oldest, 1);
        if (pending[oldest]?.role === "assistant") pending.splice(oldest, 1);
        dropped = true;
      }
    }
    reply.content = result.text || reply.content;
    const stats = result.stats || {};
    $("s-tps").textContent = stats.decodeTokensPerSec > 0 ? stats.decodeTokensPerSec.toFixed(1) : "–";
    $("s-ttft").textContent = fmtMs(stats.ttftMs);
    const notes = [];
    if (result.finishReason === "abort") notes.push("Stopped");
    else if (result.finishReason === "length") notes.push("Reached the max length");
    notes.push(`${stats.newTokens ?? count} tokens`);
    reply.note = notes.join(" · ");
    if (dropped) contextNotice();
    say(result.finishReason === "abort" ? "Stopped." : `Answer: ${reply.content.slice(0, 1200)}`);
  } catch (error) {
    if (isDeviceLost(error)) {
      reply.note = "Cut off: the GPU reset";
      if (state.engine === engine) deviceLost();
    } else {
      // Nothing usable came back: take the turn out and give the message back.
      state.messages.splice(state.messages.indexOf(reply), 1);
      reply.node.remove();
      const i = state.messages.indexOf(last);
      if (i >= 0) { state.messages.splice(i, 1); last.node.remove(); }
      $("prompt").value = $("prompt").value ? `${last.content}\n\n${$("prompt").value}` : last.content;
      grow();
      showError(error?.message === "too long"
        ? "That message is too long for this model's memory. Shorten it, or lower Max tokens in Settings."
        : `The answer failed: ${error?.message || error}`);
    }
  } finally {
    cancelAnimationFrame(frame);
    body.classList.remove("streaming");
    if (state.messages.includes(reply)) {
      paint();
      if (!reply.content) body.textContent = "(no answer)";
    }
    state.generating = null;
    $("run-note").textContent = "";
    decorate();
    render();
    if (document.activeElement === document.body) (narrow.matches || !state.engine ? $("transcript") : $("prompt")).focus({ preventScroll: true });
  }
}

function contextNotice() {
  $("transcript").querySelector(".context-note")?.remove();
  const note = document.createElement("div");
  note.className = "context-note";
  const p = document.createElement("p");
  p.textContent = "This chat filled the model's memory, so its oldest messages are no longer sent to it.";
  note.append(p, actionButton("edit", "Start a new chat", newChat));
  $("transcript").append(note);
  toBottom();
}

function runGenerate() {
  const content = $("prompt").value.trim();
  if (!state.engine || state.generating || otherModel()) return;
  if (!content) { $("prompt").focus(); return; }
  showError("");
  const message = { role: "user", content };
  state.messages.push(message);
  $("transcript").querySelector(".empty")?.remove();
  $("transcript").append(turnNode(message));
  $("prompt").value = "";
  grow();
  return answer();
}

function retryLast() {
  if (!state.engine || state.generating) return;
  const last = state.messages.at(-1);
  if (last?.role === "assistant") { state.messages.pop(); last.node.remove(); }
  if (state.messages.at(-1)?.role === "user") answer();
}

function newChat() {
  if (state.generating) return;
  state.messages = [];
  $("transcript").replaceChildren();
  $("s-tps").textContent = $("s-ttft").textContent = "–";
  trace(null);
  showError("");
  $("jump").hidden = true;
  render();
  $("prompt").focus({ preventScroll: true });
}

function grow() {
  const t = $("prompt");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight + 2, 160) + "px";
}

$("composer").addEventListener("submit", (e) => { e.preventDefault(); runGenerate(); });
$("stop").addEventListener("click", () => state.generating?.abort());
$("clear").addEventListener("click", newChat);
$("prompt").addEventListener("input", grow);
$("prompt").addEventListener("keydown", (e) => {
  // On touch keyboards Return makes a new line; the Send button sends.
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !phone.matches) { e.preventDefault(); runGenerate(); }
});
$("settings").addEventListener("submit", (e) => e.preventDefault());

// ------------------------------------------------------------------ shelf, settings, keys
function setShelf(open) {
  if (!narrow.matches) open = false;
  const was = $("app").dataset.view === "models";
  $("app").dataset.view = open ? "models" : "chat";
  $("model-button").setAttribute("aria-expanded", String(open));
  if (open) $("model-list").querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
  else if (was) $("model-button").focus({ preventScroll: true });
}
$("model-button").addEventListener("click", () => setShelf($("app").dataset.view !== "models"));
$("shelf-close").addEventListener("click", () => setShelf(false));
narrow.addEventListener("change", () => setShelf(false));

function setSettings(open) {
  $("settings").hidden = !open;
  $("settings-button").setAttribute("aria-expanded", String(open));
}
$("settings-button").addEventListener("click", () => setSettings($("settings").hidden));

document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || $("confirm").open || document.querySelector("[popover]:popover-open")) return;
  if (state.generating) { e.preventDefault(); state.generating.abort(); }
  else if (!$("settings").hidden) { setSettings(false); $("settings-button").focus(); }
  else if ($("app").dataset.view === "models") setShelf(false);
});

// ------------------------------------------------------------------ display preferences
const THEMES = { blood: "Blood", light: "Light", dark: "Dark", flame: "Flame" };
const themeNow = () => (root.dataset.theme in THEMES ? root.dataset.theme : "blood");
const nextTheme = () => { const names = Object.keys(THEMES); return names[(names.indexOf(themeNow()) + 1) % names.length]; };
function paintTheme() {
  const now = themeNow();
  $("theme").querySelector(".label").textContent = THEMES[now];
  $("theme").setAttribute("aria-label", `Theme: ${THEMES[now]}. Switch to ${THEMES[nextTheme()]}`);
  for (const radio of document.querySelectorAll('[name="pref-theme"]')) radio.checked = radio.value === now;
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue("--p8-color-canvas").trim();
}
function setTheme(name) {
  root.dataset.theme = name;
  store.set("theme", name);
  paintTheme();
}
$("theme").addEventListener("click", () => setTheme(nextTheme()));
for (const radio of document.querySelectorAll('[name="pref-theme"]')) radio.addEventListener("change", () => setTheme(radio.value));
paintTheme();

const fit = mountFigures();
function pref(input, attr, value, key) {
  input.checked = root.dataset[attr] === value;
  input.addEventListener("change", () => {
    if (input.checked) root.dataset[attr] = value;
    else delete root.dataset[attr];
    store.set(key, input.checked ? value : "");
    fit();
  });
}
pref($("pref-motion"), "motion", "off", "pulse-motion");
pref($("pref-font"), "font", "mono", "pulse-font");
for (const radio of document.querySelectorAll('[name="pref-text"]')) {
  radio.checked = radio.value === (root.dataset.text || "0");
  radio.addEventListener("change", () => {
    root.dataset.text = radio.value;
    store.set("pulse-text", radio.value);
    fit();
  });
}
for (const a of document.querySelectorAll("#sections a")) a.addEventListener("click", () => $("sections").hidePopover?.());

// Contents rail: mark the section being read.
const rail = [...document.querySelectorAll(".rail a")];
const sections = rail.map((a) => document.querySelector(a.getAttribute("href")));
let queued = 0;
addEventListener("scroll", () => {
  if (queued) return;
  queued = requestAnimationFrame(() => {
    queued = 0;
    const end = innerHeight + scrollY >= document.body.scrollHeight - 4;
    let current = 0;
    sections.forEach((s, i) => { if (i && s.getBoundingClientRect().top < innerHeight * 0.4) current = i; });
    if (end) current = sections.length - 1;
    rail.forEach((a, i) => a.toggleAttribute("aria-current", i === current));
    document.querySelector(".rail").classList.toggle("on", current > 0);
  });
}, { passive: true });

// Licences table, from the catalogue.
const licences = () => $("licence-table").querySelector("tbody").replaceChildren(...MODELS.filter(offered).map((m) => {
  const tr = document.createElement("tr");
  const name = document.createElement("th");
  const a = document.createElement("a");
  a.href = m.modelUrl ? m.modelUrl.replace("/resolve/", "/tree/").replace(/\/[^/]+$/, "") : "https://huggingface.co/Qwen";
  a.textContent = m.name;
  name.append(a);
  const status = document.createElement("td");
  status.textContent = m.status === "ready" ? "Available" : "Coming soon";
  const licence = document.createElement("td");
  const l = document.createElement("a");
  l.href = m.licenceUrl;
  l.textContent = m.licence;
  licence.append(l);
  tr.append(name, status, licence);
  return tr;
}));
licences();

// Links into the repository stay hidden until it is public.
for (const node of document.querySelectorAll("[data-source]")) {
  node.hidden = !SOURCE_URL;
  if (SOURCE_URL && node.tagName === "A") node.href = SOURCE_URL + node.dataset.source;
}
for (const node of document.querySelectorAll("[data-no-source]")) node.hidden = Boolean(SOURCE_URL);

$("copy-snippet").addEventListener("click", (e) => copyText($("snippet").textContent, e.currentTarget));
$("copy-agents").addEventListener("click", async (e) => {
  const button = e.currentTarget;
  try { await copyText(await (await fetch("llms.txt")).text(), button); }
  catch { showError("Could not read llms.txt."); }
});

// ------------------------------------------------------------------ the explainer: numbers, charts, diagrams
const small = matchMedia("(max-width: 40rem)");
function drawExplainer() {
  drawDiagrams(small.matches);
  drawCharts(small.matches);
  fill();
}
const KERNELS = {
  embedding: "looks up the vectors for the input tokens", rmsnorm: "normalises each row",
  rope: "adds position to Q and K, and writes K and V to the cache", attention: "attention over the KV-cache",
  bias: "adds a bias", swiglu: "the activation between the two halves of the MLP", residual: "adds the layer's input back",
  select: "picks the best tokens on the GPU",
};
function kernelRow(k) {
  const [family] = k.name.split("_");
  let what = KERNELS[family] || "";
  if (family === "matmul") {
    what = `${/q(\d)/.exec(k.name)?.[1]}-bit matrix multiply` +
      (k.name.includes("prefill") ? ", reading a prompt" : k.name.includes("decode") ? ", writing a token" : "") +
      (k.name.includes("swiglu") ? ", with SwiGLU" : "");
  }
  const tr = document.createElement("tr");
  for (const text of [k.id, k.name, what, (k.requires || k.features || []).join(", ") || "–"]) tr.append(Object.assign(document.createElement("td"), { textContent: text }));
  return tr;
}
async function explainer() {
  try {
    const data = await loadBench();
    shownModels = new Set(data.models.filter((m) => m.show).map((m) => m.id));
    drawExplainer();
    licences();
    render();
    // A link straight to a section was followed before there was anything in it.
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
  } catch (error) {
    console.warn("data/benchmarks.json could not be read", error);
  }
  try {
    const kernels = await (await fetch("vein/kernels/manifest.json")).json();
    $("kernels").querySelector("tbody").replaceChildren(...kernels.map(kernelRow));
  } catch { /* the list ships with the built site */ }
}
small.addEventListener("change", drawExplainer);
$("play-step").addEventListener("click", () => playStep(document.querySelector('[data-dia="d2"]')));

// Plain highlighting for the code samples: comments, strings, keywords and numbers.
const TOKENS = /(\/\/.*|(?<=\s|^)#\s.*)|("(?:[^"\\\n]|\\.)*"|`[^`\n]*`)|(@\w+|\b(?:pub|fn|let|mut|if|else|for|in|return|try|catch|true|false|struct|var|const|await|import|from)\b)|\b(\d[\d._]*u?)\b/gm;
for (const code of document.querySelectorAll("code[data-lang]")) {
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

// ------------------------------------------------------------------ start
async function start() {
  if (USE_MOCK) $("mock-banner").hidden = false;
  render();
  await explainer();
  state.gpu = await checkWebGpu();
  try {
    await engineApi();
  } catch {
    state.problem = { title: "The engine isn't built yet", text: "pulse.js is missing from this build. Run scripts/deploy-pulse-demo.sh --build-only, or preview the page with ?mock=1." };
  }
  await refreshSaved();
  if (!USE_MOCK && state.api && !savedFor(state.selected)?.complete) {
    state.selected = MODELS.find((m) => offered(m) && savedFor(m)?.complete) || state.selected;
  }
  render();
  // A model that is already saved costs nothing to load; anything else waits for a click.
  if (state.gpu.ok && state.api && savedFor(state.selected)?.complete) startLoad(state.selected, { auto: true });
}
start();

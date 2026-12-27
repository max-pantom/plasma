import { ICONS } from "./src/icons.js";
import {
  DEFAULT_MODEL_URL,
  clearWeightsCache,
  fetchCachedModel,
  isWeightsCached,
} from "./cache.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const USE_MOCK = params.get("mock") === "1";
const SIMULATE = params.get("simulate") || "";

for (const el of document.querySelectorAll("[data-icon]")) {
  el.innerHTML = ICONS[el.dataset.icon] || "";
}

const SAMPLES = {
  webgpu: "In two short paragraphs, how does WebGPU run compute shaders in the browser?",
  haiku: "Write a haiku about running a language model locally on your own device.",
  code: "Write FizzBuzz up to n in Blood.",
};

// Theme (persisted in localStorage, defaults to system preference)
const root = document.documentElement;
function setTheme(theme) {
  root.dataset.theme = theme;
  $("theme").innerHTML = ICONS[theme === "dark" ? "sun" : "moon"];
  $("theme").setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
}
setTheme(
  params.get("theme") ||
    localStorage.getItem("theme") ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
);
$("theme").addEventListener("click", () => {
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", next);
  setTheme(next);
});

const fmtBytes = (n) => {
  if (!Number.isFinite(n) || n <= 0) return "–";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " MB";
  if (n >= 1e3) return (n / 1e3).toFixed(0) + " KB";
  return n + " B";
};

const fmtMs = (ms) => {
  if (!Number.isFinite(ms) || ms <= 0) return "–";
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return ms.toFixed(0) + " ms";
};

let engine = null;
let modelBlobRevoke = null;
let abortCtrl = null;
let generating = false;
let messages = [];
let lastAssistantText = "";

function showError(msg) {
  const el = $("error");
  el.textContent = msg || "";
  el.hidden = !msg;
}

function setProgress(stage, loaded, total) {
  const labels = {
    wasm: "Loading WebAssembly module…",
    tokenizer: "Loading Qwen2.5 tokenizer…",
    cache: "Reading cached weights…",
    download: "Downloading weights from Hugging Face…",
    weights: "Loading weights…",
    gpu: "Uploading weights to WebGPU…",
    ready: "Ready",
  };
  $("load-stage").textContent = labels[stage] || stage || "Loading…";
  const pct = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
  $("progress-fill").style.width = pct + "%";
  $("progress-bar").setAttribute("aria-valuenow", String(pct));
  $("load-detail").textContent =
    total > 0 ? `${fmtBytes(loaded)} / ${fmtBytes(total)} (${pct}%)` : "";
}

function setControlsState() {
  const ready = Boolean(engine) && !generating;
  $("send").disabled = !ready;
  $("stop").disabled = !generating;
  // At most one primary button per view: Generate when idle, Stop while streaming.
  $("send").classList.toggle("primary", !generating);
  $("stop").classList.toggle("primary", generating);
  $("prompt").disabled = !engine;
  $("copy").disabled = !lastAssistantText;
  $("clear").disabled = messages.length === 0 || generating;
}

function showDeviceLost(reason) {
  if (abortCtrl) {
    abortCtrl.abort();
    abortCtrl = null;
  }
  generating = false;
  if (engine) {
    try { engine.unload(); } catch { /* ignore */ }
    engine = null;
  }
  $("device-lost").hidden = false;
  if (reason) {
    $("device-lost-detail").textContent =
      `The GPU context was lost (${reason}). Reload the model to continue.`;
  }
  $("load-stage").textContent = "WebGPU device lost";
  setControlsState();
}

function isDeviceLostError(err) {
  const msg = String(err?.message || err || "");
  return /device\s*lost|gpudevice|lost\s+context/i.test(msg);
}

function appendTurn(role, initialText = "") {
  const list = $("transcript");
  const placeholder = list.querySelector(".placeholder");
  if (placeholder) placeholder.remove();
  const wrap = document.createElement("div");
  wrap.className = "turn";
  const heading = document.createElement("div");
  heading.className = "turn-role";
  heading.textContent = role === "user" ? "You" : "Qwen2.5-0.5B";
  const body = document.createElement("p");
  body.className = "turn-body";
  body.textContent = initialText;
  wrap.append(heading, body);
  list.append(wrap);
  list.scrollTop = list.scrollHeight;
  return body;
}

function resetTranscript() {
  messages = [];
  lastAssistantText = "";
  $("transcript").innerHTML =
    '<p class="placeholder">Ask a question below to start streaming tokens.</p>';
  $("run-note").textContent = "";
  $("s-tps").textContent = "–";
  $("s-ttft").textContent = "–";
  setControlsState();
}

async function checkWebGpu() {
  if (SIMULATE === "no-webgpu") {
    return { ok: false, detail: "Simulated missing WebGPU (?simulate=no-webgpu)." };
  }
  if (!("gpu" in navigator) || !navigator.gpu) {
    return {
      ok: false,
      detail:
        "navigator.gpu is unavailable in this browser. Try Chrome, Edge, or Safari with WebGPU enabled, or open ?mock=1 to preview the interface.",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return {
        ok: false,
        detail:
          "WebGPU is present, but no compatible GPU adapter was returned. Check browser hardware acceleration settings or open ?mock=1 to preview the interface.",
      };
    }
    return { ok: true, adapter };
  } catch (err) {
    return { ok: false, detail: `WebGPU adapter check failed: ${err?.message || err}` };
  }
}

async function loadEngine() {
  showError("");
  $("no-webgpu").hidden = true;
  $("device-lost").hidden = true;
  if (modelBlobRevoke) {
    modelBlobRevoke();
    modelBlobRevoke = null;
  }
  if (engine) {
    try { engine.unload(); } catch { /* ignore */ }
    engine = null;
  }
  setControlsState();

  if (USE_MOCK) {
    $("mock-banner").hidden = false;
  } else {
    const gpu = await checkWebGpu();
    if (!gpu.ok) {
      $("no-webgpu").hidden = false;
      $("no-webgpu-detail").textContent = gpu.detail;
      $("load-stage").textContent = "WebGPU unavailable";
      return;
    }
  }

  let mod;
  if (USE_MOCK) {
    mod = await import("./mock-engine.js");
  } else {
    try {
      mod = await import("./pulse.js");
    } catch {
      $("load-stage").textContent = "Engine module not built yet";
      showError(
        "pulse.js is not present in this build yet (assembled at Step 2 integration). Open ?mock=1 to test the UI against the Step 2 contract.",
      );
      return;
    }
  }

  const tTotal0 = performance.now();
  let modelUrl = DEFAULT_MODEL_URL;
  let downloadedBytes = 0;
  let fromCache = false;

  try {
    if (!USE_MOCK) {
      const cached = await fetchCachedModel(DEFAULT_MODEL_URL, {
        onProgress: ({ stage, loaded, total }) => setProgress(stage, loaded, total),
      });
      modelUrl = cached.objectUrl;
      modelBlobRevoke = cached.revoke;
      downloadedBytes = cached.bytes;
      fromCache = cached.cached;
      $("clear-cache").hidden = !(await isWeightsCached(DEFAULT_MODEL_URL));
    }

    const eng = await mod.load({
      wasmUrl: "pulse.wasm",
      modelUrl,
      tokenizerUrl: "vocab/qwen2.5.tokenizer.json",
      onProgress: ({ stage, loaded, total }) => setProgress(stage, loaded, total),
      onDeviceLost: (info) => showDeviceLost(info?.message || info?.reason || "device lost"),
    });

    if (eng.lost && typeof eng.lost.then === "function") {
      eng.lost.then((info) => {
        if (engine === eng) {
          showDeviceLost(info?.message || info?.reason || "device lost");
        }
      });
    }

    engine = eng;
    const info = eng.info();
    const totalLoadMs = USE_MOCK ? info.loadMs : performance.now() - tTotal0;
    const sizeBytes = downloadedBytes || info.downloadBytes || 0;

    setProgress("ready", sizeBytes || 1, sizeBytes || 1);
    $("load-detail").textContent = fromCache ? "cached in browser" : USE_MOCK ? "mock" : "cached";
    $("adapter-line").textContent =
      `Model: ${info.model || "Qwen2.5-0.5B-Instruct Q4_0"} · Adapter: ${info.adapter || "WebGPU"}`;
    $("s-load").textContent = fmtMs(totalLoadMs);
    $("s-size").textContent =
      fmtBytes(sizeBytes) + (fromCache ? " (cached)" : "");

    setControlsState();

    if (SIMULATE === "device-lost") {
      if (typeof eng._simulateDeviceLost === "function") {
        eng._simulateDeviceLost();
      } else {
        showDeviceLost("simulated device loss");
      }
    }
  } catch (err) {
    if (isDeviceLostError(err)) {
      showDeviceLost(err?.message || "device lost");
    } else {
      $("load-stage").textContent = "Load failed";
      showError(`Could not load the model: ${err?.message || err}`);
    }
  }
}

async function runGenerate() {
  if (!engine || generating) return;
  const text = $("prompt").value.trim();
  if (!text) {
    $("prompt").focus();
    return;
  }

  showError("");
  generating = true;
  abortCtrl = new AbortController();
  messages.push({ role: "user", content: text });
  $("prompt").value = "";
  appendTurn("user", text);
  const assistantBody = appendTurn("assistant", "");
  assistantBody.classList.add("streaming");
  $("run-note").textContent = "prefilling…";
  setControlsState();

  const temperature = Math.max(0, Number($("p-temp").value) || 0);
  const topP = Math.min(1, Math.max(0, Number($("p-topp").value) || 0));
  const maxTokens = Math.max(1, Math.floor(Number($("p-max").value) || 256));
  const seed = Math.max(0, Math.floor(Number($("p-seed").value) || 0));

  const t0 = performance.now();
  let firstAt = 0;
  let streamedTokens = 0;
  let streamedText = "";

  try {
    const result = await engine.generate({
      messages: messages.map((m) => ({ ...m })),
      maxTokens,
      temperature,
      topP,
      seed,
      ignoreEos: false,
      signal: abortCtrl.signal,
      onToken: ({ text: chunk }) => {
        streamedTokens += 1;
        if (firstAt === 0) {
          firstAt = performance.now();
          $("s-ttft").textContent = fmtMs(firstAt - t0);
          $("run-note").textContent = "streaming…";
        }
        if (chunk) {
          streamedText += chunk;
          assistantBody.textContent = streamedText;
          $("transcript").scrollTop = $("transcript").scrollHeight;
        }
        if (streamedTokens > 1) {
          const dt = (performance.now() - firstAt) / 1000;
          if (dt > 0) {
            $("s-tps").textContent = ((streamedTokens - 1) / dt).toFixed(1);
          }
        }
      },
    });

    assistantBody.classList.remove("streaming");
    const finalText = result.text || streamedText;
    assistantBody.textContent = finalText || (result.finishReason === "abort" ? "(stopped)" : "");
    lastAssistantText = finalText;
    if (finalText) {
      messages.push({ role: "assistant", content: finalText });
    }

    const st = result.stats || {};
    $("s-tps").textContent =
      st.decodeTokensPerSec > 0 ? st.decodeTokensPerSec.toFixed(1) : "–";
    $("s-ttft").textContent = fmtMs(st.ttftMs);
    $("run-note").textContent =
      `${st.promptTokens ?? 0} prompt · ${st.newTokens ?? 0} generated · ${result.finishReason || "stop"}`;
  } catch (err) {
    assistantBody.classList.remove("streaming");
    if (isDeviceLostError(err)) {
      showDeviceLost(err?.message || "device lost");
    } else if (err?.name !== "AbortError") {
      showError(`Generation failed: ${err?.message || err}`);
      $("run-note").textContent = "error";
    }
  } finally {
    generating = false;
    abortCtrl = null;
    setControlsState();
    $("prompt").focus();
  }
}

function stopGenerate() {
  if (abortCtrl) abortCtrl.abort();
}

$("send").addEventListener("click", runGenerate);
$("stop").addEventListener("click", stopGenerate);
$("clear").addEventListener("click", resetTranscript);
$("reload-btn").addEventListener("click", loadEngine);

$("clear-cache").addEventListener("click", async () => {
  await clearWeightsCache();
  $("clear-cache").hidden = true;
  $("load-detail").textContent = "cache cleared";
});

$("copy").addEventListener("click", async () => {
  if (!lastAssistantText) return;
  try {
    await navigator.clipboard.writeText(lastAssistantText);
    const ico = $("copy").querySelector(".ico");
    ico.innerHTML = ICONS.check;
    setTimeout(() => {
      ico.innerHTML = ICONS.copy;
    }, 1200);
  } catch {
    showError("Could not copy: the browser blocked clipboard access.");
  }
});

for (const btn of document.querySelectorAll("[data-sample]")) {
  btn.addEventListener("click", () => {
    $("prompt").value = SAMPLES[btn.dataset.sample] || "";
    $("prompt").focus();
  });
}

$("prompt").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault();
    runGenerate();
  }
});

document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && generating) {
    ev.preventDefault();
    stopGenerate();
  }
});

window.addEventListener("beforeunload", () => {
  if (modelBlobRevoke) modelBlobRevoke();
  if (engine) {
    try { engine.unload(); } catch { /* ignore */ }
  }
});

loadEngine();

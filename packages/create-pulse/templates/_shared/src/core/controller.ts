// The whole chat, with no framework in it: one store holding what is on screen, and the actions that change it.
// React, Vue, Svelte and plain TypeScript all draw this same state. Only the public API of @primitive8/pulse is used.
import { Pulse, type LoadProgress, type Message, type PulseModel } from "@primitive8/pulse";
import { APP_NAME, DEFAULT_INSTRUCTIONS, MODELS, type ModelOption } from "../config";
import { formatBytes, formatLeft, formatMs, formatShort } from "./format";

export interface Turn {
  id: number;
  role: "user" | "assistant";
  /** The heading: "You" or the model's name. */
  who: string;
  content: string;
  /** Shown under an answer: "Stopped · 12 tokens". */
  note: string;
  streaming?: boolean;
}
export interface Settings { temp: string; topp: string; max: string; seed: string; system: string }
export interface Problem { title: string; text: string; retry?: string; unsaved?: boolean }
export interface Loading {
  model: ModelOption;
  /** "Downloading", "Preparing the GPU" and so on. */
  label: string;
  numbers: string;
  percent: number;
  /** How much of the file has arrived, 0 to 1. */
  fraction: number;
  downloading: boolean;
}
export interface Confirm { title: string; lines: string[]; yes: string; resolve(answer: boolean): void }
export interface Saved { bytes: number; complete: boolean }

export interface State {
  /** null while the browser is being checked. */
  gpu: { ok: boolean; detail?: string } | null;
  selected: ModelOption;
  /** What is kept in browser storage, by model id. */
  saved: Record<string, Saved>;
  /** The loaded model. */
  engine: ModelOption | null;
  loading: Loading | null;
  problem: Problem | null;
  generating: boolean;
  messages: Turn[];
  /** Set once old messages are no longer sent because the model's memory is full: the note goes after this turn. */
  fullAfter: number | null;
  draft: string;
  error: string;
  deviceLost: boolean;
  /** "Reading…" or "Writing…" in the toolbar. */
  activity: string;
  stats: { tps: string; ttft: string; load: string; size: string; detail: string };
  /** One height per recent token, for the line in the status bar. */
  beats: number[];
  settings: Settings;
  settingsOpen: boolean;
  modelsOpen: boolean;
  confirm: Confirm | null;
  fullscreen: boolean;
}

const storage = {
  get(key: string) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key: string, value: string) { try { localStorage.setItem(key, value); } catch {} },
};

export const DEFAULT_SETTINGS: Settings = { temp: "0.7", topp: "0.8", max: "512", seed: "", system: DEFAULT_INSTRUCTIONS };

function savedSettings(): Settings {
  const settings = { ...DEFAULT_SETTINGS };
  try {
    const kept = JSON.parse(storage.get("pulse-chat-settings") ?? "null");
    for (const key of Object.keys(settings) as (keyof Settings)[]) if (typeof kept?.[key] === "string") settings[key] = kept[key];
  } catch {}
  return settings;
}

let state: State = {
  gpu: null,
  selected: MODELS.find((m) => m.id === storage.get("pulse-model")) ?? MODELS[0],
  saved: {},
  engine: null,
  loading: null,
  problem: null,
  generating: false,
  messages: [],
  fullAfter: null,
  draft: "",
  error: "",
  deviceLost: false,
  activity: "",
  stats: { tps: "–", ttft: "–", load: "–", size: "–", detail: "" },
  beats: [],
  settings: savedSettings(),
  settingsOpen: false,
  modelsOpen: false,
  confirm: null,
  fullscreen: false,
};

const listeners = new Set<(state: State) => void>();
function set(patch: Partial<State>) {
  state = { ...state, ...patch };
  for (const listener of [...listeners]) listener(state);
}
const setStats = (patch: Partial<State["stats"]>) => set({ stats: { ...state.stats, ...patch } });

// These two touch elements by id, which every template shares.
/** Moves the keyboard focus once the screen has caught up. */
const focus = (id: string) => setTimeout(() => {
  const el = document.getElementById(id);
  if (el && !el.closest("[hidden]")) el.focus({ preventScroll: true });
});
/** Tells screen readers, through the #sr status line. */
function say(text: string) {
  const el = document.getElementById("sr");
  if (!el) return;
  el.textContent = "";
  el.textContent = text;
}

const narrow = () => matchMedia("(max-width: 56rem)").matches;
const isDeviceLost = (error: unknown) => /device\s*(was\s*)?lost|lost\s+context/i.test(String((error as Error)?.message || error));

let ai: PulseModel | null = null;
let loadControl: AbortController | null = null;
let answerControl: AbortController | null = null;
let turnId = 0;
const turn = (role: Turn["role"], content: string): Turn => ({ id: ++turnId, role, who: role === "user" ? "You" : (state.engine ?? state.selected).name, content, note: "" });

// ------------------------------------------------------------------ saved files
const plainUrl = (url: string) => {
  const u = new URL(url, location.href);
  u.searchParams.delete("pulse-weights");
  return u.href;
};

/** Whether a saved file belongs to this model. */
function matches(model: ModelOption, url: string): boolean {
  const known = Pulse.models().find((m) => m.id === model.source);
  if (known) return plainUrl(known.url) === url;
  const hf = /^(?:hf:)?([\w.-]+\/[\w.-]+)(?:\/([^@]+\.gguf))?(?:@.+)?$/.exec(model.source);
  if (hf && (model.source.startsWith("hf:") || !model.source.endsWith(".gguf"))) return url.includes(`huggingface.co/${hf[1]}/resolve/`) && (!hf[2] || url.endsWith(hf[2]));
  return plainUrl(model.source) === url;
}

async function refreshSaved() {
  const saved: State["saved"] = {};
  try {
    for (const entry of await Pulse.listSavedModels()) {
      const model = MODELS.find((m) => matches(m, plainUrl(entry.url)));
      if (model && (!saved[model.id] || entry.complete)) saved[model.id] = { bytes: entry.bytes, complete: entry.complete };
    }
  } catch { /* storage blocked: treat as nothing saved */ }
  set({ saved });
}

const loadOptions = (model: ModelOption) => (Pulse.models().some((m) => m.id === model.source) ? {} : { tiedOutput: model.tiedOutput });

// ------------------------------------------------------------------ device notes
export function deviceNotes(model: ModelOption) {
  const notes: string[] = [];
  const nav = navigator as Navigator & { connection?: { saveData?: boolean; type?: string; effectiveType?: string }; deviceMemory?: number };
  const link = nav.connection;
  const metered = Boolean(link?.saveData || link?.type === "cellular" || /(^|-)2g|3g/.test(link?.effectiveType || ""));
  const big = model.downloadBytes >= 2e9;
  const isPhone = matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < 600;
  if (big) notes.push(`This is a large model: ${formatBytes(model.downloadBytes)} to download and about ${formatBytes(model.gpuBytes)} of graphics memory.`);
  if (big && isPhone) notes.push("Most phones cannot hold a model this size. The browser may close the tab part way. A computer is a much better bet.");
  else if (isPhone) notes.push("On a phone this uses a lot of memory and battery.");
  if (metered) notes.push(`Your connection looks metered or slow. The download is ${formatBytes(model.downloadBytes)}.`);
  if (nav.deviceMemory && model.gpuBytes > nav.deviceMemory * 1e9 * 0.6) notes.push("This device reports little memory for a model of this size.");
  return { notes, big };
}

const REASONS: Record<string, [string, string]> = {
  "no-webgpu": ["This browser can't use your GPU", "WebGPU is not available here. Try a current Chrome or Edge on a computer."],
  "gpu-limits": ["Your graphics chip is too small for this model", "It cannot hold buffers this large. A smaller model, or a computer with a stronger GPU, should work."],
  storage: ["Not enough space to save the model", "The browser will not give this site enough storage. Free some disk space, or leave private browsing. You can also try without saving it."],
  "unsupported-model": ["Pulse can't run this model yet", "The file's header describes something the engine does not support."],
  network: ["Couldn't reach Hugging Face", "Check your connection and try again. Nothing was downloaded."],
};

// ------------------------------------------------------------------ dialogs and panels
function confirmBox(title: string, lines: string[], yes: string) {
  return new Promise<boolean>((resolve) => set({ confirm: { title, lines, yes, resolve: (answer) => { set({ confirm: null }); resolve(answer); } } }));
}

function openSettings(open: boolean) {
  set({ settingsOpen: open });
  if (open) setTimeout(() => document.querySelector<HTMLInputElement>("#settings input:checked, #settings input")?.focus({ preventScroll: true }));
}

function openModels(open: boolean) {
  if (open === state.modelsOpen) return;
  set({ modelsOpen: open, settingsOpen: open ? false : state.settingsOpen });
  if (open) setTimeout(() => document.querySelector<HTMLElement>('#shelf .model[aria-pressed="true"]')?.focus({ preventScroll: true }));
}

function selectModel(model: ModelOption) {
  if (state.loading && state.loading.model !== model) return;
  storage.set("pulse-model", model.id);
  set({ selected: model, problem: null, error: "" });
  openModels(false);
  focus("load-btn");
}

// ------------------------------------------------------------------ loading
function dropEngine() {
  answerControl?.abort();
  try { ai?.dispose(); } catch { /* already gone */ }
  ai = null;
  if (state.engine) set({ engine: null });
}

function deviceLost() {
  dropEngine();
  set({ deviceLost: true });
  setStats({ detail: "GPU lost" });
}

async function load(model: ModelOption, { save = true, auto = false } = {}) {
  if (state.loading) return;
  set({ error: "", problem: null, deviceLost: false });
  const saved = state.saved[model.id];
  const complete = Boolean(saved?.complete);
  if (!complete && !auto) {
    const { notes, big } = deviceNotes(model);
    if (big && !(await confirmBox(`Download ${formatBytes(model.downloadBytes)}?`, [...notes, "You can cancel and resume later."], `Download ${formatShort(model.downloadBytes)}`))) return;
    if (state.loading) return;
  }
  dropEngine();
  const control = (loadControl = new AbortController());
  const { signal } = control;
  // A saved copy is read again from the start, so the meter and the block count it from zero.
  let bytes = complete ? 0 : saved?.bytes ?? 0, total = model.downloadBytes, stage = "wasm";
  const samples: [number, number][] = [];
  const meter = (label: string, numbers: string) => {
    const fraction = stage === "gpu" || stage === "tokenizer" ? 1 : total ? bytes / total : 0;
    const percent = total ? Math.min(100, Math.floor((bytes / total) * 100)) : 0;
    set({ loading: { model, label, numbers, percent, fraction, downloading: stage === "download" } });
  };
  const onProgress = ({ stage: now, loaded, total: size }: LoadProgress) => {
    if (signal.aborted) return;
    if (now === "download" || now === "cache" || now === "upload") {
      // Uploading to the GPU overlaps the download; the meter only moves forward.
      if (now !== "upload" && size) total = size;
      if (now !== "upload") bytes = Math.max(bytes, loaded);
      if (now === "download") {
        stage = "download";
        const time = performance.now();
        samples.push([time, loaded]);
        while (samples.length > 2 && time - samples[0][0] > 4000) samples.shift();
      } else if (stage !== "download") stage = "cache";
      if (total && bytes >= total) stage = "gpu";
    } else if (now === "tokenizer") stage = "tokenizer";

    const labels: Record<string, string> = { wasm: "Starting the engine", download: "Downloading", cache: "Reading the saved model", gpu: "Preparing the GPU", tokenizer: "Loading the tokenizer" };
    const label = labels[stage];
    let numbers = "";
    if (total && (stage === "download" || stage === "cache")) {
      numbers = `${formatBytes(bytes)} of ${formatBytes(total)}`;
      const [first, last] = [samples[0], samples.at(-1)];
      if (stage === "download" && first && last && last[0] - first[0] > 500) {
        const rate = (last[1] - first[1]) / ((last[0] - first[0]) / 1000);
        if (rate > 0) numbers += ` · ${(rate / 1e6).toFixed(1)} MB/s · ${formatLeft((total - bytes) / rate)}`;
      }
    }
    if (label !== state.loading?.label) say(label);
    meter(label, numbers);
  };
  setStats({ load: "–", size: "–", detail: "" });
  meter("Starting the engine", "");
  focus("cancel-btn");
  const started = performance.now();
  try {
    if (!complete && save) {
      meter("Checking this device", "");
      const check = await Pulse.checkModel(model.source, { ...loadOptions(model), signal });
      if (!check.ok) {
        const [title, text] = REASONS[check.reason ?? ""] ?? ["This model can't run here", "The engine refused it."];
        const room = check.reason === "storage" && check.storageFree !== null
          ? ` It needs ${formatBytes(Math.max(0, check.downloadBytes - check.cachedBytes))} and ${formatBytes(check.storageFree)} is free.` : "";
        set({ problem: { title, text: text + room, unsaved: check.reason === "storage" } });
        return;
      }
    }
    signal.throwIfAborted();
    const loaded = await Pulse.load(model.source, { ...loadOptions(model), worker: true, signal, onProgress });
    if (signal.aborted) { loaded.dispose(); signal.throwIfAborted(); }
    ai = loaded;
    set({ engine: model });
    loaded.lost.then(() => { if (ai === loaded) deviceLost(); });
    const info = loaded.info() as { downloadBytes?: number; cached?: boolean; cacheAvailable?: boolean };
    setStats({
      load: formatMs(performance.now() - started),
      size: formatBytes(info.downloadBytes ?? model.downloadBytes),
      detail: info.cached ? "cached in browser" : info.cacheAvailable ? "saved in browser" : "not saved",
    });
    if (!info.cacheAvailable && save) set({ error: "The model is running, but the browser would not save it. It will download again next visit." });
    say(`${model.name} is ready.`);
  } catch (error) {
    const message = String((error as Error)?.message || error);
    if ((error as Error)?.name === "AbortError" || signal.aborted) say("Cancelled.");
    else {
      await refreshSaved();
      const kept = state.saved[model.id];
      const offline = error instanceof TypeError || /download|network|fetch|range|truncated/i.test(message);
      const problem: Problem = offline
        ? { title: "The download stopped", text: kept ? `${formatBytes(kept.bytes)} is saved, and resuming carries on from there.` : "Check your connection and try again.", retry: kept ? "Resume download" : "Try again" }
        : /memory|allocation/i.test(message)
          ? { title: "Not enough graphics memory", text: "Close other tabs and apps that use the GPU, then try again, or pick a smaller model." }
          : { title: "The model didn't load", text: message };
      say(problem.title);
      if (isDeviceLost(error)) deviceLost();
      else set({ problem });
    }
  } finally {
    await refreshSaved();
    loadControl = null;
    set({ loading: null });
    focus(state.engine && !narrow() ? "prompt" : "load-btn");
  }
}

function cancelLoad() {
  if (!loadControl || !state.loading) return;
  loadControl.abort();
  set({ loading: { ...state.loading, label: "Cancelling" } });
}

async function deleteModel(model: ModelOption) {
  const saved = state.saved[model.id];
  if (!saved || !(await confirmBox("Delete download?", [
    `${model.name} takes ${formatBytes(saved.bytes)} in this browser. You would need to download it again to use it after a reload.`,
  ], "Delete"))) return;
  const ok = await Pulse.deleteSavedModel(model.source).catch(() => false);
  await refreshSaved();
  set({ problem: null });
  if (!ok) set({ error: "The browser would not delete the file. Clearing this site's data will." });
  setStats({ detail: state.engine === model ? "not saved" : "" });
  say("Deleted.");
}

// ------------------------------------------------------------------ conversation
/** True when a message can be sent: a model is loaded, idle, and it is the one picked. */
export const canSend = (s: State) => Boolean(s.engine) && !s.generating && s.selected === s.engine;

const number = (value: string, fallback: number) => (value.trim() && Number.isFinite(Number(value)) ? Number(value) : fallback);

// One spike per token on the status bar line.
function beat(beats: number[], interval: number) {
  return [...beats, Math.max(0.12, Math.min(1, 18 / Math.max(interval, 1)))].slice(-16);
}

async function answer() {
  const model = ai;
  if (!model) return;
  const before = state.messages;
  const question = before.at(-1)!;
  const control = (answerControl = new AbortController());
  let reply: Turn = { ...turn("assistant", ""), streaming: true };
  set({ messages: [...before, reply], generating: true, activity: "Reading…", beats: [] });
  setStats({ tps: "–", ttft: "–" });
  focus("stop");

  const { system, temp, topp, max, seed } = state.settings;
  const history: Message[] = before.filter((m) => m.content).map(({ role, content }) => ({ role, content }));
  if (system.trim()) history.unshift({ role: "system", content: system.trim() });
  const start = performance.now();
  let text = "", first = 0, previous = 0, count = 0, frame = 0, beats: number[] = [], tps = "–";
  const update = (patch: Partial<Turn>) => {
    const next = { ...reply, ...patch };
    set({ messages: state.messages.map((m) => (m.id === reply.id ? next : m)) });
    reply = next;
  };
  // Tokens only add to a string here. Drawing waits for the next paint, so it never holds up generation.
  const paint = () => {
    frame = 0;
    update({ content: text });
    set({ beats, stats: { ...state.stats, tps } });
  };

  try {
    const options = {
      maxTokens: Math.max(1, Math.floor(number(max, 512))),
      temperature: Math.max(0, number(temp, 0.7)),
      topP: Math.min(1, Math.max(0, number(topp, 0.8))),
      topK: 20,
      seed: Math.max(0, Math.floor(number(seed, Math.floor(Math.random() * 2 ** 31)))),
      signal: control.signal,
    };
    let dropped = false;
    let result;
    for (;;) {
      try {
        const stream = model.stream(history, options);
        for await (const piece of stream) {
          const now = performance.now();
          count++;
          if (!first) {
            first = now;
            set({ activity: "Writing…" });
            setStats({ ttft: formatMs(now - start) });
            beats = beat(beats, 60);
          } else {
            beats = beat(beats, now - previous);
            if (now > first) tps = ((count - 1) / ((now - first) / 1000)).toFixed(1);
          }
          previous = now;
          text += piece;
          if (!frame) frame = requestAnimationFrame(paint);
        }
        result = await stream.result;
        break;
      } catch (error) {
        // The chat no longer fits the model's memory: forget the oldest exchange and try again.
        if (!(error instanceof RangeError) || !/context limit/i.test(error.message)) throw error;
        const oldest = history.findIndex((m, i) => i < history.length - 1 && m.role !== "system");
        if (oldest === -1) throw new RangeError("too long");
        history.splice(oldest, 1);
        if (history[oldest]?.role === "assistant") history.splice(oldest, 1);
        dropped = true;
      }
    }
    text = result.text || text;
    const { stats } = result;
    const note = result.finishReason === "abort" ? "Stopped · " : result.finishReason === "length" ? "Reached the max length · " : "";
    cancelAnimationFrame(frame);
    update({ content: text, note: `${note}${stats.newTokens ?? count} tokens`, streaming: false });
    set({ beats, fullAfter: dropped ? reply.id : state.fullAfter });
    setStats({ tps: stats.decodeTokensPerSec > 0 ? stats.decodeTokensPerSec.toFixed(1) : "–", ttft: formatMs(stats.ttftMs) });
    say(result.finishReason === "abort" ? "Stopped." : `Answer: ${text.slice(0, 1200)}`);
  } catch (error) {
    cancelAnimationFrame(frame);
    if (isDeviceLost(error)) {
      update({ content: text, note: "Cut off: the GPU reset", streaming: false });
      if (ai === model) deviceLost();
    } else {
      // Nothing usable came back: take the turn out and give the message back.
      set({
        messages: state.messages.filter((m) => m.id !== reply.id && m.id !== question.id),
        draft: state.draft ? `${question.content}\n\n${state.draft}` : question.content,
        error: (error as Error)?.message === "too long"
          ? "That message is too long for this model's memory. Shorten it, or lower Max tokens in Settings."
          : `The answer failed: ${(error as Error)?.message || error}`,
      });
    }
  } finally {
    answerControl = null;
    set({ generating: false, activity: "" });
    setTimeout(() => { if (document.activeElement === document.body) focus(narrow() || !state.engine ? "transcript" : "prompt"); });
  }
}

function send() {
  const content = state.draft.trim();
  if (!canSend(state)) return;
  if (!content) return void focus("prompt");
  set({ error: "", draft: "", messages: [...state.messages, turn("user", content)] });
  void answer();
}

function retry() {
  if (!ai || state.generating) return;
  if (state.messages.at(-1)?.role === "assistant") set({ messages: state.messages.slice(0, -1) });
  if (state.messages.at(-1)?.role === "user") void answer();
}

function newChat() {
  if (state.generating) return;
  set({ messages: [], fullAfter: null, beats: [], error: "" });
  setStats({ tps: "–", ttft: "–" });
  focus("prompt");
}

function useExample(text: string) {
  set({ draft: text });
  if (state.engine) send();
  else focus("prompt");
}

/** Copies, and says so on the button for a moment. */
async function copy(text: string, button: Element) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    return set({ error: "The browser blocked clipboard access." });
  }
  const el = button as HTMLElement;
  const label = (el.querySelector(".label") ?? el).firstChild!;
  const before = (el.dataset.text ??= label.nodeValue!);
  el.style.minWidth = el.offsetWidth + "px";
  label.nodeValue = "Copied";
  say("Copied.");
  setTimeout(() => { label.nodeValue = before; }, 1600);
}

function changeSettings(patch: Partial<Settings>) {
  const settings = { ...state.settings, ...patch };
  storage.set("pulse-chat-settings", JSON.stringify(settings));
  set({ settings });
}

// ------------------------------------------------------------------ start
async function checkWebGpu(): Promise<{ ok: boolean; detail?: string }> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!Pulse.supported() || !gpu) return { ok: false, detail: isSecureContext ? "This browser does not offer WebGPU." : "WebGPU only works over HTTPS or on localhost." };
  try {
    if (await gpu.requestAdapter()) return { ok: true };
    return { ok: false, detail: "WebGPU is here, but it found no usable graphics chip. Check that hardware acceleration is on." };
  } catch (error) {
    return { ok: false, detail: `WebGPU failed to start: ${(error as Error)?.message || error}` };
  }
}

let started = false;
/** Call once, after the page is on screen. */
async function start() {
  if (started) return;
  started = true;
  document.title = `${APP_NAME} Chat`;

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || state.confirm) return;
    if (state.generating) { e.preventDefault(); answerControl?.abort(); }
    else if (state.settingsOpen) { openSettings(false); focus("settings-button"); }
  });
  // A click outside the Settings panel closes it.
  document.addEventListener("pointerdown", (e) => {
    const target = e.target as Element;
    if (state.settingsOpen && target.isConnected && !target.closest("dialog, #settings, #settings-button")) openSettings(false);
  });
  document.addEventListener("fullscreenchange", () => set({ fullscreen: Boolean(document.fullscreenElement) }));

  const gpu = await checkWebGpu();
  await refreshSaved();
  const ready = (m: ModelOption) => state.saved[m.id]?.complete;
  set({ gpu, selected: ready(state.selected) ? state.selected : MODELS.find(ready) ?? state.selected });
  // A model that is already saved costs nothing to load; anything else waits for a click.
  if (gpu.ok && ready(state.selected)) void load(state.selected, { auto: true });
}

export const chat = {
  getState: () => state,
  /** Calls `listener` now and after every change, so it is also a Svelte store. */
  subscribe(listener: (state: State) => void) {
    listeners.add(listener);
    listener(state);
    return () => { listeners.delete(listener); };
  },
  start,
  load: (options?: { save?: boolean }) => void load(state.selected, options),
  cancelLoad,
  selectModel,
  deleteModel,
  send,
  stop: () => answerControl?.abort(),
  retry,
  newChat,
  useExample,
  copy,
  setDraft: (draft: string) => set({ draft }),
  changeSettings,
  resetSettings: () => changeSettings(DEFAULT_SETTINGS),
  openSettings,
  openModels,
  dismissError: () => set({ error: "" }),
  toggleFullscreen: () => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {}),
};

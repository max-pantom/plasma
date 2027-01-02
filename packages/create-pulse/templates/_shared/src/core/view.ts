// What the state means on screen, worked out in one place so that every template shows the same thing.
import { MODELS, MODELS_NOTE, type ModelOption } from "../config";
import { canSend, deviceNotes, type Settings, type State } from "./controller";
import { formatBytes, formatShort } from "./format";
import type { IconName } from "./icons";

export interface Button { icon?: IconName; label: string; run: "load" | "load-unsaved" }

/** The middle of the window when there is no conversation to show: which model, and its state. */
export function stageView(s: State) {
  const m = s.selected;
  const saved = s.saved[m.id];
  const load = s.loading;
  let title: string, text: string, notes: string[] = [];
  let primary: Button | null = null, alt: Button | null = null;
  let facts: [string, string][] = [
    ["Download", saved?.complete ? "done" : saved ? `${formatShort(Math.max(0, m.downloadBytes - saved.bytes))} to go` : formatBytes(m.downloadBytes)],
    ["GPU memory", "about " + formatShort(m.gpuBytes)],
    ["Saved", saved?.complete ? "yes" : saved ? "partly" : "no"],
  ];

  if (s.gpu && !s.gpu.ok) {
    title = "This browser can't run Pulse";
    text = `${s.gpu.detail} Pulse needs WebGPU: try a current Chrome or Edge on a computer. Nothing has been downloaded.`;
    facts = [];
  } else if (load) {
    title = `${load.downloading ? "Downloading" : "Loading"} ${load.model.name}`;
    text = load.downloading ? "You can cancel and pick up later from the same place." : "This takes a moment.";
  } else if (s.problem) {
    title = s.problem.title;
    text = s.problem.text;
    primary = { label: s.problem.retry ?? "Try again", run: "load" };
    if (s.problem.unsaved) alt = { label: "Try without saving", run: "load-unsaved" };
  } else if (!s.gpu) {
    title = "Checking this browser…";
    text = "";
  } else {
    title = m.name;
    text = m.tested ? m.about : `${m.about} Not tested yet.`;
    primary = saved?.complete ? { icon: "play", label: "Load model", run: "load" }
      : saved ? { icon: "download", label: `Resume download, ${formatShort(Math.max(0, m.downloadBytes - saved.bytes))} to go`, run: "load" }
      : { icon: "download", label: `Download ${formatShort(m.downloadBytes)}`, run: "load" };
    if (!saved?.complete) notes = [...deviceNotes(m).notes, "Nothing downloads until you press the button. It is saved here for next time."];
  }

  // The stage takes over while a model loads or has a problem; the chat is kept.
  const shown = !(s.messages.length || s.engine) || Boolean(load || s.problem) || (Boolean(s.engine) && s.selected !== s.engine);
  // While a model waits to be downloaded or loaded, the window offers it and a way to the others.
  const more = shown && Boolean(primary);
  const arrived = load ? load.fraction : saved ? (saved.complete ? 1 : saved.bytes / m.downloadBytes) : 0;
  return { shown, title, text, facts, notes, primary, alt, more, picking: more && title === m.name, arrived };
}

export const placeholder = (s: State) => (s.engine ? "Write a message" : s.loading ? "Write while it loads" : "Load a model first");

/** The rows of the Models window. */
export function modelRows(s: State) {
  return MODELS.map((model: ModelOption) => {
    const saved = s.saved[model.id];
    return {
      model,
      selected: s.selected === model,
      disabled: Boolean(s.loading && s.loading.model !== model),
      download: `${model.tested ? "" : "about "}${formatShort(model.downloadBytes)}`,
      tag: s.engine === model ? "Running" : saved?.complete ? "Saved" : saved ? `Partly saved, ${formatShort(saved.bytes)}` : "",
      deleteLabel: saved ? (saved.complete ? "Delete download" : "Delete partial download") : "",
    };
  });
}

export function storageLine(s: State) {
  const used = Object.values(s.saved).reduce((n, entry) => n + entry.bytes, 0);
  return `${MODELS_NOTE} ${used ? `${formatBytes(used)} of models saved in this browser.` : "No models saved in this browser yet."}`;
}

export const reloadLabel = (s: State) => (s.saved[s.selected.id]?.complete ? "Reload model" : `Download again, ${formatShort(s.selected.downloadBytes)}`);

export const TONES = [
  { value: "0.2,0.8", name: "Precise", about: "Likeliest words. Facts and code." },
  { value: "0.7,0.8", name: "Balanced", about: "Some variety. Most things." },
  { value: "1.1,0.95", name: "Creative", about: "Less likely words. Ideas." },
];
export const LENGTHS = [
  { value: "128", name: "Short", about: "About 90 words" },
  { value: "512", name: "Medium", about: "About 380 words" },
  { value: "2048", name: "Long", about: "About 1,500 words" },
];
export const DIALS = [
  { id: "p-temp", key: "temp", label: "Temperature", min: 0, max: 2, step: 0.1, about: "Higher means less predictable words. 0 always picks the likeliest." },
  { id: "p-topp", key: "topp", label: "Top-p", min: 0, max: 1, step: 0.05, about: "Lower keeps only the likeliest words." },
  { id: "p-max", key: "max", label: "Max tokens", min: 64, max: 2048, step: 64, about: "A token is a word or a piece of one." },
] as const;

export const tone = (settings: Settings) => `${Number(settings.temp)},${Number(settings.topp)}`;
/** Shown on the Settings button: "Balanced, with instructions". */
export const settingsSummary = (settings: Settings) =>
  (TONES.find((t) => t.value === tone(settings))?.name ?? "Custom") + (settings.system.trim() ? ", with instructions" : "");
export const toneSettings = (value: string) => { const [temp, topp] = value.split(","); return { temp, topp }; };
/** Where a slider's filled part ends. */
export const dialFill = (value: string, min: number, max: number) => `${((Number(value) - min) / (max - min)) * 100}%`;
export const dialText = (value: string) => Number(value).toLocaleString("en-US");

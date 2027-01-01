import { Pulse, type Chat, type PulseModel } from "@primitive8/pulse";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const log = $<HTMLDivElement>("log");
const picker = $<HTMLSelectElement>("model");
const custom = $<HTMLInputElement>("custom");
const file = $<HTMLInputElement>("file");
const loadButton = $<HTMLButtonElement>("loadBtn");
const bar = $<HTMLProgressElement>("bar");
const input = $<HTMLInputElement>("msg");
const sendButton = $<HTMLButtonElement>("sendBtn");

let ai: PulseModel | undefined;
let chat: Chat | undefined;

if (!Pulse.supported()) {
  log.textContent = "This browser has no WebGPU. Try a current Chrome or Edge.";
  loadButton.disabled = true;
}

loadButton.onclick = async () => {
  // Any of these work: a local .gguf file, "owner/repo" from Hugging Face, a GGUF URL, or a built-in name.
  const model = file.files?.[0] ?? (custom.value.trim() || picker.value);
  loadButton.disabled = true;
  sendButton.disabled = input.disabled = true;
  bar.value = 0;
  log.textContent = "Loading…";
  try {
    ai?.dispose();
    ai = await Pulse.load(model, {
      worker: true,
      onProgress: ({ fraction }) => { if (fraction !== null) bar.value = fraction; },
    });
    chat = ai.chat({ system: "You are a helpful assistant." });
    sendButton.disabled = input.disabled = false;
    log.textContent = `Ready: ${ai.name}`;
  } catch (error) {
    log.textContent = (error as Error).message;
  } finally {
    loadButton.disabled = false;
  }
};

$<HTMLFormElement>("form").onsubmit = async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!chat || !text || sendButton.disabled) return;
  input.value = "";
  sendButton.disabled = true;
  const question = document.createElement("p");
  question.textContent = `You: ${text}`;
  const answer = document.createElement("p");
  answer.textContent = "AI: ";
  log.append(question, answer);
  try {
    for await (const piece of chat.send(text)) answer.textContent += piece;
  } catch (error) {
    answer.textContent += `\n[error: ${(error as Error).message}]`;
  } finally {
    sendButton.disabled = false;
    input.focus();
  }
};

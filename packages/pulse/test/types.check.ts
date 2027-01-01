import { Pulse, type PulseModel, type Stream, type GenerateResult } from "@primitive8/pulse";
import { usePulse, usePulseChat } from "@primitive8/pulse/react";
import { createChat, type ChatState } from "@primitive8/pulse/chat";
import { Cell, type Tokenizer } from "@primitive8/cell";

async function main() {
  if (!Pulse.supported()) return;
  const check = await Pulse.checkModel("qwen2.5-0.5b", { f16Kv: false });
  const reason: string | null = check.reason;
  const ai: PulseModel = await Pulse.load("qwen2.5-0.5b", {
    worker: true, f16Activations: true, subgroupMatrix: false, f16Kv: false,
    onProgress: (p) => console.log(p.stage, p.fraction),
  });
  const s: Stream = ai.stream("hi", { maxTokens: 10, system: "x" });
  for await (const piece of s) { const t: string = piece; console.log(t); }
  const r: GenerateResult = await s.result;
  console.log(r.finishReason, r.stats.decodeTokensPerSec, reason);
  const chat = ai.chat({ system: "be brief" });
  const answer: string = await chat.send("hello", { maxTokens: 5 }).text();
  for await (const word of chat.stream("and again?", { maxTokens: 5 })) console.log(word);
  console.log(answer, chat.messages.length, check.detail);
  await Pulse.load("https://example.com/m.gguf");
  await Pulse.load("hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF", { hfToken: "hf_xxx", preferQuant: "Q4_0" });
  await Pulse.load(new Blob([]));
  const saved = await Pulse.listSavedModels();
  await Pulse.deleteSavedModel(saved[0]?.id ?? "qwen2.5-0.5b");
  ai.dispose();
  const tok: Tokenizer = await Cell.load("gpt-4o");
  const ggufTok: Tokenizer = await Cell.fromGGUF(new Blob([]), { hfToken: "hf_xxx" });
  await Cell.load("hf:Qwen/Qwen2.5-0.5B-Instruct", { hfToken: "hf_xxx" });
  ai.chat({ messages: [{ role: "user", content: "x" }] });
  const ids: Uint32Array = tok.encode("x");
  console.log(tok.count("x"), tok.decode(ids), ggufTok.count("x"));
  // @ts-expect-error maxTokens is a number
  ai.stream("x", { maxTokens: "a" });
}
export function store() {
  const chat = createChat({ model: "Qwen/Qwen2.5-1.5B-Instruct-GGUF" });
  return chat.subscribe((state: ChatState) => console.log(state.status, state.messages.length));
}
export function Component() { const { status, ai, load } = usePulse("qwen2.5-0.5b", { autoLoad: true }); return [status, ai?.name, load]; }
export function ChatComponent() {
  const { messages, status, send, stop, retry, clear, percent } = usePulseChat({ model: "hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF", system: "x", temperature: 0.5, autoLoad: false, onFinish: (m, r) => console.log(m.content, r.finishReason) });
  const writing: boolean = status === "writing";
  return [messages.map((m) => m.id), writing, percent, () => send("hi"), stop, retry, () => clear([{ role: "user", content: "x" }])];
}
main();

// Ordinary generation through the public API only: nothing here uses this wish.
import { Pulse } from "@primitive8/pulse";

const CASES: [string | { role: "system" | "user" | "assistant"; content: string }[], object][] = [
  ["Count from 1 to 10.", { maxTokens: 40 }],
  ["Name a colour and say why you like it.", { maxTokens: 40 }],
  ["Invent a person. Reply in JSON.", { maxTokens: 60 }],
  ["Write a short poem about rain.", { maxTokens: 60, temperature: 0.8, topK: 20, topP: 0.9, seed: 7 }],
  ["What should I cook tonight?", { maxTokens: 40, temperature: 1.1, topP: 0.95, seed: 123 }],
  ["Tell me about the sea.", { maxTokens: 40, temperature: 0.7, topK: 32, seed: 2 }],
  [[{ role: "system", content: "You are brief." }, { role: "user", content: "My name is Zed." },
    { role: "assistant", content: "Hello Zed." }, { role: "user", content: "What is my name?" }], { maxTokens: 24 }],
];
(window as any).run = async (modelUrl: string) => {
  const ai = await Pulse.load(modelUrl, { tiedOutput: true, contextLength: 1024 });
  const out = [];
  for (const [prompt, options] of CASES) {
    const r = await ai.generate(prompt, options);
    out.push({ text: r.text, finishReason: r.finishReason, promptTokens: r.stats.promptTokens, newTokens: r.stats.newTokens });
  }
  ai.dispose();
  return out;
};

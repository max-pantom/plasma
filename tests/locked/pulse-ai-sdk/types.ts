// User code must type-check against the installed types.
import { Pulse, type PulseModel } from "@primitive8/pulse";
import { pulse, type PulseLanguageModel } from "@primitive8/pulse/ai-sdk";
import { DirectChatTransport, ToolLoopAgent, generateText, streamText, type LanguageModel } from "ai";

export async function use(ai: PulseModel, file: File) {
  const model: PulseLanguageModel = pulse();
  const asSdk: LanguageModel = model;
  pulse("qwen2.5-0.5b", { worker: true, onProgress: (p) => p.fraction });
  pulse("hf:owner/repo", { contextLength: 2048 });
  pulse(file);
  pulse(ai);
  const loaded: PulseModel = await model.load();
  await generateText({ model: asSdk, prompt: "hi", maxOutputTokens: 5, temperature: 0.5, topK: 10, topP: 0.9, seed: 1 });
  streamText({ model, messages: [{ role: "user", content: "hi" }] });
  new DirectChatTransport({ agent: new ToolLoopAgent({ model }) });
  model.dispose();
  return [loaded, Pulse] as const;
}

// A user's app: the AI SDK with Pulse in the browser, and useChat with no server.
import { useChat } from "@ai-sdk/react";
import { Pulse } from "@primitive8/pulse";
import { pulse } from "@primitive8/pulse/ai-sdk";
import { DirectChatTransport, ToolLoopAgent, generateText, streamText } from "ai";
import { createRoot } from "react-dom/client";

const w = window as any;

w.api = async (url: string) => {
  const model = pulse(url, { tiedOutput: true, contextLength: 1024 });
  const ai = await model.load();
  const prompt = "Count from 1 to 10.";
  const plain = await ai.generate(prompt, { maxTokens: 30 });
  const generated = await generateText({ model, prompt, maxOutputTokens: 30 });
  const streamed = streamText({ model, prompt, maxOutputTokens: 30 });
  let pieces = 0, text = "";
  for await (const piece of streamed.textStream) { pieces++; text += piece; }
  const controller = new AbortController();
  const long = streamText({ model, prompt: "Write a long story about the sea.", maxOutputTokens: 300, abortSignal: controller.signal });
  const types: string[] = [];
  let deltas = 0;
  for await (const part of long.fullStream) { types.push(part.type); if (part.type === "text-delta" && ++deltas === 5) controller.abort(); }
  const started = performance.now();
  const after = await generateText({ model, prompt: "Say OK.", maxOutputTokens: 4 });
  const afterMs = performance.now() - started;
  const worker = pulse(url, { tiedOutput: true, contextLength: 512, worker: true });
  const inWorker = await generateText({ model: worker, prompt, maxOutputTokens: 30 });
  worker.dispose();
  const result = {
    plain: { text: plain.text, stats: plain.stats, finishReason: plain.finishReason },
    generated: { text: generated.text, usage: generated.usage, finishReason: generated.finishReason },
    streamed: { text, pieces, finishReason: await streamed.finishReason },
    abort: { types: [...new Set(types)], deltas, after: after.text, afterMs },
    worker: inWorker.text,
  };
  model.dispose();
  return result;
};

w.chat = (url: string) => {
  const model = pulse(url, { tiedOutput: true, contextLength: 1024 });
  const transport = new DirectChatTransport({ agent: new ToolLoopAgent({ model, maxOutputTokens: 40 }) });
  function Chat() {
    const { messages, sendMessage, status, error } = useChat({ transport });
    w.state = {
      status, error: error?.message ?? null,
      messages: messages.map((m) => ({ role: m.role, text: m.parts.map((p) => (p.type === "text" ? p.text : "")).join("") })),
    };
    w.send = (text: string) => sendMessage({ text });
    return <ul>{w.state.messages.map((m: any, i: number) => <li key={i}>{m.role}: {m.text}</li>)}</ul>;
  }
  createRoot(document.getElementById("root")!).render(<Chat />);
};

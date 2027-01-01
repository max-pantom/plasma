// An app that uses the AI SDK with the installed package. verify-packages.sh type-checks and builds it in a fresh project.
import { pulse } from "@primitive8/pulse/ai-sdk";
import { DirectChatTransport, ToolLoopAgent, generateText, streamText } from "ai";

const model = pulse("qwen2.5-0.5b", { worker: true, onProgress: ({ fraction }) => console.log(fraction) });

export async function answer(prompt: string, signal: AbortSignal) {
  const { text, usage, warnings } = await generateText({ model, prompt, maxOutputTokens: 100, abortSignal: signal });
  for await (const piece of streamText({ model, prompt }).textStream) console.log(piece);
  return { text, usage, warnings };
}

export const transport = new DirectChatTransport({ agent: new ToolLoopAgent({ model }) });

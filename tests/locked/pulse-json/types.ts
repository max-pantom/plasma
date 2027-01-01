// User code must type-check against the installed types.
import { Pulse, type PulseJsonError, type PulseModel } from "@primitive8/pulse";
import { pulse } from "@primitive8/pulse/ai-sdk";
import { Output, generateText, jsonSchema } from "ai";

const schema = { type: "object", properties: { a: { type: "string" } } } as const;

export async function use(ai: PulseModel) {
  const r = await ai.generate("hi", { schema, addSchemaToPrompt: false });
  const object: unknown = r.object;
  const streamed = await ai.stream("hi", { schema }).result;
  await ai.chat().send("hi", { schema }).result;
  try { await ai.generate("hi", { schema }); }
  catch (error) { if ((error as Error).name === "PulseJsonError") { const text: string = (error as PulseJsonError).text; return text; } }
  await generateText({ model: pulse(ai), prompt: "hi", output: Output.object({ schema: jsonSchema({ type: "object" }) }), providerOptions: { pulse: { addSchemaToPrompt: false } } });
  return [object, streamed.object, Pulse];
}

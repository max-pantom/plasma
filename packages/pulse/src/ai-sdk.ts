// @primitive8/pulse/ai-sdk: Pulse as a Vercel AI SDK language model (AI SDK 7, LanguageModelV4), for streamText,
// generateText and useChat in the browser. `ai` and `@ai-sdk/provider` are optional peer dependencies.
import { UnsupportedFunctionalityError } from "@ai-sdk/provider";
import type {
  LanguageModelV4, LanguageModelV4CallOptions, LanguageModelV4FinishReason, LanguageModelV4Prompt, LanguageModelV4StreamPart,
  LanguageModelV4Usage, SharedV4ProviderMetadata, SharedV4Warning,
} from "@ai-sdk/provider";
import { createModel } from "./chat.ts";
import type { ModelOptions, ModelStore } from "./chat.ts";
import { DEFAULT_MODEL } from "./models.ts";
import { joinLine, sharedModels, unlessAborted } from "./turns.ts";
import type { GenerateOptions, GenerateResult, Message, ModelSource, PulseJsonError, PulseModel, Stream } from "./types.ts";

/** How to load the model. Ignored when pulse() is given a model that is already loaded. */
export type PulseProviderOptions = Omit<ModelOptions, "autoLoad">;

export interface PulseLanguageModel extends LanguageModelV4 {
  /** Loads the model now instead of on the first request. */
  load(): Promise<PulseModel>;
  /** Frees the model, for everything that shares it. The next request loads it again. */
  dispose(): void;
}

const isLoaded = (model: unknown): model is PulseModel => typeof (model as PulseModel | null)?.generate === "function";

/**
 * A language model for the AI SDK. Pass what Pulse.load() takes (a name, "hf:owner/repo", a URL or a File) or a model that
 * is already loaded. Nothing is downloaded until the first request or load().
 */
export function pulse(model: ModelSource | PulseModel = DEFAULT_MODEL, options: PulseProviderOptions = {}): PulseLanguageModel {
  let store: ModelStore | null = null;
  let modelId: string;
  if (isLoaded(model)) modelId = model.model;
  else modelId = model instanceof URL ? model.href : typeof model === "string" ? model : (model as Blob & { name?: string }).name ?? "local.gguf";

  async function load(): Promise<PulseModel> {
    if (isLoaded(model)) return model;
    store ??= createModel(model, options);
    const ai = await store.load();
    if (ai) return ai;
    const { status, error } = store.getState();
    if (status === "unsupported") throw new Error("Pulse needs WebGPU, in a secure context (HTTPS or localhost). It runs in the browser, not on a server.");
    throw error ?? new DOMException("Pulse load aborted", "AbortError");
  }

  // Loads the model and starts generating, after the requests ahead of this one.
  async function start(call: LanguageModelV4CallOptions): Promise<{ stream: Stream; warnings: SharedV4Warning[] }> {
    const messages = toMessages(call.prompt);
    const { abortSignal: signal } = call;
    signal?.throwIfAborted();
    const ai = await unlessAborted(load(), signal);
    const shared = sharedModels.get(ai);
    if (shared) return { stream: shared.wait(messages, settings(call)), warnings: warningsFor(call) };
    // Something else with the shape of a PulseModel, such as a wrapper around one: take turns out here.
    const place = joinLine(ai);
    try {
      await unlessAborted(place.ahead, signal);
      const stream = ai.stream(messages, settings(call));
      stream.result.then(place.leave, place.leave);
      return { stream, warnings: warningsFor(call) };
    } catch (error) {
      place.leave();
      throw error;
    }
  }

  return {
    specificationVersion: "v4",
    provider: "pulse",
    modelId,
    supportedUrls: {},
    load,
    dispose() {
      if (isLoaded(model)) return model.dispose();
      store?.dispose();
      store?.destroy();
    },
    async doGenerate(call) {
      const { stream, warnings } = await start(call);
      const result = finished(await stream.result.catch(cutOff), call.abortSignal);
      return { content: [{ type: "text", text: result.text }], ...summary(result), warnings };
    },
    async doStream(call) {
      const { stream, warnings } = await start(call);
      const id = "0";
      let cancelled = false;
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          start(controller) {
            controller.enqueue({ type: "stream-start", warnings });
            controller.enqueue({ type: "text-start", id });
          },
          async pull(controller) {
            const end = (result: GenerateResult) => {
              const done = finished(result, call.abortSignal);
              controller.enqueue({ type: "text-end", id });
              controller.enqueue({ type: "finish", ...summary(done) });
              controller.close();
            };
            try {
              let next = await stream.next();
              while (!next.done && !next.value) next = await stream.next(); // a token can end in the middle of a character
              if (cancelled) return;
              if (!next.done) return controller.enqueue({ type: "text-delta", id, delta: next.value });
              end(await stream.result);
            } catch (caught) {
              if (cancelled) return;
              let error = caught;
              try { return end(cutOff(caught)); } catch (other) { error = other; }
              if ((error as Error)?.name === "AbortError" || call.abortSignal?.aborted) return controller.error(error);
              controller.enqueue({ type: "error", error });
              controller.close();
            }
          },
          cancel() {
            cancelled = true;
            stream.abort();
          },
        }),
      };
    },
  };
}

// ---- translating --------------------------------------------------------------------------------------------------------

const unsupported = (functionality: string) => new UnsupportedFunctionalityError({ functionality, message: `Pulse does not support ${functionality} yet.` });

/** Pulse models read and write text only. Reasoning in an earlier answer is left out, as the model never saw it as text. */
function toMessages(prompt: LanguageModelV4Prompt): Message[] {
  return prompt.map((message): Message => {
    if (message.role === "system") return { role: "system", content: message.content };
    if (message.role === "tool") throw unsupported("tool messages");
    let content = "";
    for (const part of message.content) {
      if (part.type === "text") content += part.text;
      else if (part.type !== "reasoning") throw unsupported(`${part.type} parts`);
    }
    return { role: message.role, content };
  });
}

function settings(call: LanguageModelV4CallOptions): GenerateOptions {
  const { maxOutputTokens: maxTokens, temperature, topP, topK, seed, abortSignal: signal, responseFormat, providerOptions } = call;
  const schema = responseFormat?.type === "json" ? (responseFormat.schema ?? {}) as object : undefined;
  const addSchemaToPrompt = providerOptions?.pulse?.addSchemaToPrompt === false ? false : undefined;
  const all = { maxTokens, temperature, topP, topK, seed, signal, schema, addSchemaToPrompt };
  return Object.fromEntries(Object.entries(all).filter(([, value]) => value !== undefined));
}

function warningsFor(call: LanguageModelV4CallOptions): SharedV4Warning[] {
  const ignored: [boolean | undefined, string][] = [
    [!!call.presencePenalty, "presencePenalty"],
    [!!call.frequencyPenalty, "frequencyPenalty"],
    [!!call.stopSequences?.length, "stopSequences"],
    [!!call.tools?.length, "tools"],
    [call.toolChoice?.type === "required" || call.toolChoice?.type === "tool", "toolChoice"],
    [call.reasoning !== undefined && call.reasoning !== "provider-default" && call.reasoning !== "none", "reasoning"],
    [call.includeRawChunks, "includeRawChunks"],
  ];
  return ignored.filter(([used]) => used).map(([, feature]) => ({ type: "unsupported", feature }));
}

function finished(result: GenerateResult, signal: AbortSignal | undefined): GenerateResult & { finishReason: "stop" | "length" } {
  if (result.finishReason === "abort") throw signal?.aborted ? signal.reason : new DOMException("Pulse generation aborted", "AbortError");
  return result as GenerateResult & { finishReason: "stop" | "length" };
}

/**
 * The AI SDK reports a cut-off answer through finishReason "length", and refuses to read an object from it. Text that
 * happens to parse, such as "12" on the way to "123", would slip through, so that stays an error.
 */
function cutOff(error: unknown): GenerateResult {
  const { name, text, stats } = error as PulseJsonError;
  if (name !== "PulseJsonError") throw error;
  try { JSON.parse(text); } catch { return { text, finishReason: "length", stats }; }
  throw error;
}

function summary({ finishReason, stats }: GenerateResult & { finishReason: "stop" | "length" }) {
  const usage: LanguageModelV4Usage = {
    inputTokens: { total: stats.promptTokens, noCache: stats.promptTokens - stats.reusedTokens, cacheRead: stats.reusedTokens, cacheWrite: undefined },
    outputTokens: { total: stats.newTokens, text: stats.newTokens, reasoning: undefined },
  };
  const reason: LanguageModelV4FinishReason = { unified: finishReason, raw: finishReason };
  const providerMetadata: SharedV4ProviderMetadata = { pulse: { ...stats } };
  return { finishReason: reason, usage, providerMetadata };
}

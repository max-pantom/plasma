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
import type { GenerateOptions, GenerateResult, Message, ModelSource, PulseModel, Stream } from "./types.ts";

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

  // Loads the model, waits for this request's turn and starts generating.
  async function start(call: LanguageModelV4CallOptions): Promise<{ stream: Stream; warnings: SharedV4Warning[] }> {
    const messages = toMessages(call.prompt);
    const { abortSignal: signal } = call;
    signal?.throwIfAborted();
    const ai = await unlessAborted(load(), signal);
    const done = await turn(ai, signal);
    try {
      signal?.throwIfAborted();
      const stream = ai.stream(messages, settings(call));
      stream.result.then(done, done);
      return { stream, warnings: warningsFor(call) };
    } catch (error) {
      done();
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
      const result = finished(await stream.result, call.abortSignal);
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
            try {
              let next = await stream.next();
              while (!next.done && !next.value) next = await stream.next(); // a token can end in the middle of a character
              if (cancelled) return;
              if (!next.done) return controller.enqueue({ type: "text-delta", id, delta: next.value });
              const result = finished(await stream.result, call.abortSignal);
              controller.enqueue({ type: "text-end", id });
              controller.enqueue({ type: "finish", ...summary(result) });
              controller.close();
            } catch (error) {
              if (cancelled) return;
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

// ---- one request at a time --------------------------------------------------------------------------------------------
// The engine answers one request at a time, so requests for one loaded model take turns.

const turns = new WeakMap<PulseModel, Promise<unknown>>();

/** Waits for the requests ahead and returns the function that gives the turn away. */
async function turn(ai: PulseModel, signal: AbortSignal | undefined): Promise<() => void> {
  const ahead = turns.get(ai) ?? Promise.resolve();
  let done!: () => void;
  const mine = new Promise<void>((resolve) => { done = resolve; });
  turns.set(ai, ahead.then(() => mine));
  try {
    await unlessAborted(ahead, signal);
  } catch (error) {
    done();
    throw error;
  }
  return done;
}

/** The promise, unless the signal fires first. The work behind the promise carries on. */
function unlessAborted<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return promise;
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    else signal.addEventListener("abort", abort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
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

function settings({ maxOutputTokens: maxTokens, temperature, topP, topK, seed, abortSignal: signal }: LanguageModelV4CallOptions): GenerateOptions {
  const all = { maxTokens, temperature, topP, topK, seed, signal };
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
    [call.responseFormat?.type === "json", "responseFormat"],
    [call.includeRawChunks, "includeRawChunks"],
  ];
  return ignored.filter(([used]) => used).map(([, feature]) => ({ type: "unsupported", feature }));
}

function finished(result: GenerateResult, signal: AbortSignal | undefined): GenerateResult & { finishReason: "stop" | "length" } {
  if (result.finishReason === "abort") throw signal?.aborted ? signal.reason : new DOMException("Pulse generation aborted", "AbortError");
  return result as GenerateResult & { finishReason: "stop" | "length" };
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

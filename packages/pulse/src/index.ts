// @primitive8/pulse: run a language model in the browser, on the GPU, with no server.
// This file is the friendly API. The engine itself (pulse-wasm/js/pulse.ts) is Pulse's own code, unchanged.
import { DEFAULT_MODEL, MODELS, resolveModelSpec } from "./models.ts";
import type { ModelSpec } from "./models.ts";
import { formatPulseError } from "./hf.ts";
import { packageAssets } from "./urls.ts";
import { withKernels } from "./assets.ts";
import { joinLine, lineLength, sharedModels, unlessAborted } from "./turns.ts";
import type { Backend, EngineProgress, FromWorker, WorkerError } from "./protocol.ts";
import type {
  Assets, Chat, ChatOptions, CheckOptions, CheckResult, GenerateOptions, GenerateResult, LoadOptions, Message, ModelInfo, ModelSource,
  PulseModel, SavedModel, Stream,
} from "./types.ts";

export type * from "./types.ts";

type ResolvedAssets = Assets & { wasm: string | URL; tokenizer: string | URL };
type StartOptions = { signal?: AbortSignal; onProgress?: (progress: EngineProgress) => void };
type Sampling = Pick<GenerateOptions, "maxTokens" | "temperature" | "topP" | "topK" | "seed">;

let enginePromise: Promise<typeof import("../../../pulse-wasm/js/pulse.ts")> | undefined;
const loadEngine = () => (enginePromise ??= import("../../../pulse-wasm/js/pulse.ts"));

const DEFAULTS = { maxTokens: 512 };
const SAMPLING = ["maxTokens", "temperature", "topP", "topK", "seed"] as const;

function supported(): boolean {
  return typeof navigator !== "undefined" && "gpu" in navigator && (typeof isSecureContext === "undefined" || isSecureContext);
}

function assetsFrom(options: { assets?: Assets }): ResolvedAssets {
  return { ...packageAssets(), ...options.assets } as ResolvedAssets;
}

function abortError(message = "Pulse load aborted") {
  return new DOMException(message, "AbortError");
}

function revive({ name, message }: WorkerError): Error {
  const error = name === "AbortError" ? abortError(message)
    : new (({ RangeError, TypeError, SyntaxError } as Record<string, ErrorConstructor>)[name] ?? Error)(message);
  if (!(error instanceof DOMException) && name && error.name !== name) error.name = name;
  return error;
}

// ---- engine behind a Web Worker ------------------------------------------------------------------------------------

interface Job {
  resolve(value: any): void;
  reject(error: Error): void;
  onProgress?: (progress: EngineProgress) => void;
  onToken?: (token: { id: number; text: string }) => void;
}

function connectWorker(worker: Worker) {
  const pending = new Map<number, Job>();
  let counter = 0, dead: Error | null = null;
  let loseLost: (error: Error) => void;
  const lost = new Promise<Error>((resolve) => { loseLost = resolve; });
  const failAll = (error: Error) => {
    dead = error;
    for (const job of pending.values()) job.reject(error);
    pending.clear();
  };
  worker.addEventListener("message", ({ data }: MessageEvent<FromWorker>) => {
    if (data.type === "lost") return loseLost(revive(data.error));
    const job = pending.get(data.id);
    if (!job) return;
    if (data.type === "progress") job.onProgress?.(data.value);
    else if (data.type === "token") job.onToken?.(data.value);
    else if (data.type === "result") { pending.delete(data.id); job.resolve(data.value); }
    else if (data.type === "error") { pending.delete(data.id); job.reject(revive(data.error)); }
  });
  worker.addEventListener("error", (event) => failAll(new Error(`Pulse worker failed: ${event.message || "could not start"}`)));
  worker.addEventListener("messageerror", () => failAll(new Error("Pulse worker sent a message that could not be read")));
  function call<T>(type: string, payload: object, { signal, onProgress, onToken }: StartOptions & Pick<Job, "onToken"> = {}): Promise<T> {
    if (dead) return Promise.reject(dead);
    const id = ++counter;
    return new Promise<T>((resolve, reject) => {
      pending.set(id, { resolve, reject, onProgress, onToken });
      const abort = () => worker.postMessage({ id, type: "abort" });
      if (signal) {
        if (signal.aborted) abort();
        else signal.addEventListener("abort", abort, { once: true });
      }
      worker.postMessage({ id, type, ...payload });
    });
  }
  return { call, lost, terminate() { failAll(new Error("Pulse was disposed")); worker.terminate(); } };
}

async function startWorker(request: true | Worker, spec: ModelSpec, assets: ResolvedAssets, { signal, onProgress }: StartOptions): Promise<Backend> {
  const worker = request instanceof Worker ? request : new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const link = connectWorker(worker);
  try {
    const info = await link.call<ReturnType<Backend["info"]>>("load", {
      kernels: assets.kernels ?? null,
      options: {
        wasmUrl: assets.wasm, tokenizerUrl: assets.tokenizer, modelUrl: spec.url,
        tiedOutput: spec.tiedOutput, contextLength: spec.contextLength, headers: spec.headers,
      },
    }, { signal, onProgress });
    return {
      info: () => info,
      lost: link.lost,
      generate: ({ signal, onToken, ...options } = {}) => link.call("generate", { options }, { signal, onToken }),
      unload() { worker.postMessage({ type: "unload" }); link.terminate(); },
    };
  } catch (error) {
    link.terminate();
    throw error;
  }
}

async function startDirect(spec: ModelSpec, assets: ResolvedAssets, { signal, onProgress }: StartOptions): Promise<Backend> {
  const pulse = await loadEngine();
  const engine = await withKernels(assets.kernels, (kernelsUrl) => pulse.load({
    wasmUrl: assets.wasm, tokenizerUrl: assets.tokenizer, kernelsUrl,
    modelUrl: spec.url, tiedOutput: spec.tiedOutput, contextLength: spec.contextLength,
    headers: spec.headers, signal, onProgress,
  }));
  // The schema checker is downloaded the first time a schema is used.
  const generate: Backend["generate"] = async (options) => options?.schema === undefined ? engine.generate(options)
    : engine.generate({ ...options, constrain: (await import("../../../pulse-wasm/js/json.ts")).constrain });
  return { info: () => engine.info(), lost: engine.lost, generate, unload: () => engine.unload() };
}

// ---- streams ------------------------------------------------------------------------------------------------------

// What a stream is: an async iterator of text pieces, plus `result` (a promise of { text, finishReason, stats }),
// `text()` and `abort()`. Leaving a `for await` loop early (break, return, throw) stops the generation.
function startStream(run: (signal: AbortSignal, onPiece: (piece: string) => void) => Promise<GenerateResult>, signal?: AbortSignal): Stream {
  const controller = new AbortController();
  if (signal) {
    if (signal.aborted) controller.abort(signal.reason);
    else signal.addEventListener("abort", () => controller.abort(signal.reason), { once: true });
  }
  const queue: string[] = [];
  let wake: (() => void) | null = null, finished = false, failure: unknown = null, hasFailure = false;
  const notify = () => { const fn = wake; wake = null; fn?.(); };
  const result = run(controller.signal, (piece) => { queue.push(piece); notify(); });
  result.then(
    () => { finished = true; notify(); },
    (error) => { finished = true; failure = error; hasFailure = true; notify(); },
  );
  result.catch(() => {}); // the error reaches the caller through the iterator or through `result`
  return {
    result,
    text: () => result.then((r) => r.text),
    abort: () => controller.abort(),
    [Symbol.asyncIterator]() { return this; },
    async next() {
      for (;;) {
        if (queue.length) return { value: queue.shift()!, done: false };
        if (finished) {
          if (hasFailure) { hasFailure = false; throw failure; }
          return { value: undefined, done: true };
        }
        await new Promise<void>((resolve) => { wake = resolve; });
      }
    },
    async return() {
      controller.abort();
      await result.catch(() => {});
      return { value: undefined, done: true };
    },
  };
}

function toMessages(prompt: string | Message[], system?: string): Message[] {
  if (typeof prompt === "string") return [...(system ? [{ role: "system", content: system } as const] : []), { role: "user", content: prompt }];
  if (!Array.isArray(prompt) || !prompt.length) throw new TypeError("Pulse: the prompt must be a string or a non-empty array of { role, content }");
  for (const m of prompt) {
    if (!m || !["system", "user", "assistant"].includes(m.role) || typeof m.content !== "string")
      throw new TypeError('Pulse: each message needs role "system", "user" or "assistant" and a string content');
  }
  const copy = prompt.map(({ role, content }) => ({ role, content }));
  return system && copy[0].role !== "system" ? [{ role: "system", content: system }, ...copy] : copy;
}

function sampling(...sources: (Sampling | undefined)[]): Sampling {
  const out: Sampling = { ...DEFAULTS };
  for (const source of sources) for (const key of SAMPLING) if (source?.[key] !== undefined) out[key] = source[key];
  return out;
}

const NOTHING = { reusedTokens: 0, promptTokens: 0, newTokens: 0, tokenizeMs: 0, prefillMs: 0, ttftMs: 0, decodeMs: 0, decodeTokensPerSec: 0 };
const cutOff = (text: string, stats: GenerateResult["stats"]) => Object.assign(
  new Error("Pulse: the JSON was cut off at maxTokens before it was complete. Raise maxTokens, or bound the schema with maxLength and maxItems."),
  { name: "PulseJsonError", text, finishReason: "length" as const, stats });
const isContextError = (error: unknown) => error instanceof RangeError && /context limit/i.test(error.message);

// ---- the loaded model ---------------------------------------------------------------------------------------------

function makeModel(backend: Backend, spec: ModelSpec): PulseModel {
  let disposed = false, shared = false, current: Stream | null = null;
  let lose!: () => void;
  const gone = new Promise<void>((resolve) => { lose = resolve; });

  // `build` returns the messages to send. After a context-limit error `shrink` may drop old messages and return true to retry.
  // With `wait`, a request made while another is running waits its turn; without it that is an error.
  function generate(build: () => Message[], options: GenerateOptions, shrink?: () => boolean, wait = shared): Stream {
    if (disposed) throw new Error("Pulse was disposed");
    if (!wait && lineLength(ai)) throw new Error("Pulse is already generating. Wait for the current stream or chat.send() to finish, or abort it.");
    const place = joinLine(ai);
    let stream: Stream | undefined;
    try {
      stream = startStream((signal, onPiece) => (async () => {
        try {
          if (place.mustWait) {
            try {
              await unlessAborted(Promise.race([place.ahead, gone]), signal);
            } catch {
              return { text: "", finishReason: "abort" as const, stats: { ...NOTHING } }; // stopped before its turn
            }
            if (disposed) throw new Error("Pulse was disposed");
            current = stream!;
          }
          for (;;) {
            try {
              const { schema, addSchemaToPrompt } = options;
              const r = await backend.generate({ messages: build(), ...sampling(options), schema, addSchemaToPrompt, signal, onToken: ({ text }) => onPiece(text) });
              const result: GenerateResult = { text: r.text, finishReason: r.finishReason, stats: r.stats };
              if (schema === undefined || r.finishReason === "abort") return result;
              if (r.finishReason === "length") throw cutOff(r.text, r.stats);
              return { ...result, object: JSON.parse(r.text) };
            } catch (error) {
              if (isContextError(error) && shrink?.()) continue;
              throw error;
            }
          }
        } finally {
          place.leave();
          if (current === stream) current = null;
        }
      })(), options?.signal);
    } catch (error) {
      place.leave();
      throw error;
    }
    if (!place.mustWait) current = stream;
    return stream;
  }

  const ai = {
    model: (spec.id ?? spec.url) as string,
    name: spec.name,
    get disposed() { return disposed; },
    lost: backend.lost,
    info: () => backend.info() as unknown as Record<string, unknown>,
    stream(prompt: string | Message[], options: GenerateOptions = {}) {
      const messages = toMessages(prompt, options.system);
      return generate(() => messages, options);
    },
    async generate(prompt: string | Message[], options: GenerateOptions = {}) {
      return ai.stream(prompt, options).result;
    },
    chat({ system, messages, ...defaults }: ChatOptions = {}): Chat {
      let pending = false; // one chat answers one message at a time, shared model or not
      const history = messages?.length ? toMessages(messages) : [];
      if (history[0]?.role === "system") system ??= history.shift()!.content;
      const all = (): Message[] => [...(system ? [{ role: "system", content: system } as const] : []), ...history];
      function send(text: string, options: Omit<GenerateOptions, "system"> = {}): Stream {
        if (typeof text !== "string" || !text) throw new TypeError("Pulse: chat.send needs a non-empty string");
        if (pending) throw new Error("Pulse is already generating. Wait for the current stream or chat.send() to finish, or abort it.");
        const user: Message = { role: "user", content: text };
        const before = history.length;
        history.push(user);
        const shrink = () => {
          // Keep the newest message. Drop the oldest user message and the answer to it.
          if (history.length < 2) return false;
          history.splice(0, history[1]?.role === "assistant" ? 2 : 1);
          return history.length > 0 && history[history.length - 1] === user;
        };
        let stream: Stream;
        try {
          stream = generate(all, { ...defaults, ...options }, shrink);
          pending = true;
        } catch (error) {
          history.length = before;
          throw error;
        }
        const result = stream.result.then(
          (r) => {
            pending = false;
            if (r.text || r.finishReason !== "abort") history.push({ role: "assistant", content: r.text });
            else history.pop();
            return r;
          },
          (error) => {
            pending = false;
            const at = history.indexOf(user);
            if (at >= 0) history.splice(at);
            throw error;
          },
        );
        result.catch(() => {});
        return Object.assign(Object.create(stream), { result, text: () => result.then((r) => r.text) });
      }
      return {
        get messages() { return all().map((m) => ({ ...m })); },
        send,
        stream: send,
        reset() {
          if (pending || (!shared && lineLength(ai))) throw new Error("Pulse is generating; abort the stream before reset()");
          history.length = 0;
        },
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      lose();
      current?.abort();
      backend.unload();
    },
  };
  (ai as PulseModel).unload = ai.dispose;
  sharedModels.set(ai as PulseModel, {
    share() { shared = true; },
    wait: (messages, options) => generate(() => messages, options, undefined, true),
  });
  return ai as PulseModel;
}

// ---- static API ---------------------------------------------------------------------------------------------------

function rethrowFriendly(error: any): never {
  if (error?.name === "AbortError" || error instanceof TypeError || error instanceof RangeError) throw error;
  const friendly = formatPulseError(error);
  if (friendly !== error?.message) throw new Error(friendly, { cause: error });
  throw error;
}

async function load(model?: ModelSource, options: LoadOptions = {}): Promise<PulseModel> {
  const { signal, onProgress, worker = false } = options;
  signal?.throwIfAborted?.();
  if (!supported()) throw new Error("Pulse needs WebGPU, in a secure context (HTTPS or localhost). Check Pulse.supported() first.");
  const spec = await resolveModelSpec(model, options);
  const assets = assetsFrom(options);
  const progress = onProgress && ((p: EngineProgress) => onProgress({ ...p, fraction: p.total > 0 ? Math.min(1, p.loaded / p.total) : p.stage === "ready" ? 1 : null }));
  if (worker && typeof Worker === "undefined") throw new Error("Pulse: this environment has no Web Workers");
  let backend: Backend;
  try {
    backend = worker
      ? await startWorker(worker as true | Worker, spec, assets, { signal, onProgress: progress })
      : await startDirect(spec, assets, { signal, onProgress: progress });
  } catch (error) {
    rethrowFriendly(error);
  }
  if (signal?.aborted) { backend.unload(); throw abortError(); }
  return makeModel(backend, spec);
}

async function checkModel(model?: ModelSource, options: CheckOptions = {}): Promise<CheckResult> {
  const spec = await resolveModelSpec(model, options);
  const assets = assetsFrom(options);
  const pulse = await loadEngine();
  const res = await withKernels(assets.kernels, (kernelsUrl) => pulse.checkModel({
    modelUrl: spec.url, tiedOutput: spec.tiedOutput, contextLength: spec.contextLength,
    wasmUrl: assets.wasm, kernelsUrl, headers: spec.headers, signal: options.signal,
  }));
  if (res.detail) res.detail = formatPulseError(res.detail);
  return res;
}

async function listSavedModels(): Promise<SavedModel[]> {
  const pulse = await loadEngine();
  const byUrl = new Map(Object.values(MODELS).map((m) => [m.url, m.id]));
  return (await pulse.listSavedModels()).map((copy) => ({ ...copy, id: byUrl.get(copy.url) ?? null }));
}

async function deleteSavedModel(model: ModelSource, options: Pick<CheckOptions, "hfToken" | "preferQuant" | "signal"> = {}): Promise<boolean> {
  const { url } = await resolveModelSpec(model, options);
  if (typeof url !== "string") return false;
  return (await loadEngine()).deleteSavedModel(url);
}

function models(): ModelInfo[] {
  return Object.values(MODELS).map((m) => ({ ...m }));
}

export const Pulse = Object.freeze({ DEFAULT_MODEL, supported, models, load, checkModel, listSavedModels, deleteSavedModel });
export { DEFAULT_MODEL, supported, models, load, checkModel, listSavedModels, deleteSavedModel };
export default Pulse;

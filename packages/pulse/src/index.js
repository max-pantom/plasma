// @primitive8/pulse: run a language model in the browser, on the GPU, with no server.
// This file is the friendly API. The engine itself (engine/pulse-wasm/js/pulse.js) is Pulse's own code, unchanged.
import { DEFAULT_MODEL, MODELS, resolveModelSpec } from "./models.js";
import { formatPulseError } from "./hf.js";
import { packageAssets } from "./urls.js";
import { withKernels } from "./assets.js";

let enginePromise;
const loadEngine = () => (enginePromise ??= import("./engine/pulse-wasm/js/pulse.js"));

const DEFAULTS = { maxTokens: 512 };
const SAMPLING = ["maxTokens", "temperature", "topP", "topK", "seed"];

function supported() {
  return typeof navigator !== "undefined" && "gpu" in navigator && (typeof isSecureContext === "undefined" || isSecureContext);
}

function assetsFrom(options) {
  return { ...packageAssets(), ...options.assets };
}

function abortError(message = "Pulse load aborted") {
  return new DOMException(message, "AbortError");
}

function revive({ name, message }) {
  const error = name === "AbortError" ? abortError(message)
    : new ({ RangeError, TypeError, SyntaxError }[name] ?? Error)(message);
  if (!(error instanceof DOMException) && name && error.name !== name) error.name = name;
  return error;
}

// ---- engine behind a Web Worker ------------------------------------------------------------------------------------

function connectWorker(worker) {
  const pending = new Map();
  let counter = 0, dead = null;
  let loseLost;
  const lost = new Promise((resolve) => { loseLost = resolve; });
  const failAll = (error) => {
    dead = error;
    for (const job of pending.values()) job.reject(error);
    pending.clear();
  };
  worker.addEventListener("message", ({ data }) => {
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
  function call(type, payload, { signal, onProgress, onToken } = {}) {
    if (dead) return Promise.reject(dead);
    const id = ++counter;
    return new Promise((resolve, reject) => {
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

async function startWorker(request, spec, assets, { signal, onProgress }) {
  const worker = request instanceof Worker ? request : new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const link = connectWorker(worker);
  try {
    const info = await link.call("load", {
      kernels: assets.kernels ?? null,
      options: {
        wasmUrl: assets.wasm, tokenizerUrl: assets.tokenizer, modelUrl: spec.url,
        tiedOutput: spec.tiedOutput, contextLength: spec.contextLength, headers: spec.headers,
      },
    }, { signal, onProgress });
    return {
      info: () => info,
      lost: link.lost,
      generate: ({ signal, onToken, ...options }) => link.call("generate", { options }, { signal, onToken }),
      unload() { worker.postMessage({ type: "unload" }); link.terminate(); },
    };
  } catch (error) {
    link.terminate();
    throw error;
  }
}

async function startDirect(spec, assets, { signal, onProgress }) {
  const pulse = await loadEngine();
  const engine = await withKernels(assets.kernels, (kernelsUrl) => pulse.load({
    wasmUrl: assets.wasm, tokenizerUrl: assets.tokenizer, kernelsUrl,
    modelUrl: spec.url, tiedOutput: spec.tiedOutput, contextLength: spec.contextLength,
    headers: spec.headers, signal, onProgress,
  }));
  return { info: () => engine.info(), lost: engine.lost, generate: (options) => engine.generate(options), unload: () => engine.unload() };
}

// ---- streams ------------------------------------------------------------------------------------------------------

// What a stream is: an async iterator of text pieces, plus `result` (a promise of { text, finishReason, stats }),
// `text()` and `abort()`. Leaving a `for await` loop early (break, return, throw) stops the generation.
function startStream(run, signal) {
  const controller = new AbortController();
  if (signal) {
    if (signal.aborted) controller.abort(signal.reason);
    else signal.addEventListener("abort", () => controller.abort(signal.reason), { once: true });
  }
  const queue = [];
  let wake = null, finished = false, failure = null, hasFailure = false;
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
        if (queue.length) return { value: queue.shift(), done: false };
        if (finished) {
          if (hasFailure) { hasFailure = false; throw failure; }
          return { value: undefined, done: true };
        }
        await new Promise((resolve) => { wake = resolve; });
      }
    },
    async return() {
      controller.abort();
      await result.catch(() => {});
      return { value: undefined, done: true };
    },
  };
}

function toMessages(prompt, system) {
  if (typeof prompt === "string") return [...(system ? [{ role: "system", content: system }] : []), { role: "user", content: prompt }];
  if (!Array.isArray(prompt) || !prompt.length) throw new TypeError("Pulse: the prompt must be a string or a non-empty array of { role, content }");
  for (const m of prompt) {
    if (!m || !["system", "user", "assistant"].includes(m.role) || typeof m.content !== "string")
      throw new TypeError('Pulse: each message needs role "system", "user" or "assistant" and a string content');
  }
  const copy = prompt.map(({ role, content }) => ({ role, content }));
  return system && copy[0].role !== "system" ? [{ role: "system", content: system }, ...copy] : copy;
}

function sampling(...sources) {
  const out = { ...DEFAULTS };
  for (const source of sources) for (const key of SAMPLING) if (source?.[key] !== undefined) out[key] = source[key];
  return out;
}

const isContextError = (error) => error instanceof RangeError && /context limit/i.test(error.message);

// ---- the loaded model ---------------------------------------------------------------------------------------------

function makeModel(backend, spec) {
  let busy = false, disposed = false, current = null;

  // `build` returns the messages to send. After a context-limit error `shrink` may drop old messages and return true to retry.
  function generate(build, options, shrink) {
    if (disposed) throw new Error("Pulse was disposed");
    if (busy) throw new Error("Pulse is already generating. Wait for the current stream or chat.send() to finish, or abort it.");
    busy = true;
    let stream;
    try {
      stream = startStream((signal, onPiece) => (async () => {
        try {
          for (;;) {
            try {
              const r = await backend.generate({ messages: build(), ...sampling(options), signal, onToken: ({ text }) => onPiece(text) });
              return { text: r.text, finishReason: r.finishReason, stats: r.stats };
            } catch (error) {
              if (isContextError(error) && shrink?.()) continue;
              throw error;
            }
          }
        } finally {
          busy = false;
          current = null;
        }
      })(), options?.signal);
    } catch (error) {
      busy = false;
      throw error;
    }
    current = stream;
    return stream;
  }

  const ai = {
    model: spec.id ?? spec.url,
    name: spec.name,
    get disposed() { return disposed; },
    lost: backend.lost,
    info: () => backend.info(),
    stream(prompt, options = {}) {
      const messages = toMessages(prompt, options.system);
      return generate(() => messages, options);
    },
    async generate(prompt, options = {}) {
      return ai.stream(prompt, options).result;
    },
    chat({ system, messages, ...defaults } = {}) {
      const history = messages?.length ? toMessages(messages) : [];
      if (history[0]?.role === "system") system ??= history.shift().content;
      const all = () => [...(system ? [{ role: "system", content: system }] : []), ...history];
      function send(text, options = {}) {
        if (typeof text !== "string" || !text) throw new TypeError("Pulse: chat.send needs a non-empty string");
        const user = { role: "user", content: text };
        const before = history.length;
        history.push(user);
        const shrink = () => {
          // Keep the newest message. Drop the oldest user message and the answer to it.
          if (history.length < 2) return false;
          history.splice(0, history[1]?.role === "assistant" ? 2 : 1);
          return history.length > 0 && history[history.length - 1] === user;
        };
        let stream;
        try {
          stream = generate(all, { ...defaults, ...options }, shrink);
        } catch (error) {
          history.length = before;
          throw error;
        }
        const result = stream.result.then(
          (r) => {
            if (r.text || r.finishReason !== "abort") history.push({ role: "assistant", content: r.text });
            else history.pop();
            return r;
          },
          (error) => {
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
          if (busy) throw new Error("Pulse is generating; abort the stream before reset()");
          history.length = 0;
        },
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      current?.abort();
      backend.unload();
    },
  };
  ai.unload = ai.dispose;
  return ai;
}

// ---- static API ---------------------------------------------------------------------------------------------------

function rethrowFriendly(error) {
  if (error?.name === "AbortError" || error instanceof TypeError || error instanceof RangeError) throw error;
  const friendly = formatPulseError(error);
  if (friendly !== error?.message) throw new Error(friendly, { cause: error });
  throw error;
}

async function load(model, options = {}) {
  const { signal, onProgress, worker = false } = options;
  signal?.throwIfAborted?.();
  if (!supported()) throw new Error("Pulse needs WebGPU, in a secure context (HTTPS or localhost). Check Pulse.supported() first.");
  const spec = await resolveModelSpec(model, options);
  const assets = assetsFrom(options);
  const progress = onProgress && ((p) => onProgress({ ...p, fraction: p.total > 0 ? Math.min(1, p.loaded / p.total) : p.stage === "ready" ? 1 : null }));
  if (worker && typeof Worker === "undefined") throw new Error("Pulse: this environment has no Web Workers");
  let backend;
  try {
    backend = worker
      ? await startWorker(worker, spec, assets, { signal, onProgress: progress })
      : await startDirect(spec, assets, { signal, onProgress: progress });
  } catch (error) {
    rethrowFriendly(error);
  }
  if (signal?.aborted) { backend.unload(); throw abortError(); }
  return makeModel(backend, spec);
}

async function checkModel(model, options = {}) {
  const spec = await resolveModelSpec(model, options);
  const assets = assetsFrom(options);
  const pulse = await loadEngine();
  const res = await withKernels(assets.kernels, (kernelsUrl) => pulse.checkModel({
    modelUrl: spec.url, tiedOutput: spec.tiedOutput, contextLength: spec.contextLength,
    wasmUrl: assets.wasm, kernelsUrl, headers: spec.headers, signal: options.signal,
  }));
  if (res.detail) res.detail = formatPulseError(res.detail, { maxGpuBytes: res.maxBufferSize });
  return res;
}

async function listSavedModels() {
  const pulse = await loadEngine();
  const byUrl = new Map(Object.values(MODELS).map((m) => [m.url, m.id]));
  return (await pulse.listSavedModels()).map((copy) => ({ ...copy, id: byUrl.get(copy.url) ?? null }));
}

async function deleteSavedModel(model, options = {}) {
  const { url } = await resolveModelSpec(model, options);
  if (typeof url !== "string") return false;
  return (await loadEngine()).deleteSavedModel(url);
}

function models() {
  return Object.values(MODELS).map((m) => ({ ...m }));
}

export const Pulse = Object.freeze({ DEFAULT_MODEL, supported, models, load, checkModel, listSavedModels, deleteSavedModel });
export { DEFAULT_MODEL, supported, models, load, checkModel, listSavedModels, deleteSavedModel };
export default Pulse;

// @primitive8/pulse/chat: a model and a whole chat as small stores, for any framework or none.
// A store has getState() and subscribe(fn), where fn is called at once and after every change. Svelte reads that directly
// ($chat.messages), Solid through from(chat), and the React and Vue entry points are thin layers over this file.
import { Pulse } from "./index.js";

const IDLE = Object.freeze({ status: "idle", progress: null, percent: null, error: null, ai: null });
const UNSUPPORTED = Object.freeze({ ...IDLE, status: "unsupported" });
const SAMPLING = ["maxTokens", "temperature", "topP", "topK", "seed"];
const LOADING = ["worker", "tiedOutput", "contextLength", "hfToken", "preferQuant", "assets"];
const pick = (from, names) => Object.fromEntries(names.filter((name) => from[name] !== undefined).map((name) => [name, from[name]]));

// ---- shared models --------------------------------------------------------------------------------------------------
// Everything that asks for the same model with the same options shares one copy, because each copy costs hundreds of
// megabytes of GPU memory. The model is freed when its last user has let go.

const entries = new Map();
const objectIds = new WeakMap();
let nextObjectId = 0;
const identity = (value) => {
  if (value instanceof URL) return value.href;
  if (value === null || typeof value !== "object") return value;
  if (Object.getPrototypeOf(value) === Object.prototype) return Object.entries(value).sort().map(([k, v]) => [k, identity(v)]);
  if (!objectIds.has(value)) objectIds.set(value, ++nextObjectId);
  return { object: objectIds.get(value) };
};
const keyOf = (model, options) => JSON.stringify([identity(model), ...LOADING.map((name) => identity(options[name]) ?? null)]);
const entryFor = (key, model, options) => entries.get(key) ?? createEntry(key, model, pick(options, LOADING));

function createEntry(key, model, options) {
  let state = IDLE, run = null, users = 0;
  const listeners = new Set(), watchers = new Set();
  const set = (next) => { state = next; for (const listener of [...listeners]) listener(); };

  const entry = {
    key,
    tail: Promise.resolve(), // chats on one model take turns: the engine answers one request at a time
    getState: () => state,
    listen(listener, onProgress) {
      listeners.add(listener); watchers.add(onProgress);
      return () => { listeners.delete(listener); watchers.delete(onProgress); };
    },
    check() { if (state.status === "idle" && !Pulse.supported()) set(UNSUPPORTED); },
    retain() {
      users++;
      entries.set(key, entry);
      return () => {
        users--;
        // Wait a moment: Strict Mode and route changes let go and ask again straight away.
        setTimeout(() => { if (users === 0) { entry.dispose(); if (entries.get(key) === entry) entries.delete(key); } }, 0);
      };
    },
    load() {
      if (run) return run.promise;
      if (!Pulse.supported()) { set(UNSUPPORTED); return Promise.resolve(null); }
      const current = { controller: new AbortController(), ai: null, promise: null };
      run = current;
      const live = () => run === current;
      set({ ...IDLE, status: "loading" });
      current.promise = (async () => {
        try {
          const ai = await Pulse.load(model, {
            ...options,
            signal: current.controller.signal,
            onProgress(progress) {
              if (!live()) return;
              const percent = progress.fraction == null ? state.percent : Math.round(progress.fraction * 100);
              set({ ...state, progress, percent });
              for (const watcher of [...watchers]) watcher(progress);
            },
          });
          if (!live()) { ai.dispose(); return null; }
          current.ai = ai;
          // A lost GPU device cannot be used again. Let go of it, so that load() starts afresh.
          ai.lost.then((error) => { if (live()) { run = null; ai.dispose(); set({ ...IDLE, status: "error", error }); } });
          set({ ...IDLE, status: "ready", percent: 100, ai });
          return ai;
        } catch (error) {
          if (live()) { run = null; set(error?.name === "AbortError" ? IDLE : { ...IDLE, status: "error", error }); }
          return null;
        }
      })();
      return current.promise;
    },
    dispose() {
      const current = run;
      run = null;
      current?.controller.abort();
      current?.ai?.dispose();
      if (state.status !== "unsupported") set(IDLE);
    },
  };
  return entry;
}

// The part createModel and createChat have in common: a user of one shared model, with a state made of the model's and its own.
function createUser(initial, derive, onSwitch) {
  let options = initial, entry = null, release = null, own = null, cache = null;
  const listeners = new Set();
  const modelOf = (o) => o.model ?? Pulse.DEFAULT_MODEL;
  const find = () => entryFor(keyOf(modelOf(options), options), modelOf(options), options);
  entry = find();
  const user = {
    get entry() { return entry; },
    get options() { return options; },
    get own() { return own; },
    set(next) { own = { ...own, ...next }; user.emit(); },
    emit() { const state = user.getState(); for (const listener of [...listeners]) listener(state); },
    getState() {
      const shared = entry.getState();
      if (cache?.shared !== shared || cache.own !== own) cache = { shared, own, state: derive(shared, own) };
      return cache.state;
    },
    subscribe(listener) { listeners.add(listener); listener(user.getState()); return () => { listeners.delete(listener); }; },
    connect() {
      if (release) return;
      entry = find(); // another component may have loaded this model since
      const free = entry.retain(), stop = entry.listen(user.emit, (progress) => options.onProgress?.(progress));
      release = () => { stop(); free(); };
      entry.check();
      user.emit();
      if (options.autoLoad) entry.load();
    },
    disconnect() { const free = release; release = null; free?.(); },
    setOptions(next) {
      const before = options;
      options = next;
      if (keyOf(modelOf(next), next) !== entry.key) {
        const connected = release !== null;
        onSwitch?.();
        user.disconnect();
        entry = find();
        if (connected) user.connect(); else user.emit();
      } else if (release && next.autoLoad && !before.autoLoad) entry.load();
    },
    load() { user.connect(); return entry.load(); },
    dispose() { entry.dispose(); },
  };
  return user;
}

export function createModel(model = Pulse.DEFAULT_MODEL, options = {}) {
  const user = createUser({ ...options, model }, (shared) => shared);
  return {
    getState: user.getState, getInitialState: () => IDLE, subscribe: user.subscribe,
    load: user.load, dispose: user.dispose,
    connect: user.connect, destroy: user.disconnect,
    setOptions: (model = Pulse.DEFAULT_MODEL, options = {}) => user.setOptions({ ...options, model }),
  };
}

// ---- a whole chat ---------------------------------------------------------------------------------------------------

let nextMessageId = 0;
const message = ({ role, content }) => ({ id: `m${++nextMessageId}`, role, content });
const plain = ({ role, content }) => ({ role, content });

function chatState(shared, { messages, phase, failure, stats }) {
  const status = shared.status === "ready" ? phase ?? (failure ? "error" : "ready")
    : failure && shared.status === "idle" ? "error" : shared.status;
  return { ...shared, messages, status, isBusy: phase !== null, error: failure ?? shared.error, stats };
}

export function createChat(options = {}) {
  let job = null;
  const quiet = { phase: null, failure: null, stats: null };
  const halt = () => { job?.controller.abort(); job = null; };
  const user = createUser(options, chatState, () => { halt(); user.set({ phase: null }); });
  // Ids made here are the same on a server and in the browser, so the first render matches.
  const first = { ...quiet, messages: (options.initialMessages ?? []).map((m, i) => ({ id: `i${i}`, ...plain(m) })) };
  user.set(first);
  const initial = chatState(IDLE, first);

  // Answers the last user message in `history`.
  async function answer(history) {
    const mine = job = { controller: new AbortController() };
    const live = () => job === mine;
    const { signal } = mine.controller;
    const stopped = new Promise((resolve) => signal.addEventListener("abort", () => resolve(null), { once: true }));
    const reply = message({ role: "assistant", content: "" });
    let text = "", timer = null, done;
    const paint = () => { clearTimeout(timer); timer = null; if (live() && text) user.set({ messages: [...history, { ...reply, content: text }] }); };
    user.connect();
    const { entry } = user;
    user.set({ ...quiet, messages: history, phase: "thinking" });
    const turn = entry.tail;
    entry.tail = new Promise((resolve) => { done = resolve; });
    try {
      const ai = await Promise.race([entry.load(), stopped]); // stop() does not wait for a download, which carries on
      if (signal.aborted) return null;
      if (!ai) {
        const { status, error } = entry.getState();
        if (status === "unsupported") throw new Error("This browser cannot run Pulse: it needs WebGPU, on HTTPS or localhost.");
        if (error) throw error;
        return null; // the load was stopped
      }
      await Promise.race([turn, stopped]);
      if (signal.aborted) return null;
      const chat = ai.chat({ system: user.options.system, messages: history.slice(0, -1).map(plain) });
      const stream = chat.send(history.at(-1).content, { ...pick(user.options, SAMPLING), signal });
      for await (const piece of stream) {
        if (!text && live()) user.set({ phase: "writing" });
        text += piece;
        timer ??= setTimeout(paint, 33); // about 30 updates a second, however fast the model writes
      }
      const result = await stream.result;
      paint();
      if (live()) {
        user.set({ stats: result.stats });
        if (result.finishReason !== "abort") user.options.onFinish?.({ ...reply, content: result.text }, result);
      }
      return result;
    } catch (error) {
      paint();
      if (live() && error?.name !== "AbortError") { user.set({ failure: error }); user.options.onError?.(error); }
      return null;
    } finally {
      clearTimeout(timer);
      turn.then(done);
      if (live()) { job = null; user.set({ phase: null }); }
    }
  }

  return {
    getState: user.getState, getInitialState: () => initial, subscribe: user.subscribe,
    send(text) {
      const content = typeof text === "string" ? text.trim() : "";
      if (!content || job) return Promise.resolve(null);
      return answer([...user.own.messages, message({ role: "user", content })]);
    },
    stop() { job?.controller.abort(); },
    retry() {
      const { messages } = user.own;
      const at = messages.findLastIndex((m) => m.role === "user");
      if (at < 0 || job) return Promise.resolve(null);
      return answer(messages.slice(0, at + 1));
    },
    clear(messages = []) { halt(); user.set({ ...quiet, messages: messages.map(message) }); },
    load: user.load, dispose: user.dispose, setOptions: user.setOptions,
    connect: user.connect,
    destroy() { halt(); if (user.own.phase) user.set({ phase: null }); user.disconnect(); },
  };
}

// @primitive8/pulse/chat: a model and a whole chat as small stores, for any framework or none.
// A store has getState() and subscribe(fn), where fn is called at once and after every change. Svelte reads that directly
// ($chat.messages), Solid through from(chat), and the React and Vue entry points are thin layers over this file.
import { Pulse } from "./index.ts";
import type { GenerateResult, GenerateStats, LoadOptions, LoadProgress, Message, ModelSource, PulseModel } from "./types.ts";

export interface ModelOptions extends Omit<LoadOptions, "signal"> {
  /** Start loading when the component mounts. Default false: call load() yourself, for example from a button. */
  autoLoad?: boolean;
}

export type PulseStatus = "idle" | "loading" | "ready" | "error" | "unsupported";

export interface ModelState {
  status: PulseStatus;
  /** What the engine last reported while loading. */
  progress: LoadProgress | null;
  /** Progress of the current loading stage as a whole number from 0 to 100, or null before it is known. */
  percent: number | null;
  error: Error | null;
  ai: PulseModel | null;
}

export interface ModelActions {
  /** Loads the model, or returns the load that is already running. Resolves with null if it was stopped or failed (see `error`). */
  load(): Promise<PulseModel | null>;
  /** Stops a load or frees the model, for everything that shares it. */
  dispose(): void;
}

export interface ChatMessage extends Message {
  /** Stable: use it as the React key. */
  id: string;
}

export interface CreateChatOptions extends ModelOptions {
  /** A built-in name, "hf:owner/repo", a GGUF URL or a local File. Default "qwen2.5-0.5b". */
  model?: ModelSource;
  /** Instructions for the model. Not part of `messages`. */
  system?: string;
  /** Messages the chat starts with, for example a saved conversation. Read once, at the start. */
  initialMessages?: Message[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  onFinish?: (message: ChatMessage, result: GenerateResult) => void;
  onError?: (error: Error) => void;
}

export interface ChatState extends Omit<ModelState, "status"> {
  messages: ChatMessage[];
  /** The model's status, plus "thinking" (reading the prompt) and "writing" (streaming the answer). */
  status: PulseStatus | "thinking" | "writing";
  /** True from send() until the answer ends. Includes loading the model when send() started that. */
  isBusy: boolean;
  /** Speed and token counts of the last answer. */
  stats: GenerateStats | null;
}

export interface ChatActions extends ModelActions {
  /** Adds a user message and streams the answer. Loads the model first if needed. Ignored while an answer is running. */
  send(text: string): Promise<GenerateResult | null>;
  /** Stops the answer and keeps the text so far. */
  stop(): void;
  /** Answers the last user message again. */
  retry(): Promise<GenerateResult | null>;
  /** Empties the chat, or replaces its messages. */
  clear(messages?: Message[]): void;
}

export interface Store<State> {
  getState(): State;
  /** The state before anything happened, which is what a server renders. */
  getInitialState(): State;
  /** Calls `listener` at once and after every change. Returns a function that stops that. */
  subscribe(listener: (state: State) => void): () => void;
  /** Claims the model (and loads it with `autoLoad`). load() and send() do this by themselves. */
  connect(): void;
  /** Stops any answer and lets go of the model, which is freed when nothing else uses it. */
  destroy(): void;
}

export interface ModelStore extends Store<ModelState>, ModelActions {
  setOptions(model?: ModelSource, options?: ModelOptions): void;
}

export interface ChatStore extends Store<ChatState>, ChatActions {
  /** Replaces all options. A new `model` stops the answer and keeps the messages. */
  setOptions(options: CreateChatOptions): void;
}

const IDLE: ModelState = Object.freeze({ status: "idle", progress: null, percent: null, error: null, ai: null });
const UNSUPPORTED: ModelState = Object.freeze({ ...IDLE, status: "unsupported" });
const SAMPLING = ["maxTokens", "temperature", "topP", "topK", "seed"] as const;
const LOADING = ["worker", "tiedOutput", "contextLength", "hfToken", "preferQuant", "f16Activations", "subgroupMatrix", "assets"] as const;
const pick = <T extends object, K extends keyof T>(from: T, names: readonly K[]) => Object.fromEntries(names.filter((name) => from[name] !== undefined).map((name) => [name, from[name]])) as Pick<T, K>;

// ---- shared models --------------------------------------------------------------------------------------------------
// Everything that asks for the same model with the same options shares one copy, because each copy costs hundreds of
// megabytes of GPU memory. The model is freed when its last user has let go.

type Listener = () => void;
type OnProgress = (progress: LoadProgress) => void;
interface Run { controller: AbortController; ai: PulseModel | null; promise: Promise<PulseModel | null> }

const entries = new Map<string, Entry>();
const objectIds = new WeakMap<object, number>();
let nextObjectId = 0;
const identity = (value: unknown): unknown => {
  if (value instanceof URL) return value.href;
  if (value === null || typeof value !== "object") return value;
  if (Object.getPrototypeOf(value) === Object.prototype) return Object.entries(value).sort().map(([k, v]) => [k, identity(v)]);
  if (!objectIds.has(value)) objectIds.set(value, ++nextObjectId);
  return { object: objectIds.get(value) };
};
const keyOf = (model: ModelSource, options: ModelOptions) => JSON.stringify([identity(model), ...LOADING.map((name) => identity(options[name]) ?? null)]);
const entryFor = (key: string, model: ModelSource, options: ModelOptions): Entry => entries.get(key) ?? createEntry(key, model, pick(options, LOADING));

type Entry = ReturnType<typeof createEntry>;

function createEntry(key: string, model: ModelSource, options: LoadOptions) {
  let state = IDLE, run: Run | null = null, users = 0;
  const listeners = new Set<Listener>(), watchers = new Set<OnProgress>();
  const set = (next: ModelState) => { state = next; for (const listener of [...listeners]) listener(); };

  const entry = {
    key,
    tail: Promise.resolve() as Promise<unknown>, // chats on one model take turns: the engine answers one request at a time
    getState: () => state,
    listen(listener: Listener, onProgress: OnProgress) {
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
    load(): Promise<PulseModel | null> {
      if (run) return run.promise;
      if (!Pulse.supported()) { set(UNSUPPORTED); return Promise.resolve(null); }
      const current: Run = { controller: new AbortController(), ai: null, promise: null! };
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
        } catch (error: any) {
          if (live()) { run = null; set(error?.name === "AbortError" ? IDLE : { ...IDLE, status: "error", error }); }
          return null;
        }
      })();
      return current.promise;
    },
    dispose() {
      const current = run as Run | null;
      run = null;
      current?.controller.abort();
      current?.ai?.dispose();
      if (state.status !== "unsupported") set(IDLE);
    },
  };
  return entry;
}

// The part createModel and createChat have in common: a user of one shared model, with a state made of the model's and its own.
function createUser<State, Own extends object | null>(initial: CreateChatOptions, derive: (shared: ModelState, own: Own) => State, onSwitch?: () => void) {
  let options = initial, entry: Entry = null!, release: (() => void) | null = null, own: Own = null!, cache: { shared: ModelState; own: Own; state: State } | null = null;
  const listeners = new Set<(state: State) => void>();
  const modelOf = (o: CreateChatOptions) => o.model ?? Pulse.DEFAULT_MODEL;
  const find = () => entryFor(keyOf(modelOf(options), options), modelOf(options), options);
  entry = find();
  const user = {
    get entry() { return entry; },
    get options() { return options; },
    get own() { return own; },
    set(next: Partial<Own>) { own = { ...own, ...next }; user.emit(); },
    emit() { const state = user.getState(); for (const listener of [...listeners]) listener(state); },
    getState(): State {
      const shared = entry.getState();
      if (cache?.shared !== shared || cache.own !== own) cache = { shared, own, state: derive(shared, own) };
      return cache!.state;
    },
    subscribe(listener: (state: State) => void) { listeners.add(listener); listener(user.getState()); return () => { listeners.delete(listener); }; },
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
    setOptions(next: CreateChatOptions) {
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

/** One model as a store. Everything that asks for the same model with the same options shares one copy. */
export function createModel(model: ModelSource = Pulse.DEFAULT_MODEL, options: ModelOptions = {}): ModelStore {
  const user = createUser<ModelState, null>({ ...options, model }, (shared) => shared);
  return {
    getState: user.getState, getInitialState: () => IDLE, subscribe: user.subscribe,
    load: user.load, dispose: user.dispose,
    connect: user.connect, destroy: user.disconnect,
    setOptions: (model: ModelSource = Pulse.DEFAULT_MODEL, options: ModelOptions = {}) => user.setOptions({ ...options, model }),
  };
}

// ---- a whole chat ---------------------------------------------------------------------------------------------------

let nextMessageId = 0;
interface Own {
  messages: ChatMessage[];
  phase: "thinking" | "writing" | null;
  failure: Error | null;
  stats: GenerateStats | null;
}

const message = ({ role, content }: Message): ChatMessage => ({ id: `m${++nextMessageId}`, role, content });
const plain = ({ role, content }: Message): Message => ({ role, content });

function chatState(shared: ModelState, { messages, phase, failure, stats }: Own): ChatState {
  const status = shared.status === "ready" ? phase ?? (failure ? "error" : "ready")
    : failure && shared.status === "idle" ? "error" : shared.status;
  return { ...shared, messages, status, isBusy: phase !== null, error: failure ?? shared.error, stats };
}

/** A whole chat as a store: messages, streaming, stop, retry, and loading the model on the first message. */
export function createChat(options: CreateChatOptions = {}): ChatStore {
  let job: { controller: AbortController } | null = null;
  const quiet = { phase: null, failure: null, stats: null };
  const halt = () => { job?.controller.abort(); job = null; };
  const user = createUser<ChatState, Own>(options, chatState, () => { halt(); user.set({ phase: null }); });
  // Ids made here are the same on a server and in the browser, so the first render matches.
  const first: Own = { ...quiet, messages: (options.initialMessages ?? []).map((m, i) => ({ id: `i${i}`, ...plain(m) })) };
  user.set(first);
  const initial = chatState(IDLE, first);

  // Answers the last user message in `history`.
  async function answer(history: ChatMessage[]): Promise<GenerateResult | null> {
    const mine = job = { controller: new AbortController() };
    const live = () => job === mine;
    const { signal } = mine.controller;
    const stopped = new Promise<null>((resolve) => signal.addEventListener("abort", () => resolve(null), { once: true }));
    const reply = message({ role: "assistant", content: "" });
    let text = "", timer: ReturnType<typeof setTimeout> | null = null, done: (value?: unknown) => void;
    const paint = () => { clearTimeout(timer!); timer = null; if (live() && text) user.set({ messages: [...history, { ...reply, content: text }] }); };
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
      const stream = chat.send(history.at(-1)!.content, { ...pick(user.options, SAMPLING), signal });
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
    } catch (error: any) {
      paint();
      if (live() && error?.name !== "AbortError") { user.set({ failure: error }); user.options.onError?.(error); }
      return null;
    } finally {
      clearTimeout(timer!);
      turn.then(done!);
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

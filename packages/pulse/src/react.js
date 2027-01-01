"use client";
// @primitive8/pulse/react: usePulse (the model) and usePulseChat (a whole chat). React is an optional peer dependency.
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Pulse } from "./index.js";

const IDLE = Object.freeze({ status: "idle", progress: null, percent: null, error: null, ai: null });
const UNSUPPORTED = Object.freeze({ ...IDLE, status: "unsupported" });
const SAMPLING = ["maxTokens", "temperature", "topP", "topK", "seed"];
const SHARED = ["worker", "tiedOutput", "contextLength", "hfToken", "preferQuant", "assets"];

// ---- shared models --------------------------------------------------------------------------------------------------
// Every component that asks for the same model with the same options shares one copy, because each copy costs hundreds of
// megabytes of GPU memory. The model is freed when the last of those components has unmounted.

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
const keyOf = (model, options) => JSON.stringify([identity(model), ...SHARED.map((name) => identity(options[name]) ?? null)]);

function createEntry(key, model, options) {
  let state = IDLE, run = null, users = 0;
  const listeners = new Set(), watchers = new Set();
  const set = (next) => { state = next; for (const listener of [...listeners]) listener(); };

  const entry = {
    tail: Promise.resolve(), // chats on one model take turns: the engine answers one request at a time
    getState: () => state,
    subscribe(listener) { listeners.add(listener); return () => listeners.delete(listener); },
    watch(callback) { watchers.add(callback); return () => watchers.delete(callback); },
    check() { if (state.status === "idle" && !Pulse.supported()) set(UNSUPPORTED); },
    retain() {
      users++;
      entries.set(key, entry);
      let released = false;
      return () => {
        if (released) return;
        released = true;
        users--;
        // Wait a moment: Strict Mode and route changes unmount and mount again straight away.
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
              for (const callback of [...watchers]) callback(progress);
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

function useEntry(model, { autoLoad = false, onProgress, ...options }) {
  const key = keyOf(model, options);
  const entry = useMemo(() => {
    const shared = entries.get(key);
    if (shared) return shared;
    const created = createEntry(key, model, options);
    if (typeof window !== "undefined") entries.set(key, created);
    return created;
  }, [key]);
  const state = useSyncExternalStore(entry.subscribe, entry.getState, () => IDLE);
  const report = useRef(onProgress);
  useEffect(() => { report.current = onProgress; });
  useEffect(() => {
    const release = entry.retain();
    const unwatch = entry.watch((progress) => report.current?.(progress));
    entry.check();
    return () => { unwatch(); release(); };
  }, [entry]);
  useEffect(() => { if (autoLoad) entry.load(); }, [entry, autoLoad]);
  return { entry, state };
}

export function usePulse(model = Pulse.DEFAULT_MODEL, options = {}) {
  const { entry, state } = useEntry(model, options);
  return { ...state, load: entry.load, dispose: entry.dispose };
}

// ---- a whole chat ---------------------------------------------------------------------------------------------------

let nextMessageId = 0;
const message = (role, content) => ({ id: `m${++nextMessageId}`, role, content });
const plain = ({ role, content }) => ({ role, content });

export function usePulseChat(options = {}) {
  const { model = Pulse.DEFAULT_MODEL, system, initialMessages, onFinish, onError, ...rest } = options;
  const sampling = {}, loadOptions = {};
  for (const [name, value] of Object.entries(rest)) (SAMPLING.includes(name) ? sampling : loadOptions)[name] = value;
  const { entry, state } = useEntry(model, loadOptions);

  const [messages, setMessages] = useState(() => (initialMessages ?? []).map(({ role, content }, i) => ({ id: `i${i}`, role, content })));
  const [phase, setPhase] = useState(null); // null | "thinking" | "writing"
  const [failure, setFailure] = useState(null);
  const [stats, setStats] = useState(null);

  const latest = useRef({});
  useEffect(() => { latest.current = { system, sampling, onFinish, onError }; });
  const list = useRef(messages);
  const job = useRef(null);
  const update = useCallback((next) => { list.current = next; setMessages(next); }, []);

  const stop = useCallback(() => { job.current?.controller.abort(); }, []);

  // Answers the last user message in `history`.
  const answer = useCallback(async (history) => {
    const mine = { controller: new AbortController() };
    job.current = mine;
    const live = () => job.current === mine;
    const { signal } = mine.controller;
    const stopped = new Promise((resolve) => signal.addEventListener("abort", () => resolve(null), { once: true }));
    const reply = message("assistant", "");
    let text = "", timer = null, done;
    const paint = () => { clearTimeout(timer); timer = null; if (live() && text) update([...history, { ...reply, content: text }]); };
    update(history);
    setFailure(null);
    setStats(null);
    setPhase("thinking");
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
      const { system, sampling } = latest.current;
      const chat = ai.chat({ system, messages: history.slice(0, -1).map(plain) });
      const stream = chat.send(history.at(-1).content, { ...sampling, signal });
      for await (const piece of stream) {
        if (!text && live()) setPhase("writing");
        text += piece;
        timer ??= setTimeout(paint, 33); // about 30 updates a second, however fast the model writes
      }
      const result = await stream.result;
      paint();
      if (live()) { setStats(result.stats); if (result.finishReason !== "abort") latest.current.onFinish?.({ ...reply, content: result.text }, result); }
      return result;
    } catch (error) {
      paint();
      if (live() && error?.name !== "AbortError") { setFailure(error); latest.current.onError?.(error); }
      return null;
    } finally {
      clearTimeout(timer);
      turn.then(done);
      if (live()) { job.current = null; setPhase(null); }
    }
  }, [entry, update]);

  const send = useCallback((text) => {
    const content = typeof text === "string" ? text.trim() : "";
    if (!content || job.current) return Promise.resolve(null);
    return answer([...list.current, message("user", content)]);
  }, [answer]);

  const retry = useCallback(() => {
    const at = list.current.findLastIndex((m) => m.role === "user");
    if (at < 0 || job.current) return Promise.resolve(null);
    return answer(list.current.slice(0, at + 1));
  }, [answer]);

  const clear = useCallback((next = []) => {
    job.current?.controller.abort();
    job.current = null;
    setPhase(null); setFailure(null); setStats(null);
    update(next.map((m) => message(m.role, m.content)));
  }, [update]);

  // Stop writing when the component goes away or the model changes.
  useEffect(() => () => { job.current?.controller.abort(); job.current = null; setPhase(null); }, [entry]);

  const status = state.status === "ready" ? phase ?? (failure ? "error" : "ready") : failure && state.status === "idle" ? "error" : state.status;
  return {
    messages, status, isBusy: phase !== null, error: failure ?? state.error, stats,
    send, stop, retry, clear,
    progress: state.progress, percent: state.percent, ai: state.ai, load: entry.load, dispose: entry.dispose,
  };
}

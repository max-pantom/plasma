"use client";
// @primitive8/pulse/react: usePulse (the model) and usePulseChat (a whole chat), over chat.js. React is an optional peer dependency.
import { useEffect, useState, useSyncExternalStore } from "react";
import { createChat, createModel } from "./chat.js";

function useStore(create, update) {
  const [store] = useState(create);
  const state = useSyncExternalStore(store.subscribe, store.getState, store.getInitialState);
  useEffect(() => { update(store); });
  useEffect(() => { store.connect(); return store.destroy; }, [store]);
  return [store, state];
}

export function usePulse(model, options) {
  const [store, state] = useStore(() => createModel(model, options), (s) => s.setOptions(model, options));
  return { ...state, load: store.load, dispose: store.dispose };
}

export function usePulseChat(options = {}) {
  const [{ send, stop, retry, clear, load, dispose }, state] = useStore(() => createChat(options), (s) => s.setOptions(options));
  return { ...state, send, stop, retry, clear, load, dispose };
}

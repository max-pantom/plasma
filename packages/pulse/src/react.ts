"use client";
// @primitive8/pulse/react: usePulse (the model) and usePulseChat (a whole chat), over chat.js. React is an optional peer dependency.
import { useEffect, useState, useSyncExternalStore } from "react";
import { createChat, createModel } from "./chat.ts";
import type { ChatActions, ChatState, CreateChatOptions, ModelActions, ModelOptions, ModelState, Store } from "./chat.ts";
import type { ModelSource } from "./types.ts";

export type { ChatMessage, PulseStatus } from "./chat.ts";
export type UsePulseOptions = ModelOptions;
export type UsePulseChatOptions = CreateChatOptions;
export type UsePulseResult = ModelState & ModelActions;
export type UsePulseChatResult = ChatState & ChatActions;

function useStore<State, S extends Store<State>>(create: () => S & Store<State>, update: (store: S) => void): [S, State] {
  const [store] = useState(create);
  const state = useSyncExternalStore(store.subscribe, store.getState, store.getInitialState);
  useEffect(() => { update(store); });
  useEffect(() => { store.connect(); return store.destroy; }, [store]);
  return [store, state];
}

/** The model. Components that ask for the same model with the same options share one copy. */
export function usePulse(model?: ModelSource, options?: UsePulseOptions): UsePulseResult {
  const [store, state] = useStore(() => createModel(model, options), (s) => s.setOptions(model, options));
  return { ...state, load: store.load, dispose: store.dispose };
}

/** A whole chat: messages, streaming, stop, retry, and loading the model on the first message. */
export function usePulseChat(options: UsePulseChatOptions = {}): UsePulseChatResult {
  const [{ send, stop, retry, clear, load, dispose }, state] = useStore(() => createChat(options), (s) => s.setOptions(options));
  return { ...state, send, stop, retry, clear, load, dispose };
}

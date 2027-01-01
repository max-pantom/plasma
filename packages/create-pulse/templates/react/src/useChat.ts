import { useSyncExternalStore } from "react";
import { chat, type State } from "./core/controller";

/** The chat's state. The actions are on `chat`. */
export const useChat = (): State => useSyncExternalStore(chat.subscribe, chat.getState);

import { onScopeDispose, shallowRef } from "vue";
import { chat } from "./core/controller";

/** The chat's state as a ref. The actions are on `chat`. */
export function useChat() {
  const state = shallowRef(chat.getState());
  onScopeDispose(chat.subscribe((next) => { state.value = next; }));
  return state;
}

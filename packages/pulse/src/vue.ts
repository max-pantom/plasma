// @primitive8/pulse/vue: usePulse and usePulseChat for Vue 3, over chat.js. Vue is an optional peer dependency.
import { computed, onMounted, onScopeDispose, shallowRef, toValue, watch } from "vue";
import type { ComputedRef, MaybeRefOrGetter } from "vue";
import { createChat, createModel } from "./chat.ts";
import type { ChatActions, ChatState, CreateChatOptions, ModelActions, ModelOptions, ModelState, Store } from "./chat.ts";
import type { ModelSource } from "./types.ts";

export type { ChatMessage, PulseStatus } from "./chat.ts";
export type UsePulseOptions = ModelOptions;
export type UsePulseChatOptions = CreateChatOptions;
type Refs<State> = { readonly [Name in keyof State]: ComputedRef<State[Name]> };
export type UsePulseResult = Refs<ModelState> & ModelActions;
export type UsePulseChatResult = Refs<ChatState> & ChatActions;

function useStore<State extends object, T>(store: Store<State>, source: () => T, update: (value: T) => void): Refs<State> {
  const state = shallowRef(store.getInitialState());
  const unsubscribe = store.subscribe((next) => { state.value = next; });
  watch(source, update, { deep: false });
  onMounted(store.connect);
  onScopeDispose(() => { unsubscribe(); store.destroy(); });
  return Object.fromEntries((Object.keys(state.value) as (keyof State)[]).map((name) => [name, computed(() => state.value[name])])) as Refs<State>;
}

/** The model. Components that ask for the same model with the same options share one copy. */
export function usePulse(model?: MaybeRefOrGetter<ModelSource | undefined>, options?: MaybeRefOrGetter<UsePulseOptions | undefined>): UsePulseResult {
  const store = createModel(toValue(model), toValue(options));
  const state = useStore(store, () => [toValue(model), toValue(options)] as const, ([m, o]) => store.setOptions(m, o));
  return { ...state, load: store.load, dispose: store.dispose };
}

/** A whole chat. Pass a getter, `() => ({ model: model.value })`, to follow changing options. */
export function usePulseChat(options: MaybeRefOrGetter<UsePulseChatOptions> = {}): UsePulseChatResult {
  const store = createChat(toValue(options));
  const state = useStore(store, () => toValue(options), (next) => store.setOptions(next));
  const { send, stop, retry, clear, load, dispose } = store;
  return { ...state, send, stop, retry, clear, load, dispose };
}

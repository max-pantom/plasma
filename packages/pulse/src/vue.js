// @primitive8/pulse/vue: usePulse and usePulseChat for Vue 3, over chat.js. Vue is an optional peer dependency.
import { computed, onMounted, onScopeDispose, shallowRef, toValue, watch } from "vue";
import { createChat, createModel } from "./chat.js";

function useStore(store, source, update) {
  const state = shallowRef(store.getInitialState());
  const unsubscribe = store.subscribe((next) => { state.value = next; });
  watch(source, update, { deep: false });
  onMounted(store.connect);
  onScopeDispose(() => { unsubscribe(); store.destroy(); });
  return Object.fromEntries(Object.keys(state.value).map((name) => [name, computed(() => state.value[name])]));
}

export function usePulse(model, options) {
  const store = createModel(toValue(model), toValue(options));
  const state = useStore(store, () => [toValue(model), toValue(options)], ([m, o]) => store.setOptions(m, o));
  return { ...state, load: store.load, dispose: store.dispose };
}

export function usePulseChat(options = {}) {
  const store = createChat(toValue(options));
  const state = useStore(store, () => toValue(options), (next) => store.setOptions(next));
  const { send, stop, retry, clear, load, dispose } = store;
  return { ...state, send, stop, retry, clear, load, dispose };
}

import type { ComputedRef, MaybeRefOrGetter } from "vue";
import type { ChatActions, ChatState, CreateChatOptions, ModelActions, ModelOptions, ModelState } from "./chat";
import type { ModelSource } from "./index";

export type { ChatMessage, PulseStatus } from "./chat";
export type UsePulseOptions = ModelOptions;
export type UsePulseChatOptions = CreateChatOptions;
type Refs<State> = { readonly [Name in keyof State]: ComputedRef<State[Name]> };
export type UsePulseResult = Refs<ModelState> & ModelActions;
export type UsePulseChatResult = Refs<ChatState> & ChatActions;

/** The model. Components that ask for the same model with the same options share one copy. */
export declare function usePulse(model?: MaybeRefOrGetter<ModelSource | undefined>, options?: MaybeRefOrGetter<UsePulseOptions | undefined>): UsePulseResult;
/** A whole chat. Pass a getter, `() => ({ model: model.value })`, to follow changing options. */
export declare function usePulseChat(options?: MaybeRefOrGetter<UsePulseChatOptions>): UsePulseChatResult;

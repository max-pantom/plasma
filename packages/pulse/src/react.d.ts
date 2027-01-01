import type { ChatActions, ChatState, CreateChatOptions, ModelActions, ModelOptions, ModelState } from "./chat";
import type { ModelSource } from "./index";

export type { ChatMessage, PulseStatus } from "./chat";
export type UsePulseOptions = ModelOptions;
export type UsePulseChatOptions = CreateChatOptions;
export type UsePulseResult = ModelState & ModelActions;
export type UsePulseChatResult = ChatState & ChatActions;

/** The model. Components that ask for the same model with the same options share one copy. */
export declare function usePulse(model?: ModelSource, options?: UsePulseOptions): UsePulseResult;
/** A whole chat: messages, streaming, stop, retry, and loading the model on the first message. */
export declare function usePulseChat(options?: UsePulseChatOptions): UsePulseChatResult;

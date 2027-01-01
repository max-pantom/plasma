import type { GenerateResult, GenerateStats, LoadOptions, LoadProgress, Message, ModelSource, PulseModel } from "./index";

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

/** One model as a store. Everything that asks for the same model with the same options shares one copy. */
export declare function createModel(model?: ModelSource, options?: ModelOptions): ModelStore;
/** A whole chat as a store: messages, streaming, stop, retry, and loading the model on the first message. */
export declare function createChat(options?: CreateChatOptions): ChatStore;

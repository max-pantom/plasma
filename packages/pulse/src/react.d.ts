import type { GenerateResult, GenerateStats, LoadOptions, LoadProgress, Message, ModelSource, PulseModel } from "./index";

export interface UsePulseOptions extends Omit<LoadOptions, "signal"> {
  /** Start loading when the component mounts. Default false: call load() yourself, for example from a button. */
  autoLoad?: boolean;
}

export type PulseStatus = "idle" | "loading" | "ready" | "error" | "unsupported";

interface PulseState {
  /** What the engine last reported while loading. */
  progress: LoadProgress | null;
  /** Progress of the current loading stage as a whole number from 0 to 100, or null before it is known. */
  percent: number | null;
  ai: PulseModel | null;
  /** Loads the model, or returns the load that is already running. Resolves with null if it was stopped or failed (see `error`). */
  load(): Promise<PulseModel | null>;
  /** Stops a load or frees the model, for every component that shares it. Unmounting does this by itself. */
  dispose(): void;
}

export interface UsePulseResult extends PulseState {
  status: PulseStatus;
  error: Error | null;
}

/** The model. Components that ask for the same model with the same options share one copy. */
export declare function usePulse(model?: ModelSource, options?: UsePulseOptions): UsePulseResult;

export interface ChatMessage extends Message {
  /** Stable: use it as the React key. */
  id: string;
}

export interface UsePulseChatOptions extends UsePulseOptions {
  /** A built-in name, "hf:owner/repo", a GGUF URL or a local File. Default "qwen2.5-0.5b". */
  model?: ModelSource;
  /** Instructions for the model. Not part of `messages`. */
  system?: string;
  /** Messages the chat starts with, for example a saved conversation. Read once, on mount. */
  initialMessages?: Message[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  onFinish?: (message: ChatMessage, result: GenerateResult) => void;
  onError?: (error: Error) => void;
}

export interface UsePulseChatResult extends PulseState {
  messages: ChatMessage[];
  /** The model's status, plus "thinking" (reading the prompt) and "writing" (streaming the answer). */
  status: PulseStatus | "thinking" | "writing";
  /** True from send() until the answer ends. Includes loading the model when send() started that. */
  isBusy: boolean;
  error: Error | null;
  /** Speed and token counts of the last answer. */
  stats: GenerateStats | null;
  /** Adds a user message and streams the answer. Loads the model first if needed. Ignored while an answer is running. */
  send(text: string): Promise<GenerateResult | null>;
  /** Stops the answer and keeps the text so far. */
  stop(): void;
  /** Answers the last user message again. */
  retry(): Promise<GenerateResult | null>;
  /** Empties the chat, or replaces its messages. */
  clear(messages?: Message[]): void;
}

/** A whole chat: messages, streaming, stop, retry, and loading the model on the first message. */
export declare function usePulseChat(options?: UsePulseChatOptions): UsePulseChatResult;

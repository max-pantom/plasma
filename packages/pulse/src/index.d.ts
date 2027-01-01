export interface Message {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LoadProgress {
  /** "wasm", then the weights stages the engine reports, then "tokenizer" and "ready". */
  stage: string;
  loaded: number;
  total: number;
  /** loaded / total from 0 to 1, or null when the total is not known yet. */
  fraction: number | null;
}

export interface Assets {
  /** Where pulse.wasm is. Defaults to the file inside the package. */
  wasm?: string | URL;
  /** Where the Qwen 2.5 tokenizer.json is. Defaults to the file inside the package. */
  tokenizer?: string | URL;
  /** A kernels manifest.json (with the .wgsl files next to it). Defaults to the kernels inside the package. */
  kernels?: string | URL;
}

export interface ModelInfo {
  id: string;
  name: string;
  url: string;
  sha256: string;
  tiedOutput: boolean;
  contextLength: number;
  fileBytes: number;
  /** Bytes fetched over the network on a first load. */
  downloadBytes: number;
  /** Approximate GPU memory the weights and caches use. */
  gpuBytes: number;
  licence: string;
  licenceUrl: string;
}

/**
 * What to load: a built-in name, a Hugging Face repo ("hf:owner/repo", "hf:owner/repo/file.gguf", or just "owner/repo"),
 * a GGUF URL, or a local File. Hugging Face models must be qwen2 GGUFs for now.
 */
export type ModelSource = "qwen2.5-0.5b" | `hf:${string}/${string}` | (string & {}) | URL | Blob;
export type SupportedQuant = "Q4_0" | "Q8_0" | "F16" | "BF16" | "F32";

export interface LoadOptions {
  signal?: AbortSignal;
  onProgress?: (progress: LoadProgress) => void;
  /** true runs the engine in a module Web Worker; or pass your own Worker running the package's worker.js. */
  worker?: boolean | Worker;
  /** Skip downloading a separate output.weight tensor when true. Defaults to the catalog setting, or false for custom URLs/files. */
  tiedOutput?: boolean;
  /** Tokens of context (prompt plus answer). Default: the model's, 4096 for a custom URL/file. */
  contextLength?: number;
  /** Optional Hugging Face access token for gated or private models. Attached to live requests only; never stored. */
  hfToken?: string;
  /** Preferred weight format when resolving a Hugging Face repo (e.g. "Q4_0" or "Q8_0"). */
  preferQuant?: SupportedQuant;
  assets?: Assets;
}

export interface CheckOptions {
  signal?: AbortSignal;
  tiedOutput?: boolean;
  contextLength?: number;
  hfToken?: string;
  preferQuant?: SupportedQuant;
  assets?: Assets;
}

export type CheckReason = "no-webgpu" | "gpu-limits" | "storage" | "unsupported-model" | "network";

export interface CheckResult {
  ok: boolean;
  reason: CheckReason | null;
  detail: string | null;
  name: string;
  contextLength: number;
  downloadBytes: number;
  gpuBytes: number;
  cachedBytes: number;
  storageFree: number | null;
  maxBufferSize: number | null;
  maxStorageBufferBindingSize: number | null;
}

export interface SavedModel {
  /** The short name, or null for a model loaded by URL. */
  id: string | null;
  url: string;
  tiedOutput: boolean;
  bytes: number;
  complete: boolean;
}

export interface GenerateOptions {
  /** Added as the first message when the prompt is a string or has no system message. */
  system?: string;
  /** Default 512. */
  maxTokens?: number;
  /** Default 0, which is greedy. */
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  signal?: AbortSignal;
}

export interface GenerateStats {
  reusedTokens: number;
  promptTokens: number;
  newTokens: number;
  tokenizeMs: number;
  prefillMs: number;
  ttftMs: number;
  decodeMs: number;
  decodeTokensPerSec: number;
}

export interface GenerateResult {
  text: string;
  /** "stop" (the model ended), "length" (maxTokens) or "abort". */
  finishReason: "stop" | "length" | "abort";
  stats: GenerateStats;
}

export interface Stream extends AsyncIterableIterator<string> {
  /** Resolves when the generation ends; rejects if it failed. */
  readonly result: Promise<GenerateResult>;
  /** The whole answer. */
  text(): Promise<string>;
  abort(): void;
}

export interface ChatOptions {
  system?: string;
  /** An earlier conversation to carry on from, such as a saved copy of `chat.messages`. */
  messages?: Message[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
}

export interface Chat {
  /** A copy of the conversation so far, including the system message. */
  readonly messages: Message[];
  send(text: string, options?: Omit<GenerateOptions, "system">): Stream;
  /** Same as send(): returns an async iterable Stream of text pieces. */
  stream(text: string, options?: Omit<GenerateOptions, "system">): Stream;
  reset(): void;
}

export interface PulseModel {
  /** The short name, or the URL. */
  readonly model: string;
  readonly name: string;
  readonly disposed: boolean;
  /** Settles with an error if the GPU device is lost. */
  readonly lost: Promise<Error>;
  info(): Record<string, unknown>;
  stream(prompt: string | Message[], options?: GenerateOptions): Stream;
  generate(prompt: string | Message[], options?: GenerateOptions): Promise<GenerateResult>;
  chat(options?: ChatOptions): Chat;
  dispose(): void;
  /** Same as dispose(). */
  unload(): void;
}

export declare const DEFAULT_MODEL: "qwen2.5-0.5b";
export declare function supported(): boolean;
export declare function models(): ModelInfo[];
export declare function load(model?: ModelSource, options?: LoadOptions): Promise<PulseModel>;
export declare function checkModel(model?: ModelSource, options?: CheckOptions): Promise<CheckResult>;
export declare function listSavedModels(): Promise<SavedModel[]>;
export declare function deleteSavedModel(model: ModelSource, options?: Pick<CheckOptions, "hfToken" | "preferQuant" | "signal">): Promise<boolean>;

export declare const Pulse: {
  readonly DEFAULT_MODEL: typeof DEFAULT_MODEL;
  supported: typeof supported;
  models: typeof models;
  load: typeof load;
  checkModel: typeof checkModel;
  listSavedModels: typeof listSavedModels;
  deleteSavedModel: typeof deleteSavedModel;
};
export default Pulse;

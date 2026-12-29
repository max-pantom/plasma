export interface CellOptions {
  /** The vocabulary's file name. Needed for bytes of a .tiktoken file (it selects the pre-tokenizer); optional otherwise. */
  name?: string;
  /** What to do with special-token text such as "<|endoftext|>": "allow" makes it the token, "text" encodes it as ordinary text, "deny" throws. */
  special?: "allow" | "text" | "deny";
  /** Add the special tokens the vocabulary adds around a text (for example a BOS token). Default true. */
  addSpecial?: boolean;
  /** Optional whole-word table (.wwt) for the exact vocabulary file. It only changes speed, never the ids. */
  table?: Uint8Array | ArrayBuffer | null;
  signal?: AbortSignal;
}

export interface EncodeOptions {
  special?: "allow" | "text" | "deny";
  addSpecial?: boolean;
}

export interface Tokenizer {
  readonly name: string;
  encode(text: string, options?: EncodeOptions): Uint32Array;
  count(text: string, options?: EncodeOptions): number;
  decode(ids: ArrayLike<number> | Iterable<number>): string;
  free(): void;
}

export interface VocabularyInfo {
  id: string;
  file: string;
  url: string;
  sha256: string;
  licence: string;
}

export type VocabularySource = "gpt2" | "qwen2.5" | "cl100k" | "o200k" | "gpt-4o" | "gpt-4" | "gpt-3.5" | (string & {}) | URL | Response | ArrayBuffer | ArrayBufferView;

export declare function load(source: VocabularySource, options?: CellOptions): Promise<Tokenizer>;
export declare const Cell: { load: typeof load; vocabularies(): VocabularyInfo[] };
export default Cell;

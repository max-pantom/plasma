// Models that resolve by short name. Every URL is pinned to a Hugging Face revision.
// A model is listed here only after it has been loaded and run with Pulse: Qwen2.5-0.5B-Instruct is the only one so far.
// Any other qwen2 or SmolLM2 GGUF (Q4_0, Q8_0, F16, BF16, F32) can be loaded via hf:owner/repo, URL, or a local File.
import { authHeaders, parseHfRef, resolveHfModel } from "./hf.ts";
import type { CheckOptions, ModelInfo, ModelSource } from "./types.ts";

/** Where a model is and how to load it. */
export interface ModelSpec {
  id: string | null;
  name: string;
  url: string | Blob;
  tiedOutput: boolean;
  contextLength: number;
  headers: Record<string, string> | undefined;
  revision?: string;
  quant?: string | null;
}

type SpecOptions = Pick<CheckOptions, "tiedOutput" | "contextLength" | "hfToken" | "preferQuant" | "signal">;

export const DEFAULT_MODEL = "qwen2.5-0.5b";

export const MODELS: Readonly<Record<string, Readonly<ModelInfo>>> = Object.freeze({
  "qwen2.5-0.5b": Object.freeze({
    id: "qwen2.5-0.5b",
    name: "Qwen2.5 0.5B Instruct",
    url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf",
    sha256: "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed",
    tiedOutput: true,
    contextLength: 4096,
    fileBytes: 428_730_208,
    downloadBytes: 284_200_000,
    gpuBytes: 420_000_000,
    licence: "Apache-2.0",
    licenceUrl: "https://www.apache.org/licenses/LICENSE-2.0",
  }),
});

const looksLikeUrl = (s: string) => /^(https?:)?\/\//i.test(s) || /^(\.{0,2}\/)/.test(s);
const isBlob = (v: unknown): v is Blob & { name?: string } => typeof Blob !== "undefined" && v instanceof Blob;

// Synchronous resolver for short names, plain URLs, and local File/Blob.
export function resolveModel(model: ModelSource = DEFAULT_MODEL, { tiedOutput, contextLength, hfToken }: SpecOptions = {}): ModelSpec {
  if (isBlob(model)) {
    return {
      id: null,
      name: model.name || "local.gguf",
      url: model,
      tiedOutput: tiedOutput ?? false,
      contextLength: contextLength ?? 4096,
      headers: undefined,
    };
  }
  if (model instanceof URL) model = model.href;
  if (typeof model !== "string" || !model) {
    throw new TypeError("Pulse: the model must be a short name, hf:owner/repo, URL, or local File/Blob");
  }
  const known = Object.hasOwn(MODELS, model) ? MODELS[model] : null;
  if (known) {
    if (tiedOutput !== undefined && tiedOutput !== known.tiedOutput) {
      throw new TypeError(`Pulse: ${model} has tiedOutput: ${known.tiedOutput}; do not pass another value`);
    }
    return {
      id: known.id,
      name: known.name,
      url: known.url,
      tiedOutput: known.tiedOutput,
      contextLength: contextLength ?? known.contextLength,
      headers: undefined,
    };
  }
  if (!looksLikeUrl(model)) {
    throw new Error(
      `Pulse: unknown model "${model}". Names that work: ${Object.keys(MODELS).join(", ")}. ` +
      `Or pass "hf:owner/repo", a GGUF URL, or a local File.`
    );
  }
  const url = typeof location === "undefined" ? model : new URL(model, location.href).href;
  // Default tiedOutput to false for unknown URLs so models with a separate output.weight (e.g. 7B) work
  // automatically, while files without output.weight are tied by the loader either way.
  return {
    id: null,
    name: url.split("/").pop() || url,
    url,
    tiedOutput: tiedOutput ?? false,
    contextLength: contextLength ?? 4096,
    headers: authHeaders(hfToken),
  };
}

// Asynchronous resolver: handles everything resolveModel handles, plus hf:owner/repo and Hugging Face repo/blob URLs.
export async function resolveModelSpec(model: ModelSource = DEFAULT_MODEL, options: SpecOptions = {}): Promise<ModelSpec> {
  if (typeof model === "string" && parseHfRef(model)) {
    // No memory check here: WebGPU does not say how much memory there is. Its maxBufferSize is the largest single buffer,
    // and the engine splits weights over many. A model that is too big fails while loading, with a clear error.
    const resolved = (await resolveHfModel(model, {
      hfToken: options.hfToken,
      signal: options.signal,
      preferQuant: options.preferQuant,
      tiedOutput: options.tiedOutput ?? false,
    }))!;
    return {
      id: null,
      name: `${resolved.repo}/${resolved.file}`,
      url: resolved.url,
      revision: resolved.revision,
      quant: resolved.quant,
      tiedOutput: options.tiedOutput ?? false,
      contextLength: options.contextLength ?? 4096,
      headers: resolved.headers,
    };
  }
  return resolveModel(model, options);
}

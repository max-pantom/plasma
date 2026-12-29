// Models that resolve by short name. Every URL is pinned to a Hugging Face revision.
// A model is listed here only after it has been loaded and run with Pulse: Qwen2.5-0.5B-Instruct is the only one so far.
// Any other qwen2 Q4_0 GGUF can be loaded by URL (see README), but nothing here promises that it works.

export const DEFAULT_MODEL = "qwen2.5-0.5b";

export const MODELS = Object.freeze({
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

const looksLikeUrl = (s) => /^(https?:)?\/\//i.test(s) || /^(\.{0,2}\/)/.test(s);

// Turns the first argument of Pulse.load and friends into { id, name, url, tiedOutput, contextLength }.
// `needTied` is true when the caller needs to know whether the file has a separate output layer.
export function resolveModel(model = DEFAULT_MODEL, { tiedOutput, contextLength } = {}, needTied = true) {
  if (model instanceof URL) model = model.href;
  if (typeof model !== "string" || !model) throw new TypeError("Pulse: the model must be a short name or a URL string");
  const known = Object.hasOwn(MODELS, model) ? MODELS[model] : null;
  if (known) {
    if (tiedOutput !== undefined && tiedOutput !== known.tiedOutput)
      throw new TypeError(`Pulse: ${model} has tiedOutput: ${known.tiedOutput}; do not pass another value`);
    return { id: known.id, name: known.name, url: known.url, tiedOutput: known.tiedOutput, contextLength: contextLength ?? known.contextLength };
  }
  if (!looksLikeUrl(model))
    throw new Error(`Pulse: unknown model "${model}". Names that work: ${Object.keys(MODELS).join(", ")}. Or pass the URL of a qwen2 Q4_0 GGUF file.`);
  if (needTied && typeof tiedOutput !== "boolean")
    throw new TypeError("Pulse: a model loaded by URL needs { tiedOutput: true | false }. Use true when the GGUF file has no separate output.weight tensor (Qwen2.5 0.5B and 1.5B), false when it has one.");
  const url = typeof location === "undefined" ? model : new URL(model, location.href).href;
  return { id: null, name: url.split("/").pop() || url, url, tiedOutput, contextLength: contextLength ?? 4096 };
}

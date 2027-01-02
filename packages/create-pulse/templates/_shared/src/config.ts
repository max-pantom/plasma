// The things you are most likely to change.
import logo from "./assets/pulse-wordmark.svg";

/** The page title, and the toolbar text when LOGO is null. */
export const APP_NAME = "Pulse";
/** The toolbar image. Set to null to show APP_NAME as text. */
export const LOGO: string | null = logo;
/** What the Instructions box starts with. The model reads it before every message. */
export const DEFAULT_INSTRUCTIONS = "";

/** Suggestions shown when the model is loaded and the chat is empty. */
export const EXAMPLES = [
  "Explain how a GPU works, simply.",
  "Write a haiku about rain.",
  "Write a JavaScript function that reverses a string.",
  "Draft a short email asking for a later deadline.",
];

export interface ModelOption {
  id: string;
  name: string;
  about: string;
  /** "qwen2.5-0.5b", "hf:owner/repo", "hf:owner/repo/file.gguf" or the URL of a .gguf file. */
  source: string;
  /** Download and GPU memory sizes shown before loading. Rough figures are fine. */
  downloadBytes: number;
  gpuBytes: number;
  /** Transformer layers, for the picture of the model. */
  layers: number;
  /** True for files whose output layer is shared with the input layer (smaller download). */
  tiedOutput?: boolean;
  tested?: boolean;
}

/** Said at the bottom of the Models window. */
export const MODELS_NOTE = "Qwen2.5 0.5B, SmolLM and SmolLM2 are tested. The others are not.";

const hf = (repo: string, revision: string, file: string) => `https://huggingface.co/${repo}/resolve/${revision}/${file}`;

/** The first one is the default. */
export const MODELS: ModelOption[] = [
  {
    id: "qwen2.5-0.5b", name: "Qwen2.5 0.5B Instruct",
    about: "A small model for short answers and drafts. It often gets facts wrong.",
    source: "qwen2.5-0.5b", downloadBytes: 284_200_000, gpuBytes: 420_000_000, layers: 24, tested: true,
  },
  {
    id: "smollm2-135m", name: "SmolLM2 135M Instruct",
    about: "The smallest and fastest here. Simple questions only, and often wrong.",
    source: hf("bartowski/SmolLM2-135M-Instruct-GGUF", "09816acd5d99df7be770d85ea30822623dab342c", "SmolLM2-135M-Instruct-Q4_0.gguf"),
    downloadBytes: 91_893_088, gpuBytes: 284_000_000, layers: 30, tiedOutput: true, tested: true,
  },
  {
    id: "smollm2-360m", name: "SmolLM2 360M Instruct",
    about: "Short answers from a small download. It often gets facts wrong.",
    source: hf("bartowski/SmolLM2-360M-Instruct-GGUF", "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec", "SmolLM2-360M-Instruct-Q4_0.gguf"),
    downloadBytes: 229_733_280, gpuBytes: 571_000_000, layers: 32, tiedOutput: true, tested: true,
  },
  {
    id: "smollm-135m", name: "SmolLM 135M Instruct",
    about: "The first version of SmolLM 135M, for shorter chats.",
    source: hf("second-state/SmolLM-135M-Instruct-GGUF", "24b2243231d5a7b55cbd3f35a99ce2eda85c0310", "SmolLM-135M-Instruct-Q4_0.gguf"),
    downloadBytes: 91_726_752, gpuBytes: 189_000_000, layers: 30, tiedOutput: true, tested: true,
  },
  {
    id: "smollm-360m", name: "SmolLM 360M Instruct",
    about: "The first version of SmolLM 360M, for shorter chats.",
    source: hf("second-state/SmolLM-360M-Instruct-GGUF", "5d70b6026dd84f2fce825a240200474b17e5cb9e", "SmolLM-360M-Instruct-Q4_0.gguf"),
    downloadBytes: 229_118_400, gpuBytes: 403_000_000, layers: 32, tiedOutput: true, tested: true,
  },
  {
    id: "qwen2.5-coder-0.5b", name: "Qwen2.5 Coder 0.5B Instruct",
    about: "A small model for short bits of code.",
    source: hf("Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF", "ebb2015119c907b064c512bf053e945850b5875f", "qwen2.5-coder-0.5b-instruct-q4_0.gguf"),
    downloadBytes: 284_200_000, gpuBytes: 420_000_000, layers: 24, tiedOutput: true,
  },
  {
    id: "qwen2.5-1.5b", name: "Qwen2.5 1.5B Instruct",
    about: "Everyday chat and writing.",
    source: hf("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9", "qwen2.5-1.5b-instruct-q4_0.gguf"),
    downloadBytes: 874_900_000, gpuBytes: 1_120_000_000, layers: 28, tiedOutput: true,
  },
  {
    id: "qwen2.5-coder-1.5b", name: "Qwen2.5 Coder 1.5B Instruct",
    about: "Code: small functions, explanations and fixes.",
    source: hf("Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "f86cb2c1fa58255f8052cc32aeede1b7482d4361", "qwen2.5-coder-1.5b-instruct-q4_0.gguf"),
    downloadBytes: 874_900_000, gpuBytes: 1_120_000_000, layers: 28, tiedOutput: true,
  },
  {
    id: "deepseek-r1-qwen-1.5b", name: "DeepSeek R1 Distill Qwen 1.5B",
    about: "Thinks out loud before answering.",
    source: hf("bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", "9cc28b17e86fa2415fcb070f8ee5ec27c965aa61", "DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf"),
    downloadBytes: 1_070_000_000, gpuBytes: 1_320_000_000, layers: 28,
  },
  {
    id: "qwen2.5-7b", name: "Qwen2.5 7B Instruct",
    about: "Longer answers. Needs a strong computer.",
    source: hf("bartowski/Qwen2.5-7B-Instruct-GGUF", "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031", "Qwen2.5-7B-Instruct-Q4_0.gguf"),
    downloadBytes: 4_400_000_000, gpuBytes: 4_950_000_000, layers: 28,
  },
  {
    id: "qwen2.5-coder-7b", name: "Qwen2.5 Coder 7B Instruct",
    about: "Programming work. Needs a strong computer.",
    source: hf("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "qwen2.5-coder-7b-instruct-q4_0.gguf"),
    downloadBytes: 4_430_000_000, gpuBytes: 4_950_000_000, layers: 28,
  },
];

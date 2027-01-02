// The model catalogue (docs/launch-contract.md). Every URL is pinned to a revision.
// "ready" models have been run and checked here. "untested" ones are offered too, and say so in `use`.
// gpuBytes and the downloadBytes of untested models are estimates, and shown as "about".
import { DEFAULT_MODEL_URL } from "./cache.js";

// The repository is private for now, so the page shows no links to it. Set this to the
// repository's public URL (no trailing slash) to bring them back.
export const SOURCE_URL = null;

const hf = (repo, revision, file) => `https://huggingface.co/Qwen/${repo}/resolve/${revision}/${file}`;
const APACHE = { licence: "Apache-2.0", licenceUrl: "https://www.apache.org/licenses/LICENSE-2.0" };

export const MODELS = [
  {
    id: "qwen2.5-0.5b", name: "Qwen2.5 0.5B Instruct", size: "0.5B", layers: 24,
    use: "A small model for short answers and drafts. It often gets facts wrong.",
    modelUrl: DEFAULT_MODEL_URL, tiedOutput: true,
    downloadBytes: 284_200_000, gpuBytes: 420_000_000, contextLength: 4096, status: "ready", ...APACHE,
  },
  {
    id: "smollm2-135m", name: "SmolLM2 135M Instruct", size: "135M", layers: 30,
    use: "The smallest and fastest here. Simple questions only, and often wrong.",
    modelUrl: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf",
    tiedOutput: true, downloadBytes: 91_893_088, gpuBytes: 284_000_000, contextLength: 4096, status: "ready", ...APACHE,
  },
  {
    id: "smollm2-360m", name: "SmolLM2 360M Instruct", size: "360M", layers: 32,
    use: "Short answers from a small download. It often gets facts wrong.",
    modelUrl: "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_0.gguf",
    tiedOutput: true, downloadBytes: 229_733_280, gpuBytes: 571_000_000, contextLength: 4096, status: "ready", ...APACHE,
  },
  {
    id: "smollm-135m", name: "SmolLM 135M Instruct", size: "135M", layers: 30,
    use: "The first version of SmolLM 135M, for shorter chats.",
    modelUrl: "https://huggingface.co/second-state/SmolLM-135M-Instruct-GGUF/resolve/24b2243231d5a7b55cbd3f35a99ce2eda85c0310/SmolLM-135M-Instruct-Q4_0.gguf",
    tiedOutput: true, downloadBytes: 91_726_752, gpuBytes: 189_000_000, contextLength: 2048, status: "ready", ...APACHE,
  },
  {
    id: "smollm-360m", name: "SmolLM 360M Instruct", size: "360M", layers: 32,
    use: "The first version of SmolLM 360M, for shorter chats.",
    modelUrl: "https://huggingface.co/second-state/SmolLM-360M-Instruct-GGUF/resolve/5d70b6026dd84f2fce825a240200474b17e5cb9e/SmolLM-360M-Instruct-Q4_0.gguf",
    tiedOutput: true, downloadBytes: 229_118_400, gpuBytes: 403_000_000, contextLength: 2048, status: "ready", ...APACHE,
  },
  {
    id: "qwen2.5-coder-0.5b", name: "Qwen2.5 Coder 0.5B Instruct", size: "0.5B", layers: 24,
    use: "A small model for short bits of code. Not tested yet.",
    modelUrl: hf("Qwen2.5-Coder-0.5B-Instruct-GGUF", "ebb2015119c907b064c512bf053e945850b5875f", "qwen2.5-coder-0.5b-instruct-q4_0.gguf"),
    tiedOutput: true, downloadBytes: 284_200_000, gpuBytes: 420_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-1.5b", name: "Qwen2.5 1.5B Instruct", size: "1.5B", layers: 28,
    use: "Everyday chat and writing. Not tested yet.",
    modelUrl: hf("Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9", "qwen2.5-1.5b-instruct-q4_0.gguf"),
    tiedOutput: true, downloadBytes: 874_900_000, gpuBytes: 1_120_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-coder-1.5b", name: "Qwen2.5 Coder 1.5B Instruct", size: "1.5B", layers: 28,
    use: "Code: small functions, explanations and fixes. Not tested yet.",
    modelUrl: hf("Qwen2.5-Coder-1.5B-Instruct-GGUF", "f86cb2c1fa58255f8052cc32aeede1b7482d4361", "qwen2.5-coder-1.5b-instruct-q4_0.gguf"),
    tiedOutput: true, downloadBytes: 874_900_000, gpuBytes: 1_120_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "deepseek-r1-qwen-1.5b", name: "DeepSeek R1 Distill Qwen 1.5B", size: "1.5B", layers: 28,
    use: "Thinks out loud before answering. Not tested yet.",
    modelUrl: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/9cc28b17e86fa2415fcb070f8ee5ec27c965aa61/DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf",
    tiedOutput: false, downloadBytes: 1_070_000_000, gpuBytes: 1_320_000_000, contextLength: 4096, status: "untested",
    licence: "MIT", licenceUrl: "https://opensource.org/license/mit",
  },
  {
    id: "qwen2.5-7b", name: "Qwen2.5 7B Instruct", size: "7B", layers: 28,
    use: "Longer answers. Needs a strong computer. Not tested yet.",
    // Qwen publishes this in two files, which Pulse does not load yet, so this is a single-file copy.
    modelUrl: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/Qwen2.5-7B-Instruct-Q4_0.gguf",
    tiedOutput: false, downloadBytes: 4_400_000_000, gpuBytes: 4_950_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-coder-7b", name: "Qwen2.5 Coder 7B Instruct", size: "7B", layers: 28,
    use: "Programming work. Needs a strong computer. Not tested yet.",
    modelUrl: hf("Qwen2.5-Coder-7B-Instruct-GGUF", "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "qwen2.5-coder-7b-instruct-q4_0.gguf"),
    tiedOutput: false, downloadBytes: 4_430_000_000, gpuBytes: 4_950_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
];

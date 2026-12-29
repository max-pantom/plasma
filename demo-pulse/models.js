// The model catalogue (docs/launch-contract.md). Every URL is pinned to a revision.
// Only "ready" models have been run and checked here; the page does not offer the others.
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
    use: "Short answers, rewrites and drafts. Small and quick, and it gets facts wrong.",
    modelUrl: DEFAULT_MODEL_URL, tiedOutput: true,
    downloadBytes: 284_200_000, gpuBytes: 420_000_000, contextLength: 4096, status: "ready", ...APACHE,
  },
  {
    id: "qwen2.5-1.5b", name: "Qwen2.5 1.5B Instruct", size: "1.5B", layers: 28,
    use: "Everyday chat and writing, with fewer mistakes than 0.5B.",
    modelUrl: hf("Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9", "qwen2.5-1.5b-instruct-q4_0.gguf"),
    tiedOutput: true, downloadBytes: 1_070_000_000, gpuBytes: 1_500_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-coder-1.5b", name: "Qwen2.5 Coder 1.5B Instruct", size: "1.5B", layers: 28,
    use: "Code: small functions, explanations and fixes.",
    modelUrl: hf("Qwen2.5-Coder-1.5B-Instruct-GGUF", "f86cb2c1fa58255f8052cc32aeede1b7482d4361", "qwen2.5-coder-1.5b-instruct-q4_0.gguf"),
    tiedOutput: true, downloadBytes: 1_070_000_000, gpuBytes: 1_500_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-7b", name: "Qwen2.5 7B Instruct", size: "7B", layers: 28,
    use: "Longer, more careful answers. Needs a strong computer.",
    modelUrl: null, // published as two files, which Pulse does not load yet
    tiedOutput: false, downloadBytes: 4_400_000_000, gpuBytes: 5_500_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
  {
    id: "qwen2.5-coder-7b", name: "Qwen2.5 Coder 7B Instruct", size: "7B", layers: 28,
    use: "Harder programming work. Needs a strong computer.",
    modelUrl: hf("Qwen2.5-Coder-7B-Instruct-GGUF", "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "qwen2.5-coder-7b-instruct-q4_0.gguf"),
    tiedOutput: false, downloadBytes: 4_430_000_000, gpuBytes: 5_500_000_000, contextLength: 4096, status: "untested", ...APACHE,
  },
];

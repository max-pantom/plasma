// Hugging Face repo/file resolution and clear BYOM error formatting for @primitive8/pulse.
// Never persists hfToken to storage or caches; only attaches it to live fetch headers.

const SUPPORTED_ORDER = ["Q4_0", "Q8_0", "F16", "BF16", "F32"];

const GGML_TYPE_NAMES = {
  0: "F32",
  1: "F16",
  2: "Q4_0",
  3: "Q4_1",
  6: "Q5_0",
  7: "Q5_1",
  8: "Q8_0",
  9: "Q8_1",
  10: "Q2_K",
  11: "Q3_K",
  12: "Q4_K",
  13: "Q5_K",
  14: "Q6_K",
  15: "Q8_K",
  16: "IQ2_XXS",
  17: "IQ2_XS",
  18: "IQ3_XXS",
  19: "IQ1_S",
  20: "IQ4_NL",
  21: "IQ3_S",
  22: "IQ2_S",
  23: "IQ4_XS",
  24: "I8",
  25: "I16",
  26: "I32",
  27: "I64",
  28: "F64",
  29: "IQ1_M",
  30: "BF16",
  34: "TQ1_0",
  35: "TQ2_0",
};

const SPLIT_RE = /-\d{5}-of-\d{5}\.gguf$/i;

const QUANT_PATTERNS = [
  [/[._-](q4_0_\d+_\d+)(?=[._-]|$)/i, null, false], // repacked for ARM CPUs; not the same as Q4_0
  [/[._-]q4_0(?=[._-]|$)/i, "Q4_0", true],
  [/[._-]q8_0(?=[._-]|$)/i, "Q8_0", true],
  [/[._-](?:f16|fp16)(?=[._-]|$)/i, "F16", true],
  [/[._-]bf16(?=[._-]|$)/i, "BF16", true],
  [/[._-](?:f32|fp32)(?=[._-]|$)/i, "F32", true],
  [/[._-](iq\d+_[a-z0-9]+|q\d+_k(?:_[a-z]+)?|q\d+_[01]|tq\d+_\d+)(?=[._-]|$)/i, null, false],
];

export function detectQuant(filename) {
  const name = String(filename || "");
  if (!/\.gguf$/i.test(name)) return { quant: null, supported: false, split: false };
  if (SPLIT_RE.test(name)) return { quant: null, supported: false, split: true };
  const stem = name.replace(/\.gguf$/i, "");
  for (const [re, label, supported] of QUANT_PATTERNS) {
    const m = re.exec(stem);
    if (m) return { quant: label || m[1].toUpperCase(), supported, split: false };
  }
  return { quant: null, supported: false, split: false };
}

// "owner/repo", "owner/repo@revision" or "owner/repo/file.gguf", without the hf: prefix. A single-folder path to a local file
// ("models/x.gguf") is not one of these.
const BARE_RE = /^[A-Za-z0-9][\w.-]*\/(?![^/]*\.gguf$)[A-Za-z0-9][\w.-]*(@[\w.-]+)?(\/.+\.gguf)?$/;

export function parseHfRef(input) {
  if (typeof input !== "string") return null;
  let trimmed = input.trim();
  if (BARE_RE.test(trimmed)) trimmed = `hf:${trimmed}`;
  if (trimmed.startsWith("hf:")) {
    const body = trimmed.slice(3).replace(/^\/+/, "");
    const parts = body.split("/");
    if (parts.length < 2 || !parts[0] || !parts[1]) {
      throw Error(`Invalid Hugging Face reference "${input}". Expected "hf:owner/repo" or "hf:owner/repo/file.gguf".`);
    }
    const owner = parts[0];
    const [repo, rev = null] = parts[1].split("@");
    const file = parts.length > 2 ? parts.slice(2).join("/") : null;
    if (!repo) throw Error(`Invalid Hugging Face reference "${input}".`);
    return { owner, repo, rev: rev || null, file: file || null };
  }
  if (/^https?:\/\/huggingface\.co\//i.test(trimmed)) {
    let url;
    try { url = new URL(trimmed); } catch { return null; }
    const segs = url.pathname.replace(/^\/+|\/+$/g, "").split("/");
    // Plain repo URL: https://huggingface.co/owner/repo
    if (segs.length === 2 && !segs[1].endsWith(".gguf")) {
      return { owner: segs[0], repo: segs[1], rev: null, file: null };
    }
    // Blob view URL: https://huggingface.co/owner/repo/blob/rev/file.gguf
    if (segs.length >= 5 && segs[2] === "blob") {
      return { owner: segs[0], repo: segs[1], rev: segs[3], file: segs.slice(4).join("/") };
    }
  }
  return null;
}

export function authHeaders(hfToken) {
  if (!hfToken) return undefined;
  return { Authorization: `Bearer ${hfToken}` };
}

function formatGb(bytes) {
  return (bytes / 1e9).toFixed(1);
}

// Conservative GPU footprint estimate from GGUF file size (weights + activations + KV cache).
export function estimateGpuBytes(fileBytes, tiedOutput = true) {
  const factor = tiedOutput ? 1.25 : 1.35;
  return Math.round(fileBytes * factor + 128 * 1024 * 1024);
}

export async function resolveHfModel(input, {
  hfToken,
  signal,
  maxGpuBytes = null,
  preferQuant = null,
  tiedOutput = true,
  fetchImpl = globalThis.fetch,
} = {}) {
  const ref = parseHfRef(input);
  if (!ref) return null;

  const headers = authHeaders(hfToken);
  const revPath = ref.rev ? `/revision/${encodeURIComponent(ref.rev)}` : "";
  const apiUrl = `https://huggingface.co/api/models/${encodeURIComponent(ref.owner)}/${encodeURIComponent(ref.repo)}${revPath}?blobs=true`;
  const resp = await fetchImpl(apiUrl, { signal, ...(headers ? { headers } : {}) });
  if (resp.status === 401 || resp.status === 403) {
    throw Error(`Hugging Face repo ${ref.owner}/${ref.repo} is gated or private. Pass { hfToken } to load it.`);
  }
  if (resp.status === 404) {
    throw Error(`Hugging Face repo ${ref.owner}/${ref.repo}${ref.rev ? `@${ref.rev}` : ""} was not found.`);
  }
  if (!resp.ok) {
    throw Error(`Hugging Face API request failed for ${ref.owner}/${ref.repo} (HTTP ${resp.status}).`);
  }
  const meta = await resp.json();
  const sha = meta.sha || ref.rev || "main";
  const siblings = Array.isArray(meta.siblings) ? meta.siblings : [];

  if (ref.file) {
    const match = siblings.find(s => s.rfilename === ref.file);
    if (siblings.length > 0 && !match) {
      throw Error(`File "${ref.file}" was not found in ${ref.owner}/${ref.repo}.`);
    }
    const info = detectQuant(ref.file);
    if (info.split) {
      throw Error(`"${ref.file}" is a split multi-part GGUF. Pulse currently loads single-file GGUFs only.`);
    }
    if (info.quant && !info.supported) {
      throw Error(`Format ${info.quant} ("${ref.file}") is not supported yet. Supported formats: ${SUPPORTED_ORDER.join(", ")} (K-quants are next).`);
    }
    const size = match?.size ?? null;
    if (size && maxGpuBytes && estimateGpuBytes(size, tiedOutput) > maxGpuBytes) {
      const need = estimateGpuBytes(size, tiedOutput);
      throw Error(`"${ref.file}" needs ~${formatGb(need)} GB of GPU memory, but your device allows ~${formatGb(maxGpuBytes)} GB.`);
    }
    const encodedPath = ref.file.split("/").map(encodeURIComponent).join("/");
    return {
      url: `https://huggingface.co/${ref.owner}/${ref.repo}/resolve/${sha}/${encodedPath}`,
      repo: `${ref.owner}/${ref.repo}`,
      revision: sha,
      file: ref.file,
      size,
      quant: info.quant,
      headers,
    };
  }

  const ggufs = siblings.filter(s => typeof s.rfilename === "string" && /\.gguf$/i.test(s.rfilename));
  if (!ggufs.length) {
    throw Error(`No GGUF files were found in ${ref.owner}/${ref.repo}.`);
  }

  const supported = [];
  const unsupportedQuants = new Set();
  let splitCount = 0;

  for (const s of ggufs) {
    const info = detectQuant(s.rfilename);
    if (info.split) { splitCount++; continue; }
    if (info.supported) {
      supported.push({ file: s.rfilename, size: s.size ?? null, quant: info.quant });
    } else if (info.quant) {
      unsupportedQuants.add(info.quant);
    }
  }

  if (!supported.length) {
    if (unsupportedQuants.size > 0) {
      throw Error(
        `${ref.owner}/${ref.repo} has GGUF files in ${[...unsupportedQuants].join(", ")}, which are not supported yet. ` +
        `Pulse currently supports ${SUPPORTED_ORDER.join(", ")} (K-quants like Q4_K_M are next).`
      );
    }
    if (splitCount > 0) {
      throw Error(`${ref.owner}/${ref.repo} only has split multi-part GGUF files, which Pulse does not load yet.`);
    }
    throw Error(`No supported GGUF files (${SUPPORTED_ORDER.join(", ")}) were found in ${ref.owner}/${ref.repo}.`);
  }

  const rank = quant => {
    if (preferQuant && quant.toUpperCase() === preferQuant.toUpperCase()) return -1;
    const idx = SUPPORTED_ORDER.indexOf(quant);
    return idx < 0 ? 99 : idx;
  };
  supported.sort((a, b) => rank(a.quant) - rank(b.quant) || (a.size ?? Infinity) - (b.size ?? Infinity));

  let chosen = supported[0];
  if (maxGpuBytes) {
    const fitting = supported.find(c => !c.size || estimateGpuBytes(c.size, tiedOutput) <= maxGpuBytes);
    if (!fitting) {
      const smallest = supported.reduce((a, b) => (a.size ?? Infinity) <= (b.size ?? Infinity) ? a : b);
      const need = estimateGpuBytes(smallest.size, tiedOutput);
      throw Error(
        `${ref.owner}/${ref.repo} needs ~${formatGb(need)} GB of GPU memory (${smallest.file}), ` +
        `but your device allows ~${formatGb(maxGpuBytes)} GB.`
      );
    }
    chosen = fitting;
  }

  const encodedPath = chosen.file.split("/").map(encodeURIComponent).join("/");
  return {
    url: `https://huggingface.co/${ref.owner}/${ref.repo}/resolve/${sha}/${encodedPath}`,
    repo: `${ref.owner}/${ref.repo}`,
    revision: sha,
    file: chosen.file,
    size: chosen.size,
    quant: chosen.quant,
    headers,
  };
}

export function formatPulseError(error, { maxGpuBytes = null } = {}) {
  const msg = typeof error === "string" ? error : (error?.message || String(error));
  const archMatch = /unsupported architecture "([^"]*)"/i.exec(msg);
  if (archMatch) {
    const arch = archMatch[1] || "unknown";
    return `Architecture "${arch}" is not supported yet (Pulse currently supports qwen2; Llama and K-quants are next).`;
  }
  if (/malformed or unsupported tensor descriptor/i.test(msg)) {
    return `Pulse cannot run this model yet. It runs qwen2 models (Qwen2.5, Qwen2.5 Coder, DeepSeek-R1-Distill-Qwen) in ${SUPPORTED_ORDER.join(", ")}. If this is one of those, the file may be damaged. (${msg})`;
  }
  const typeMatch = /tensor (\S+) has unsupported ggml type (\d+)/i.exec(msg);
  if (typeMatch) {
    const [, tensor, rawId] = typeMatch;
    const id = Number(rawId);
    const name = GGML_TYPE_NAMES[id] || `type ${id}`;
    return `Weight format ${name} in "${tensor}" is not supported yet (supported: ${SUPPORTED_ORDER.join(", ")}; K-quants are next).`;
  }
  if (/too little GPU memory/i.test(msg)) {
    return maxGpuBytes
      ? `Not enough GPU memory to load this model (device limit ~${formatGb(maxGpuBytes)} GB).`
      : "Not enough GPU memory to load this model.";
  }
  if (/HTTP (401|403)\b/.test(msg)) {
    return `${msg}. If this is a gated Hugging Face model, pass { hfToken }.`;
  }
  return msg;
}

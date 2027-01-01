import assert from "node:assert/strict";
import test from "node:test";
import { parseHfRef, detectQuant, resolveHfModel, formatPulseError, estimateGpuBytes } from "../src/hf.ts";
import { resolveModelSpec } from "../src/models.ts";

const reply = (response: object) => (async () => response) as unknown as typeof fetch;

test("parseHfRef parses hf: repo, pinned revision, exact file, and HF web URLs", () => {
  assert.deepEqual(parseHfRef("hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF"), {
    owner: "Qwen", repo: "Qwen2.5-1.5B-Instruct-GGUF", rev: null, file: null,
  });
  assert.deepEqual(parseHfRef("hf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_0.gguf"), {
    owner: "bartowski", repo: "Qwen2.5-7B-Instruct-GGUF", rev: null, file: "Qwen2.5-7B-Instruct-Q4_0.gguf",
  });
  assert.deepEqual(parseHfRef("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@abc123/qwen2.5-0.5b-instruct-q4_0.gguf"), {
    owner: "Qwen", repo: "Qwen2.5-0.5B-Instruct-GGUF", rev: "abc123", file: "qwen2.5-0.5b-instruct-q4_0.gguf",
  });
  assert.deepEqual(parseHfRef("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF"), {
    owner: "Qwen", repo: "Qwen2.5-1.5B-Instruct-GGUF", rev: null, file: null,
  });
  assert.deepEqual(parseHfRef("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_0.gguf"), {
    owner: "Qwen", repo: "Qwen2.5-1.5B-Instruct-GGUF", rev: "main", file: "qwen2.5-1.5b-instruct-q4_0.gguf",
  });
  assert.equal(parseHfRef("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/sha/file.gguf"), null);
  assert.equal(parseHfRef("qwen2.5-0.5b"), null);
  const bare = { owner: "Qwen", repo: "Qwen2.5-1.5B-Instruct-GGUF", rev: null, file: null };
  assert.deepEqual(parseHfRef("Qwen/Qwen2.5-1.5B-Instruct-GGUF"), bare);
  assert.deepEqual(parseHfRef("Qwen/Qwen2.5-1.5B-Instruct-GGUF/a-q4_0.gguf"), { ...bare, file: "a-q4_0.gguf" });
  for (const path of ["models/a.gguf", "./models/a", "/models/a", "models/", "http://x/y"]) assert.equal(parseHfRef(path), null, path);
});

test("detectQuant classifies supported, unsupported, and split GGUFs", () => {
  assert.deepEqual(detectQuant("qwen2.5-1.5b-instruct-q4_0.gguf"), { quant: "Q4_0", supported: true, split: false });
  assert.deepEqual(detectQuant("qwen2.5-1.5b-instruct-q8_0.gguf"), { quant: "Q8_0", supported: true, split: false });
  assert.deepEqual(detectQuant("qwen2.5-1.5b-instruct-fp16.gguf"), { quant: "F16", supported: true, split: false });
  assert.deepEqual(detectQuant("qwen2.5-1.5b-instruct-q4_k_m.gguf"), { quant: "Q4_K_M", supported: true, split: false });
  assert.deepEqual(detectQuant("Qwen2.5-7B-Instruct-Q4_0_4_4.gguf"), { quant: "Q4_0_4_4", supported: false, split: false });
  assert.deepEqual(detectQuant("qwen2.5-7b-q4_0-00001-of-00002.gguf"), { quant: null, supported: false, split: true });
});

test("resolveHfModel selects supported quant, pins SHA, and passes hfToken header", async () => {
  let seenHeaders;
  const mockFetch: any = async (url: string, init?: RequestInit) => {
    seenHeaders = init?.headers;
    assert.match(url, /\/api\/models\/Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF\?blobs=true$/);
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          sha: "91cad51170dc346986eccefdc2dd33a9da36ead9",
          siblings: [
            { rfilename: "qwen2.5-1.5b-instruct-q4_k_m.gguf", size: 1_117_000_000 },
            { rfilename: "qwen2.5-1.5b-instruct-q8_0.gguf", size: 1_894_000_000 },
            { rfilename: "qwen2.5-1.5b-instruct-q4_0.gguf", size: 1_066_000_000 },
          ],
        };
      },
    };
  };

  const resolved = await resolveHfModel("hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF", {
    hfToken: "hf_secret_test",
    maxGpuBytes: 4_000_000_000,
    fetchImpl: mockFetch,
  });
  assert.equal(resolved.revision, "91cad51170dc346986eccefdc2dd33a9da36ead9");
  assert.equal(resolved.file, "qwen2.5-1.5b-instruct-q4_0.gguf");
  assert.equal(resolved.quant, "Q4_0");
  assert.equal(resolved.url, "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_0.gguf");
  assert.deepEqual(seenHeaders, { Authorization: "Bearer hf_secret_test" });
});

test("resolveHfModel fails fast with clear errors for unsupported quants, memory limits, and gated repos", async () => {
  await assert.rejects(
    () => resolveHfModel("hf:foo/only-kquants", {
      fetchImpl: reply({
        ok: true, status: 200,
        async json() { return { sha: "deadbeef", siblings: [{ rfilename: "model-Q5_K_M.gguf", size: 500_000_000 }] }; },
      }),
    }),
    /Q5_K_M.*not supported yet.*Q4_0, Q8_0/
  );

  await assert.rejects(
    () => resolveHfModel("hf:foo/too-big", {
      maxGpuBytes: 3_800_000_000,
      fetchImpl: reply({
        ok: true, status: 200,
        async json() { return { sha: "deadbeef", siblings: [{ rfilename: "big-Q4_0.gguf", size: 4_400_000_000 }] }; },
      }),
    }),
    /needs ~.*GB of GPU memory.*3\.8 GB/
  );

  await assert.rejects(
    () => resolveHfModel("hf:meta-llama/gated", {
      fetchImpl: reply({ ok: false, status: 401 }),
    }),
    /gated or private.*hfToken/
  );
});

test("a model bigger than the largest single GPU buffer is not refused before loading", async () => {
  const before = { fetch: globalThis.fetch, gpu: Object.getOwnPropertyDescriptor(navigator, "gpu") };
  globalThis.fetch = reply({ ok: true, status: 200, json: async () => ({ sha: "deadbeef", siblings: [{ rfilename: "m-Q4_0.gguf", size: 4_400_000_000 }] }) });
  Object.defineProperty(navigator, "gpu", { configurable: true, value: { requestAdapter: async () => ({ limits: { maxBufferSize: 4_294_967_292 } }) } });
  try {
    assert.match(String((await resolveModelSpec("bartowski/Qwen2.5-7B-Instruct-GGUF")).url), /\/m-Q4_0\.gguf$/);
  } finally {
    globalThis.fetch = before.fetch;
    if (before.gpu) Object.defineProperty(navigator, "gpu", before.gpu); else delete (navigator as any).gpu;
  }
});

test("formatPulseError translates Blood GGUF errors clearly", () => {
  assert.match(
    formatPulseError(new Error('Pulse GGUF: GGUF: unsupported architecture "gemma3" (only qwen2)')),
    /Architecture "gemma3" is not supported yet/
  );
  assert.match(
    formatPulseError(new Error("Pulse GGUF: GGUF: tensor blk.0.attn_q.weight has unsupported ggml type 13")),
    /Weight format Q5_K in "blk\.0\.attn_q\.weight" is not supported yet/
  );
  assert.ok(estimateGpuBytes(1_000_000_000) > 1_000_000_000);
});

test("Q4_K_M is explicit even when the automatic choices exceed the memory budget", async () => {
  const file = "model-Q4_K_M.gguf";
  const fetchImpl = reply({ok: true, async json() {
    return {sha: "abc", siblings: [{ rfilename: file, size: 400_000_000 }, { rfilename: "model-Q8_0.gguf", size: 2_000_000_000 }]};
  }});
  const repo = "hf:foo/bar";
  assert.equal((await resolveHfModel(repo, { fetchImpl }))?.quant, "Q8_0");
  await assert.rejects(resolveHfModel(repo, { fetchImpl, maxGpuBytes: 1_000_000_000 }), /needs/);
  assert.equal((await resolveHfModel(repo, { fetchImpl, preferQuant: "Q4_K_M" }))?.file, file);
  assert.equal((await resolveHfModel(repo + "/" + file, { fetchImpl }))?.quant, "Q4_K_M");
});

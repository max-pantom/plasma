// Loader, cache and identity checks for the tied output layer (tiedOutput: true).
async function checkTied({ fileBytes, standaloneBytes }) {
  const { load, isWeightsCached, clearWeightsCache } = await import("/pulse-wasm/js/pulse.js");
  const OUTPUT_GPU = 136134656 + 8508416; // Q8_0 output.weight: data and scales
  const RANGE_BYTES = fileBytes - 144643072 + (6029312 - 5947744);
  const assert = (ok, message) => { if (!ok) throw Error(message); };
  const cases = await (await fetch("/reference-tied/cases.json")).json();
  const prompts = [Uint32Array.of(785, 6722, 315, 9625, 374), ...[1, 10, 11].map(i => Uint32Array.from(cases[i].ids))];
  const options = { wasmUrl: "/pulse.wasm", tokenizerUrl: "/vocab/qwen2.5.tokenizer.json",
    cacheWeights: false, subgroups: false, contextLength: 512 };
  const requests = async () => (await (await fetch("/log")).json());

  // Loads one variant, returns what identifies it, and unloads.
  async function probe(path, extra) {
    await requests();
    const engine = await load({ ...options, modelUrl: path, ...extra });
    try {
      const logits = [];
      for (const prompt of prompts) logits.push(await engine.logits(prompt));
      const { ids, text } = await engine.generate({ promptIds: prompts[0], maxTokens: 12 });
      const { gpuBytes, downloadBytes, cached } = engine.info();
      assert(ids[0] === 12095, `${path}: expected Paris first, got ${ids[0]}`);
      return { logits, ids: ids.join(), text, gpuBytes, downloadBytes, cached, requests: await requests() };
    } finally { engine.unload(); }
  }
  const peak = (a, b) => Math.max(...a.logits.map((logits, i) =>
    logits.reduce((max, value, j) => Math.max(max, Math.abs(value - b.logits[i][j])), 0)));
  const identical = (a, b, what) => assert(peak(a, b) === 0 && a.ids === b.ids, `${what}: logits differ by ${peak(a, b)}`);

  await clearWeightsCache();
  const { checkModel, listSavedModels, deleteSavedModel } = await import("/pulse-wasm/js/pulse.js");
  const modelUrl = new URL("/version.gguf", location.href).href;
  const estimate = await checkModel({ ...options, modelUrl });
  assert(estimate.ok && estimate.downloadBytes === RANGE_BYTES && estimate.cachedBytes === 0,
    "bad preflight " + JSON.stringify(estimate));
  assert((await requests()).every(r => Number(r.range?.split("-")[1]) < 7 * 1024 ** 2), "preflight fetched payload");
  const controller = new AbortController();
  try {
    await load({ ...options, modelUrl, cacheWeights: true, signal: controller.signal,
      onProgress({ stage, loaded }) {
        if (stage === "download" && loaded > 20 * 1024 ** 2) controller.abort();
      } });
    throw Error("abort ignored");
  } catch (e) { assert(e.name === "AbortError", String(e)); }
  const [part] = await listSavedModels();
  assert(part?.bytes > 0 && !part.complete && part.tiedOutput, "missing abort checkpoint");
  const savedFetch = window.fetch;
  let cut = false;
  window.fetch = async (...args) => {
    const response = await savedFetch(...args);
    if (args[0] !== modelUrl || !args[1]?.headers?.Range) return response;
    assert(args[1].headers.Range.startsWith("bytes=" + (150590816 + part.bytes - 6029312) + "-"),
      "resume requested the wrong offset");
    let received = 0;
    const body = response.body.pipeThrough(new TransformStream({
      transform(chunk, out) {
        received += chunk.length;
        if (received > 20 * 1024 ** 2) { cut = true; throw Error("connection cut"); }
        out.enqueue(chunk);
      },
    }));
    return new Response(body, { status: response.status, headers: response.headers });
  };
  try {
    await load({ ...options, modelUrl, cacheWeights: true });
    throw Error("connection cut ignored");
  } catch (e) { assert(cut && /connection cut/.test(e.message), String(e)); }
  finally { window.fetch = savedFetch; }
  const [more] = await listSavedModels();
  assert(more.bytes > part.bytes && !more.complete, "cut discarded saved chunks");
  const resumed = await probe(modelUrl, { cacheWeights: true });
  const kvSavedAtStart = (512 - 128) * 24 * 2 * 512;
  assert(resumed.gpuBytes === estimate.gpuBytes - kvSavedAtStart && resumed.requests.length === 1 &&
    resumed.requests[0].range.startsWith("bytes=" + (150590816 + more.bytes - 6029312) + "-"),
    "resume or GPU estimate mismatch " + JSON.stringify([estimate, resumed.gpuBytes, resumed.requests]));
  assert((await listSavedModels())[0].complete, "resume did not commit");
  assert(await deleteSavedModel(modelUrl) && !await deleteSavedModel(modelUrl), "delete result");
  assert(!(await listSavedModels()).length, "deleted chunks remain");
  const put = Cache.prototype.put;
  Cache.prototype.put = async () => { throw new DOMException("full", "QuotaExceededError"); };
  try {
    identical(resumed, await probe(modelUrl, { cacheWeights: true }), "quota fallback");
    assert(!(await listSavedModels()).length, "quota saved a copy");
  } finally { Cache.prototype.put = put; }
  console.log("Preflight, abort, resume after disconnect, deletion and quota passed");

  for (const path of ["/changed.gguf", "/version.gguf"]) {
    let error;
    try {
      await load({ ...options, modelUrl: path, cacheWeights: true, onProgress({ stage, loaded }) {
        if (path === "/version.gguf" && stage === "download" && loaded > 10 * 1024 ** 2)
          throw Error("abort download");
      } });
    } catch (e) { error = e.message; }
    assert(path === "/changed.gguf" ? /file changed/.test(error) : error === "abort download", error);
    assert(!await isWeightsCached(new URL(path, location.href).href), "partial cache after failure");
  }
  const version = () => probe("/version.gguf", { cacheWeights: true });
  assert(!(await version()).cached && (await version()).cached, "unchanged ETag not cached");
  await fetch("/replace");
  // The server withholds HEAD until the cached engine has been used and unloaded.
  assert((await version()).cached, "a pending HEAD blocked the cached load");
  assert(await (await fetch("/release-head")).text() === "true", "HEAD was not still pending");
  const urlVersion = new URL("/version.gguf", location.href).href;
  const deadline = performance.now() + 3000;
  while (await isWeightsCached(urlVersion) && performance.now() < deadline)
    await new Promise(resolve => setTimeout(resolve, 20));
  const refreshed = await version();
  assert(!refreshed.cached && refreshed.requests.some(r => r.range), "changed ETag reused stale weights");
  await clearWeightsCache();

  // Exercise the real WASM patcher and GPU with a limited adapter and
  // a shader fault that is invisible to short verification prompts.
  const adapter = await navigator.gpu.requestAdapter();
  if (adapter.features.has("subgroups")) {
    const proto = Object.getPrototypeOf(adapter.info);
    const descriptor = Object.getOwnPropertyDescriptor(proto, "subgroupMinSize");
    const create = GPUDevice.prototype.createShaderModule;
    for (const minimum of [8, undefined]) {
      let engine;
      try {
        Object.defineProperty(proto, "subgroupMinSize", { configurable: true, get: () => minimum });
        if (minimum === undefined) GPUDevice.prototype.createShaderModule = function (spec) {
          if (spec.code.includes("fn store_swiglu4") && spec.code.includes("enable subgroups"))
            spec = { ...spec, code: spec.code.replace("= res[j];", "= select(res[j], 0.0, p.tokens > 64u);") };
          return create.call(this, spec);
        };
        engine = await load({ ...options, modelUrl: "/model.gguf", subgroups: "auto", f16: false });
        const info = engine.info();
        assert(info.decodeSubgroups && !info.attentionSubgroups && info.prefillSubgroups === (minimum === 8),
          "unexpected subgroup fallback " + JSON.stringify(info));
        const { ids } = await engine.generate({ promptIds: prompts[0], maxTokens: 1 });
        assert(ids[0] === 12095, "fallback output differs");
      } finally {
        engine?.unload();
        GPUDevice.prototype.createShaderModule = create;
        if (descriptor) Object.defineProperty(proto, "subgroupMinSize", descriptor);
        else delete proto.subgroupMinSize;
      }
    }
  }

  const full = await probe("/model.gguf", { tiedOutput: false });
  const range = await probe("/model.gguf", { tiedOutput: true });
  console.log(JSON.stringify({ eightBit: { gpuBytes: full.gpuBytes, downloadBytes: full.downloadBytes, text: full.text },
    tied: { gpuBytes: range.gpuBytes, downloadBytes: range.downloadBytes, text: range.text }, logitsPeakBetweenVariants: peak(full, range) }));
  assert(full.downloadBytes === fileBytes, "8-bit load must download the whole file");
  assert(full.requests.length === 1 && full.requests[0].range === null, "8-bit load must send one plain request");
  assert(peak(full, range) > 0, "The tied load did not change the output layer");
  assert(full.gpuBytes - range.gpuBytes === OUTPUT_GPU, `GPU bytes differ by ${full.gpuBytes - range.gpuBytes}`);
  assert(range.downloadBytes === RANGE_BYTES, `Tied range load downloaded ${range.downloadBytes}, want ${RANGE_BYTES}`);
  console.log("range requests", JSON.stringify(range.requests.map(r => r.range)));
  assert(range.requests.every(r => r.range) &&
    range.requests.at(-1).range === `bytes=150590816-${fileBytes - 1}`, "Unexpected range requests");

  const unset = await probe("/model.gguf");
  identical(range, unset, "load() without tiedOutput");
  assert(unset.downloadBytes === RANGE_BYTES && unset.gpuBytes === range.gpuBytes, "The default load is not the tied one");

  const standalone = await probe("/standalone.gguf");
  identical(range, standalone, "standalone tied file");
  assert(standalone.downloadBytes === standaloneBytes && standalone.gpuBytes === range.gpuBytes, "standalone sizes differ");
  const ignored = await probe("/norange.gguf", { tiedOutput: true });
  identical(range, ignored, "server ignoring Range");
  assert(ignored.downloadBytes === fileBytes && ignored.gpuBytes === range.gpuBytes, "Range ignored: wrong sizes");
  assert(ignored.requests.length === 1, "Range ignored: the reply to the first request must be used");
  console.log("Standalone file and ignored Range give identical logits");
  for (const path of ["/badrange.gguf", "/forgetful.gguf"]) {
    if (path === "/forgetful.gguf") {
      // Honours the header ranges, then answers the tensor range with the whole file.
      await clearWeightsCache();
      const dropped = await probe(path, { tiedOutput: true, cacheWeights: true });
      identical(range, dropped, "server dropping Range midway");
      assert(dropped.downloadBytes > range.downloadBytes, "discarded bytes were not counted");
      await fetch("/offline?on=1");
      identical(range, await probe(path, { tiedOutput: true, cacheWeights: true }), "copy saved while Range was dropped");
      await fetch("/offline?on=0");
      await clearWeightsCache();
      continue;
    }
    let error;
    try { await load({ ...options, modelUrl: path, tiedOutput: true }); } catch (e) { error = e.message; }
    assert(/unusable reply/.test(error), `A wrong Content-Range was not rejected: ${error}`);
  }
  console.log("Wrong Content-Range rejected; dropped Range discarded correctly");

  for (const mib of [128, 32]) { // 32 MiB splits the shared embedding into three shards
    const split = await probe("/model.gguf", { tiedOutput: true, bindingLimit: mib * 1024 ** 2 });
    console.log(`tied, ${mib} MiB bindings: max logit difference ${peak(range, split)}`);
    assert(peak(range, split) < 0.04 && split.ids === range.ids, `${mib} MiB split differs`);
    assert(split.gpuBytes === range.gpuBytes, "A split load used a different amount of GPU memory");
  }

  // Cache separation. `true`/`false` below is the tiedOutput option.
  const url = new URL("/model.gguf", location.href).href;
  const cached = tiedOutput => probe("/model.gguf", { tiedOutput, cacheWeights: true });
  await clearWeightsCache();
  const first = await cached(true);
  assert(!first.cached && await isWeightsCached(url, { tiedOutput: true }) && await isWeightsCached(url) &&
    !await isWeightsCached(url, { tiedOutput: false }),
    "A tied copy must not count as the whole file");
  const second = await cached(false);
  assert(!second.cached && second.downloadBytes === fileBytes, "The 8-bit load reused a tied copy");
  identical(full, second, "8-bit load beside a tied copy");
  await fetch("/offline?on=1");
  const again = await cached(true), whole = await cached(false);
  assert(again.cached && again.downloadBytes === range.downloadBytes && !again.requests.length, "tied copy not reused");
  assert(whole.cached && whole.downloadBytes === fileBytes && !whole.requests.length, "whole copy not reused");
  identical(range, again, "tied load from its cached copy");
  identical(full, whole, "8-bit load from its cached copy");
  await fetch("/offline?on=0");
  await clearWeightsCache();
  await cached(false);
  await fetch("/offline?on=1");
  const reuse = await cached(true);
  assert(reuse.cached && reuse.downloadBytes === fileBytes, "tied load did not reuse the whole cached file");
  identical(range, reuse, "tied load from the whole cached file");
  await fetch("/offline?on=0");
  await clearWeightsCache();
  console.log("Weight cache keeps the variants apart");
}

async function run({ full, subgroup, f16, split, tied }) {
  if (typeof tied !== "boolean") throw Error("Say which output layer to test");
  // The CPU fixtures of the two variants are separate.
  const fixtures = tied ? "/reference-tied/" : "/reference/";
  const { load } = await import("/pulse-wasm/js/pulse.js");
  let device, loss;
  let previousStage;
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    device = await requestDevice.apply(this, args);
    return device;
  };
  const options = {
    wasmUrl: "/pulse.wasm", tokenizerUrl: "/vocab/qwen2.5.tokenizer.json", modelUrl: "/model.gguf",
    subgroups: subgroup, f16, bindingLimit: split ? 128 * 1024 ** 2 : undefined,
    cacheWeights: false, profile: true, tiedOutput: tied,
    onProgress({ stage, loaded }) {
      if (stage !== previousStage && stage !== "upload" && stage !== "download") console.log(stage, loaded);
      previousStage = stage;
    },
    onDeviceLost(error) { loss = error; },
  };
  let engine;
  try { engine = await load(options); }
  finally { GPUAdapter.prototype.requestDevice = requestDevice; }
  try {
    const info = engine.info();
    console.log(JSON.stringify({ ...info, limit: info.limits.maxStorageBufferBindingSize }));
    if (!/apple/i.test(info.adapter)) throw Error("Physical Apple GPU required");
    if (subgroup !== info.subgroup) throw Error("Unexpected subgroup path");
    if (f16 !== info.features.includes("shader-f16")) throw Error("Unexpected f16 path");
    const limit = info.limits.maxStorageBufferBindingSize;
    if (split ? limit !== 128 * 1024 ** 2 : limit < 136134656) throw Error("Wrong device binding limit for this test");
    const promptIds = Uint32Array.of(785, 6722, 315, 9625, 374);
    const start = await engine.generate({ promptIds, maxTokens: 4 });
    if (start.ids[0] !== 12095) throw Error(`Expected Paris (12095), got ${start.ids[0]}`);
    console.log(JSON.stringify(start));
    const controller = new AbortController();
    const stopped = await engine.generate({ promptIds, maxTokens: 10, signal: controller.signal,
      onToken: () => controller.abort() });
    if (stopped.finishReason !== "abort" || stopped.ids.length !== 1 || stopped.stats.decodeTokensPerSec !== 0)
      throw Error("Abort or single-token speed contract failed");
    await checkQueuedSteps(engine, promptIds);
    if (full && tied) await checkSavedKv(load, options, promptIds);
    try {
      await engine.generate({ promptIds: new Uint32Array(info.contextLength + 1), maxTokens: 1 });
      throw Error("Oversized context accepted");
    } catch (error) {
      if (!/context limit/.test(error.message)) throw error;
    }
    await checkContextBoundary(load, options, promptIds);
    for (const topK of [20, 40, 0]) {
      const params = { promptIds, maxTokens: 3, temperature: 0.7, topP: 0.85, topK, seed: 123, ignoreEos: true };
      const first = await engine.generate(params);
      const second = await engine.generate(params);
      if (first.ids.length !== 3 || !first.ids.every((id, i) => id === second.ids[i]))
        throw Error(`Pulse sampling is not deterministic for topK=${topK}`);
    }
    const firstIds = new Set();
    for (const seed of [0, 1, 2, 3, 4, 5, 6, 7]) {
      const { ids } = await engine.generate({ promptIds, maxTokens: 1, temperature: 1, seed, ignoreEos: true });
      if (ids.length !== 1) throw Error(`Missing sampled token for seed ${seed}`);
      firstIds.add(ids[0]);
    }
    if (firstIds.size < 2) throw Error("Temperature 1 produced the same token for every seed");
    if (full) await compare(engine, fixtures);
    const timing = { promptIds: Uint32Array.from({ length: 128 }, (_, i) => promptIds[i % promptIds.length]),
      maxTokens: 24, ignoreEos: true };
    await engine.generate(timing);
    const samples = [];
    for (let i = 0; i < 5; i++) samples.push((await engine.generate(timing)).stats);
    const median = values => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
    const allSteps = samples.flatMap(sample => sample.steps);
    const mean = Object.fromEntries(Object.keys(allSteps[0]).map(key =>
      [key, allSteps[0][key] === null ? null : allSteps.reduce((sum, step) => sum + step[key], 0) / allSteps.length]));
    const tps = samples.map(s => s.decodeTokensPerSec);
    const ttft = samples.map(s => s.ttftMs);
    const prefill = samples.map(s => 128000 / s.prefillMs);
    const performance = {
      decodeTokensPerSec: median(tps), tpsRange: [Math.min(...tps), Math.max(...tps)],
      ttftMs: median(ttft), ttftRange: [Math.min(...ttft), Math.max(...ttft)],
      prefillTokensPerSec: median(prefill), prefillRange: [Math.min(...prefill), Math.max(...prefill)],
      gpuBytes: engine.info().gpuBytes, mean,
    };
    device.destroy();
    const error = await engine.lost;
    if (error !== loss || !/device lost/i.test(error.message)) throw Error("Device loss was not reported through both APIs");
    try {
      await engine.generate({ promptIds, maxTokens: 1 });
      throw Error("Device loss allowed generation");
    } catch (error) {
      if (error !== loss) throw error;
    }
    return performance;
  } finally { engine.unload(); }
}

// Greedy decoding queues one step ahead. Stopping in the middle must leave no
// trace in the next request, and the queued ids must match a CPU-fed replay.
async function checkQueuedSteps(engine, promptIds) {
  const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  const run = (ids, maxTokens, extra) => engine.generate({ promptIds: ids, maxTokens, ignoreEos: true, ...extra });
  const full = (await run(promptIds, 12)).ids;
  for (let i = 0; i < full.length; i++) {
    const logits = await engine.debugLogits(Uint32Array.from([...promptIds, ...full.subarray(0, i)]));
    if (logits.indexOf(logits.reduce((a, b) => Math.max(a, b), -Infinity)) !== full[i])
      throw Error(`Queued decode step ${i} differs from a fresh prefill`);
  }
  for (const length of [1, 2, 3]) {
    if (!same((await run(promptIds, length)).ids, full.subarray(0, length))) throw Error(`Short completion of ${length} differs`);
  }
  for (const stopAt of [1, 2, 5]) {
    const controller = new AbortController();
    let n = 0;
    const stopped = await run(promptIds, 12, { signal: controller.signal, onToken: () => { if (++n === stopAt) controller.abort(); } });
    if (stopped.finishReason !== "abort" || !same(stopped.ids, full.subarray(0, stopAt))) throw Error(`Abort at ${stopAt} differs`);
    await run(Uint32Array.from([...promptIds].reverse()), 4);
    if (!same((await run(promptIds, 12)).ids, full)) throw Error(`A request after an abort at ${stopAt} differs`);
  }
  let thrown = 0;
  await run(promptIds, 12, { onToken: () => { if (thrown++ === 2) throw Error("from onToken"); } }).catch(() => {});
  const recovered = await run(promptIds, 12);
  if (thrown !== 3 || recovered.stats.reusedTokens || !same(recovered.ids, full))
    throw Error("A request after a callback error differs");
  console.log("Queued decode steps, abort and callback errors passed");
}

async function checkContextBoundary(load, options, ids) {
  const contextLength = 193;
  const engine = await load({ ...options, contextLength, onProgress: undefined, onDeviceLost: undefined });
  try {
    const promptIds = Uint32Array.from({ length: contextLength }, (_, i) => ids[i % ids.length]);
    const full = await engine.generate({ promptIds, maxTokens: 1, ignoreEos: true });
    const logits = await engine.debugLogits(promptIds, { batchSize: 19 });
    const best = logits.indexOf(logits.reduce((max, logit) => Math.max(max, logit), -Infinity));
    if (full.ids[0] !== best) throw Error("First token disagrees at the context limit");
    const single = await engine.generate({ promptIds: ids.subarray(0, 1), maxTokens: 1, ignoreEos: true });
    if (single.ids.length !== 1) throw Error("Single-token prompt failed");
    const short = await load({ ...options, contextLength: 48, onProgress: undefined, onDeviceLost: undefined });
    try {
      if (short.info().prefillBatchSize !== 48) throw Error("Default batch was not clamped to a short context");
    } finally { short.unload(); }
    console.log("Context-limit, partial-batch and single-token prompts passed");
  } finally { engine.unload(); }
}

async function compare(engine, fixtures) {
  const reference = await (await fetch(fixtures + "cases.json")).json();
  const floats = async path => new Float32Array(await (await fetch(fixtures + path)).arrayBuffer());
  const ids = Uint32Array.from(reference[0].ids);
  const prefillTrace = await engine.debugLogits(ids, { trace: true });
  const decodeTrace = await engine.debugLogits(ids, { trace: true, decodeLast: true });
  const discrepancy = (a, b) => {
    if (a.length !== b.length) throw Error(`Array size mismatch ${a.length}/${b.length}`);
    let peak = 0, relative = 0;
    for (let i = 0; i < a.length; i++) {
      const delta = Math.abs(a[i] - b[i]);
      peak = Math.max(peak, delta);
      relative = Math.max(relative, delta / Math.max(1, Math.abs(b[i])));
    }
    return { peak, relative };
  };
  const index = await fetch(fixtures + "trace/index.tsv");
  if (!index.ok) throw Error("Missing CPU trace index");
  const rows = (await index.text()).trimEnd().split("\n").slice(1).map(row => row.split("\t"));
  const activations = rows.filter(([, name]) => name !== "logits");
  if (prefillTrace.activations.length !== activations.length || decodeTrace.activations.length !== activations.length)
    throw Error(`Expected ${activations.length} activations, got prefill ${prefillTrace.activations.length}, decode ${decodeTrace.activations.length}`);
  for (const [i, [file, name]] of activations.entries()) {
    const prefillActivation = prefillTrace.activations[i];
    const decodeActivation = decodeTrace.activations[i];
    if (prefillActivation.name !== name || decodeActivation.name !== name) throw Error(`Expected activation ${name} at index ${i}`);
    const { values } = prefillActivation;
    const target = await floats(`trace/${file}`);
    const prefill = discrepancy(values, target);
    const decode = discrepancy(decodeActivation.values, target.subarray(-decodeActivation.values.length));
    console.log(name, JSON.stringify({ prefill, decode }));
    if (!(prefill.relative < 0.003 && decode.relative < 0.003)) throw Error(`Activation mismatch at ${name}`);
  }
  const decodeLogits = discrepancy(decodeTrace.logits, await floats("logits-0.f32"));
  console.log("decode logits", JSON.stringify(decodeLogits));
  if (!(decodeLogits.peak < 0.04)) throw Error("Decode logit mismatch");
  const failures = [];
  for (let i = 0; i < reference.length; i++) {
    const { name, ids, greedy, top } = reference[i];
    const promptIds = Uint32Array.from(ids);
    const expected = await floats(`logits-${i}.f32`);
    const errors = [];
    for (const batchSize of [1, 7, 19, 32, 128]) {
      const logits = await engine.debugLogits(promptIds, { batchSize });
      const error = discrepancy(logits, expected);
      errors.push(error.peak);
      let best = 0;
      for (let j = 1; j < logits.length; j++) if (logits[j] > logits[best]) best = j;
      if (best !== greedy[0]) failures.push(`${name}: first token at batch ${batchSize} was ${best}, expected ${greedy[0]}, GPU logits ${logits[best]}/${logits[greedy[0]]}`);
      if (!(error.peak < 0.04)) failures.push(`${name}: batch ${batchSize}, logit error ${error.peak}`);
    }
    const result = await engine.generate({ promptIds, maxTokens: greedy.length });
    const got = Array.from(result.ids);
    const wanted = greedy.at(-1) === 151645 ? greedy.slice(0, -1) : greedy;
    let difference = wanted.findIndex((id, index) => got[index] !== id);
    if (difference < 0 && got.length !== wanted.length) difference = wanted.length;
    if (difference >= 0) {
      const logits = await engine.debugLogits(Uint32Array.from([...ids, ...wanted.slice(0, difference)]));
      const a = wanted[difference], b = got[difference];
      failures.push(`${name} token ${difference}: CPU ${a} GPU ${b}, GPU logits ${logits[a]}/${logits[b]}, CPU top ${JSON.stringify(top[difference])}`);
    }
    console.log(name, `${difference < 0 ? got.length + "/" + wanted.length : "mismatch at " + difference}; max logits error by batch [1,7,19,32,128]: ${errors.map(e => e.toFixed(6)).join(", ")}`);
  }
  if (failures.length) throw Error(failures.join("\n"));
}

async function checkSavedKv(load, options, promptIds) {
  const { clearSavedKv, savedKvBytes } = await import("/pulse-wasm/js/pulse.js");
  const { identity, codeHash, DEFAULT_LIMIT } = await import("/pulse-wasm/js/kv.js");
  const key = (size, etag) => identity(options.modelUrl, size, etag, true, 24, 512);
  if (key(10, "a") === key(11, "a") || key(10, "a") === key(10, "b")) throw Error("Stale model identity");
  if (DEFAULT_LIMIT !== 256 * 1024 ** 2) throw Error("Wrong default KV limit");
  const version = async (byte, manifest, shader) => identity(options.modelUrl, 10, "a", true, 24, 512,
    await codeHash(Uint8Array.of(byte), [manifest, shader]));
  const versions = await Promise.all([version(1, "a", "b"), version(2, "a", "b"),
    version(1, "c", "b"), version(1, "a", "c")]);
  if (new Set(versions).size !== 4) throw Error("Code changes did not invalidate KV identity");
  for (const saveKv of [null, 1, "on", [], ...[0, -1, 1.5, 2 ** 53, "10", null].map(maxBytes => ({ maxBytes }))]) {
    try { await load({ ...options, saveKv }); }
    catch (error) { if (error instanceof RangeError) continue; throw error; }
    throw Error("Accepted invalid saveKv");
  }
  await clearSavedKv();
  const engine = await load({ ...options, saveKv: true });
  const run = () => engine.generate({ promptIds, maxTokens: 2, ignoreEos: true });
  const put = Cache.prototype.put;
  try {
    Cache.prototype.put = () => { throw new DOMException("Full", "QuotaExceededError"); };
    await run();
    await engine.kvSaved();
    if (await savedKvBytes()) throw Error("Failed transaction left saved KV");
    Cache.prototype.put = put;
    await run();
    await engine.kvSaved();
    if (!(await savedKvBytes())) throw Error("Missing saved KV");
    const cache = await caches.open("plasma-pulse-kv");
    const index = "/.pulse-kv/index";
    const entries = await (await cache.match(index)).json();
    await cache.put(index, new Response("{"));
    await run();
    await engine.kvSaved();
    const repaired = await (await cache.match(index)).json();
    if (repaired.length !== 1 || await cache.match(entries[0].key)) throw Error("Failed to rebuild KV index");

    // Hold the writer while three distinct prompts compete for the waiting slot.
    let release, entered;
    const blocked = new Promise(resolve => { release = resolve; });
    const writing = new Promise(resolve => { entered = resolve; });
    const writes = [];
    Cache.prototype.put = async function (key, response) {
      if (key === index) {
        writes.push((await response.clone().json()).at(-1).ids[0]);
        entered();
        await blocked;
      }
      return put.call(this, key, response);
    };
    const request = id => engine.generate({ promptIds: Uint32Array.of(id, 23, 45), maxTokens: 1 });
    try {
      await request(101);
      await writing;
      for (const id of [102, 103, 104]) await request(id);
      await engine.logits(promptIds);
    } finally { release(); }
    await engine.kvSaved();
    Cache.prototype.put = put;
    if (writes.join() !== "101,104") throw Error("Unexpected save queue " + writes);
    if ((await request(104)).stats.reusedTokens !== 2) throw Error("Lost latest waiting snapshot");
    await engine.kvSaved();
    const current = await (await cache.match(index)).json();
    current[0].digest = "damaged";
    await cache.put(index, new Response(JSON.stringify(current)));
    await engine.logits(promptIds);
    if ((await run()).stats.reusedTokens) throw Error("Trusted damaged metadata");
    if (!await clearSavedKv()) throw Error("Clear failed");
    await engine.kvSaved();
    if (await savedKvBytes()) throw Error("Save survived clear");
    await run();
    engine.unload();
    await engine.kvSaved();
  } finally {
    Cache.prototype.put = put;
    engine.unload();
    await clearSavedKv();
  }
}

// Browser-side proof for the pulse-kv-size wish.
// Instruments WebGPU buffer creation/destruction BEFORE importing any engine so
// every byte count, peak memory during growth, and leak check comes from real
// GPUBuffer allocations rather than self-reported numbers alone.

const MIB = 1024 * 1024;
const ORIG_FULL_KV_BYTES = 96 * MIB; // 4096 * 24 layers * 2 * 128 * 4

function installGpuTracker() {
  if (globalThis.__pulseKvTracker) return globalThis.__pulseKvTracker;
  const origCreate = GPUDevice.prototype.createBuffer;
  const origBufDestroy = GPUBuffer.prototype.destroy;
  const origDevDestroy = GPUDevice.prototype.destroy;

  const byDevice = new Map(); // GPUDevice -> Map<GPUBuffer, { size, usage }>
  const bufToDevice = new WeakMap();

  const state = {
    liveBuffers: 0,
    liveBytes: 0,
    storageBytes: 0,
    peakLiveBytes: 0,
    peakStorageBytes: 0,
    createdCount: 0,
    destroyedCount: 0,
    createdBytes: 0,
    destroyedBytes: 0,
    leakedBeforeDeviceDestroy: 0,
    lastDevice: null,
    failureRule: null, // { match(desc, device), mode: "throw" | "invalid-usage", hits: number, triggered: boolean }
    resetCounters() {
      state.peakLiveBytes = state.liveBytes;
      state.peakStorageBytes = state.storageBytes;
      state.createdCount = 0;
      state.destroyedCount = 0;
      state.createdBytes = 0;
      state.destroyedBytes = 0;
      state.leakedBeforeDeviceDestroy = 0;
    },
    deviceStats(device) {
      const m = byDevice.get(device);
      if (!m) return { liveBuffers: 0, liveBytes: 0, storageBytes: 0 };
      let liveBytes = 0, storageBytes = 0;
      for (const info of m.values()) {
        liveBytes += info.size;
        if (info.usage & GPUBufferUsage.STORAGE) storageBytes += info.size;
      }
      return { liveBuffers: m.size, liveBytes, storageBytes };
    },
  };

  GPUDevice.prototype.createBuffer = function (desc) {
    state.lastDevice = this;
    const rule = state.failureRule;
    if (rule && rule.match(desc, this)) {
      rule.hits++;
      if (rule.hits === rule.atHit) {
        rule.triggered = true;
        if (rule.mode === "throw") {
          throw new DOMException("Simulated GPU out-of-memory during KV growth", "OperationError");
        }
        // Trigger a real WebGPU validation error inside the device's error scope while
        // keeping desc.size intact so Capillary accounting stays exact on cleanup.
        const bad = origCreate.call(this, { ...desc, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.STORAGE });
        trackBuffer(this, bad, desc.size, desc.usage);
        return bad;
      }
    }
    const buf = origCreate.call(this, desc);
    trackBuffer(this, buf, desc.size, desc.usage);
    return buf;
  };

  function trackBuffer(device, buf, size, usage) {
    let m = byDevice.get(device);
    if (!m) {
      m = new Map();
      byDevice.set(device, m);
    }
    m.set(buf, { size, usage });
    bufToDevice.set(buf, device);
    state.liveBuffers++;
    state.liveBytes += size;
    if (usage & GPUBufferUsage.STORAGE) state.storageBytes += size;
    if (state.liveBytes > state.peakLiveBytes) state.peakLiveBytes = state.liveBytes;
    if (state.storageBytes > state.peakStorageBytes) state.peakStorageBytes = state.storageBytes;
    state.createdCount++;
    state.createdBytes += size;
  }

  GPUBuffer.prototype.destroy = function () {
    const device = bufToDevice.get(this);
    if (device) {
      const m = byDevice.get(device);
      const info = m?.get(this);
      if (info) {
        m.delete(this);
        state.liveBuffers--;
        state.liveBytes -= info.size;
        if (info.usage & GPUBufferUsage.STORAGE) state.storageBytes -= info.size;
        state.destroyedCount++;
        state.destroyedBytes += info.size;
      }
    }
    return origBufDestroy.call(this);
  };

  GPUDevice.prototype.destroy = function () {
    const m = byDevice.get(this);
    if (m) {
      state.leakedBeforeDeviceDestroy += m.size;
      for (const info of m.values()) {
        state.liveBuffers--;
        state.liveBytes -= info.size;
        if (info.usage & GPUBufferUsage.STORAGE) state.storageBytes -= info.size;
      }
      byDevice.delete(this);
    }
    return origDevDestroy.call(this);
  };

  globalThis.__pulseKvTracker = state;
  return state;
}

const tracker = installGpuTracker();

function expandCase(c) {
  if (c.turns) return c;
  if (!c.repeatParagraphs) return c;
  const body = Array.from({ length: c.repeatParagraphs }, (_, i) =>
    c.paragraph.replaceAll("{i}", String(i + 1)),
  ).join("\n\n");
  return {
    ...c,
    messages: c.messages.map((m) => ({ ...m, content: m.content.replace("{REPEAT}", body) })),
  };
}

function summarizeNumbers(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  const median = s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  return { median: +median.toFixed(2), min: +s[0].toFixed(2), max: +s[s.length - 1].toFixed(2), n: s.length };
}

async function sha256Float32(arr) {
  const copy = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength).slice();
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function topKLogits(logits, k = 64) {
  // Partial selection of top k indices without sorting 151k elements repeatedly:
  // filter above a quick threshold or sort indices (151k sort takes ~15ms, fine for a few prompts).
  const idx = Array.from({ length: logits.length }, (_, i) => i);
  idx.sort((a, b) => logits[b] - logits[a]);
  return idx.slice(0, k).map((id) => [id, logits[id]]);
}

function compareLogitsFull(base, test) {
  const n = base.length;
  let maxAbs = 0, se = 0, ma = 0, mb = 0;
  let topBase = 0, topTest = 0, hasNonFinite = false;
  for (let i = 0; i < n; i++) {
    const a = base[i], b = test[i];
    if (!Number.isFinite(b)) hasNonFinite = true;
    if (a > base[topBase]) topBase = i;
    if (b > test[topTest]) topTest = i;
    const d = Math.abs(a - b);
    if (d > maxAbs) maxAbs = d;
    se += d * d;
    ma += a;
    mb += b;
  }
  ma /= n;
  mb /= n;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < n; i++) {
    const x = base[i] - ma, y = test[i] - mb;
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => base[b] - base[a]).slice(0, 50);
  let top50MaxAbs = 0;
  for (const i of idx) top50MaxAbs = Math.max(top50MaxAbs, Math.abs(base[i] - test[i]));
  return {
    hasNonFinite,
    maxAbs,
    top50MaxAbs,
    rmse: Math.sqrt(se / n),
    pearson: ab / Math.sqrt(aa * bb),
    top1Match: topBase === topTest,
    topBase,
    topTest,
    regret: base[topBase] - base[topTest],
  };
}

function compareTopLogits(baseTop, testLogits) {
  let maxAbs = 0;
  for (const [id, val] of baseTop) {
    maxAbs = Math.max(maxAbs, Math.abs(val - testLogits[id]));
  }
  return maxAbs;
}

async function runPromptCase(engine, rawCase, { captureFullLogits = false, reuseKv = true } = {}) {
  const c = expandCase(rawCase);
  if (c.turns) {
    const history = [c.turns[0]];
    const turnResults = [];
    for (let i = 1; i < c.turns.length; i++) {
      history.push(c.turns[i]);
      const t0 = performance.now();
      tracker.resetCounters();
      const beforeStorage = tracker.storageBytes;
      const beforeLive = tracker.liveBytes;
      const res = await engine.generate({ messages: history.map((m) => ({ ...m })), maxTokens: c.maxTokens, temperature: 0 });
      const wallMs = performance.now() - t0;
      const afterStorage = tracker.storageBytes;
      const peakStorage = tracker.peakStorageBytes;
      history.push({ role: "assistant", content: res.text });
      turnResults.push({
        turn: i,
        promptLen: res.promptIds.length,
        ids: Array.from(res.ids),
        text: res.text,
        finishReason: res.finishReason,
        reusedTokens: res.stats.reusedTokens,
        wallMs: +wallMs.toFixed(2),
        beforeStorage,
        peakStorage,
        afterStorage,
        extraPeakBytes: Math.max(0, peakStorage - afterStorage),
        createdCount: tracker.createdCount,
        destroyedCount: tracker.destroyedCount,
        infoGpuBytes: engine.info().gpuBytes,
        liveBytes: tracker.liveBytes,
        liveBuffers: tracker.liveBuffers,
      });
    }
    return { name: c.name, multiTurn: true, turns: turnResults };
  }
  tracker.resetCounters();
  const beforeStorage = tracker.storageBytes;
  const tokenTimes = [];
  let prevAt = performance.now();
  const t0 = prevAt;
  const res = await engine.generate({
    messages: c.messages,
    maxTokens: c.maxTokens,
    temperature: 0,
    onToken: () => {
      const now = performance.now();
      tokenTimes.push(now - prevAt);
      prevAt = now;
    },
  });
  const wallMs = performance.now() - t0;
  const afterStorage = tracker.storageBytes;
  const peakStorage = tracker.peakStorageBytes;
  const out = {
    name: c.name,
    multiTurn: false,
    promptLen: res.promptIds.length,
    totalTokens: res.promptIds.length + res.ids.length,
    ids: Array.from(res.ids),
    text: res.text,
    finishReason: res.finishReason,
    reusedTokens: res.stats.reusedTokens,
    wallMs: +wallMs.toFixed(2),
    tokenIntervalsMs: tokenTimes.map((x) => +x.toFixed(2)),
    beforeStorage,
    peakStorage,
    afterStorage,
    extraPeakBytes: Math.max(0, peakStorage - afterStorage),
    createdCount: tracker.createdCount,
    destroyedCount: tracker.destroyedCount,
    infoGpuBytes: engine.info().gpuBytes,
    liveBytes: tracker.liveBytes,
    liveBuffers: tracker.liveBuffers,
  };
  if (c.checkLogits) {
    const logits = await engine.logits(res.promptIds, { reuse: false });
    out.logitsSha256 = await sha256Float32(logits);
    out.top64 = topKLogits(logits, 64);
    if (captureFullLogits) out._fullLogits = logits;
  }
  return out;
}

export async function recordBaseline({ engineUrl, loadArgs, devCases, heldoutCases }) {
  const pulse = await import(engineUrl);
  const baseLoad = { ...loadArgs, cacheWeights: false, contextLength: 4096 };
  const engine = await pulse.load({ ...baseLoad, reuseKv: false });
  let fixedStorageBytes;
  const results = {};
  try {
    const atLoadStorage = tracker.storageBytes;
    fixedStorageBytes = atLoadStorage - ORIG_FULL_KV_BYTES;
    const info = engine.info();
    for (const [split, list] of [["dev", devCases], ["heldout", heldoutCases]]) {
      for (const c of list) {
        // Fresh KV per case by running with reuseKv default on a clean sequence? Use separate load or reuseKv: false.
        // Running on one engine with reuseKv: false for single-turn, and a reuseKv: true engine for multi-turn.
        if (c.turns) {
          const e2 = await pulse.load({ ...baseLoad, reuseKv: true });
          try {
            const r = await runPromptCase(e2, c);
            results[c.name] = { split, ...r };
          } finally {
            e2.unload();
          }
        } else {
          const r = await runPromptCase(engine, c);
          results[c.name] = { split, ...r };
        }
      }
    }
    return {
      recordedFrom: engineUrl,
      fixedStorageBytes,
      origFullKvBytes: ORIG_FULL_KV_BYTES,
      origLoadStorageBytes: atLoadStorage,
      origLoadLiveBytes: tracker.liveBytes,
      origInfoGpuBytes: info.gpuBytes,
      cases: results,
    };
  } finally {
    engine.unload();
  }
}

export async function runMain({
  engineUrl,
  loadArgs,
  baseline,
  tolerance,
  devCases,
  heldoutCases,
  origEngineUrl,
  origLoadArgs,
  rounds,
  only,
  hasPackagesDist,
}) {
  const pulse = await import(engineUrl);
  const baseLoad = { ...loadArgs, cacheWeights: false, contextLength: 4096 };
  const fixedStorage = baseline.fixedStorageBytes;
  const kvMib = (storageBytes) => +((storageBytes - fixedStorage) / MIB).toFixed(2);

  const violations = [];
  const memory = {};
  const growths = [];
  const equivResults = [];
  const fullLogitsByCase = new Map();

  // ---- A. Real GPU buffer bytes at load, short, 500, 1500, 4096 + multi-turn growth pause/peak ----
  {
    tracker.resetCounters();
    const engine = await pulse.load({ ...baseLoad, reuseKv: true });
    try {
      const infoLoad = engine.info();
      memory.atLoad = {
        liveBytes: tracker.liveBytes,
        storageBytes: tracker.storageBytes,
        kvBytes: tracker.storageBytes - fixedStorage,
        kvMib: kvMib(tracker.storageBytes),
        infoGpuBytes: infoLoad.gpuBytes,
        liveBuffers: tracker.liveBuffers,
        f16Kv: infoLoad.f16Kv ?? null,
        kvCapacity: infoLoad.kvCapacity ?? null,
      };
      if (infoLoad.f16Kv === true) violations.push("default load enabled f16Kv (must be OFF by default)");
      if (tracker.storageBytes < fixedStorage) {
        violations.push(`storageBytes below fixed model weights: ${tracker.storageBytes} < ${fixedStorage}`);
      }
      if (Math.abs(tracker.liveBytes - infoLoad.gpuBytes) > 4096) {
        violations.push(`gpuBytes mismatch at load: real=${tracker.liveBytes} info=${infoLoad.gpuBytes}`);
      }

      // Short 1-line chat
      const shortCase = devCases.find((c) => c.name === "short-capital");
      const shortRes = await runPromptCase(engine, shortCase, { captureFullLogits: true });
      fullLogitsByCase.set(shortCase.name, shortRes._fullLogits);
      memory.atShort = {
        tokens: shortRes.totalTokens,
        liveBytes: shortRes.liveBytes,
        storageBytes: shortRes.afterStorage,
        kvBytes: shortRes.afterStorage - fixedStorage,
        kvMib: kvMib(shortRes.afterStorage),
        infoGpuBytes: shortRes.infoGpuBytes,
      };
      equivResults.push({ split: "dev", ...checkEquiv(shortRes, baseline.cases[shortCase.name]) });

      // Multi-turn chat growing across boundaries
      const multiCase = devCases.find((c) => c.name === "multi-turn-grow");
      const multiRes = await runPromptCase(engine, multiCase);
      for (const t of multiRes.turns) {
        growths.push({
          label: `multi-turn-${t.turn}`,
          promptLen: t.promptLen,
          beforeKvMib: kvMib(t.beforeStorage),
          peakKvMib: kvMib(t.peakStorage),
          afterKvMib: kvMib(t.afterStorage),
          extraPeakMib: +(t.extraPeakBytes / MIB).toFixed(2),
          createdCount: t.createdCount,
          destroyedCount: t.destroyedCount,
          wallMs: t.wallMs,
        });
      }
      equivResults.push({ split: "dev", ...checkEquiv(multiRes, baseline.cases[multiCase.name]) });
    } finally {
      engine.unload();
    }
    memory.afterUnload1 = {
      liveBuffers: tracker.liveBuffers,
      liveBytes: tracker.liveBytes,
      leakedBeforeDeviceDestroy: tracker.leakedBeforeDeviceDestroy,
    };
  }

  // Fresh engine for 500-token chat (headline Step 1 metric)
  {
    const engine = await pulse.load({ ...baseLoad, reuseKv: false });
    try {
      const c500 = devCases.find((c) => c.name === "chat-500");
      const r500 = await runPromptCase(engine, c500, { captureFullLogits: true });
      fullLogitsByCase.set(c500.name, r500._fullLogits);
      memory.at500_f32 = {
        tokens: r500.totalTokens,
        liveBytes: r500.liveBytes,
        storageBytes: r500.afterStorage,
        kvBytes: r500.afterStorage - fixedStorage,
        kvMib: kvMib(r500.afterStorage),
        peakKvMib: kvMib(r500.peakStorage),
        extraPeakMib: +(r500.extraPeakBytes / MIB).toFixed(2),
        infoGpuBytes: r500.infoGpuBytes,
        liveBuffers: r500.liveBuffers,
      };
      if (Math.abs(r500.liveBytes - r500.infoGpuBytes) > 4096) {
        violations.push(`gpuBytes mismatch at 500 tok: real=${r500.liveBytes} info=${r500.infoGpuBytes}`);
      }
      equivResults.push({ split: "dev", ...checkEquiv(r500, baseline.cases[c500.name]) });
    } finally {
      engine.unload();
    }
  }

  // Fresh engine for mid-decode boundary growth (128 and 256)
  for (const name of ["mid-decode-128", "mid-decode-256"]) {
    const engine = await pulse.load({ ...baseLoad, reuseKv: false });
    try {
      const c = devCases.find((x) => x.name === name);
      const r = await runPromptCase(engine, c, { captureFullLogits: true });
      fullLogitsByCase.set(c.name, r._fullLogits);
      const decodeIntervals = r.tokenIntervalsMs.slice(1); // index 0 is prefill+first token
      const medDecode = decodeIntervals.length ? summarizeNumbers(decodeIntervals).median : 0;
      const maxDecode = decodeIntervals.length ? Math.max(...decodeIntervals) : 0;
      growths.push({
        label: name,
        promptLen: r.promptLen,
        totalTokens: r.totalTokens,
        beforeKvMib: kvMib(r.beforeStorage),
        peakKvMib: kvMib(r.peakStorage),
        afterKvMib: kvMib(r.afterStorage),
        extraPeakMib: +(r.extraPeakBytes / MIB).toFixed(2),
        createdCount: r.createdCount,
        destroyedCount: r.destroyedCount,
        medianDecodeMs: medDecode,
        maxDecodeMs: +maxDecode.toFixed(2),
        growthPauseEstMs: +Math.max(0, maxDecode - medDecode).toFixed(2),
      });
      equivResults.push({ split: "dev", ...checkEquiv(r, baseline.cases[name]) });
    } finally {
      engine.unload();
    }
  }

  // Fresh engine for long-jump-1500 (jumps past 256, 512, 1024 at once)
  let longJumpInfo = null;
  {
    const engine = await pulse.load({ ...baseLoad, reuseKv: false });
    try {
      const c = devCases.find((x) => x.name === "long-jump-1500");
      const r = await runPromptCase(engine, c, { captureFullLogits: true });
      fullLogitsByCase.set(c.name, r._fullLogits);
      longJumpInfo = {
        promptLen: r.promptLen,
        beforeKvMib: kvMib(r.beforeStorage),
        peakKvMib: kvMib(r.peakStorage),
        afterKvMib: kvMib(r.afterStorage),
        extraPeakMib: +(r.extraPeakBytes / MIB).toFixed(2),
        createdCount: r.createdCount,
        destroyedCount: r.destroyedCount,
      };
      memory.at1500_f32 = {
        tokens: r.totalTokens,
        kvBytes: r.afterStorage - fixedStorage,
        kvMib: kvMib(r.afterStorage),
      };
      growths.push({ label: "long-jump-1500", ...longJumpInfo });
      equivResults.push({ split: "dev", ...checkEquiv(r, baseline.cases[c.name]) });
    } finally {
      engine.unload();
    }
  }

  // Fresh engine for full-4096
  {
    const engine = await pulse.load({ ...baseLoad, reuseKv: false });
    try {
      const c = devCases.find((x) => x.name === "full-4096");
      const r = await runPromptCase(engine, c);
      memory.at4096_f32 = {
        tokens: r.totalTokens,
        liveBytes: r.liveBytes,
        storageBytes: r.afterStorage,
        kvBytes: r.afterStorage - fixedStorage,
        kvMib: kvMib(r.afterStorage),
        infoGpuBytes: r.infoGpuBytes,
      };
      equivResults.push({ split: "dev", ...checkEquiv(r, baseline.cases[c.name]) });
    } finally {
      engine.unload();
    }
  }

  // ---- B. Held-out prompts (default f32 equivalence) ----
  for (const c of heldoutCases) {
    const engine = await pulse.load({ ...baseLoad, reuseKv: Boolean(c.turns) });
    try {
      const r = await runPromptCase(engine, c, { captureFullLogits: Boolean(c.checkLogits) });
      if (r._fullLogits) fullLogitsByCase.set(c.name, r._fullLogits);
      equivResults.push({ split: "heldout", ...checkEquiv(r, baseline.cases[c.name]) });
    } finally {
      engine.unload();
    }
  }

  // ---- C. Step 2: Opt-in f16 KV cache measurement & accuracy ----
  const f16Report = {
    supported: false,
    active: false,
    atLoad: null,
    at500: null,
    at4096: null,
    accuracy: null,
    withF16Activations: null,
  };
  {
    const engine = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: false });
    try {
      const info = engine.info();
      f16Report.active = info.f16Kv === true;
      f16Report.atLoad = {
        kvBytes: tracker.storageBytes - fixedStorage,
        kvMib: kvMib(tracker.storageBytes),
        infoGpuBytes: info.gpuBytes,
      };
      // Measure at 500 tokens
      const c500 = devCases.find((c) => c.name === "chat-500");
      const r500 = await runPromptCase(engine, c500, { captureFullLogits: true });
      f16Report.at500 = {
        tokens: r500.totalTokens,
        liveBytes: r500.liveBytes,
        storageBytes: r500.afterStorage,
        kvBytes: r500.afterStorage - fixedStorage,
        kvMib: kvMib(r500.afterStorage),
        infoGpuBytes: r500.infoGpuBytes,
      };
      // Accuracy across all dev + heldout prompts
      const accCases = [];
      let top1Match = 0, exactGreedy = 0, totalPrompts = 0, totalTokens = 0, matchingPrefixSum = 0;
      let worstTop50 = 0, worstMaxAbs = 0, worstRmse = 0, minPearson = 1, worstRegret = 0;
      let anyNonFinite = false, logitsChecked = 0, logitsPassTol = 0;

      const evalF16 = async (split, c, reuseEngine, precomputed = null) => {
        const res = precomputed ?? await runPromptCase(reuseEngine, c, { captureFullLogits: Boolean(c.checkLogits) });
        const base = baseline.cases[c.name];
        if (c.turns) {
          for (let i = 0; i < res.turns.length; i++) {
            const bt = base.turns[i], ct = res.turns[i];
            totalPrompts++;
            if (bt.ids[0] === ct.ids[0]) top1Match++;
            let firstDiff = -1;
            for (let j = 0; j < bt.ids.length; j++) {
              if (bt.ids[j] !== ct.ids[j]) { firstDiff = j; break; }
            }
            totalTokens += bt.ids.length;
            if (firstDiff === -1) { exactGreedy++; matchingPrefixSum += bt.ids.length; }
            else matchingPrefixSum += firstDiff;
            if (split === "dev") accCases.push({ name: `${c.name}#${i + 1}`, promptLen: ct.promptLen, firstTokenSame: bt.ids[0] === ct.ids[0], firstDiff, len: bt.ids.length });
          }
          return;
        }
        totalPrompts++;
        if (base.ids[0] === res.ids[0]) top1Match++;
        let firstDiff = -1;
        for (let j = 0; j < base.ids.length; j++) {
          if (base.ids[j] !== res.ids[j]) { firstDiff = j; break; }
        }
        totalTokens += base.ids.length;
        if (firstDiff === -1) { exactGreedy++; matchingPrefixSum += base.ids.length; }
        else matchingPrefixSum += firstDiff;

        let logitCmp = null;
        if (res._fullLogits && fullLogitsByCase.has(c.name)) {
          logitCmp = compareLogitsFull(fullLogitsByCase.get(c.name), res._fullLogits);
          logitsChecked++;
          if (logitCmp.hasNonFinite) anyNonFinite = true;
          worstTop50 = Math.max(worstTop50, logitCmp.top50MaxAbs);
          worstMaxAbs = Math.max(worstMaxAbs, logitCmp.maxAbs);
          worstRmse = Math.max(worstRmse, logitCmp.rmse);
          minPearson = Math.min(minPearson, logitCmp.pearson);
          worstRegret = Math.max(worstRegret, logitCmp.regret);
          const passTol = !logitCmp.hasNonFinite &&
            logitCmp.top50MaxAbs <= tolerance.logits.top50MaxAbsDiff &&
            logitCmp.rmse <= tolerance.logits.rmseAllVocab &&
            logitCmp.pearson >= tolerance.logits.minPearsonAllVocab;
          if (passTol) logitsPassTol++;
        }
        if (split === "dev") {
          accCases.push({
            name: c.name,
            promptLen: res.promptLen,
            firstTokenSame: base.ids[0] === res.ids[0],
            firstDiff,
            len: base.ids.length,
            ...(logitCmp ? {
              top50MaxAbs: +logitCmp.top50MaxAbs.toFixed(5),
              maxAbs: +logitCmp.maxAbs.toFixed(5),
              rmse: +logitCmp.rmse.toFixed(6),
              pearson: +logitCmp.pearson.toFixed(7),
              regret: +logitCmp.regret.toFixed(5),
            } : {}),
          });
        }
      };

      // Evaluate chat-500 (already computed) + remaining dev & heldout
      await evalF16("dev", c500, engine, r500);
      for (const c of devCases) {
        if (c.name === "chat-500" || c.name === "full-4096") continue;
        if (c.turns) {
          const eMulti = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: true });
          try { await evalF16("dev", c, eMulti); } finally { eMulti.unload(); }
        } else {
          await evalF16("dev", c, engine);
        }
      }
      for (const c of heldoutCases) {
        if (c.turns) {
          const eMulti = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: true });
          try { await evalF16("heldout", c, eMulti); } finally { eMulti.unload(); }
        } else {
          await evalF16("heldout", c, engine);
        }
      }
      // Measure 4096 in f16
      const c4096 = devCases.find((c) => c.name === "full-4096");
      const r4096 = await runPromptCase(engine, c4096);
      f16Report.at4096 = {
        tokens: r4096.totalTokens,
        liveBytes: r4096.liveBytes,
        storageBytes: r4096.afterStorage,
        kvBytes: r4096.afterStorage - fixedStorage,
        kvMib: kvMib(r4096.afterStorage),
        infoGpuBytes: r4096.infoGpuBytes,
      };
      f16Report.accuracy = {
        top1Match,
        exactGreedy,
        totalPrompts,
        matchingPrefixTokens: matchingPrefixSum,
        totalTokens,
        logitsChecked,
        logitsPassStep2Tol: logitsPassTol,
        anyNonFinite,
        worstTop50: +worstTop50.toFixed(5),
        worstMaxAbs: +worstMaxAbs.toFixed(5),
        worstRmse: +worstRmse.toFixed(6),
        minPearson: +minPearson.toFixed(7),
        worstRegret: +worstRegret.toFixed(5),
        devCases: accCases,
      };
    } finally {
      engine.unload();
    }
    // Check f16Kv + f16Activations together
    if (f16Report.active) {
      const eCombo = await pulse.load({ ...baseLoad, f16Kv: true, f16Activations: true, contextLength: 512 });
      try {
        const info = eCombo.info();
        const c = devCases.find((x) => x.name === "short-capital");
        const r = await eCombo.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
        f16Report.withF16Activations = {
          ok: info.f16Kv === true && info.f16Activations === true && /Paris/i.test(r.text),
          prefillPath: info.prefillPath,
          text: r.text,
        };
      } finally {
        eCombo.unload();
      }
    }
  }

  // ---- D. Alternating paired speed benchmark (orig vs curr) ----
  let speed = null;
  if (origEngineUrl && only !== "features") {
    const origPulse = await import(origEngineUrl);
    const c500 = expandCase(devCases.find((c) => c.name === "chat-500"));
    const c256 = expandCase(devCases.find((c) => c.name === "mid-decode-256"));
    const origE = await origPulse.load({ ...origLoadArgs, cacheWeights: false, contextLength: 4096, reuseKv: false });
    const currE = await pulse.load({ ...baseLoad, reuseKv: false });
    let currF16E = null;
    if (f16Report.active) {
      currF16E = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: false });
    }
    try {
      const timeRun = async (eng, c, maxTokens) => {
        const t0 = performance.now();
        let firstAt = 0;
        const r = await eng.generate({
          messages: c.messages,
          maxTokens,
          temperature: 0,
          ignoreEos: true,
          onToken: () => { if (!firstAt) firstAt = performance.now(); },
        });
        const totalMs = performance.now() - t0;
        const ttftMs = (firstAt || performance.now()) - t0;
        return {
          totalMs,
          ttftMs,
          decodeMs: totalMs - ttftMs,
          decodeTps: r.stats.decodeTokensPerSec,
        };
      };
      // Warmup
      await timeRun(origE, c500, 24);
      await timeRun(currE, c500, 24);
      if (currF16E) await timeRun(currF16E, c500, 24);

      const steadyOrig = [], steadyCurr = [], steadyF16 = [];
      for (let i = 0; i < rounds; i++) {
        const pair = i % 2 === 0
          ? [["orig", origE, steadyOrig], ["curr", currE, steadyCurr], ...(currF16E ? [["f16", currF16E, steadyF16]] : [])]
          : [...(currF16E ? [["f16", currF16E, steadyF16]] : []), ["curr", currE, steadyCurr], ["orig", origE, steadyOrig]];
        for (const [, eng, bucket] of pair) {
          bucket.push(await timeRun(eng, c500, 24));
        }
      }
      origE.unload();
      currE.unload();
      currF16E?.unload();

      // Across-growth paired benchmark: fresh engines each round so curr actually grows 128 -> 256 -> 512!
      const growOrig = [], growCurr = [];
      const growRounds = Math.min(rounds, 3);
      const cShort = expandCase(devCases.find((c) => c.name === "short-capital"));
      const runFreshGrowth = async (mod, lArgs) => {
        const eng = await mod.load({ ...lArgs, cacheWeights: false, contextLength: 4096, reuseKv: false });
        try {
          const t0 = performance.now();
          await eng.generate({ messages: cShort.messages, maxTokens: 12, temperature: 0, ignoreEos: true });
          await eng.generate({ messages: c256.messages, maxTokens: 20, temperature: 0, ignoreEos: true });
          await eng.generate({ messages: c500.messages, maxTokens: 20, temperature: 0, ignoreEos: true });
          return performance.now() - t0;
        } finally {
          eng.unload();
        }
      };
      // 1 warmup pair
      await runFreshGrowth(origPulse, origLoadArgs);
      await runFreshGrowth(pulse, loadArgs);
      for (let i = 0; i < growRounds; i++) {
        if (i % 2 === 0) {
          growOrig.push(await runFreshGrowth(origPulse, origLoadArgs));
          growCurr.push(await runFreshGrowth(pulse, loadArgs));
        } else {
          growCurr.push(await runFreshGrowth(pulse, loadArgs));
          growOrig.push(await runFreshGrowth(origPulse, origLoadArgs));
        }
      }

      const sOrig = summarizeNumbers(steadyOrig.map((x) => x.totalMs));
      const sCurr = summarizeNumbers(steadyCurr.map((x) => x.totalMs));
      const sOrigTtft = summarizeNumbers(steadyOrig.map((x) => x.ttftMs));
      const sCurrTtft = summarizeNumbers(steadyCurr.map((x) => x.ttftMs));
      const sOrigDec = summarizeNumbers(steadyOrig.map((x) => x.decodeTps));
      const sCurrDec = summarizeNumbers(steadyCurr.map((x) => x.decodeTps));
      const gOrig = summarizeNumbers(growOrig);
      const gCurr = summarizeNumbers(growCurr);
      const steadyRatio = +(sCurr.median / sOrig.median).toFixed(4);
      const growRatio = +(gCurr.median / gOrig.median).toFixed(4);
      const f16Summary = steadyF16.length ? {
        totalMs: summarizeNumbers(steadyF16.map((x) => x.totalMs)),
        ttftMs: summarizeNumbers(steadyF16.map((x) => x.ttftMs)),
        decodeTps: summarizeNumbers(steadyF16.map((x) => x.decodeTps)),
        ratioVsOrig: +(summarizeNumbers(steadyF16.map((x) => x.totalMs)).median / sOrig.median).toFixed(4),
      } : null;

      speed = {
        steady500: { orig: sOrig, curr: sCurr, ratio: steadyRatio, origTtft: sOrigTtft, currTtft: sCurrTtft, origDecodeTps: sOrigDec, currDecodeTps: sCurrDec },
        acrossGrowth: { orig: gOrig, curr: gCurr, ratio: growRatio },
        worstRatio: +Math.max(steadyRatio, growRatio).toFixed(4),
        f16Steady500: f16Summary,
      };
    } finally {
      try { origE.unload(); } catch {}
      try { currE.unload(); } catch {}
      try { currF16E?.unload(); } catch {}
    }
  }

  // ---- E. All MUST KEEP WORKING feature checks ----
  const features = {};
  const featureDetails = {};
  const runFeature = async (name, fn) => {
    try {
      const res = await fn();
      if (typeof res === "boolean") features[name] = res;
      else {
        features[name] = Boolean(res?.ok);
        featureDetails[name] = res;
      }
    } catch (e) {
      features[name] = false;
      featureDetails[name] = { error: e?.message || String(e) };
    }
  };

  // 1. KV reuse between turns across growth
  await runFeature("kv-reuse-turns", async () => {
    const c = devCases.find((x) => x.name === "multi-turn-grow");
    const base = baseline.cases[c.name];
    const e = await pulse.load({ ...baseLoad, reuseKv: true });
    try {
      const r = await runPromptCase(e, c);
      const t2Reuse = r.turns[1].reusedTokens > 0;
      const t3Reuse = r.turns[2].reusedTokens > r.turns[1].reusedTokens;
      const exact = r.turns.every((t, i) => t.text === base.turns[i].text && t.ids.join(",") === base.turns[i].ids.join(","));
      return { ok: t2Reuse && t3Reuse && exact, reused: r.turns.map((t) => t.reusedTokens), exact };
    } finally {
      e.unload();
    }
  });

  // 2. Saved chats (kv.ts): save > initial capacity, verify current "f32-v1" format & byte-for-byte
  // compatibility with the original engine, and restore on a fresh engine (must grow before restore).
  await runFeature("saved-kv-current-format", async () => {
    await pulse.clearSavedKv();
    const c = expandCase(devCases.find((x) => x.name === "mid-decode-256"));
    const base = baseline.cases["mid-decode-256"];
    const readCachedEntry = async () => {
      const cache = await caches.open("plasma-pulse-kv");
      const idxRes = await cache.match("/.pulse-kv/index");
      const entries = idxRes ? await idxRes.json() : [];
      const entry = entries[entries.length - 1];
      if (!entry) return null;
      const payload = new Uint8Array(await (await cache.match(entry.key)).arrayBuffer());
      const tag = JSON.parse(entry.model)[0];
      return { entry, tag, payload };
    };

    let origPayload = null;
    if (origEngineUrl) {
      const origPulse = await import(origEngineUrl);
      const eo = await origPulse.load({ ...origLoadArgs, cacheWeights: false, contextLength: 4096, reuseKv: true, saveKv: true });
      try {
        await eo.generate({ messages: c.messages, maxTokens: c.maxTokens, temperature: 0 });
        await eo.kvSaved();
        origPayload = (await readCachedEntry())?.payload ?? null;
      } finally {
        eo.unload();
        await pulse.clearSavedKv();
      }
    }

    const e1 = await pulse.load({ ...baseLoad, reuseKv: true, saveKv: true });
    let savedBytes = 0, formatTag = null, matchesOrigFormatBytes = true;
    try {
      await e1.generate({ messages: c.messages, maxTokens: c.maxTokens, temperature: 0 });
      await e1.kvSaved();
      savedBytes = await pulse.savedKvBytes();
      const saved = await readCachedEntry();
      formatTag = saved?.tag ?? null;
      if (origPayload && saved?.payload) {
        matchesOrigFormatBytes = saved.payload.length === origPayload.length &&
          saved.payload.every((b, i) => b === origPayload[i]);
      } else if (origEngineUrl) {
        matchesOrigFormatBytes = false;
      }
    } finally {
      e1.unload();
    }
    const e2 = await pulse.load({ ...baseLoad, reuseKv: true, saveKv: true });
    try {
      const r2 = await e2.generate({ messages: c.messages, maxTokens: c.maxTokens, temperature: 0 });
      const exact = r2.text === base.text && Array.from(r2.ids).join(",") === base.ids.join(",");
      return {
        ok: savedBytes > 0 && formatTag === "f32-v1" && matchesOrigFormatBytes && r2.stats.reusedTokens >= base.promptLen - 1 && exact,
        savedBytes,
        formatTag,
        matchesOrigFormatBytes,
        reused: r2.stats.reusedTokens,
        exact,
      };
    } finally {
      e2.unload();
      await pulse.clearSavedKv();
    }
  });

  // 3. Saved chats f32 <-> f16 rule (clean isolation: f32 miss on f16, f16 miss on f32, f16 reload reuses & half disk bytes)
  await runFeature("saved-kv-f32-f16-rule", async () => {
    if (!f16Report.active) return { ok: false, reason: "f16Kv not active" };
    await pulse.clearSavedKv();
    const c = expandCase(devCases.find((x) => x.name === "mid-decode-256"));
    const base = baseline.cases["mid-decode-256"];

    // Save f32 snapshot
    const eF32a = await pulse.load({ ...baseLoad, f16Kv: false, reuseKv: true, saveKv: true });
    let f32Bytes = 0;
    try {
      await eF32a.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
      await eF32a.kvSaved();
      f32Bytes = await pulse.savedKvBytes();
    } finally { eF32a.unload(); }

    // Open with f16Kv: true -> must be clean miss (reusedTokens === 0), no error, saves f16
    const eF16a = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: true, saveKv: true });
    let f16MissOnF32 = false;
    try {
      const r = await eF16a.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
      await eF16a.kvSaved();
      f16MissOnF32 = r.stats.reusedTokens === 0 && r.ids.length === 16;
    } finally { eF16a.unload(); }

    // Reopen with f16Kv: true -> must reuse f16 snapshot
    const eF16b = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: true, saveKv: true });
    let f16Hit = false;
    try {
      const r = await eF16b.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
      f16Hit = r.stats.reusedTokens >= base.promptLen - 1;
    } finally { eF16b.unload(); }

    // Clear and save ONLY f16, check disk bytes ~ half of f32, then open with f16Kv: false -> clean miss
    await pulse.clearSavedKv();
    const eF16c = await pulse.load({ ...baseLoad, f16Kv: true, reuseKv: true, saveKv: true });
    let f16Bytes = 0;
    try {
      await eF16c.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
      await eF16c.kvSaved();
      f16Bytes = await pulse.savedKvBytes();
    } finally { eF16c.unload(); }

    const eF32b = await pulse.load({ ...baseLoad, f16Kv: false, reuseKv: true, saveKv: true });
    let f32MissOnF16 = false;
    try {
      const r = await eF32b.generate({ messages: c.messages, maxTokens: 16, temperature: 0 });
      f32MissOnF16 = r.stats.reusedTokens === 0 && Array.from(r.ids).join(",") === base.ids.slice(0, 16).join(",");
    } finally {
      eF32b.unload();
      await pulse.clearSavedKv();
    }
    const ratio = f32Bytes > 0 ? +(f16Bytes / f32Bytes).toFixed(3) : 0;
    return { ok: f16MissOnF32 && f16Hit && f32MissOnF16 && ratio > 0.45 && ratio < 0.55, f32Bytes, f16Bytes, ratio, f16MissOnF32, f16Hit, f32MissOnF16 };
  });

  // 4. Abort in the middle of a prompt
  await runFeature("abort-mid-prompt", async () => {
    const e = await pulse.load({ ...baseLoad, reuseKv: true });
    try {
      const longCase = expandCase(devCases.find((x) => x.name === "long-jump-1500"));
      const shortCase = devCases.find((x) => x.name === "short-capital");
      const baseShort = baseline.cases["short-capital"];
      const ac = new AbortController();
      setTimeout(() => ac.abort(), 80);
      const aborted = await e.generate({ messages: longCase.messages, maxTokens: 20, temperature: 0, signal: ac.signal });
      const after = await e.generate({ messages: shortCase.messages, maxTokens: shortCase.maxTokens, temperature: 0 });
      const exactAfter = after.text === baseShort.text && Array.from(after.ids).join(",") === baseShort.ids.join(",");
      return { ok: aborted.finishReason === "abort" && exactAfter, finishReason: aborted.finishReason, exactAfter };
    } finally {
      e.unload();
    }
  });

  // 5. Context limit error
  await runFeature("context-limit-error", async () => {
    const e = await pulse.load({ ...loadArgs, cacheWeights: false, contextLength: 256, reuseKv: true });
    try {
      const big = expandCase(devCases.find((x) => x.name === "chat-500"));
      const med = expandCase(devCases.find((x) => x.name === "mid-decode-128"));
      const short = devCases.find((x) => x.name === "short-capital");
      const baseShort = baseline.cases["short-capital"];
      let promptErr = false, completionErr = false;
      try {
        await e.generate({ messages: big.messages, maxTokens: 8, temperature: 0 });
      } catch (err) {
        promptErr = err instanceof RangeError && /context limit/i.test(err.message);
      }
      try {
        await e.generate({ messages: med.messages, maxTokens: 200, temperature: 0 });
      } catch (err) {
        completionErr = err instanceof RangeError && /context limit/i.test(err.message);
      }
      const after = await e.generate({ messages: short.messages, maxTokens: short.maxTokens, temperature: 0 });
      const exactAfter = after.text === baseShort.text && Array.from(after.ids).join(",") === baseShort.ids.join(",");
      return { ok: promptErr && completionErr && exactAfter, promptErr, completionErr, exactAfter };
    } finally {
      e.unload();
    }
  });

  // 6. Long prompt jumping past several growth sizes at once
  await runFeature("long-prompt-multi-jump", async () => {
    if (!longJumpInfo) return { ok: false, reason: "no longJumpInfo" };
    // Must start small (<= 6 MiB KV) and jump to ~48 MiB KV (2048 cap) in a single growth (48 buffers, not 3*48)
    const startedSmall = longJumpInfo.beforeKvMib <= 6.5;
    const endedAt2048 = longJumpInfo.afterKvMib >= 40 && longJumpInfo.afterKvMib <= 52;
    const singleJump = longJumpInfo.createdCount >= 48 && longJumpInfo.createdCount <= 52 && longJumpInfo.destroyedCount >= 48;
    const eq = equivResults.find((x) => x.name === "long-jump-1500");
    return { ok: startedSmall && endedAt2048 && singleJump && Boolean(eq?.ok), ...longJumpInfo };
  });

  // 7. Several models loaded together
  await runFeature("multiple-models-loaded", async () => {
    const eA = await pulse.load({ ...baseLoad, reuseKv: true });
    const devA = tracker.lastDevice;
    const eB = await pulse.load({ ...baseLoad, reuseKv: true });
    const devB = tracker.lastDevice;
    try {
      const cShort = devCases.find((x) => x.name === "short-capital");
      const c500 = expandCase(devCases.find((x) => x.name === "chat-500"));
      const rA1 = await eA.generate({ messages: cShort.messages, maxTokens: cShort.maxTokens, temperature: 0 });
      const rB1 = await eB.generate({ messages: c500.messages, maxTokens: c500.maxTokens, temperature: 0 });
      const statsA = tracker.deviceStats(devA);
      const statsB = tracker.deviceStats(devB);
      eB.unload();
      const statsBAfter = tracker.deviceStats(devB);
      const rA2 = await eA.generate({ messages: cShort.messages, maxTokens: cShort.maxTokens, temperature: 0 });
      const baseShort = baseline.cases["short-capital"];
      const base500 = baseline.cases["chat-500"];
      const exactA = rA1.text === baseShort.text && rA2.text === baseShort.text;
      const exactB = rB1.text === base500.text;
      const bFreed = statsBAfter.liveBuffers === 0 && statsBAfter.liveBytes === 0;
      const independentSize = statsB.storageBytes >= statsA.storageBytes;
      return {
        ok: exactA && exactB && bFreed && independentSize,
        aKvMib: kvMib(statsA.storageBytes),
        bKvMib: kvMib(statsB.storageBytes),
        bFreed,
        exactA,
        exactB,
      };
    } finally {
      try { eB.unload(); } catch {}
      try { eA.unload(); } catch {}
    }
  });

  // 8. Web Worker mode
  await runFeature("web-worker-mode", async () => {
    if (!hasPackagesDist) return { ok: false, reason: "packages/pulse/dist not built" };
    const { Pulse } = await import("/repo/packages/pulse/dist/index.js");
    const assets = {
      wasm: new URL(loadArgs.wasmUrl, location.href).href,
      tokenizer: new URL(loadArgs.tokenizerUrl, location.href).href,
      kernels: new URL(loadArgs.kernelsUrl, location.href).href,
    };
    const modelHref = new URL(loadArgs.modelUrl, location.href).href;
    const cShort = devCases.find((x) => x.name === "short-capital");
    const c500 = expandCase(devCases.find((x) => x.name === "chat-500"));
    const ai = await Pulse.load(modelHref, { worker: true, tiedOutput: true, contextLength: 4096, assets });
    let f16WorkerOk = true;
    try {
      const loadBytes = ai.info().gpuBytes;
      const r1 = await ai.generate(cShort.messages, { maxTokens: cShort.maxTokens, temperature: 0 });
      const r2 = await ai.generate(c500.messages, { maxTokens: c500.maxTokens, temperature: 0 });
      const after500Bytes = ai.info().gpuBytes;
      const exact = r1.text === baseline.cases["short-capital"].text && r2.text === baseline.cases["chat-500"].text;
      const grewIfSmall = loadBytes >= baseline.origInfoGpuBytes - 32 * MIB || after500Bytes > loadBytes;
      ai.dispose();
      if (f16Report.active) {
        const ai16 = await Pulse.load(modelHref, { worker: true, tiedOutput: true, contextLength: 4096, f16Kv: true, assets });
        try {
          const r16 = await ai16.generate(c500.messages, { maxTokens: 16, temperature: 0 });
          const info16 = ai16.info();
          f16WorkerOk = info16.f16Kv === true && info16.gpuBytes < after500Bytes && r16.text.length > 0;
        } finally { ai16.dispose(); }
      }
      return { ok: exact && grewIfSmall && f16WorkerOk, loadBytes, after500Bytes, grewIfSmall, f16WorkerOk, exact };
    } finally {
      ai.dispose();
    }
  });

  // 9. Dispose freeing every old buffer (and zero leaked buffers during growth)
  await runFeature("dispose-frees-all", async () => {
    tracker.resetCounters();
    const e = await pulse.load({ ...baseLoad, reuseKv: true });
    const loadBuffers = tracker.liveBuffers;
    try {
      const c = devCases.find((x) => x.name === "multi-turn-grow");
      await runPromptCase(e, c);
      const afterGrowBuffers = tracker.liveBuffers;
      e.unload();
      const leakedOnUnload = tracker.leakedBeforeDeviceDestroy;
      const afterUnloadBuffers = tracker.liveBuffers;
      const afterUnloadBytes = tracker.liveBytes;
      // Allow at most +2 staging buffers allocated on demand during generate/logits, never +48 leaked KV buffers!
      const noGrowthLeak = afterGrowBuffers <= loadBuffers + 4;
      return {
        ok: noGrowthLeak && leakedOnUnload === 0 && afterUnloadBuffers === 0 && afterUnloadBytes === 0,
        loadBuffers,
        afterGrowBuffers,
        leakedOnUnload,
        afterUnloadBuffers,
        afterUnloadBytes,
      };
    } finally {
      try { e.unload(); } catch {}
    }
  });

  // 10. Failed GPU allocation during growth leaves current chat usable with clear error
  await runFeature("oom-growth-recovery", async () => {
    let lostError = null;
    const e = await pulse.load({ ...baseLoad, reuseKv: true, onDeviceLost: (err) => { lostError = err; } });
    try {
      const cMulti = devCases.find((x) => x.name === "multi-turn-grow");
      const baseMulti = baseline.cases["multi-turn-grow"];
      // Turn 1 (~90 tokens) + Turn 2 (~240 tokens -> grows to 256)
      const hist = [cMulti.turns[0], cMulti.turns[1]];
      const r1 = await e.generate({ messages: hist.map((m) => ({ ...m })), maxTokens: cMulti.maxTokens, temperature: 0 });
      hist.push({ role: "assistant", content: r1.text }, cMulti.turns[2]);
      const r2 = await e.generate({ messages: hist.map((m) => ({ ...m })), maxTokens: cMulti.maxTokens, temperature: 0 });
      hist.push({ role: "assistant", content: r2.text });

      const c1500 = expandCase(devCases.find((x) => x.name === "long-jump-1500"));
      const beforeBuffers = tracker.liveBuffers;
      const beforeBytes = tracker.liveBytes;
      const results = [];

      for (const mode of ["invalid-usage", "throw"]) {
        tracker.failureRule = {
          match: (desc) => Boolean(desc.usage & GPUBufferUsage.STORAGE) && desc.size >= 512 * 256,
          atHit: 5, // fail after 4 buffers are already allocated to verify partial cleanup!
          hits: 0,
          triggered: false,
          mode,
        };
        let errMsg = null;
        try {
          await e.generate({ messages: c1500.messages, maxTokens: 8, temperature: 0 });
        } catch (err) {
          errMsg = err?.message || String(err);
        } finally {
          const triggered = tracker.failureRule.triggered;
          tracker.failureRule = null;
          results.push({
            mode,
            triggered,
            errMsg,
            cleanBuffers: tracker.liveBuffers === beforeBuffers,
            cleanBytes: tracker.liveBytes === beforeBytes,
          });
        }
      }

      // Now verify the current chat is STILL usable AND still reuses its KV prefix!
      const followup = [...hist.slice(0, 3), cMulti.turns[2]]; // re-ask Turn 2 (fits in existing 256 cap, reuses Turn 1!)
      const rAfter = await e.generate({ messages: followup.map((m) => ({ ...m })), maxTokens: cMulti.maxTokens, temperature: 0 });
      const exactAfter = rAfter.text === baseMulti.turns[1].text && Array.from(rAfter.ids).join(",") === baseMulti.turns[1].ids.join(",");
      const allTriggeredAndClean = results.every((x) => x.triggered && x.errMsg && /memory|kv|alloc/i.test(x.errMsg) && x.cleanBuffers && x.cleanBytes);
      return {
        ok: !lostError && allTriggeredAndClean && exactAfter && rAfter.stats.reusedTokens > 0,
        lostError: lostError?.message ?? null,
        results,
        exactAfter,
        reusedAfter: rAfter.stats.reusedTokens,
      };
    } finally {
      tracker.failureRule = null;
      e.unload();
    }
  });

  // 11. Mid-decode growth (128 and 256 boundaries)
  await runFeature("mid-decode-growth", async () => {
    const g128 = growths.find((x) => x.label === "mid-decode-128");
    const g256 = growths.find((x) => x.label === "mid-decode-256");
    const eq128 = equivResults.find((x) => x.name === "mid-decode-128");
    const eq256 = equivResults.find((x) => x.name === "mid-decode-256");
    const grew128 = g128 && g128.afterKvMib > g128.beforeKvMib && g128.createdCount >= 48;
    const grew256 = g256 && g256.afterKvMib >= 11.0 && g256.afterKvMib > g256.beforeKvMib && g256.createdCount >= 48;
    return { ok: Boolean(grew128 && grew256 && eq128?.ok && eq256?.ok), g128, g256 };
  });

  // 12. Automatic fallback to f32 when shader-f16 is absent
  await runFeature("f16-fallback-no-shader-f16", async () => {
    const origReq = navigator.gpu.requestAdapter.bind(navigator.gpu);
    navigator.gpu.requestAdapter = async (...args) => {
      const adapter = await origReq(...args);
      if (!adapter) return adapter;
      const fakeFeatures = new Set([...adapter.features].filter((f) => f !== "shader-f16"));
      return new Proxy(adapter, {
        get(target, prop) {
          if (prop === "features") return fakeFeatures;
          if (prop === "requestDevice") {
            return (desc = {}) => {
              if (desc.requiredFeatures?.includes("shader-f16")) {
                return Promise.reject(new TypeError("shader-f16 unsupported"));
              }
              return target.requestDevice(desc);
            };
          }
          const v = Reflect.get(target, prop, target);
          return typeof v === "function" ? v.bind(target) : v;
        },
      });
    };
    let e;
    try {
      e = await pulse.load({ ...loadArgs, cacheWeights: false, contextLength: 512, f16Kv: true });
      const info = e.info();
      const c = devCases.find((x) => x.name === "short-capital");
      const r = await e.generate({ messages: c.messages, maxTokens: c.maxTokens, temperature: 0 });
      const base = baseline.cases["short-capital"];
      const exact = r.text === base.text && Array.from(r.ids).join(",") === base.ids.join(",");
      return { ok: info.f16Kv === false && exact, f16Kv: info.f16Kv, exact };
    } finally {
      navigator.gpu.requestAdapter = origReq;
      e?.unload();
    }
  });

  return {
    memory,
    growths,
    equivResults,
    f16: f16Report,
    speed,
    features,
    featureDetails,
    violations,
  };
}

function checkEquiv(actual, expected) {
  const failures = [];
  if (!expected) return { name: actual.name, ok: false, failures: ["missing baseline"] };
  if (actual.multiTurn) {
    if (actual.turns.length !== expected.turns.length) {
      failures.push(`turn count ${actual.turns.length} != ${expected.turns.length}`);
    } else {
      for (let i = 0; i < actual.turns.length; i++) {
        const a = actual.turns[i], b = expected.turns[i];
        if (a.ids.join(",") !== b.ids.join(",")) failures.push(`turn ${i + 1} ids differ`);
        if (a.text !== b.text) failures.push(`turn ${i + 1} text differs`);
      }
    }
    return { name: actual.name, ok: failures.length === 0, failures };
  }
  if (actual.ids.join(",") !== expected.ids.join(",")) failures.push(`ids differ: got [${actual.ids.slice(0, 6)}] vs [${expected.ids.slice(0, 6)}]`);
  if (actual.text !== expected.text) failures.push(`text differs`);
  let top64MaxDiff = null, bitExact = null;
  if (expected.top64 && actual._fullLogits) {
    top64MaxDiff = compareTopLogits(expected.top64, actual._fullLogits);
    bitExact = actual.logitsSha256 === expected.logitsSha256;
    if (!(top64MaxDiff <= 1e-5)) failures.push(`top64 logit maxAbsDiff ${top64MaxDiff} > 1e-5`);
  }
  return { name: actual.name, ok: failures.length === 0, failures, top64MaxDiff, bitExact };
}

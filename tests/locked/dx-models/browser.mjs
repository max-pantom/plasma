// Functions serialized by Playwright. Each batch owns its own GPU device.
export async function checkHeaders(jobs) {
  const { checkModel } = await import("/candidate/pulse-wasm/js/pulse.ts");
  const results = [];
  for (const [index, [, , name, size]] of jobs.entries()) {
    const data = new Uint8Array(await (await fetch("/header/" + index)).arrayBuffer());
    async function check(bytes, length) {
      const modelUrl = new File([bytes, new Uint8Array(8388608 - bytes.length)], name);
      Object.defineProperty(modelUrl, "size", { value: length });
      return checkModel({ modelUrl, wasmUrl: "/candidate.wasm", kernelsUrl: "/candidate/vein/kernels/manifest.json" });
    }
    const r = await check(data, size);
    if (!r.ok && r.reason !== "unsupported-model") throw Error(r.detail);
    results.push(r.ok);
    if (index === 0 || index === 1) {
      if ((await check(data, 10000000)).ok) throw Error("accepted truncated model");
      const token = new TextEncoder().encode("token_embd.weight");
      let at = data.length - token.length;
      while (at > 0 && !token.every((x, k) => data[at + k] === x)) at--;
      const invalid = data.slice();
      const view = new DataView(invalid.buffer);
      const dims = at + token.length;
      if (at === 0 || view.getUint32(dims, true) !== 2) throw Error("embedding descriptor missing");
      view.setUint32(dims + 20, 13, true); // unsupported Q5_K
      if ((await check(invalid, size)).ok) throw Error("unsupported tensor");
      data[0] = 0;
      if ((await check(data, size)).ok) throw Error("accepted bad magic");
    }
  }
  return results;
}

export async function regression({ cases, corrupt }) {
  const modelUrl = document.querySelector("input").files[0];
  const engines = [];
  for (const root of ["base", "candidate"]) {
    const { load } = await import("/" + root + "/pulse-wasm/js/pulse.ts");
    engines.push(
      await load({ modelUrl, wasmUrl: "/" + root + ".wasm", kernelsUrl: "/" + root + "/vein/kernels/manifest.json" }),
    );
  }
  const output = (r) => [Array.from(r.promptIds), Array.from(r.ids), r.text, r.finishReason];
  const samples = [];
  for (const engine of engines) {
    const rows = [];
    for (const c of cases) {
      for (const temperature of [0, 0.8]) {
        const stream = [];
        const result = await engine.generate({
          messages: c.messages,
          maxTokens: c.maxTokens,
          ignoreEos: c.ignoreEos,
          temperature,
          seed: 1234,
          topP: 0.9,
          onToken: (t) => stream.push([t.id, t.text]),
        });
        rows.push([output(result), stream]);
      }
    }
    samples.push(JSON.stringify(rows));
  }
  if (corrupt) samples[1] = samples[1].slice(0, -1);
  if (samples[0] !== samples[1]) throw Error("legacy output mismatch");
  for (const e of engines) await e.unload();
  return samples[0];
}

export async function speed() {
  const modelUrl = document.querySelector("input").files[0];
  const engines = [];
  for (const root of ["base", "candidate"]) {
    const { load } = await import("/" + root + "/pulse-wasm/js/pulse.ts");
    engines.push(
      await load({ modelUrl, wasmUrl: "/" + root + ".wasm", kernelsUrl: "/" + root + "/vein/kernels/manifest.json" }),
    );
  }
  const runs = [];
  for (let i = 0; i < 12; i++) {
    const promptIds = Uint32Array.from({ length: 512 }, (_, j) => 1000 + i + j);
    const pair = [];
    for (const k of i % 2 ? [1, 0] : [0, 1]) {
      const times = [];
      for (let j = 0; j < 2; j++) {
        const start = performance.now();
        let first;
        const r = await engines[k].generate({
          promptIds,
          temperature: 0,
          ignoreEos: true,
          maxTokens: 32,
          onToken: () => {
            first ??= performance.now();
          },
        });
        if (r.ids.length !== 32 || (!j && r.stats.reusedTokens !== 0) || (j && r.stats.reusedTokens < 384))
          throw Error("wrong KV workload");
        times.push(first - start, (performance.now() - first) / 31, Array.from(r.ids).join(","));
      }
      pair[k] = times;
    }
    if (pair[0][2] !== pair[1][2] || pair[0][5] !== pair[1][5]) throw Error("speed output mismatch");
    if (i) runs.push(pair.map((t) => [t[0], t[1], t[3]]));
  }
  for (const e of engines) await e.unload();
  return runs;
}

export async function verify({ variant, cases, tol }) {
  const { load, checkModel } = await import("/candidate/pulse-wasm/js/pulse.ts");
  const opts = {
    modelUrl: document.querySelector("input").files[0],
    wasmUrl: "/candidate.wasm",
    kernelsUrl: "/candidate/vein/kernels/manifest.json",
    bindingLimit: 128 * 1024 * 1024,
    tiedOutput: variant !== "separate",
  };
  const check = await checkModel(opts);
  if (!check.ok) {
    if (check.reason !== "unsupported-model") throw Error(check.detail);
    return { unsupported: check.detail };
  }
  const e = await load(opts);
  const metrics = [];
  for (const c of cases) {
    const args = { messages: c.messages, temperature: 0, maxTokens: c.maxTokens, ignoreEos: c.ignoreEos };
    const stream = [];
    const r = await e.generate({ ...args, onToken: (t) => stream.push(t) });
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    if (
      !same(r.promptIds, c.promptIds) ||
      !same(
        r.ids,
        stream.map((x) => x.id),
      ) ||
      r.text !== stream.map((x) => x.text).join("") ||
      r.finishReason !== c.ref.finishReason
    )
      throw Error("chat, stream or termination mismatch");
    const again = await e.generate({ ...args, messages: undefined, promptIds: r.promptIds });
    if (!same(r.ids, again.ids) || r.text !== again.text || again.stats.reusedTokens === 0)
      throw Error("KV replay mismatch");
    const want = c.ref.ids.slice();
    if (c.ref.finishReason === "stop") want.pop();
    let base = 0,
      got = r.ids,
      ties = 0;
    while (base < want.length || got.length) {
      let i = 0;
      while (i < got.length && got[i] === want[base + i]) i++;
      base += i;
      if (base === want.length && i === got.length) break;
      if (i === got.length || base >= want.length) throw Error("length mismatch");
      const top = c.ref.top[base],
        match = top.find(([id]) => id === got[i]);
      if (!match || !(top[0][1] - match[1] <= tol.greedy.maxRegret) || ++ties > tol.greedy.maxTiesPerPrompt)
        throw Error("greedy reference mismatch at step " + base);
      base++;
      if (base === want.length) break;
      got = (
        await e.generate({
          promptIds: Uint32Array.from([...c.promptIds, ...want.slice(0, base)]),
          temperature: 0,
          maxTokens: c.maxTokens - base,
          ignoreEos: c.ignoreEos,
        })
      ).ids;
    }
    const a = await e.logits(r.promptIds);
    const b = new Float32Array(await (await fetch("/reference/" + variant + "/" + c.name + ".f32")).arrayBuffer());
    if (a.length !== b.length || b.length !== 151936) throw Error("vocabulary mismatch");
    const top = Array.from(b.keys())
      .sort((x, y) => b[y] - b[x])
      .slice(0, 50);
    const max = Math.max(...top.map((i) => Math.abs(a[i] - b[i])));
    const mean = (v) => v.reduce((s, x) => s + x, 0) / v.length;
    const ma = mean(a),
      mb = mean(b);
    let err = 0,
      xx = 0,
      yy = 0,
      xy = 0;
    for (let i = 0; i < a.length; i++) {
      err += (a[i] - b[i]) ** 2;
      const x = a[i] - ma,
        y = b[i] - mb;
      xx += x * x;
      yy += y * y;
      xy += x * y;
    }
    const rmse = Math.sqrt(err / a.length),
      corr = xy / Math.sqrt(xx * yy);
    if (!(
      max <= tol.logits.top50MaxAbsDiff &&
      rmse <= tol.logits.rmseAllVocab &&
      corr >= tol.logits.minPearsonAllVocab
    ))
      throw Error("logits outside tolerance " + JSON.stringify({ max, rmse, corr }));
    metrics.push({ max, rmse, corr, ties });
  }
  await e.unload();
  return { metrics };
}

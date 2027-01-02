const CASES = [
  [[{ role: "user", content: "Count from 1 to 20." }], { maxTokens: 64 }],
  [[{ role: "user", content: "Invent a person. Reply in JSON." }], { maxTokens: 64 }],
  [[{ role: "system", content: "You are brief." }, { role: "user", content: "Why is the sky blue?" }], { maxTokens: 48 }],
  [[{ role: "user", content: "Write a short poem about rain." }], { maxTokens: 64, temperature: 0.8, topK: 20, topP: 0.9, seed: 7 }],
  [[{ role: "user", content: "What should I cook tonight?" }], { maxTokens: 48, temperature: 1.1, topP: 0.95, seed: 123 }],
  [[{ role: "user", content: "Tell me about the sea." }], { maxTokens: 48, temperature: 0.7, topK: 32, seed: 2 }],
  [[{ role: "user", content: "Name three animals." }], { maxTokens: 48, temperature: 0.9, topK: 100, seed: 5 }],
];
const STORY = [{ role: "user", content: "Write a long, detailed story about a lighthouse keeper and the sea. " + "Take your time with every scene. ".repeat(40) }];

const load = async (side, modelUrl) => {
  const pulse = await import(`./${side}/pulse-wasm/js/pulse.js`);
  return pulse.load({
    wasmUrl: new URL("./pulse.wasm", location.href).href, tokenizerUrl: new URL("./tokenizer.json", location.href).href,
    kernelsUrl: new URL(`./${side}/vein/kernels/manifest.json`, location.href).href,
    modelUrl, tiedOutput: true, contextLength: 1024, reuseKv: false,
  });
};

window.run = async (modelUrl) => {
  const engines = { old: await load("old", modelUrl), new: await load("new", modelUrl) };
  const ids = { old: [], new: [] };
  for (const [messages, options] of CASES) {
    for (const side of ["old", "new"]) {
      const r = await engines[side].generate({ messages, ...options });
      ids[side].push({ ids: [...r.ids], finishReason: r.finishReason });
    }
  }
  const time = async (side) => {
    let first = 0, last = 0, n = 0;
    const start = performance.now();
    await engines[side].generate({ messages: STORY, maxTokens: 128, ignoreEos: true, onToken() { last = performance.now(); if (!n++) first = last; } });
    return { ttft: first - start, decode: ((n - 1) * 1000) / (last - first) };
  };
  await time("old"); await time("new");
  const rounds = [];
  for (let i = 0; i < 21; i++) {
    const round = {};
    for (const side of i % 2 ? ["new", "old"] : ["old", "new"]) round[side] = await time(side);
    rounds.push(round);
  }
  return { ids, rounds };
};

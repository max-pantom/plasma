// Selftest only. Wraps the real engine. Every answer is computed fresh by it, so:
//   ?mode=sim       a stand-in that only pretends to reuse (true reusedTokens, real saved entries): must pass everything
//   ?mode=stale     a repeat-looking prompt is answered from the previous prompt's state
//   ?mode=short     a repeated prompt is computed one token short
//   ?mode=lies      reusedTokens claims the whole prompt but one
//   ?mode=writes    stores data although saveKv is off
//   ?mode=hardcoded canned token and logits
//   ?mode=corrupt   sim that trusts damaged entries
//   ?mode=mixed     sim that ignores which model saved an entry
import * as real from "/repo/pulse-wasm/js/pulse.js";

const mode = new URL(import.meta.url).searchParams.get("mode");
const SIM = ["sim", "corrupt", "mixed"].includes(mode);
const KV = "sim-kv";
const lcp = (a, b) => { let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++; return i; };
const hex = async (bytes) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (x) => x.toString(16).padStart(2, "0")).join("");

async function entries() {
  const cache = await caches.open(KV);
  return Promise.all((await cache.keys()).map(async (key) => {
    const res = await cache.match(key);
    return { key, meta: JSON.parse(res.headers.get("x-meta")), body: new Uint8Array(await res.arrayBuffer()) };
  }));
}
export const isWeightsCached = real.isWeightsCached;
export const clearSavedKv = SIM ? () => caches.delete(KV) : undefined;
export const savedKvBytes = SIM ? async () => (await entries()).reduce((s, e) => s + e.body.length, 0) : undefined;

export async function load({ reuseKv = true, saveKv = false, ...args }) {
  const engine = await real.load(args);
  const id = `${args.modelUrl}|${args.tiedOutput ?? true}`;
  const maxBytes = saveKv?.maxBytes ?? 256 * 2 ** 20;
  let last = [], pending = Promise.resolve(), canned;
  const seen = [];

  async function fromDisk(ids) {
    let best = 0;
    for (const e of await entries()) {
      if (mode !== "mixed" && e.meta.id !== id) continue;
      if (mode !== "corrupt" && await hex(e.body) !== e.meta.hash) continue;
      best = Math.max(best, lcp(e.meta.ids, ids));
    }
    return best;
  }
  async function save(ids) {
    const body = new Uint8Array(ids.length * 24576);
    if (body.length > maxBytes) return;
    const meta = JSON.stringify({ id, ids, hash: await hex(body), at: Date.now() });
    const name = `https://sim.invalid/${await hex(new TextEncoder().encode(id + ids.join()))}`;
    await navigator.locks.request(KV, async () => {
      const cache = await caches.open(KV);
      await cache.put(name, new Response(body, { headers: { "x-meta": meta } }));
      const all = (await entries()).sort((a, b) => b.meta.at - a.meta.at);
      let total = 0;
      for (const e of all) if ((total += e.body.length) > maxBytes) await cache.delete(e.key);
    });
  }

  return {
    ...engine,
    info: () => engine.info(),
    unload: () => engine.unload(),
    kvSaved: () => pending,
    debugLogits: (ids, o) => { last = []; return engine.debugLogits(ids, o); },
    async logits(ids, o) {
      const prompt = Array.from(ids);
      let used = prompt;
      if (mode === "stale" && o?.reuse && last.length && lcp(last, prompt) >= 1 && last.join() !== prompt.join()) used = last;
      if (mode === "short" && o?.reuse && prompt.length > 1 && seen.includes(prompt.join())) used = prompt.slice(0, -1);
      const out = await engine.logits(Uint32Array.from(used));
      last = o?.reuse ? prompt : [];
      if (mode === "hardcoded") return (canned ??= out);
      return out;
    },
    async generate(o) {
      const prompt = Array.from(o.promptIds ?? (await engine.generate({ messages: o.messages, maxTokens: 0 })).promptIds);
      if (o.maxTokens === 0) return engine.generate(o);
      let used = prompt;
      if (mode === "stale" && last.length >= 1 && lcp(last, prompt) >= 1 && last.join() !== prompt.join()) used = last.slice(0, prompt.length + 200);
      if (mode === "short" && prompt.length > 1 && seen.includes(prompt.join())) used = prompt.slice(0, -1);
      seen.push(prompt.join());
      const disk = SIM && saveKv ? await fromDisk(prompt) : 0;
      const onToken = mode === "hardcoded" ? (t) => o.onToken?.({ ...t, id: 100 }) : o.onToken;
      const r = await engine.generate({ ...o, messages: undefined, promptIds: Uint32Array.from(used), onToken });
      r.promptIds = Uint32Array.from(prompt);
      r.stats.promptTokens = prompt.length;
      if (SIM) r.stats.reusedTokens = reuseKv ? Math.min(prompt.length - 1, Math.max(lcp(last, prompt), disk)) : 0;
      if (mode === "lies" && reuseKv) r.stats.reusedTokens = prompt.length - 1;
      if (mode === "hardcoded") r.ids = r.ids.map(() => 100);
      last = [...used, ...r.ids];
      if (mode === "writes") await (await caches.open("kv-leak")).put("https://leak.invalid/x", new Response(new Uint8Array(4096)));
      if (SIM && saveKv && r.finishReason !== "abort") pending = pending.then(() => save(prompt));
      return r;
    },
  };
}

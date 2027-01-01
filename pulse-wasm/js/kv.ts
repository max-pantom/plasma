// Pulse stores f32 or f16 K and V rows in layer order. Web Locks serialize
// LRU changes across tabs. A shared Web Lock covers the earlier GPU snapshot too,
// so an exclusive clear cannot be overtaken by an outstanding save.
import type { Capillary } from "../../vein/js/capillary.ts";

type Bytes = Uint8Array<ArrayBuffer>;
type Ids = ArrayLike<number>;

interface Entry {
  key: string;
  model: string;
  ids: number[];
  digest: string;
  bytes: number;
}

interface Job {
  ready?: Promise<boolean>;
  start?: (go: boolean) => void;
  drop?: () => void;
  work?: Promise<void>;
}

export interface SaveKvOptions { maxBytes?: number }

const NAME = "plasma-pulse-kv";
const CHUNK = 4 << 20;
export const DEFAULT_LIMIT = 256 << 20;

export function common(a: Ids, b: Ids): number {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return i;
}

export async function codeHash(binary: ArrayBuffer, sources: string[]): Promise<string> {
  const bytes = await new Blob([binary, JSON.stringify(sources)]).arrayBuffer();
  return new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)).join(".");
}

export function identity(
  url: string, size: number, etag: string | null, tied: boolean, layers: number, stride: number,
  code: string | null | undefined, kvDtype: "f32" | "f16" = "f32",
): string {
  return JSON.stringify([`${kvDtype}-v1`, url, size, etag, tied, layers, stride, code]);
}

// The index is small enough to read without loading the KV payloads. Writers
// serialize eviction and publication. Readers can use the previous index while
// a large response is streaming to disk, and treat a deleted key as a miss.
const INDEX = "/.pulse-kv/index";
const WRITE = NAME + "-write";
const encode = (entries: Entry[]) => new TextEncoder().encode(JSON.stringify(entries));
const total = (entries: Entry[]) => entries.length ? entries.reduce((s, e) => s + e.bytes, encode(entries).length) : 0;

async function index(cache: Cache): Promise<Entry[]> {
  const response = await cache.match(INDEX);
  if (!response) return [];
  const entries = await response.json().catch(() => null);
  if (!Array.isArray(entries) || !entries.every(e =>
    e && typeof e.model === "string" && Array.isArray(e.ids) && e.ids.every(Number.isSafeInteger) && typeof e.digest === "string" &&
    /^\/\.pulse-kv\/[0-9a-f-]{36}$/.test(e.key) && Number.isSafeInteger(e.bytes) && e.bytes > 0))
    return [];
  return entries;
}

export async function savedKvBytes() {
  try {
    if (!await caches.has(NAME)) return 0;
    return total(await index(await caches.open(NAME)));
  } catch { return 0; }
}

export async function clearSavedKv() {
  try {
    await navigator.locks.request(NAME, () => caches.delete(NAME));
    return true;
  } catch { return false; }
}

// Hash bounded slices so WebCrypto never has to copy the whole context in
// one task. Bind the ordered chunk digests to the model and token sequence.
async function checksum(model: string, ids: number[], data: Bytes, parts?: Blob[]): Promise<string> {
  const hash = async (bytes: Bytes) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));
  const hashes: number[][] = [];
  for (let i = 0; i < data.length; i += CHUNK) {
    const chunk = data.subarray(i, i + CHUNK);
    parts?.push(new Blob([chunk]));
    hashes.push(await hash(chunk));
  }
  return (await hash(new TextEncoder().encode(JSON.stringify([model, ids, hashes])))).join(".");
}

async function commit(entry: Entry, blob: Blob, limit: number) {
  await navigator.locks.request(WRITE, async () => {
    const cache = await caches.open(NAME);
    const entries = await index(cache);
    // A shorter save can finish after its extension in a different tab.
    if (total(entries) <= limit && entries.some(e => e.model === entry.model &&
        e.ids.length > entry.ids.length && common(e.ids, entry.ids) === entry.ids.length)) return;
    const keep = entries.filter(e => e.model !== entry.model || common(e.ids, entry.ids) < e.ids.length);
    keep.push(entry);
    while (total(keep) > limit) keep.shift();
    // Also reclaim orphaned payloads left by a closed tab or a failed put.
    const live = new Set(keep.map(e => e.key));
    for (const request of await cache.keys()) {
      const path = new URL(request.url).pathname;
      if (path !== INDEX && !live.has(path)) await cache.delete(request);
    }
    await cache.put(entry.key, new Response(blob));
    try { await cache.put(INDEX, new Response(encode(keep))); }
    catch (error) { await cache.delete(entry.key); throw error; }
  });
}

async function touch(cache: Cache, key: string) {
  await navigator.locks.request(WRITE, async () => {
    const entries = await index(cache);
    const at = entries.findIndex(e => e.key === key);
    if (at < 0 || at === entries.length - 1) return;
    entries.push(...entries.splice(at, 1));
    await cache.put(INDEX, new Response(encode(entries)));
  });
}

export function persistence(gpu: Capillary, graph: { kv: number[]; stride: number; model: string }, options: SaveKvOptions) {
  const { kv, stride, model } = graph;
  const limit = options.maxBytes ?? DEFAULT_LIMIT;
  let active: Job | undefined, waiting: Job | undefined;
  const row = stride * kv.length;

  async function restore(prompt: Ids, memory: number): Promise<number> {
    let match: Entry | undefined;
    try {
      if (!await caches.has(NAME)) return memory;
      const cache = await caches.open(NAME);
      let best = memory;
      for (const e of await index(cache)) {
        if (e.model !== model) continue;
        const n = Math.min(prompt.length - 1, common(e.ids, prompt));
        if (n > best) { best = n; match = e; }
      }
      if (!match || match.bytes !== row * match.ids.length) return memory;
      const response = await cache.match(match.key);
      if (!response) return memory;
      const data = new Uint8Array(await response.arrayBuffer());
      if (data.length !== match.bytes) return memory;
      if (await checksum(model, match.ids, data) !== match.digest) return memory;
      touch(cache, match.key).catch(() => {});
      const n = best;
      const size = n * stride;
      for (const [i, handle] of kv.entries())
        gpu.device.queue.writeBuffer(gpu.range(handle, 0, size), 0, data, i * stride * match.ids.length, size);
      return n;
    } catch {
      // A failed upload may have overwritten part of the old prefix.
      return match ? 0 : memory;
    }
  }

  async function snapshot(tokens: Uint32Array, job: Job) {
    const length = tokens.length * row;
    const device = gpu.device;
    const size = tokens.length * stride;
    // Submit before returning control to the caller. Later generations may
    // immediately overwrite every live row without waiting for map or disk.
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let stage: GPUBuffer | undefined, validation: Promise<GPUError | null> | undefined, oom: Promise<GPUError | null> | undefined;
    try {
      try {
        stage = device.createBuffer({ size: length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const encoder = device.createCommandEncoder();
        for (const [i, handle] of kv.entries())
          encoder.copyBufferToBuffer(gpu.range(handle, 0, size), 0, stage, i * size, size);
        gpu.submit(encoder);
      } finally {
        validation = device.popErrorScope();
        oom = device.popErrorScope();
      }
      // Register both slots before returning so clear waits for both. A
      // superseded copy can be destroyed without mapping or writing it.
      job.drop = () => { stage!.destroy(); job.start!(false); };
      await navigator.locks.request(NAME, { mode: "shared" }, async () => {
        if (!await job.ready) return;
        if (await validation || await oom) return;
        await stage!.mapAsync(GPUMapMode.READ);
        const data = new Uint8Array(stage!.getMappedRange());
        const ids = Array.from(tokens);
        const parts: Blob[] = [];
        const digest = await checksum(model, ids, data, parts);
        gpu.ready();
        const entry = { key: "/.pulse-kv/" + crypto.randomUUID(), model, ids, digest, bytes: length };
        if (total([entry]) > limit) return;
        const blob = new Blob(parts);
        stage!.destroy();
        await commit(entry, blob, limit);
      });
    } finally { stage?.destroy(); }
  }

  return {
    restore,
    save(tokens: Uint32Array) {
      if (tokens.length * row > Math.min(limit, gpu.limits.maxBufferSize)) return;
      waiting?.drop?.();
      const job: Job = {};
      job.ready = new Promise(resolve => { job.start = resolve; });
      if (active) waiting = job;
      else {
        active = job;
        job.start!(true);
      }
      job.work = snapshot(tokens, job).catch(() => {}).finally(() => {
        if (waiting === job) waiting = undefined;
        if (active === job) {
          active = waiting;
          waiting = undefined;
          active?.start!(true);
        }
      });
    },
    async done() {
      while (waiting || active) await (waiting ?? active)!.work;
    },
  };
}

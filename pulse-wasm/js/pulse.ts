import { createDevice } from "../../vein/js/capillary.ts";
import type { Capillary, Checkpoint, ReadMetrics } from "../../vein/js/capillary.ts";

import { common, codeHash, identity, persistence } from "./kv.ts";
import type { SaveKvOptions } from "./kv.ts";
export { clearSavedKv, savedKvBytes } from "./kv.ts";

// ---- types ----------------------------------------------------------------------------------------------------------

type Bytes = Uint8Array<ArrayBuffer>;
type Words = Uint32Array<ArrayBuffer>;
type Range = [from: number, to: number];
/** A Blob, which has a name and a date when it is a File. */
interface LocalFile extends Blob { name?: string; lastModified?: number }
type RequestHeaders = Record<string, string>;
type Call = (...args: (number | bigint)[]) => number;
type Progress = (stage: string, loaded?: number, total?: number) => void;
type CommandMode = "core" | "pick" | "logits";

/** What pulse.wasm exports (pulse-wasm/src). Pointers and lengths are u32. */
interface Wasm {
  memory: WebAssembly.Memory;
  __wasm_call_ctors?: () => void;
  blood_alloc: Call;
  blood_free: Call;
  pulse_layout: Call;
  pulse_record: Call;
  pulse_select: Call;
  pulse_position_offsets: Call;
  pulse_position: Call;
  pulse_rebind_kv: Call;
  pulse_patch: Call;
  pulse_convert: Call;
  pulse_pack: Call;
  pulse_vocab: Call;
  pulse_chat: Call;
  pulse_sample: Call;
}

interface CopyIndex { count: number; bytes: number; complete: boolean }
interface CacheWriter {
  write(bytes: Bytes): Promise<void>;
  finish(ok: boolean): boolean | Promise<boolean>;
}
type Reader = Pick<ReadableStreamDefaultReader<Bytes>, "read" | "cancel">;
type FetchedRange = { response: Response; size?: undefined; end?: undefined; etag?: undefined }
  | { response: Response; size: number; end: number; etag: string | null };

/** Yields the model file in increasing order. See wholeSource for what the fields mean. */
interface WeightSource {
  size: number;
  etag: string | null;
  expected: number;
  discarded?: number;
  cached: boolean;
  at: number;
  pause: boolean;
  next(): Promise<Bytes | null>;
  select(ranges: Range[]): Promise<void>;
  cancel(): Promise<unknown>;
  finish(ok: boolean): Promise<boolean>;
}

/** A recorded command list in WebAssembly memory. */
interface CommandList {
  ptr: number;
  words: number;
  tail: number;
  core: number;
  trace: Words;
  offsets?: number;
  offsetCount?: number;
  k?: number;
  subgroup?: number;
}

interface Tokenizer {
  count: number;
  isStop(id: number): boolean;
  chat(messages: unknown): Words;
  decode(id: number, utf8: TextDecoder): string;
}

interface Graph {
  ident: string;
  vocab: number;
  layers: number;
  context: number;
  batch: number;
  eos: number;
  tiles: number;
  selected: number;
  ids: number;
  logits: number;
  width: number;
  kv: number[];
  kvCapacity: number;
  stride: number;
  f16Kv: boolean;
  lists: CommandList[];
  tokenizer: Tokenizer | null;
  model: string;
  cached: boolean;
  cacheAvailable: boolean;
  downloadBytes: number;
}

export interface SavedCopy { url: string; tiedOutput: boolean; bytes: number; complete: boolean }

export interface CheckOptions {
  modelUrl: string | URL | LocalFile;
  tiedOutput?: boolean;
  contextLength?: number;
  f16Kv?: boolean;
  kernelsUrl?: string | URL;
  signal?: AbortSignal;
  headers?: RequestHeaders;
  wasmUrl?: string | URL;
  bindingLimit?: number;
  prefillBatchSize?: number;
}

export interface CheckResult {
  ok: boolean;
  reason: "no-webgpu" | "gpu-limits" | "storage" | "unsupported-model" | "network" | null;
  detail: string | null;
  name: string;
  contextLength: number;
  downloadBytes: number;
  gpuBytes: number;
  cachedBytes: number;
  storageFree: number | null;
  maxBufferSize: number | null;
  maxStorageBufferBindingSize: number | null;
}

export interface EngineLoadOptions extends Omit<CheckOptions, "wasmUrl"> {
  wasmUrl: string | URL;
  tokenizerUrl?: string | URL;
  onProgress?: (progress: { stage: string; loaded: number; total: number }) => void;
  onDeviceLost?: (error: Error) => void;
  subgroups?: boolean | "auto";
  f16?: boolean;
  f16Activations?: boolean;
  subgroupMatrix?: boolean;
  cacheWeights?: boolean;
  profile?: boolean;
  reuseKv?: boolean;
  saveKv?: boolean | SaveKvOptions;
}

export interface EngineMessage { role: string; content: string }

export interface EngineGenerateOptions {
  messages?: EngineMessage[];
  promptIds?: Uint32Array;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number | bigint;
  ignoreEos?: boolean;
  signal?: AbortSignal;
  onToken?: (token: { id: number; text: string }) => void;
}

type StepStats = ReadMetrics & { textMs?: number };

export interface EngineResult {
  ids: Uint32Array;
  promptIds: Uint32Array;
  text: string;
  finishReason: "stop" | "length" | "abort";
  stats: {
    reusedTokens: number;
    promptTokens: number;
    newTokens: number;
    tokenizeMs: number;
    prefillMs: number;
    ttftMs: number;
    decodeMs: number;
    decodeTokensPerSec: number;
    steps?: StepStats[];
  };
}

interface DebugOptions { trace?: boolean; batchSize?: number; decodeLast?: boolean; reuse?: boolean }
interface TracedLogits { logits: Float32Array; activations: { name: string; values: Float32Array }[] }

interface StreamOptions extends Pick<CheckOptions, "modelUrl" | "signal" | "headers"> {
  cacheWeights?: boolean;
  contextLength: number;
  prefillBatchSize: number;
  tiedOutput: boolean;
  f16Kv?: boolean;
  source?: WeightSource;
  /** Set by checkModel: fill this in from the header and stop there. */
  result?: CheckResult;
  code?: Promise<string | null>;
}

// ---- saved weights --------------------------------------------------------------------------------------------------

const CACHE = "plasma-pulse-weights-v1";
const CHUNK = 1 << 20;
const HEADER_LIMIT = 16 * CHUNK;
// Range requests of a tied load while the end of the GGUF header is unknown.
const FIRST_RANGE = 5 * CHUNK;
const NEXT_RANGE = CHUNK / 4;
const MAX_COMMANDS = 2048;
const COMMAND_WORDS = MAX_COMMANDS * 32;
const decoder = new TextDecoder();

async function fetchAsset(url: string | URL, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init);
  if (!response.ok) throw Error(`Pulse download failed for ${url} (HTTP ${response.status})`);
  return response;
}

// A tied load keeps only part of the file, under its own key. A cached copy of
// the whole file serves both variants.
function tiedKey(url: string): string {
  const key = new URL(url);
  key.searchParams.set("pulse-weights", "tied");
  return key.href;
}

export async function isWeightsCached(url: string, { tiedOutput = true }: { tiedOutput?: boolean } = {}): Promise<boolean> {
  try {
    const cache = await caches.open(CACHE);
    return Boolean(tiedOutput && complete(await cache.match(tiedKey(url))) || complete(await cache.match(url)));
  } catch { return false; }
}

export async function clearWeightsCache() {
  try { return await caches.delete(CACHE); }
  catch { return false; }
}

// Each committed index describes a contiguous prefix of the logical stream.
// Its ranges are absolute GGUF offsets (including the hole in tied models).
const PART = 16 * CHUNK;
const partKey = (key: string, i: number) => {
  const url = new URL(key);
  url.searchParams.set("pulse-chunk", i as unknown as string);
  return url.href;
};
const indexOfCopy = (response?: Response | null): CopyIndex | null => JSON.parse(response?.headers.get("x-pulse-index") ?? "null");
const complete = (response?: Response | null) => response && (indexOfCopy(response)?.complete ?? true);
const locked = <T>(url: string, fn: () => Promise<T>, signal?: AbortSignal): Promise<T> => globalThis.navigator?.locks
  ? navigator.locks.request(CACHE + url, { signal }, fn) as Promise<T> : fn();

async function removeCopy(cache: Cache, key: string): Promise<boolean> {
  const response = await cache.match(key);
  if (!response) return cache.delete(partKey(key, 0));
  await response.body?.cancel();
  const index = indexOfCopy(response);
  await cache.delete(key);
  if (index) await Promise.all(Array.from({ length: index.count + 1 }, (_, i) => cache.delete(partKey(key, i))));
  return true;
}

export async function deleteSavedModel(url: string): Promise<boolean> {
  url = new URL(url, location.href).href;
  return locked(url, async () => {
    const cache = await caches.open(CACHE);
    const copies = await Promise.all([url, tiedKey(url)].map(key => removeCopy(cache, key)));
    return copies.some(Boolean);
  });
}

export async function listSavedModels(): Promise<SavedCopy[]> {
  const cache = await globalThis.caches?.open(CACHE).catch(() => null);
  if (!cache) return [];
  const models: SavedCopy[] = [];
  for (const request of await cache.keys()) {
    const url = new URL(request.url);
    if (url.searchParams.has("pulse-chunk")) continue;
    const response = await cache.match(request);
    if (!response) continue;
    await response.body?.cancel();
    const tiedOutput = url.searchParams.get("pulse-weights") === "tied";
    if (tiedOutput) url.searchParams.delete("pulse-weights");
    const ranges = response.headers.get("x-pulse-parts");
    const bytes = indexOfCopy(response)?.bytes ?? (ranges ? ranges.split(",").reduce((n, pair) => {
      const [a, b] = pair.split("-").map(Number);
      return n + b - a;
    }, 0) : Number(response.headers.get("content-length")));
    models.push({ url: url.href, tiedOutput, bytes, complete: complete(response) as boolean });
  }
  return models;
}

function cacheWriter(cache: Cache | null, key: string, headers: HeadersInit, index: CopyIndex = { count: 0, bytes: 0, complete: false }): CacheWriter {
  const metadata = new Headers(headers);
  metadata.delete("content-length");
  metadata.set("x-pulse-write", crypto.randomUUID());
  let buffer: Bytes | undefined, used = 0;
  async function commit(done: boolean): Promise<boolean> {
    if (!cache) return false;
    try {
      if (used) {
        await cache.put(partKey(key, index.count), new Response(buffer!.subarray(0, used)));
        index.count++;
        index.bytes += used;
        used = 0;
      }
      index.complete = done;
      metadata.set("x-pulse-index", JSON.stringify(index));
      await cache.put(key, new Response(null, { headers: metadata }));
      return true;
    } catch {
      cache = null; // Quota and private browsing must not stop inference.
      return false;
    }
  }
  return {
    async write(bytes) {
      while (cache && bytes.length) {
        buffer ??= new Uint8Array(PART);
        const n = Math.min(PART - used, bytes.length);
        buffer.set(bytes.subarray(0, n), used);
        used += n;
        bytes = bytes.subarray(n);
        if (used === PART) await commit(false);
      }
    },
    finish: ok => ok ? commit(true) : false,
  };
}

function isBlob(value: unknown): value is LocalFile {
  return typeof Blob !== "undefined" && value instanceof Blob;
}

function fileSource(blob: LocalFile, tiedOutput = true): WeightSource {
  const size = blob.size;
  let offset = 0, parts: Range[], partIdx = 0;
  let end = Math.min(size, FIRST_RANGE);
  let readingHeader = true;
  return {
    size,
    etag: typeof blob.lastModified === "number" ? String(blob.lastModified) : null,
    expected: size,
    discarded: 0,
    cached: true,
    at: 0,
    pause: false,
    async next() {
      this.pause = false;
      if (readingHeader) {
        if (offset >= size) return null;
        if (offset >= end) end = Math.min(size, offset + NEXT_RANGE);
        const to = Math.min(end, offset + CHUNK);
        const buf = new Uint8Array(await blob.slice(offset, to).arrayBuffer());
        this.at = offset;
        offset += buf.length;
        this.pause = offset === end;
        return buf;
      }
      while (partIdx < parts.length) {
        const pair = parts[partIdx];
        if (offset < pair[0]) offset = pair[0];
        if (offset >= pair[1]) { partIdx++; continue; }
        const to = Math.min(pair[1], offset + CHUNK);
        const buf = new Uint8Array(await blob.slice(offset, to).arrayBuffer());
        this.at = offset;
        offset += buf.length;
        return buf;
      }
      return null;
    },
    async select(ranges) {
      readingHeader = false;
      const headerEnd = offset;
      if (!tiedOutput) ranges = [[0, size]];
      parts = [];
      for (let [from, to] of ranges) {
        from = Math.max(from, headerEnd);
        if (from >= to) continue;
        const previous = parts.at(-1);
        if (previous && from - previous[1] <= 65536) previous[1] = to;
        else parts.push([from, to]);
      }
      this.expected = headerEnd + parts.reduce((sum, [from, to]) => sum + to - from, 0);
    },
    async cancel() {},
    async finish() { return true; },
  };
}

function replayChunks(cache: Cache, key: string, hit: Response, url: string, signal?: AbortSignal, reqHeaders?: RequestHeaders): WeightSource {
  const index = indexOfCopy(hit)!;
  const headers = hit.headers;
  const size = Number(headers.get("x-pulse-size"));
  const etag = headers.get("etag");
  const save = index.complete ? null : cacheWriter(cache, key, headers, { ...index });
  let active: ReadableStreamDefaultReader<Bytes> | null | undefined, pending: Promise<Response | null | undefined> | null | undefined;
  async function* chunks(): AsyncGenerator<Bytes, undefined> {
    // Overlap one Cache Storage lookup with conversion. Read directly from
    // the response stream so a warm load never materializes a whole part.
    pending = cache.match(partKey(key, 0));
    for (let i = 0; i < index.count; i++) {
      const response = await pending;
      if (!response) {
        await removeCopy(cache, key);
        throw Error("Pulse saved chunk missing. Retry to reload the model.");
      }
      pending = i + 1 < index.count ? cache.match(partKey(key, i + 1)).catch(() => null) : null;
      active = response.body!.getReader();
      for (;;) {
        const { done, value } = await active.read();
        if (done) break;
        yield value;
      }
      active.releaseLock();
      active = null;
    }
    if (!save) return;
    let skip = index.bytes;
    for (const pair of headers.get("x-pulse-parts")!.split(",")) {
      let [from, to] = pair.split("-").map(Number);
      if (skip >= to - from) { skip -= to - from; continue; }
      from += skip;
      skip = 0;
      const range = await fetchRange(url, from, to, signal, reqHeaders);
      if (range.size !== size || range.etag !== etag) {
        await range.response.body?.cancel();
        await removeCopy(cache, key);
        throw Error("Pulse model file changed during resume. Retry to reload.");
      }
      active = range.response.body!.getReader();
      for (;;) {
        const { done, value } = await active.read();
        if (done) break;
        from += value!.length;
        if (from > to) throw Error("Pulse GGUF range overflow");
        await save.write(value!);
        yield value!;
      }
      if (from !== to) throw Error("Pulse GGUF range is truncated");
    }
  }
  const iterator = chunks();
  const source = partialSource(hit, {
    read: () => iterator.next() as ReturnType<Reader["read"]>,
    async cancel() {
      await active?.cancel();
      await (iterator.return as () => Promise<unknown>)();
      await (await pending)?.body?.cancel();
    },
  });
  source.cached = index.complete;
  source.finish = async ok => save ? save.finish(ok) : true;
  return source;
}

// A weight source yields the file in increasing order. `at` is the file offset
// of the last chunk, `size` the file length and `expected` the bytes it will
// yield in all (0 if unknown). `pause` marks a point where the header can be
// parsed before asking for more. `select` names the byte ranges still needed.
function wholeSource(response: Response, save: CacheWriter | null, cached: boolean): WeightSource {
  if (!response.body) throw Error("Pulse model response has no stream");
  const reader = response.body.getReader();
  const size = Number(response.headers.get("content-length") ?? 0);
  let end = 0;
  return {
    size, etag: response.headers.get("etag"), expected: size, cached, at: 0, pause: false,
    async next() {
      const { done, value } = await reader.read();
      if (done) return null;
      this.at = end;
      end += value.length;
      await save?.write(value);
      return value;
    },
    async select() {},
    cancel: () => reader.cancel(),
    async finish(ok) {
      reader.releaseLock();
      return Boolean(await save?.finish(ok)) || cached;
    },
  };
}

async function fetchRange(url: string, from: number, to: number, signal?: AbortSignal, reqHeaders?: RequestHeaders): Promise<FetchedRange> {
  const headers = reqHeaders ? { ...reqHeaders, Range: `bytes=${from}-${to - 1}` } : { Range: `bytes=${from}-${to - 1}` };
  const response = await fetch(url, { signal, cache: "no-store", headers });
  if (!response.ok) throw Error(`Pulse download failed for ${url} (HTTP ${response.status})`);
  if (response.status === 200) return { response };
  const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get("content-range") ?? "");
  const [first, last, size] = match ? match.slice(1).map(Number) : [];
  if (response.status !== 206 || first !== from || last !== Math.min(to, size) - 1 || !response.body) {
    await response.body?.cancel();
    throw Error(`Pulse range request for bytes ${from}-${to - 1} got an unusable reply ` +
      `(HTTP ${response.status}, Content-Range ${response.headers.get("content-range")})`);
  }
  return { response, size, end: last + 1, etag: response.headers.get("etag") };
}

// The header in small ranges, then only the tensor ranges the layout asks for.
function rangeSource(url: string, first: Extract<FetchedRange, { size: number }>, cache: Cache | null, signal?: AbortSignal, tiedOutput = true, reqHeaders?: RequestHeaders): WeightSource {
  const { size, etag } = first;
  let reader: ReadableStreamDefaultReader<Bytes> | null = first.response.body!.getReader();
  let offset = 0, end = first.end, skip = 0, parts: Range[] | undefined, save: CacheWriter | undefined;
  const header: Bytes[] = [];
  return {
    size, etag, expected: 0, discarded: 0, cached: false, at: 0, pause: false,
    async next() {
      this.pause = false;
      for (;;) {
        if (!reader) {
          const [from, to] = parts ? parts.shift() ?? [size, size] : [end, Math.min(size, end + NEXT_RANGE)];
          if (from >= to) return null;
          const range = await fetchRange(url, from, to, signal, reqHeaders);
          const length = range.size ?? Number(range.response.headers.get("content-length"));
          if (length !== size || range.response.headers.get("etag") !== etag) {
            await range.response.body?.cancel();
            throw Error("Pulse model file changed during the download");
          }
          // A server that stops honouring Range replies with the whole file:
          // discard what precedes the range and stop after it.
          skip = range.size === undefined ? from : 0;
          offset = from;
          end = range.size === undefined ? to : range.end;
          reader = range.response.body!.getReader();
        }
        let { done, value } = await reader.read() as { done: boolean; value: Bytes };
        if (done) {
          if (offset !== end || skip) throw Error("Pulse GGUF range is truncated");
          reader = null;
          continue;
        }
        const dropped = Math.min(skip, value.length);
        skip -= dropped;
        this.discarded! += dropped;
        value = value.subarray(dropped);
        if (offset + value.length >= end) {
          value = value.subarray(0, end - offset);
          await reader.cancel();
          reader = null;
        }
        if (!value.length) continue;
        this.at = offset;
        offset += value.length;
        this.pause = !parts && offset === end;
        if (save) await save.write(value);
        else header.push(value);
        return value;
      }
    },
    async select(ranges) {
      if (!tiedOutput) ranges = [[0, size]];
      const headerEnd = end;
      parts = [];
      for (let [from, to] of ranges) {
        from = Math.max(from, headerEnd);
        if (from >= to) continue;
        const previous = parts.at(-1);
        // Alignment padding is not worth another request.
        if (previous && from - previous[1] <= 65536) previous[1] = to;
        else parts.push([from, to]);
      }
      const stored: Range[] = [[0, headerEnd], ...parts];
      this.expected = stored.reduce((sum, [from, to]) => sum + to - from, 0);
      save = cacheWriter(cache, tiedOutput ? tiedKey(url) : url, {
        ...(etag ? { etag } : {}),
        "x-pulse-size": String(size), "x-pulse-parts": stored.map(part => part.join("-")).join(","),
      });
      for (const bytes of header.splice(0)) await save.write(bytes);
    },
    cancel: async () => reader?.cancel(),
    async finish(ok) { return Boolean(await save?.finish(ok)); },
  };
}

// Replays a partial copy saved by rangeSource.
function partialSource(response: Response, reader: Reader = response.body!.getReader()): WeightSource {
  const parts = response.headers.get("x-pulse-parts")!.split(",").map(part => part.split("-").map(Number));
  const expected = parts.reduce((sum, [from, to]) => sum + to - from, 0);
  let part = 0, offset = 0, held: Bytes | undefined;
  return {
    etag: response.headers.get("etag"), size: Number(response.headers.get("x-pulse-size")), expected, cached: true, at: 0, pause: false,
    async next() {
      this.pause = false;
      if (!held?.length) {
        const { done, value } = await reader.read();
        if (done) return null;
        held = value;
      }
      while (part < parts.length && offset === parts[part][1]) offset = parts[++part]?.[0];
      if (part === parts.length) throw Error("Pulse cached weights are longer than their index");
      const chunk = held.subarray(0, parts[part][1] - offset);
      held = held.subarray(chunk.length);
      this.at = offset;
      offset += chunk.length;
      this.pause = part === 0 && offset === parts[0][1];
      return chunk;
    },
    async select() {},
    cancel: () => reader.cancel(),
    async finish() { return true; },
  };
}

// A probe only invalidates the copies present when this load began.
// Serialize the identity check and delete with puts, including in other tabs.
async function invalidate(cache: Cache, key: string, original: Response | null | undefined, originalUrl: string) {
  if (!original) return;
  await locked(originalUrl, async () => {
    const current = await cache.match(key);
    if (!current) return;
    await current.body?.cancel();
    if (current.headers.get("x-pulse-write") === original.headers.get("x-pulse-write"))
      await removeCopy(cache, key);
  });
}

async function weightSource(url: string | LocalFile, cacheWeights: boolean, tiedOutput: boolean, signal?: AbortSignal, reqHeaders?: RequestHeaders): Promise<WeightSource> {
  if (isBlob(url)) return fileSource(url, tiedOutput);
  const cache = cacheWeights && navigator.locks ? await globalThis.caches?.open(CACHE).catch(() => null) : null;
  const [partial, whole] = cache ? await Promise.all(
    [tiedKey(url), url].map(key => cache.match(key).catch(() => null))) : [];
  const hit = (tiedOutput && complete(partial) && partial) || whole || (tiedOutput && partial);
  const unused = hit === partial ? whole : partial;
  unused?.body?.cancel().catch(() => {});
  if (hit) {
    const key = hit === partial ? tiedKey(url) : url;
    if (!complete(hit)) {
      const tag = hit.headers.get("etag");
      if ((tag && !tag.startsWith("W/")) || /\/resolve\/[0-9a-f]{40}\//i.test(url))
        return replayChunks(cache!, key, hit, url, signal, reqHeaders);
      await removeCopy(cache!, key);
      return weightSource(url, cacheWeights, tiedOutput, signal, reqHeaders);
    }
    const source = indexOfCopy(hit) ? replayChunks(cache!, key, hit, url, signal, reqHeaders) : hit === partial ? partialSource(hit) : wholeSource(hit, null, true);
    // Stream immediately. Even a fast HEAD must wait for this reader to
    // finish before eviction. Offline and failed probes leave both copies alone.
    const probe = fetch(url, { method: "HEAD", cache: "no-store",
      ...(reqHeaders ? { headers: reqHeaders } : {}),
      signal: AbortSignal.timeout(3000) }).catch(() => null);
    const finish = source.finish;
    source.finish = async ok => {
      const result = await finish(ok);
      probe.then(async response => {
        if (!response?.ok) return;
        const size = hit.headers.get("x-pulse-size") ?? hit.headers.get("content-length");
        const length = response.headers.get("content-length");
        if ((!length || !size || length === size) && response.headers.get("etag") === hit.headers.get("etag")) return;
        await Promise.all([invalidate(cache!, url, whole, url), invalidate(cache!, tiedKey(url), partial, url)]);
      }).catch(() => {});
      return result;
    };
    return source;
  }
  let response: Response;
  if (tiedOutput || cacheWeights) {
    const first = await fetchRange(url, 0, FIRST_RANGE, signal, reqHeaders);
    if (first.size !== undefined) return rangeSource(url, first, cache, signal, tiedOutput, reqHeaders);
    // Range was ignored: stream the whole file and discard what is not needed.
    response = first.response;
  } else response = await fetchAsset(url, { cache: "no-store", signal, ...(reqHeaders ? { headers: reqHeaders } : {}) });
  const size = Number(response.headers.get("content-length"));
  const headers = new Headers();
  if (response.headers.has("etag")) headers.set("etag", response.headers.get("etag")!);
  headers.set("x-pulse-size", size as unknown as string);
  headers.set("x-pulse-parts", "0-" + size);
  return wholeSource(response, cache && size ? cacheWriter(cache, url, headers) : null, false);
}

type MemoryIO = ReturnType<typeof memoryIO>;

function memoryIO(wasm: Wasm) {
  const { memory } = wasm;
  return {
    alloc(size: number): number {
      const p = wasm.blood_alloc(size, 16) >>> 0;
      if (!p) throw Error(`Pulse WASM allocation failed (${size} bytes)`);
      return p;
    },
    bytes: (p: number, n: number): Bytes => new Uint8Array(memory.buffer, p, n),
    words: (p: number, n: number): Words => new Uint32Array(memory.buffer, p, n),
    floats: (p: number, n: number) => new Float32Array(memory.buffer, p, n),
    free: (p: number, n: number) => wasm.blood_free(p, n),
    string(p: number, n: number): string {
      const view = this.bytes(p, n);
      const end = view.indexOf(0);
      return decoder.decode(end < 0 ? view : view.subarray(0, end));
    },
  };
}

// Run the same WASM layout as load, without creating weight buffers or
// advancing the range reader past the header.
export async function checkModel({
  modelUrl, tiedOutput = true, contextLength = 4096, f16Kv = false, kernelsUrl, signal, headers,
  wasmUrl = new URL("../../pulse.wasm", import.meta.url), bindingLimit,
  prefillBatchSize = Math.min(128, contextLength),
}: CheckOptions): Promise<CheckResult> {
  const result: CheckResult = { ok: false, reason: null, detail: null, name: "", contextLength,
    downloadBytes: 0, gpuBytes: 0, cachedBytes: 0, storageFree: null,
    maxBufferSize: null, maxStorageBufferBindingSize: null };
  signal?.throwIfAborted();
  if (!navigator.gpu) return { ...result, reason: "no-webgpu", detail: "This browser does not support WebGPU." };
  let gpu: Capillary | undefined, source: WeightSource | undefined, reason: CheckResult["reason"] = "network";
  try {
    const local = isBlob(modelUrl);
    const url = local ? `file://${modelUrl.name || "local.gguf"}` : new URL(modelUrl, location.href).href;
    const binary = await (await fetchAsset(wasmUrl, { signal })).arrayBuffer();
    const { instance: { exports: wasm } } = await WebAssembly.instantiate(binary) as unknown as { instance: { exports: Wasm } };
    wasm.__wasm_call_ctors?.();
    const io = memoryIO(wasm);
    reason = "gpu-limits";
    gpu = await createDevice(wasm.memory, {
      signal, manifestUrl: kernelsUrl, bindingLimit, maxCommands: MAX_COMMANDS,
      optionalFeatures: f16Kv ? ["shader-f16"] : [],
    });
    const activeF16Kv = Boolean(f16Kv && gpu.kernels.has(37) && gpu.kernels.has(38) && gpu.kernels.has(39) && gpu.kernels.has(40));
    result.maxBufferSize = gpu.limits.maxBufferSize;
    result.maxStorageBufferBindingSize = gpu.limits.maxStorageBufferBindingSize;
    reason = "network";
    if (local) {
      source = fileSource(modelUrl, tiedOutput);
    } else {
      const first = await fetchRange(url, 0, FIRST_RANGE, signal, headers);
      source = first.size ? rangeSource(url, first, null, signal, tiedOutput, headers) : wholeSource(first.response, null, false);
    }
    if (!Number.isInteger(contextLength) || contextLength < 1 || contextLength > 32768) throw RangeError("Invalid Pulse contextLength");
    const estimate = await navigator.storage?.estimate?.().catch(() => null);
    if (estimate?.quota !== undefined) result.storageFree = Math.max(0, estimate.quota - estimate.usage!);
    await streamModel(wasm, io, gpu, { signal, modelUrl, contextLength, prefillBatchSize,
      tiedOutput, f16Kv: activeF16Kv, source, result, headers }, () => {}, io.alloc(1024));
    if (local) {
      result.cachedBytes = result.downloadBytes;
    } else {
      const copies = await listSavedModels().catch(() => []);
      for (const copy of copies) {
        if (copy.url !== url || (copy.tiedOutput && !tiedOutput)) continue;
        if (copy.complete) result.cachedBytes = result.downloadBytes;
        else if (copy.tiedOutput === tiedOutput) result.cachedBytes = Math.max(result.cachedBytes, copy.bytes);
      }
      if (result.storageFree !== null && result.storageFree < result.downloadBytes - result.cachedBytes)
        result.reason = "storage";
    }
    result.ok = result.reason === null;
  } catch (error: any) {
    signal?.throwIfAborted();
    if (/no WebGPU adapter/.test(error.message)) reason = "no-webgpu";
    else if (/limit|binding|row group/.test(error.message)) reason = "gpu-limits";
    else if (/GGUF|Invalid Pulse/.test(error.message)) reason = "unsupported-model";
    result.reason = reason;
    result.detail = error.message || String(error);
  } finally {
    await source?.cancel().catch(() => {});
    gpu?.destroy();
  }
  return result;
}

async function streamModel(wasm: Wasm, io: MemoryIO, gpu: Capillary, options: StreamOptions, progress: Progress, err: number): Promise<Graph | undefined> {
  const { signal, modelUrl, cacheWeights = true, contextLength, prefillBatchSize, tiedOutput, f16Kv = false, headers } = options;
  const local = isBlob(modelUrl);
  const url = local ? `file://${modelUrl.name || "local.gguf"}` : new URL(modelUrl, location.href).href;
  const source = options.source ?? await weightSource(local ? modelUrl : url, cacheWeights, tiedOutput, signal, headers);
  const total = source.size;
  const tied = Number(tiedOutput);
  const layoutFlags = tied | (f16Kv ? 2 : 0);
  let downloaded = 0, chunk: Bytes | undefined, pos = 0, ok = false;
  const temps: Range[] = [];
  const alloc = (size: number) => {
    const p = io.alloc(size);
    temps.push([p, size]);
    return p;
  };
  async function next(): Promise<boolean> {
    signal?.throwIfAborted();
    gpu.ready();
    do {
      chunk = await source.next() ?? undefined;
      signal?.throwIfAborted();
      if (!chunk) return false;
    } while (!chunk.length);
    pos = 0;
    downloaded += chunk.length;
    progress(source.cached ? "cache" : "download", downloaded, source.expected);
    return true;
  }

  try {
    const headerWords = 7 + 13 + 2 * 256;
    const shardWords = 9 * 8192;
    const hdr = alloc(headerWords * 4);
    const table = alloc(shardWords * 4);
    const name = alloc(512);
    let prefixSize = 0;
    let cap = 65536;
    let prefix = io.alloc(cap);
    try {
      for (;;) {
        while (prefixSize < cap && (chunk && pos < chunk.length || await next())) {
          const n = Math.min(cap - prefixSize, chunk!.length - pos);
          io.bytes(prefix + prefixSize, n).set(chunk!.subarray(pos, pos + n));
          prefixSize += n;
          pos += n;
          if (pos === chunk!.length && source.pause) break;
        }
        const limit = Math.min(gpu.limits.maxBufferSize, gpu.limits.maxStorageBufferBindingSize);
        const status = wasm.pulse_layout(prefix, prefixSize, BigInt(total), contextLength, prefillBatchSize,
          limit, gpu.limits.maxComputeWorkgroupsPerDimension, layoutFlags, hdr, headerWords, table, shardWords, name, 512, err, 1024);
        if (status === 1) break;
        if (status === 2) throw Error("Pulse GGUF: " + io.string(err, 1024));
        if (prefixSize < cap && source.pause) continue;
        if (prefixSize < cap || cap >= HEADER_LIMIT) throw Error("Pulse GGUF header is truncated or exceeds 16 MiB");
        const larger = io.alloc(cap * 2);
        io.bytes(larger, prefixSize).set(io.bytes(prefix, prefixSize));
        io.free(prefix, cap);
        prefix = larger;
        cap *= 2;
      }

      const [vocab, layers, context, batch, eos, nbuf, count] = io.words(hdr, 7);
      if (options.result) {
        const tableView = io.words(table, count * 9);
        const ranges: Range[] = [];
        // Include the full-logits readback and a second queued greedy ID.
        let gpuBytes = gpu.gpuBytes + (Math.ceil(vocab / 1024) + 1) * 32 * 8 + vocab * 4 + 4;
        for (const size of io.words(hdr + 28, nbuf)) gpuBytes += size;
        for (let i = 0; i < tableView.length; i += 9) {
          const offset = tableView[i + 5] * 2 ** 32 + tableView[i + 4];
          ranges.push([offset, offset + tableView[i + 6]]);
          gpuBytes += tableView[i + 7] + tableView[i + 8];
        }
        if (tiedOutput) await source.select(ranges.sort((a, b) => a[0] - b[0]));
        Object.assign(options.result, { name: io.string(name, 512), contextLength: context,
          gpuBytes, downloadBytes: source.expected || total });
        return;
      }
      const handles = alloc(nbuf * 8);
      const weights = alloc(count * 28);
      const bindings = io.words(handles, nbuf * 2);
      const sizes = io.words(hdr + 28, nbuf);
      const rows = io.words(weights, count * 7);
      const kvStride = sizes[13] / context;
      const kvCap = Math.min(context, INITIAL_KV_TOKENS);
      const kvInitBytes = kvCap * kvStride;
      const shards: { type: number; offset: number; bytes: number; data: number; scales: number }[] = [];
      gpu.device.pushErrorScope("out-of-memory");
      gpu.device.pushErrorScope("validation");
      let graph: Graph;
      try {
        for (let i = 0; i < nbuf; i++) {
          const bytes = i >= 13 ? kvInitBytes : sizes[i];
          bindings[i * 2] = gpu.alloc(bytes);
          bindings[i * 2 + 1] = bytes;
        }
        const tiles = gpu.alloc(Math.ceil(vocab / 1024) * 32 * 8);
        const selected = gpu.alloc(32 * 8);
        const tableView = io.words(table, count * 9);
        for (let i = 0; i < count; i++) {
          const [tensor, type, base, n, low, high, bytes, dataBytes, scaleBytes] = tableView.subarray(i * 9, i * 9 + 9);
          const data = gpu.alloc(dataBytes);
          const scales = scaleBytes ? gpu.alloc(scaleBytes) : 0;
          rows.set([tensor, base, n, data, dataBytes, scales, scaleBytes], i * 7);
          shards.push({ type, offset: high * 0x100000000 + low, bytes, data, scales });
        }
        graph = {
          ident: io.string(name, 512), vocab, layers, context, batch, eos, tiles, selected,
          ids: bindings[0], logits: bindings[24], width: sizes[1] / (batch * 4),
          // pulse.B_CACHE = 13, followed by K then V for each layer.
          kv: Array.from({ length: layers * 2 }, (_, i) => bindings[2 * (13 + i)]),
          kvCapacity: kvCap,
          stride: kvStride,
          f16Kv,
          lists: [],
        } as unknown as Graph;
      } finally {
        const validation = await gpu.device.popErrorScope();
        const oom = await gpu.device.popErrorScope();
        if (oom) throw Error("Pulse: too little GPU memory to allocate the model and KV cache");
        if (validation) throw Error(`Pulse GPU buffer allocation failed: ${validation.message}`);
      }

      // Save the command lists before dropping the GGUF header. Only position
      // and active row counts vary within a list.
      const traceWords = 2 + 2 * (layers + 2);
      const tracePtr = alloc(traceWords * 4);
      for (const decode of [0, 1]) {
        const ptr = io.alloc(COMMAND_WORDS * 4);
        const words = wasm.pulse_record(prefix, prefixSize, context, batch, decode, tied,
          handles, nbuf * 2, weights, count * 7, ptr, COMMAND_WORDS, tracePtr, traceWords, err, 1024);
        if (!words) throw Error(io.string(err, 1024) || "Pulse could not record its model plan");
        const tail = wasm.pulse_select(ptr + words * 4, COMMAND_WORDS - words,
          vocab, graph.logits, graph.tiles, graph.selected, 32);
        if (!tail) throw Error("Pulse could not record token selection");
        const trace = io.words(tracePtr, traceWords).slice();
        const list: CommandList = { ptr, words, tail, core: trace[0], trace };
        if (decode) {
          list.offsetCount = layers * 2;
          list.offsets = io.alloc(list.offsetCount * 4);
          if (wasm.pulse_position_offsets(ptr, words, list.offsets, list.offsetCount) !== list.offsetCount)
            throw Error("Pulse decode list is missing KV position fields");
        }
        graph.lists.push(list);
      }

      // Pack the model's own vocabulary straight from the GGUF header before
      // downloading weights (returns null only when the GGUF carries no vocab).
      progress("tokenizer");
      graph.tokenizer = packTokenizer(wasm, io, prefix, prefixSize, err, context);

      // Replay the already-read prefix, followed by the remainder of the
      // response. Each conversion chunk ends on complete units for Blood.
      const input = alloc(CHUNK);
      const dataOut = alloc(CHUNK * 2);
      const scalesOut = alloc(CHUNK);
      let fileAt = 0;
      let prefixAt = 0;
      let holes = 0;
      async function consume(n: number, dst: number) {
        while (n) {
          const fromPrefix = prefixAt < prefixSize;
          if (!fromPrefix) {
            if ((!chunk || pos === chunk.length) && !await next())
              throw Error("Pulse GGUF tensor data is truncated");
            // A tied download leaves a hole where output.weight was.
            const gap = source.at + pos - fileAt;
            if (gap) {
              if (dst) throw Error("Pulse GGUF weight bytes were not downloaded");
              const skip = Math.min(n, gap);
              n -= skip;
              fileAt += skip;
              holes += skip;
              continue;
            }
          }
          const available = fromPrefix ? prefixSize - prefixAt : chunk!.length - pos;
          const take = Math.min(n, available);
          if (dst) {
            const bytes = fromPrefix ? io.bytes(prefix + prefixAt, take) : chunk!.subarray(pos, pos + take);
            io.bytes(dst, take).set(bytes);
            dst += take;
          }
          if (fromPrefix) prefixAt += take;
          else pos += take;
          n -= take;
          fileAt += take;
        }
      }

      shards.sort((a, b) => a.offset - b.offset);
      await source.select(shards.map((shard): Range => [shard.offset, shard.offset + shard.bytes]));
      const uploadTotal = source.expected || total;
      progress("upload", 0, uploadTotal);
      let queued = 0;
      for (const shard of shards) {
        if (shard.offset < fileAt) throw Error("Pulse GGUF contains overlapping weights");
        await consume(shard.offset - fileAt, 0);
        const { type } = shard;
        const unit = type === 2 ? 18 : type === 8 ? 34 : type === 0 ? 4 : 2;
        const group = shard.scales ? unit * 2 : unit;
        const step = CHUNK - CHUNK % group;
        let d = 0, s = 0;
        for (let remaining = shard.bytes; remaining;) {
          const take = Math.min(remaining, step);
          await consume(take, input);
          if (type === 14 || type === 12 || type === 6 || type === 3) {
            gpu.upload(shard.data, input, take, d);
            d += take;
            remaining -= take;
            queued += take;
            if (queued >= 32 * CHUNK) {
              await gpu.device.queue.onSubmittedWorkDone();
              queued = 0;
            }
            continue;
          }
          const units = take / unit;
          const dataBytes = units * (type === 2 ? 16 : type === 8 ? 32 : 4);
          const scaleBytes = shard.scales ? Math.ceil(units / 2) * 4 : 0;
          if (!wasm.pulse_convert(input, take, type, dataOut, dataBytes, scalesOut, scaleBytes))
            throw Error("Pulse GGUF weight conversion failed");
          gpu.upload(shard.data, dataOut, dataBytes, d);
          if (scaleBytes) gpu.upload(shard.scales, scalesOut, scaleBytes, s);
          d += dataBytes;
          s += scaleBytes;
          remaining -= take;
          queued += dataBytes + scaleBytes;
          if (queued >= 32 * CHUNK) {
            await gpu.device.queue.onSubmittedWorkDone();
            queued = 0;
            progress("upload", fileAt - holes, uploadTotal);
          }
        }
      }
      while (await next()) { /* Drain trailing file padding into the cache. */ }
      if (source.expected && source.expected !== downloaded) throw Error("Pulse GGUF file length differs from Content-Length");
      await gpu.device.queue.onSubmittedWorkDone();
      gpu.ready();
      signal?.throwIfAborted();
      graph.model = identity(url, source.size || downloaded, source.etag, tiedOutput, layers, graph.stride, await options.code, f16Kv ? "f16" : "f32");
      graph.cached = source.cached;
      graph.cacheAvailable = await source.finish(true);
      graph.downloadBytes = downloaded + (source.discarded ?? 0);
      ok = true;
      return graph;
    } finally { io.free(prefix, cap); }
  } finally {
    if (!ok) {
      await source.cancel().catch(() => {});
      await source.finish(false);
    }
    for (const [ptr, size] of temps) io.free(ptr, size);
  }
}

// pulse_patch mask. Auto uses each verified path, false disables all,
// true requires decode and prefill matmul. Attention is always optional.
const DECODE = 1, MATMUL = 2, ATTENTION = 4;

interface SubgroupMatrixConfig {
  componentType: string;
  resultComponentType: string;
  M: number;
  N: number;
  K: number;
}

interface PrefillConfig {
  f16Activations: boolean;
  subgroupMatrix: boolean;
  smFallback?: [Capillary["kernels"] extends Map<number, infer K> ? K : never, Capillary["kernels"] extends Map<number, infer K> ? K : never];
}

function hasSubgroupMatrixConfig(adapter: GPUAdapterInfo | undefined, type: "f32" | "f16"): boolean {
  if (!adapter || adapter.subgroupMinSize !== 32 || adapter.subgroupMaxSize !== 32) return false;
  const configs = (adapter as GPUAdapterInfo & { subgroupMatrixConfigs?: Iterable<SubgroupMatrixConfig> }).subgroupMatrixConfigs;
  if (!configs) return false;
  return Array.from(configs).some(c =>
    c.componentType === type && c.resultComponentType === type && c.M === 8 && c.N === 8 && c.K === 8,
  );
}

export async function load({
  signal, wasmUrl, modelUrl, tokenizerUrl, kernelsUrl, onProgress, onDeviceLost, headers,
  contextLength = 4096, prefillBatchSize = Math.min(128, contextLength),
  subgroups = "auto", f16 = true, f16Activations = false, subgroupMatrix = false, f16Kv = false,
  bindingLimit, cacheWeights = true, profile = false,
  // Project logits with the 4-bit embedding; output.weight is never fetched.
  // `false` loads the file's separate 8-bit output layer instead.
  tiedOutput = true, reuseKv = true, saveKv = false,
}: EngineLoadOptions): Promise<Engine> {
  for (const [name, value] of Object.entries({ contextLength, prefillBatchSize })) {
    if (!Number.isInteger(value) || value < 1 || value > 32768) throw RangeError(`Invalid Pulse ${name}`);
  }
  if (typeof saveKv !== "boolean" && (!saveKv || typeof saveKv !== "object" || Array.isArray(saveKv) ||
      ("maxBytes" in saveKv && (!Number.isSafeInteger(saveKv.maxBytes) || saveKv.maxBytes! <= 0))))
    throw RangeError("Invalid Pulse saveKv or maxBytes");
  signal?.throwIfAborted();
  const sources: string[] | undefined = reuseKv && saveKv ? [] : undefined;
  const loadedAt = performance.now();
  const progress: Progress = (stage, loaded = 0, total = 0) => onProgress?.({ stage, loaded, total });
  progress("wasm");
  const binary = await (await fetchAsset(wasmUrl, { signal })).arrayBuffer();
  const { instance: { exports: wasm } } = await WebAssembly.instantiate(binary) as unknown as { instance: { exports: Wasm } };
  wasm.__wasm_call_ctors?.();
  const io = memoryIO(wasm);
  let lose: (error: Error) => void;
  const lost = new Promise<Error>(resolve => { lose = resolve; });
  const gpu = await createDevice(wasm.memory, {
    signal, manifestUrl: kernelsUrl, sources, maxCommands: MAX_COMMANDS, bindingLimit,
    optionalFeatures: [
      ...(subgroups === false ? [] : ["subgroups"] as const),
      ...(f16 || f16Activations || f16Kv ? ["shader-f16"] as const : []),
      ...(subgroupMatrix && subgroups !== false ? ["chromium-experimental-subgroup-matrix" as GPUFeatureName] : []),
      ...(profile ? ["timestamp-query"] as const : []),
    ],
    onLost(error) { lose(error); onDeviceLost?.(error); },
  });
  // Kernel 17 is the shader-f16 form of the Q4 prefill matmul (kernel 5), and
  // kernel 19 is the shader-f16 form of its subgroup variant (kernel 18); kernels
  // 22 and 23 are the shader-f16 forms of the fused gate+up+SwiGLU kernels 20 and 21.
  for (const [plain, fast, half, halfFast] of [[5, 18, 17, 19], [20, 21, 22, 23]]) {
    if (!gpu.kernels.has(half)) continue;
    if (gpu.kernels.has(fast) && !gpu.kernels.has(halfFast)) continue;
    gpu.kernels.set(plain, gpu.kernels.get(half)!);
    if (gpu.kernels.has(halfFast)) gpu.kernels.set(fast, gpu.kernels.get(halfFast)!);
  }
  // Opt-in f16 activations (kernels 24-27) and experimental subgroup matrices (28-29 f32, 35-36 f16).
  let activeF16Activations = false;
  if (f16Activations && gpu.kernels.has(24) && gpu.kernels.has(26) &&
      (!gpu.kernels.has(18) || (gpu.kernels.has(25) && gpu.kernels.has(27)))) {
    gpu.kernels.set(5, gpu.kernels.get(24)!);
    gpu.kernels.set(20, gpu.kernels.get(26)!);
    if (gpu.kernels.has(25) && gpu.kernels.has(27)) {
      gpu.kernels.set(18, gpu.kernels.get(25)!);
      gpu.kernels.set(21, gpu.kernels.get(27)!);
    }
    activeF16Activations = true;
  }
  let smCandidate = false;
  let smFallback: PrefillConfig["smFallback"];
  if (subgroupMatrix && subgroups !== false) {
    const smType = activeF16Activations ? "f16" : "f32";
    const [smMatmul, smSwiglu] = activeF16Activations ? [35, 36] : [28, 29];
    if (hasSubgroupMatrixConfig(gpu.adapter, smType) && gpu.kernels.has(smMatmul) && gpu.kernels.has(smSwiglu)) {
      if (gpu.kernels.has(18) && gpu.kernels.has(21)) smFallback = [gpu.kernels.get(18)!, gpu.kernels.get(21)!];
      gpu.kernels.set(18, gpu.kernels.get(smMatmul)!);
      gpu.kernels.set(21, gpu.kernels.get(smSwiglu)!);
      smCandidate = true;
    }
  }
  // Opt-in f16 KV cache (kernels 37-41). Devices without shader-f16 fall back to f32 automatically.
  let activeF16Kv = false;
  if (f16Kv && gpu.kernels.has(37) && gpu.kernels.has(38) && gpu.kernels.has(39) && gpu.kernels.has(40)) {
    gpu.kernels.set(8, gpu.kernels.get(37)!);
    gpu.kernels.set(9, gpu.kernels.get(38)!);
    gpu.kernels.set(30, gpu.kernels.get(39)!);
    gpu.kernels.set(31, gpu.kernels.get(40)!);
    if (gpu.kernels.has(41)) gpu.kernels.set(32, gpu.kernels.get(41)!);
    else gpu.kernels.delete(32);
    activeF16Kv = true;
  }
  if (sources && (activeF16Activations || smCandidate)) {
    sources.push(`prefill:${Number(activeF16Activations)}:${Number(smCandidate)}`);
  }
  try {
    // Hash in parallel with the weights stream. Missing crypto disables saving.
    const code = sources && codeHash(binary, sources).catch(() => null);
    const err = io.alloc(1024);
    const local = isBlob(modelUrl);
    const stream = () => streamModel(wasm, io, gpu, { signal, headers,
      modelUrl, contextLength, prefillBatchSize, cacheWeights: local ? false : cacheWeights, tiedOutput, f16Kv: activeF16Kv, code,
    }, progress, err);
    const graph = (cacheWeights && !local ? await locked(new URL(modelUrl as string, location.href).href, stream, signal) : await stream())!;
    signal?.throwIfAborted();
    let tokenizer = graph.tokenizer;
    if (!tokenizer) {
      if (!tokenizerUrl) throw Error("Pulse: this GGUF has no embedded vocabulary and no fallback tokenizerUrl was provided");
      progress("tokenizer");
      tokenizer = await loadText(wasm, io, tokenizerUrl, err, graph.context, signal);
    }
    const engine = makeEngine(wasm, io, gpu, graph, tokenizer, lost, profile, reuseKv,
      (await code && saveKv) as boolean | SaveKvOptions | null | undefined,
      { f16Activations: activeF16Activations, subgroupMatrix: smCandidate, smFallback });
    if (subgroups !== false) await engine.verifySubgroups(subgroups === true);
    signal?.throwIfAborted();
    engine.loadMs = performance.now() - loadedAt;
    engine.wasmBytes = binary.byteLength;
    progress("ready", graph.downloadBytes, graph.downloadBytes);
    return engine;
  } catch (error) {
    gpu.destroy();
    if (signal?.aborted) throw new DOMException("Pulse load aborted", "AbortError");
    throw error;
  }
}

function packTokenizer(wasm: Wasm, io: MemoryIO, source: number, length: number, err: number, context: number): Tokenizer | null {
  const sizes = io.alloc(32);
  const empty = [0, 0, 0, 0, 0, 0, 0, 0];
  let packed: number[], eot: number, eos: number, arena: number, tokenRanges: number, count: number;
  try {
    const args = [source, length];
    const probe = wasm.pulse_pack(...args, ...empty, sizes, 8, err, 1024) >>> 0;
    if (probe === 2) return null; // GGUF has no embedded vocabulary; caller may fall back to tokenizerUrl.
    if (probe !== 1) throw Error(io.string(err, 1024) || "Pulse vocabulary sizing failed");
    let arenaLength: number;
    [eot, eos, arenaLength, count] = io.words(sizes + 16, 4);
    packed = Array.from(io.words(sizes, 4)).flatMap((n, i) => [io.alloc(n * [8, 1, 4, 8][i]), n]);
    if (wasm.pulse_pack(...args, ...packed, sizes, 8, err, 1024) !== 0)
      throw Error(io.string(err, 1024) || "Pulse vocabulary packing failed");
    arena = io.alloc(arenaLength);
    tokenRanges = io.alloc(count * 8);
    if (wasm.pulse_vocab(...packed, arena, arenaLength, tokenRanges, count * 2, err, 1024) !== 0)
      throw Error(io.string(err, 1024) || "Pulse token byte table failed");
  } finally {
    io.free(sizes, 32);
  }
  const output = io.alloc(context * 4);
  let memory: ArrayBuffer, ranges: Words;
  const streamOptions = { stream: true };
  return {
    count,
    isStop(id) { return id === eot || id === eos; },
    chat(messages) {
      if (!Array.isArray(messages)) throw TypeError("Pulse expects messages or promptIds");
      const json = new TextEncoder().encode(JSON.stringify(messages));
      const p = io.alloc(json.length);
      try {
        io.bytes(p, json.length).set(json);
        const n = wasm.pulse_chat(...packed, p, json.length, output, context, err, 1024) >>> 0;
        if (n === 0xffffffff) throw Error(io.string(err, 1024));
        if (n > context) throw RangeError(`Pulse context limit is ${context} tokens (prompt has ${n})`);
        return io.words(output, n).slice();
      } finally { io.free(p, json.length); }
    },
    decode(id, utf8) {
      if (id >= count) return "";
      if (memory !== wasm.memory.buffer) {
        memory = wasm.memory.buffer;
        ranges = io.words(tokenRanges, count * 2);
      }
      const start = ranges[id * 2];
      const size = ranges[id * 2 + 1];
      return utf8.decode(io.bytes(arena + start, size), streamOptions);
    },
  };
}

async function loadText(wasm: Wasm, io: MemoryIO, url: string | URL, err: number, context: number, signal?: AbortSignal): Promise<Tokenizer> {
  const vocabulary = new Uint8Array(await (await fetchAsset(url, { signal })).arrayBuffer());
  const source = io.alloc(vocabulary.length);
  try {
    io.bytes(source, vocabulary.length).set(vocabulary);
    const tokenizer = packTokenizer(wasm, io, source, vocabulary.length, err, context);
    if (!tokenizer) throw Error("Pulse fallback vocabulary file is empty or invalid");
    return tokenizer;
  } finally {
    io.free(source, vocabulary.length);
  }
}

/** What the engine reports about itself. */
export interface EngineInfo {
  model: string;
  adapter: string;
  features: string[];
  limits: Record<string, number>;
  gpuBytes: number;
  wasmBytes: number;
  wasmMemoryBytes: number;
  loadMs: number;
  downloadBytes: number;
  cached: boolean;
  cacheAvailable: boolean;
  subgroup: boolean;
  decodeSubgroups: boolean;
  prefillSubgroups: boolean;
  attentionSubgroups: boolean;
  f16Activations: boolean;
  subgroupMatrix: boolean;
  prefillPath: string;
  contextLength: number;
  prefillBatchSize: number;
  kvCapacity: number;
  kvBytes: number;
  f16Kv: boolean;
}

const INITIAL_KV_TOKENS = 128;

function kvCapacityFor(tokens: number, context: number): number {
  let cap = Math.min(context, INITIAL_KV_TOKENS);
  while (cap < tokens && cap < context) cap = Math.min(context, cap * 2);
  return cap;
}

class KvGrowthError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "KvGrowthError";
  }
}

export interface Engine {
  /** Settles with an error if the GPU device is lost. */
  lost: Promise<Error>;
  loadMs: number;
  wasmBytes: number;
  info(): EngineInfo;
  kvSaved(): Promise<void>;
  unload(): void;
  debugLogits(promptIds: Uint32Array, options?: DebugOptions): Promise<Float32Array | TracedLogits>;
  logits(promptIds: Uint32Array, options?: { reuse?: boolean }): Promise<Float32Array>;
  verifySubgroups(required?: boolean): Promise<void>;
  generate(options?: EngineGenerateOptions): Promise<EngineResult>;
}

function makeEngine(
  wasm: Wasm, io: MemoryIO, gpu: Capillary, graph: Graph, tokenizer: Tokenizer, lost: Promise<Error>,
  profile: boolean, reuseKv: boolean, saveKv?: boolean | SaveKvOptions | null,
  prefillConfig: PrefillConfig = { f16Activations: false, subgroupMatrix: false },
): Engine {
  const { vocab, batch, context, ids, logits, selected, lists } = graph;
  // Keep raw logits for comparisons, but never sample GGUF padding rows.
  const tokenCount = Math.min(vocab, tokenizer.count);
  if (tokenCount < vocab) for (const list of lists) {
    list.tail = wasm.pulse_select(list.ptr + list.words * 4, COMMAND_WORDS - list.words,
      tokenCount, logits, graph.tiles, selected, 32);
    if (!list.tail) throw Error("Pulse could not restrict token selection");
  }
  const limits = Object.fromEntries(([
    "maxBufferSize", "maxStorageBufferBindingSize", "maxComputeWorkgroupsPerDimension",
    "minStorageBufferOffsetAlignment",
  ] as const).map(key => [key, gpu.limits[key]]));
  const input = io.alloc(batch * 4);
  const output = io.alloc(vocab * 4 + 16);
  let inputView: Words, outputWords: Words, memory: ArrayBuffer;
  let busy = false, subgroup = 0, activeSubgroupMatrix = prefillConfig.subgroupMatrix;
  const cands = io.alloc(vocab * 8);
  const prob = io.alloc(vocab * 8);
  const rng = io.alloc(8);

  const disk = saveKv ? persistence(gpu, graph, saveKv as SaveKvOptions) : null;
  const prefix = new Uint32Array(context);
  let valid = 0;
  lost.then(() => { valid = 0; });

  async function ensureKv(needed: number, preserve = valid): Promise<void> {
    if (needed <= graph.kvCapacity) return;
    gpu.ready();
    const target = kvCapacityFor(needed, context);
    const newBytes = target * graph.stride;
    const newHandles: number[] = [];
    gpu.device.pushErrorScope("out-of-memory");
    gpu.device.pushErrorScope("validation");
    let allocErr: unknown;
    try {
      for (let i = 0; i < graph.kv.length; i++) newHandles.push(gpu.alloc(newBytes));
    } catch (error) {
      allocErr = error;
    } finally {
      const validation = await gpu.device.popErrorScope();
      const oom = await gpu.device.popErrorScope();
      if (allocErr || oom || validation) {
        for (const h of newHandles) if (!gpu.error) gpu.free(h);
        const detail = oom
          ? "out of GPU memory"
          : validation
            ? validation.message
            : allocErr instanceof Error
              ? allocErr.message
              : String(allocErr);
        throw new KvGrowthError(
          `Pulse: failed to grow KV cache from ${graph.kvCapacity} to ${target} tokens (${detail}); current chat remains usable at ${graph.kvCapacity} tokens`,
        );
      }
    }
    const copyBytes = Math.min(preserve, graph.kvCapacity) * graph.stride;
    if (copyBytes > 0) {
      const encoder = gpu.device.createCommandEncoder();
      for (let i = 0; i < newHandles.length; i++) {
        encoder.copyBufferToBuffer(
          gpu.range(graph.kv[i], 0, copyBytes), 0,
          gpu.range(newHandles[i], 0, copyBytes), 0,
          copyBytes,
        );
      }
      gpu.submit(encoder);
    }
    const kvPtr = io.alloc(newHandles.length * 4);
    try {
      io.words(kvPtr, newHandles.length).set(newHandles);
      for (const list of lists) {
        if (wasm.pulse_rebind_kv(list.ptr, list.words, kvPtr, newHandles.length, newBytes) !== graph.kv.length) {
          throw Error("Pulse failed to rebind KV cache handles");
        }
      }
    } finally {
      io.free(kvPtr, newHandles.length * 4);
    }
    const oldHandles = graph.kv.slice();
    for (let i = 0; i < newHandles.length; i++) graph.kv[i] = newHandles[i];
    graph.kvCapacity = target;
    for (const h of oldHandles) gpu.free(h);
  }

  async function prepare(prompt: Uint32Array): Promise<number> {
    const memory = Math.min(prompt.length - 1, common(prefix.subarray(0, valid), prompt));
    valid = 0;
    const start = disk && memory < prompt.length - 1 ? await disk.restore(prompt, memory) : memory;
    prefix.set(prompt);
    valid = start;
    return start;
  }

  function views() {
    if (memory === wasm.memory.buffer) return;
    memory = wasm.memory.buffer;
    inputView = io.words(input, batch);
    outputWords = io.words(output, vocab);
  }

  // `fed` means the input token is already on the GPU, left by the step before.
  function submit(
    pos: number, tokens: number, decode: boolean, mode: CommandMode, k: number,
    capture?: Checkpoint[], measure?: ReadMetrics, slot = 0, fed = false,
  ): Promise<void> | void {
    const list = lists[Number(decode)];
    const n = mode === "core" ? list.core : mode === "pick" ? list.words + list.tail : list.words;
    const t = measure && performance.now();
    if (!decode || list.k !== k || list.subgroup !== subgroup) {
      wasm.pulse_patch(list.ptr, list.words + list.tail, pos, tokens, list.core, k, Number(subgroup));
      list.k = k;
      list.subgroup = subgroup;
    } else {
      wasm.pulse_position(list.ptr, list.words, list.offsets!, list.offsetCount!, pos);
    }
    if (measure) measure.bloodMs = performance.now() - t!;
    if (!fed) gpu.upload(ids, input, tokens * 4);
    if (measure) measure.uploadMs = performance.now() - t! - measure.bloodMs!;
    if (mode === "core") return gpu.replay(list.ptr, n);
    const picking = mode === "pick";
    const size = picking ? (k === 1 ? 4 : k * 8) : vocab * 4;
    const feed: [number, number] | undefined = decode && picking && k === 1 ? [selected, ids] : undefined;
    return gpu.read(picking ? selected : logits, 0, size, output + slot * 4, list.ptr, n, capture, measure, slot, feed);
  }

  function validate(prompt: Uint32Array, extra = 0) {
    gpu.ready();
    if (!(prompt instanceof Uint32Array)) throw TypeError("Pulse promptIds must be a Uint32Array");
    if (!prompt.length || prompt.length + extra > context)
      throw RangeError(`Pulse context limit is ${context} tokens (prompt ${prompt.length}, completion ${extra})`);
    for (const id of prompt) if (id >= tokenCount) throw RangeError(`Pulse token ID ${id} exceeds vocabulary size ${vocab}`);
  }

  async function prefill(
    prompt: Uint32Array, signal: AbortSignal | undefined, mode: CommandMode, k: number,
    capture?: Checkpoint[], batchSize = batch, start = 0, track = false,
  ): Promise<boolean> {
    for (let at = start; at < prompt.length;) {
      if (signal?.aborted) return false;
      const n = Math.min(batchSize, prompt.length - at);
      views();
      inputView.set(prompt.subarray(at, at + n));
      if (at + n === prompt.length) {
        // A one-row suffix needs no tiled prefill matmuls. Run the same
        // single-position graph used for a continuation, with a CPU-fed id.
        const single = start > 0 && n === 1 && track;
        await submit(at, n, single, mode, k, capture);
        if (track) valid = at + n;
        return !signal?.aborted;
      }
      submit(at, n, false, "core", 0);
      // Yield at the prefill boundary for UI and cancellation. This also
      // bounds queued work when a long prompt arrives.
      await gpu.device.queue.onSubmittedWorkDone();
      at += n;
      if (track) valid = at;
    }
    return false;
  }

  let wasmMemoryBytes = wasm.memory.buffer.byteLength;
  const engine: Engine = {
    lost,
    info() {
      const a = gpu.adapter;
      const prefillSubgroups = Boolean(subgroup & MATMUL);
      const smActive = activeSubgroupMatrix && prefillSubgroups;
      const f16Act = prefillConfig.f16Activations;
      const prefillPath = smActive
        ? (f16Act ? "subgroup-matrix-f16" : "subgroup-matrix-f32")
        : f16Act
          ? (prefillSubgroups ? "f16-activations-subgroups" : "f16-activations")
          : (prefillSubgroups ? "f32-subgroups" : "f32");
      return {
        model: graph.ident, adapter: [a.vendor, a.architecture, a.device, a.description].filter(Boolean).join(" "),
        features: [...gpu.device.features], limits, gpuBytes: gpu.gpuBytes,
        wasmBytes: engine.wasmBytes, wasmMemoryBytes: wasm?.memory.buffer.byteLength ?? wasmMemoryBytes,
        loadMs: engine.loadMs, downloadBytes: graph.downloadBytes, cached: graph.cached,
        cacheAvailable: graph.cacheAvailable, subgroup: Boolean(subgroup),
        decodeSubgroups: Boolean(subgroup & DECODE), prefillSubgroups,
        attentionSubgroups: Boolean(subgroup & ATTENTION),
        f16Activations: f16Act, subgroupMatrix: smActive, prefillPath,
        contextLength: context, prefillBatchSize: batch,
        kvCapacity: graph.kvCapacity, kvBytes: graph.kvCapacity * graph.stride * graph.kv.length,
        f16Kv: graph.f16Kv,
      };
    },
    async kvSaved() { await disk?.done(); },
    unload() {
      valid = 0;
      gpu.destroy();
      if (!busy) release();
    },
    async debugLogits(promptIds: Uint32Array, { trace = false, batchSize = batch, decodeLast = false, reuse = false }: DebugOptions = {}): Promise<Float32Array | TracedLogits> {
      if (busy) throw Error("Pulse engine is already generating");
      validate(promptIds);
      if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > batch) throw RangeError("Invalid debug batch size");
      if (trace && !decodeLast && promptIds.length > batchSize)
        throw RangeError("Pulse prefill activation trace requires one batch");
      busy = true;
      const track = reuse && reuseKv && !trace && !decodeLast;
      let traceBuffer: number | undefined, tracePtr: number | undefined, traceBytes: number;
      try {
        await ensureKv(promptIds.length, track ? valid : 0);
        if (!track) valid = 0;
        if (track) promptIds = promptIds.slice();
        let capture: Checkpoint[] | undefined;
        if (trace) {
          const checkpoints = lists[Number(decodeLast)].trace;
          const rowBytes = graph.width * 4;
          const rows = decodeLast ? 1 : promptIds.length;
          traceBytes = (rows * (graph.layers + 1) + 1) * rowBytes;
          traceBuffer = gpu.alloc(traceBytes);
          tracePtr = io.alloc(traceBytes);
          let offset = 0;
          capture = Array.from({ length: checkpoints[1] }, (_, i) => {
            const size = i === graph.layers + 1 ? rowBytes : rows * rowBytes;
            const item = { after: checkpoints[i * 2 + 2], source: checkpoints[i * 2 + 3], target: traceBuffer!, offset, size };
            offset += size;
            return item;
          });
        }
        if (decodeLast) {
          await prefill(promptIds.subarray(0, -1), undefined, "core", 0, undefined, batchSize);
          views();
          inputView[0] = promptIds.at(-1)!;
          await submit(promptIds.length - 1, 1, true, "logits", 0, capture);
        } else {
          const start = track ? await prepare(promptIds) : 0;
          await prefill(promptIds, undefined, "logits", 0, capture, batchSize, start, track);
        }
        const result = io.floats(output, vocab).slice();
        if (!trace) return result;
        await gpu.read(traceBuffer!, 0, traceBytes!, tracePtr!);
        return {
          logits: result,
          activations: capture!.map(({ offset, size }, i) => ({
            name: i === 0 ? "embd" : i <= graph.layers ? `layer_${i - 1}` : "final_norm",
            values: io.floats(tracePtr! + offset, size / 4).slice(),
          })),
        };
      } catch (error) {
        if (!(error instanceof KvGrowthError)) valid = 0;
        throw error;
      } finally {
        if (traceBuffer && !gpu.error) gpu.free(traceBuffer);
        if (tracePtr) io.free(tracePtr, traceBytes!);
        busy = false;
        if (gpu.error) release();
      }
    },
    // Raw f32 logits at the last prompt position (the step 2 correctness proof).
    logits(promptIds: Uint32Array, { reuse = false }: { reuse?: boolean } = {}): Promise<Float32Array> {
      return engine.debugLogits(promptIds, { reuse }) as Promise<Float32Array>;
    },
    async verifySubgroups(required = false) {
      if (busy) throw Error("Pulse engine is already generating");
      busy = true;
      valid = 0;
      try { await verifySubgroups(required); }
      finally {
        busy = false;
        if (gpu.error) release();
      }
    },
    async generate({
      messages, promptIds, maxTokens = 128, temperature = 0, topP = 1, topK = 0,
      seed = 0, ignoreEos = false, signal, onToken,
    }: EngineGenerateOptions = {}): Promise<EngineResult> {
      if (busy) throw Error("Pulse engine is already generating");
      gpu.ready();
      if (!Number.isInteger(maxTokens) || maxTokens < 0) throw RangeError("Invalid Pulse maxTokens");
      if (!Number.isInteger(topK) || topK < 0 || topK > vocab) throw RangeError("Invalid Pulse topK");
      busy = true;
      // A greedy step queued before the token it consumes has been read back.
      let queued: { done: Promise<void>; stats?: StepStats; slot: number } | undefined;
      try {
        const start = performance.now();
        let prompt = promptIds ?? tokenizer.chat(messages);
        const tokenizeMs = performance.now() - start;
        validate(prompt, Math.max(0, maxTokens - 1));
        const greedy = !(temperature > 0) || topK === 1 || topP <= 0;
        const k = greedy ? 1 : topK > 0 && topK <= 32 ? topK : 0;
        const mode = k ? "pick" : "logits";
        const utf8 = new TextDecoder("utf-8", { ignoreBOM: true });
        const generated = new Uint32Array(maxTokens);
        let text = "", n = 0, first = 0, last = 0;
        let finishReason: EngineResult["finishReason"] = "length";
        if (!greedy) new BigUint64Array(wasm.memory.buffer, rng, 1)[0] = BigInt.asUintN(64, BigInt(seed));
        const stepStats: StepStats[] | undefined = profile ? [] : undefined;
        const prefillStart = performance.now();
        let reusedTokens = 0, ready = false;
        if (!signal?.aborted && maxTokens > 0) {
          // Snapshot caller-owned ids before yielding or invoking callbacks.
          prompt = prompt.slice();
          await ensureKv(prompt.length, reuseKv ? valid : 0);
          if (!signal?.aborted) {
            if (reuseKv) reusedTokens = await prepare(prompt);
            else { valid = 0; prefix.set(prompt); }
            ready = await prefill(prompt, signal, mode, k, undefined, batch, reusedTokens, true);
          }
        }
        const prefillMs = ready ? performance.now() - prefillStart : 0;
        if (signal?.aborted) finishReason = "abort";
        const step = (i: number, slot: number, fed: boolean) => {
          const stats: StepStats | undefined = profile ? {} : undefined;
          const done = submit(prompt.length + i - 1, 1, true, mode, k, undefined, stats, slot, fed) as Promise<void>;
          done.catch(() => {});
          return { done, stats, slot };
        };
        let at = 0, stats: StepStats | undefined;
        if (ready) while (n < maxTokens) {
          if (signal?.aborted) { finishReason = "abort"; break; }
          views();
          const t = performance.now();
          let id = outputWords[at];
          if (!greedy) {
            id = wasm.pulse_sample(rng, 1, k ? 0 : output, k ? 0 : tokenCount, k ? output : 0, k,
              temperature, topP, topK, cands, vocab, prob, vocab) >>> 0;
          }
          if (id >= tokenCount) throw Error(`Pulse GPU returned an invalid token ID ${id}`);
          if (!ignoreEos && (id === graph.eos || tokenizer.isStop(id))) { finishReason = "stop"; break; }
          const chunk = tokenizer.decode(id, utf8);
          generated[n++] = id;
          text += chunk;
          last = performance.now();
          if (n === 1) first = last;
          else if (profile) stepStats!.push({ ...stats, textMs: last - t });
          onToken?.({ id, text: chunk });
          if (signal?.aborted) { finishReason = "abort"; break; }
          if (n === maxTokens) break;
          if (!queued && prompt.length + n > graph.kvCapacity) {
            await ensureKv(prompt.length + n, valid);
            if (signal?.aborted) { finishReason = "abort"; break; }
          }
          views();
          inputView[0] = id;
          const current = queued ?? step(n, 0, false);
          queued = greedy && n + 1 < maxTokens && prompt.length + n + 1 <= graph.kvCapacity
            ? step(n + 1, current.slot ^ 1, true)
            : undefined;
          await current.done;
          // The speculative next step may consume a stop token. Only claim
          // this confirmed input, never the last emitted but unfed token.
          prefix[valid++] = id;
          ({ slot: at, stats } = current);
        }
        text += utf8.decode();
        if (disk && ready && finishReason !== "abort") disk.save(prefix.slice(0, valid));
        const decodeMs = n > 1 ? last - first : 0;
        return {
          ids: generated.slice(0, n), promptIds: prompt.slice(), text, finishReason,
          stats: { reusedTokens, promptTokens: prompt.length, newTokens: n, tokenizeMs, prefillMs,
            ttftMs: n ? first - start : 0, decodeMs, decodeTokensPerSec: decodeMs > 0 ? (n - 1) * 1000 / decodeMs : 0,
            ...(profile ? { steps: stepStats } : {}),
          },
        };
      } catch (error) {
        if (!(error instanceof KvGrowthError)) valid = 0;
        throw error;
      } finally {
        // After a stop or abort the queued step has no use. Its KV entries are
        // past the end and get overwritten; only wait for its staging buffer.
        await queued?.done.catch(() => { valid = 0; });
        busy = false;
        if (gpu.error) release();
      }
    },
  } as Partial<Engine> as Engine;
  async function verifySubgroups(required: boolean) {
    const has = (id: number) => gpu.kernels.has(id);
    const ids = Uint32Array.from({ length: Math.min(context, 81) }, (_, i) => (785 + i * 997) % vocab);
    subgroup = 0;
    // Both paths overwrite everything from start onward, so seed the KV
    // prefix just once with plain kernels. Keep 80 tokens in the large tile.
    const start = Number(context > 80);
    if (start) {
      views();
      inputView[0] = ids[0];
      submit(0, 1, false, "core", 0);
    }
    async function logits(decode: boolean) {
      if (decode) {
        views();
        inputView[0] = ids[start];
        await submit(start, 1, true, "logits", 0);
      } else {
        await prefill(ids, undefined, "logits", 0, undefined, batch, start);
      }
      return io.floats(output, vocab).slice();
    }
    async function verify(mask: number, canFallback = false): Promise<boolean> {
      const previous = subgroup;
      try {
        const baseline = await logits(mask === DECODE);
        subgroup |= mask;
        const variant = await logits(mask === DECODE);
        let peak = 0, a = 0, b = 0;
        for (let i = 0; i < vocab; i++) {
          if (baseline[i] > baseline[a]) a = i;
          if (variant[i] > variant[b]) b = i;
          peak = Math.max(peak, Math.abs(baseline[i] - variant[i]));
        }
        // Only f16 subgroup-matrix accumulation (f16 -> f16 8x8x8 MMA across full K) differs
        // appreciably from the f16-activation f32-accumulator baseline; all other paths keep < 0.02.
        const limit = (mask & MATMUL) && activeSubgroupMatrix && prefillConfig.f16Activations ? 1.0 : 0.02;
        if (!(peak < limit) || a !== b) throw Error(`Pulse subgroup verification failed (max difference ${peak}, ids ${a}/${b})`);
        return true;
      } catch (error) {
        subgroup = previous;
        gpu.ready();
        if (required && !(mask & ATTENTION) && !canFallback) throw error;
        return false;
      }
    }
    if (context >= 2 && has(15) && has(16))
      await verify(DECODE);
    // WGSL does not guarantee linear lane mapping. Exercise the matmul
    // four-lane transposes and attention's 16-wide XOR rows across tiles,
    // including a final batch at a nonzero position when context permits.
    const attention = gpu.adapter?.subgroupMinSize! >= 16 && has(32) ? ATTENTION : 0;
    const verifyPrefill = async (canFallback: boolean) => {
      const matmul = has(18) && has(21) ? MATMUL : 0;
      if (matmul || attention) {
        if (!await verify(matmul | attention, canFallback) && attention && matmul)
          await verify(matmul, canFallback);
      }
    };
    await verifyPrefill(activeSubgroupMatrix);
    if (activeSubgroupMatrix && !(subgroup & MATMUL)) {
      activeSubgroupMatrix = false;
      if (prefillConfig.smFallback) {
        gpu.kernels.set(18, prefillConfig.smFallback[0]);
        gpu.kernels.set(21, prefillConfig.smFallback[1]);
      } else {
        gpu.kernels.delete(18);
        gpu.kernels.delete(21);
      }
      await verifyPrefill(false);
    }
    if (required && (subgroup & (DECODE | MATMUL)) !== (DECODE | MATMUL))
      throw Error("Pulse subgroup kernels are unavailable");
  }

  function release() {
    valid = 0;
    if (!wasm) return;
    wasmMemoryBytes = wasm.memory.buffer.byteLength;
    wasm = io = tokenizer = memory = inputView = outputWords = null!;
  }
  return engine;
}

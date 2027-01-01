// Capillary owns all GPU resources. A handle stays unique for the device lifetime.
type Bytes = Uint8Array<ArrayBuffer>
type Words = Uint32Array<ArrayBuffer>

export interface DeviceOptions {
  signal?: AbortSignal
  manifestUrl?: string | URL
  maxCommands?: number
  features?: GPUFeatureName[]
  optionalFeatures?: GPUFeatureName[]
  /** Lowers maxStorageBufferBindingSize, to test how a model is split on smaller GPUs. */
  bindingLimit?: number
  onLost?: (error: Error) => void
  /** Filled with the manifest and shader texts when given. */
  sources?: string[]
}

interface KernelSpec {
  id: number
  name: string
  file: string
  entry: string
  bindings: unknown[]
  params?: unknown[]
  constants?: Record<string, number>
  requires?: GPUFeatureName[]
  languageFeatures?: string[]
}

export interface Kernel {
  pipeline: GPUComputePipeline
  layout: GPUBindGroupLayout
  fields: number
  count: number
}

/** Copies `size` bytes of `source` to `target` after command number `after`. */
export interface Checkpoint {
  after: number
  source: number
  target: number
  offset: number
  size: number
}

export interface ReadMetrics {
  encodeMs?: number
  submitMs?: number
  waitMs?: number
  gpuMs?: number | null
  readCopyMs?: number
  bloodMs?: number
  uploadMs?: number
}

const round = (n: number, a: number) => Math.ceil(n / a) * a
const chunk = 4 * 1024 * 1024

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw Error('Capillary: ' + message)
}

async function source(url: string | URL, signal?: AbortSignal) {
  const response = await fetch(url, { signal })
  check(response.ok, url + ' HTTP ' + response.status)
  return response
}

export async function createDevice(
  memory: WebAssembly.Memory,
  {
    signal,
    manifestUrl = new URL('../kernels/manifest.json', import.meta.url),
    maxCommands = 2048,
    features = [],
    optionalFeatures = [],
    bindingLimit,
    onLost,
    sources,
  }: DeviceOptions = {},
): Promise<Capillary> {
  check(
    navigator.gpu,
    'WebGPU unavailable. Use a secure context and a WebGPU browser.',
  )
  const adapter = await navigator.gpu.requestAdapter()
  check(adapter, 'no WebGPU adapter')
  const requiredLimits: Record<string, number> = {}
  for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize'] as const)
    requiredLimits[key] = Math.min(adapter.limits[key], 0xfffffffc)
  if (bindingLimit !== undefined)
    requiredLimits.maxStorageBufferBindingSize = Math.min(requiredLimits.maxStorageBufferBindingSize, bindingLimit)
  const device = await adapter.requestDevice({
    requiredLimits,
    requiredFeatures: [...new Set([...features, ...optionalFeatures.filter(f => adapter.features.has(f))])],
  })
  const api = new Capillary(device, memory)
  api.adapter = adapter.info
  api.onLost = onLost
  device.lost.then((info) => {
    if (api.error) return
    api.destroy(
      Error(
        'Capillary: WebGPU device lost: ' + info.reason + ' ' + info.message,
      ),
    )
  })
  device.addEventListener('uncapturederror', (event) =>
    api.destroy(event.error as unknown as Error),
  )
  try {
    const url = new URL(manifestUrl, location.href)
    const text = await (await source(url, signal)).text()
    if (sources) sources[0] = text
    const manifest = JSON.parse(text)
    const seen = new Set<number>()
    const specs: KernelSpec[] = []
    for (const k of (manifest.kernels ?? manifest) as KernelSpec[]) {
      if (k.requires?.some((f) => !device.features.has(f))) continue
      if (k.languageFeatures?.some(f => !navigator.gpu.wgslLanguageFeatures?.has(f))) continue
      check(
        Number.isInteger(k.id) &&
          k.id >= 0 &&
          k.id <= 0xffffffff &&
          !seen.has(k.id),
        'bad kernel id',
      )
      seen.add(k.id)
      specs.push(k)
    }
    const compiled = await Promise.all(specs.map(async (k, index) => {
      const fields = k.params?.length ?? 0
      const count = k.bindings.length - Number(fields > 0)
      const code = await (await source(new URL(k.file, url), signal)).text()
      if (sources) sources[index + 1] = code
      const optional = k.requires?.length
      let module: GPUShaderModule, validation: Promise<GPUError | null> | undefined
      if (optional) device.pushErrorScope('validation')
      // Pop synchronously before any other compiler can push on this device.
      try {
        module = device.createShaderModule({ code, label: k.name })
      } finally {
        if (optional) validation = device.popErrorScope()
      }
      if (optional && await validation) return null
      let pipeline: GPUComputePipeline
      try {
        pipeline = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module, entryPoint: k.entry, constants: k.constants ?? {} },
        })
      } catch (error) {
        if (k.requires?.length) return null
        throw error
      }
      return { id: k.id, pipeline, fields, count }
    }))
    let width = 0
    for (const entry of compiled) {
      if (!entry) continue
      api.kernels.set(entry.id, {
        pipeline: entry.pipeline,
        layout: entry.pipeline.getBindGroupLayout(0),
        fields: entry.fields,
        count: entry.count,
      })
      width = Math.max(width, entry.fields)
    }
    check(
      Number.isSafeInteger(maxCommands) && maxCommands > 0,
      'invalid command capacity',
    )
    api.capacity = maxCommands
    api.stride = round(width * 4, device.limits.minUniformBufferOffsetAlignment)
    if (width) {
      api.params = new Uint32Array((api.stride / 4) * maxCommands)
      api.uniform = api.make(
        api.params.byteLength,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      )
    }
    api.ready()
    return api
  } catch (error) {
    api.destroy()
    throw error
  }
}

export class Capillary {
  declare device: GPUDevice
  declare memory: WebAssembly.Memory
  declare limits: GPUSupportedLimits
  declare adapter: GPUAdapterInfo
  declare onLost: ((error: Error) => void) | undefined
  declare error: Error | undefined
  declare bytes: Bytes
  declare words: Words
  declare params: Words
  declare uniform: GPUBuffer
  declare capacity: number
  declare stride: number
  declare timer: { queries: GPUQuerySet; resolved: GPUBuffer; writes: GPUComputePassTimestampWrites } | null | undefined
  buffers = new Map<number, GPUBuffer>()
  kernels = new Map<number, Kernel>()
  slots: { kernel: Kernel; key: Words; group: GPUBindGroup }[] = []
  stages: GPUBuffer[] = []
  pending = new Set<number>()
  next = 1
  gpuBytes = 0
  submission: (GPUCommandBuffer | null)[] = [null]

  constructor(device: GPUDevice, memory: WebAssembly.Memory) {
    this.device = device
    this.memory = memory
    this.limits = device.limits
  }

  ready() {
    if (this.error) throw this.error
    if (this.bytes?.buffer !== this.memory.buffer) {
      this.bytes = new Uint8Array(this.memory.buffer)
      this.words = new Uint32Array(this.memory.buffer)
    }
  }

  make(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    check(
      Number.isSafeInteger(size) &&
        size > 0 &&
        size % 4 === 0 &&
        size <= this.limits.maxBufferSize,
      'invalid buffer size',
    )
    const buffer = this.device.createBuffer({ size, usage })
    this.gpuBytes += size
    return buffer
  }

  alloc(size: number): number {
    this.ready()
    check(this.next <= 0xffffffff, 'handles exhausted')
    const buffer = this.make(
      size,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    )
    this.buffers.set(this.next, buffer)
    return this.next++
  }

  range(handle: number, offset: number, size: number): GPUBuffer {
    const buffer = this.buffers.get(handle)
    check(
      buffer &&
        Number.isInteger(offset) &&
        offset >= 0 &&
        offset % 4 === 0 &&
        Number.isInteger(size) &&
        size > 0 &&
        size % 4 === 0 &&
        offset + size <= buffer.size,
      'invalid buffer range',
    )
    return buffer
  }

  free(handle: number) {
    this.ready()
    const buffer = this.range(handle, 0, 4)
    this.buffers.delete(handle)
    this.slots.length = 0
    this.gpuBytes -= buffer.size
    buffer.destroy()
  }

  upload(handle: number, ptr: number, size: number, offset = 0) {
    this.ready()
    const buffer = this.range(handle, offset, size)
    check(
      Number.isInteger(ptr) && ptr >= 0 && ptr + size <= this.bytes.length,
      'invalid WASM range',
    )
    for (let i = 0; i < size; i += chunk)
      this.device.queue.writeBuffer(
        buffer,
        offset + i,
        this.bytes,
        ptr + i,
        Math.min(chunk, size - i),
      )
  }

  async uploadStream(handle: number, stream: ReadableStream<Bytes>, size: number, offset = 0) {
    this.ready()
    const buffer = this.range(handle, offset, size)
    const scratch = new Uint8Array(Math.min(size, chunk))
    const reader = stream.getReader()
    let filled = 0
    try {
      for (;;) {
        const { done, value } = await reader.read()
        this.ready()
        check(this.buffers.get(handle) === buffer, 'upload buffer freed')
        if (done) break
        check(value.length <= size - filled, 'long stream')
        for (let i = 0; i < value.length;) {
          const n = Math.min(scratch.length - filled, value.length - i)
          scratch.set(value.subarray(i, i + n), filled)
          filled += n
          i += n
          if (filled === scratch.length || filled === size) {
            this.device.queue.writeBuffer(buffer, offset, scratch, 0, filled)
            offset += filled
            size -= filled
            filled = 0
          }
        }
      }
      check(size === 0, 'short stream')
    } catch (error) {
      reader.cancel(error).catch(() => {})
      throw error
    } finally {
      reader.releaseLock()
    }
  }

  group(slot: number, kernel: Kernel, start: number, end: number): GPUBindGroup {
    const w = this.words
    const hit = this.slots[slot]
    if (hit?.kernel === kernel) {
      let i = start
      while (i < end && hit.key[i - start] === w[i]) i++
      if (i === end) return hit.group
    }
    const entries: GPUBindGroupEntry[] = []
    for (let i = start; i < end; i += 3) {
      const offset = w[i + 1],
        size = w[i + 2]
      check(
        offset % this.limits.minStorageBufferOffsetAlignment === 0 &&
          size <= this.limits.maxStorageBufferBindingSize,
        'invalid storage binding',
      )
      const buffer = this.range(w[i], offset, size)
      entries.push({
        binding: entries.length,
        resource: { buffer, offset, size },
      })
    }
    if (kernel.fields)
      entries.push({
        binding: entries.length,
        resource: {
          buffer: this.uniform,
          offset: slot * this.stride,
          size: round(kernel.fields * 4, 16),
        },
      })
    const group = this.device.createBindGroup({
      layout: kernel.layout,
      entries,
    })
    this.slots[slot] = { kernel, key: w.slice(start, end), group }
    return group
  }

  replay(ptr: number, length: number) {
    this.submit(this.encode(ptr, length))
  }

  encode(ptr: number, length: number, capture?: Checkpoint[], timing?: unknown): GPUCommandEncoder {
    this.ready()
    const w = this.words
    let p = ptr / 4
    const end = p + length
    check(
      Number.isInteger(p) &&
        p >= 0 &&
        Number.isInteger(length) &&
        length > 0 &&
        end <= w.length,
      'invalid list',
    )
    const encoder = this.device.createCommandEncoder()
    if (timing && !this.timer) {
      const queries = this.device.createQuerySet({ type: 'timestamp', count: 2 })
      const resolved = this.make(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC)
      this.timer = { queries, resolved, writes: { querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }
    }
    let pass = timing ? encoder.beginComputePass({ timestampWrites: this.timer!.writes }) : encoder.beginComputePass()
    let checkpoint = 0
    let slot = 0,
      used = 0
    while (p < end) {
      check(
        slot < this.capacity && p + 6 <= end,
        'command capacity or truncated header',
      )
      const k = this.kernels.get(w[p++])
      const x = w[p++],
        y = w[p++],
        z = w[p++]
      const limit = this.limits.maxComputeWorkgroupsPerDimension
      check(x <= limit && y <= limit && z <= limit, 'dispatch too large')
      check(
        k && w[p++] === k.count && w[p++] === k.fields,
        'unknown kernel or manifest mismatch',
      )
      const params = p + 3 * k.count
      check(params + k.fields <= end, 'truncated bindings or params')
      pass.setPipeline(k.pipeline)
      pass.setBindGroup(0, this.group(slot, k, p, params))
      p = params
      if (k.fields) {
        used = (slot * this.stride) / 4
        for (let j = 0; j < k.fields; j++) this.params[used++] = w[p++]
      }
      pass.dispatchWorkgroups(x, y, z)
      slot++
      if (capture && capture[checkpoint]?.after === slot) {
        pass.end()
        const { source, target, offset, size } = capture[checkpoint++]
        encoder.copyBufferToBuffer(this.range(source, 0, size), 0, this.range(target, offset, size), offset, size)
        pass = encoder.beginComputePass()
      }
    }
    pass.end()
    if (used)
      this.device.queue.writeBuffer(this.uniform, 0, this.params, 0, used)
    return encoder
  }

  submit(encoder: GPUCommandEncoder) {
    this.submission[0] = encoder.finish()
    this.device.queue.submit(this.submission as GPUCommandBuffer[])
    this.submission[0] = null
  }

  // Each slot has its own staging buffer, so one read can be queued behind
  // another. `feed` is [source, target]: after the list, the first word of
  // source is copied to target, where a later list can use it.
  async read(
    handle: number, offset: number, size: number, ptr: number, listPtr?: number, listWords?: number,
    capture?: Checkpoint[], metrics?: ReadMetrics, slot = 0, feed?: [source: number, target: number],
  ): Promise<void> {
    this.ready()
    check(!this.pending.has(slot), 'read already pending')
    const buffer = this.range(handle, offset, size)
    check(
      Number.isInteger(ptr) && ptr >= 0 && ptr + size <= this.bytes.length,
      'invalid WASM destination',
    )
    const timing = metrics && this.device.features.has('timestamp-query')
    const ts = round(size, 8)
    const stageSize = timing ? ts + 16 : size
    let staging = this.stages[slot]
    if (!staging || staging.size < stageSize) {
      if (staging) {
        this.gpuBytes -= staging.size
        staging.destroy()
      }
      staging = this.stages[slot] = this.make(
        stageSize,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      )
    }
    const encodeStart = metrics && performance.now()
    const encoder =
      listPtr === undefined
        ? this.device.createCommandEncoder()
        : this.encode(listPtr, listWords!, capture, timing)
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, size)
    if (feed) encoder.copyBufferToBuffer(this.range(feed[0], 0, 4), 0, this.range(feed[1], 0, 4), 0, 4)
    if (timing) {
      const { queries, resolved } = this.timer!
      encoder.resolveQuerySet(queries, 0, 2, resolved, 0)
      encoder.copyBufferToBuffer(resolved, 0, staging, ts, 16)
    }
    const submitStart = metrics && performance.now()
    this.submit(encoder)
    const waitStart = metrics && performance.now()
    this.pending.add(slot)
    try {
      await staging.mapAsync(GPUMapMode.READ, 0, stageSize)
      const mappedAt = metrics && performance.now()
      this.ready()
      const mapped = staging.getMappedRange(0, stageSize)
      this.bytes.set(new Uint8Array(mapped, 0, size), ptr)
      if (metrics) {
        metrics.encodeMs = submitStart! - encodeStart!
        metrics.submitMs = waitStart! - submitStart!
        metrics.waitMs = mappedAt! - waitStart!
        metrics.gpuMs = null
        if (timing) {
          const stamps = new DataView(mapped)
          metrics.gpuMs = Number(stamps.getBigUint64(ts + 8, true) - stamps.getBigUint64(ts, true)) / 1e6
        }
        metrics.readCopyMs = performance.now() - mappedAt!
      }
    } catch (error) {
      throw this.error ?? error
    } finally {
      staging.unmap()
      this.pending.delete(slot)
    }
  }

  destroy(error?: Error) {
    if (this.error) return
    this.error = error ?? Error('Capillary: device destroyed')
    for (const buffer of this.buffers.values()) buffer.destroy()
    this.uniform?.destroy()
    for (const stage of this.stages) stage?.destroy()
    this.timer?.resolved.destroy()
    this.timer?.queries.destroy()
    this.device.destroy()
    this.memory = this.words = this.bytes = this.params = null!
    this.timer = this.uniform = null!
    this.stages.length = 0
    this.buffers.clear()
    this.kernels.clear()
    this.slots.length = 0
    this.gpuBytes = 0
    if (error) this.onLost?.(error)
  }
}

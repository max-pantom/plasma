// Capillary owns all GPU resources. A handle stays unique for the device lifetime.
const round = (n, a) => Math.ceil(n / a) * a
const chunk = 4 * 1024 * 1024

function check(ok, message) {
  if (!ok) throw Error('Capillary: ' + message)
}

async function source(url) {
  const response = await fetch(url)
  check(response.ok, url + ' HTTP ' + response.status)
  return response
}

export async function createDevice(
  memory,
  {
    manifestUrl = new URL('../kernels/manifest.json', import.meta.url),
    maxCommands = 2048,
    features = [],
    onLost,
  } = {},
) {
  check(
    navigator.gpu,
    'WebGPU unavailable. Use a secure context and a WebGPU browser.',
  )
  const adapter = await navigator.gpu.requestAdapter()
  check(adapter, 'no WebGPU adapter')
  const requiredLimits = {}
  for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize'])
    requiredLimits[key] = Math.min(adapter.limits[key], 0xfffffffc)
  const device = await adapter.requestDevice({
    requiredLimits,
    requiredFeatures: features,
  })
  const api = new Capillary(device, memory)
  device.lost.then((info) => {
    if (api.error) return
    api.destroy(
      Error(
        'Capillary: WebGPU device lost: ' + info.reason + ' ' + info.message,
      ),
    )
    onLost?.(api.error)
  })
  device.addEventListener('uncapturederror', (event) =>
    api.destroy(event.error),
  )
  try {
    const url = new URL(manifestUrl, location.href)
    const manifest = await (await source(url)).json()
    let width = 0
    for (const k of manifest.kernels ?? manifest) {
      if (k.requires?.some((f) => !device.features.has(f))) continue
      check(
        Number.isInteger(k.id) &&
          k.id >= 0 &&
          k.id <= 0xffffffff &&
          !api.kernels.has(k.id),
        'bad kernel id',
      )
      const fields = k.params?.length ?? 0
      const count = k.bindings.length - Number(fields > 0)
      const code = await (await source(new URL(k.file, url))).text()
      const module = device.createShaderModule({ code, label: k.name })
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: k.entry, constants: k.constants ?? {} },
      })
      api.kernels.set(k.id, {
        pipeline,
        layout: pipeline.getBindGroupLayout(0),
        fields,
        count,
      })
      width = Math.max(width, fields)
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

class Capillary {
  buffers = new Map()
  kernels = new Map()
  slots = []
  next = 1
  gpuBytes = 0
  submission = [null]

  constructor(device, memory) {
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

  make(size, usage) {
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

  alloc(size) {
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

  range(handle, offset, size) {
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

  free(handle) {
    this.ready()
    const buffer = this.range(handle, 0, 4)
    this.buffers.delete(handle)
    this.slots.length = 0
    this.gpuBytes -= buffer.size
    buffer.destroy()
  }

  upload(handle, ptr, size, offset = 0) {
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

  async uploadStream(handle, stream, size, offset = 0) {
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

  group(slot, kernel, start, end) {
    const w = this.words
    const hit = this.slots[slot]
    if (hit?.kernel === kernel) {
      let i = start
      while (i < end && hit.key[i - start] === w[i]) i++
      if (i === end) return hit.group
    }
    const entries = []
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

  replay(ptr, length) {
    this.submit(this.encode(ptr, length))
  }

  encode(ptr, length) {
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
    const pass = encoder.beginComputePass()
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
    }
    pass.end()
    if (used)
      this.device.queue.writeBuffer(this.uniform, 0, this.params, 0, used)
    return encoder
  }

  submit(encoder) {
    this.submission[0] = encoder.finish()
    this.device.queue.submit(this.submission)
    this.submission[0] = null
  }

  async read(handle, offset, size, ptr, listPtr, listWords) {
    this.ready()
    check(!this.busy, 'read already pending')
    const buffer = this.range(handle, offset, size)
    check(
      Number.isInteger(ptr) && ptr >= 0 && ptr + size <= this.bytes.length,
      'invalid WASM destination',
    )
    if (!this.stage || this.stage.size < size) {
      if (this.stage) {
        this.gpuBytes -= this.stage.size
        this.stage.destroy()
      }
      this.stage = this.make(
        size,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      )
    }
    const encoder =
      listPtr === undefined
        ? this.device.createCommandEncoder()
        : this.encode(listPtr, listWords)
    encoder.copyBufferToBuffer(buffer, offset, this.stage, 0, size)
    this.submit(encoder)
    this.busy = true
    try {
      await this.stage.mapAsync(GPUMapMode.READ, 0, size)
      this.ready()
      this.bytes.set(new Uint8Array(this.stage.getMappedRange(0, size)), ptr)
    } catch (error) {
      throw this.error ?? error
    } finally {
      this.stage.unmap()
      this.busy = false
    }
  }

  destroy(error = Error('Capillary: device destroyed')) {
    if (this.error) return
    this.error = error
    this.device.destroy()
    this.memory = this.words = this.bytes = this.params = null
    this.buffers.clear()
    this.kernels.clear()
    this.slots.length = 0
    this.gpuBytes = 0
  }
}

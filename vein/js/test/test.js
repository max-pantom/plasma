import { createDevice } from '../capillary.js'

function assert(condition) {
  if (!condition) throw Error('assertion failed')
}
async function rejects(fn, pattern) {
  try {
    await fn()
  } catch (e) {
    if (pattern.test(e.message)) return
    throw e
  }
  throw Error('Expected ' + pattern)
}

export async function run() {
  const memory = new WebAssembly.Memory({ initial: 66 })
  const lost = Promise.withResolvers()
  const gpu = await createDevice(memory, {
    manifestUrl: 'manifest.json',
    maxCommands: 2,
    onLost: lost.resolve,
  })
  try {
    const { vendor, architecture } = gpu.device.adapterInfo
    assert(vendor === 'apple')
    const base = gpu.gpuBytes
    const size = 4 * 1024 * 1024 + 4
    const a = gpu.alloc(size),
      b = gpu.alloc(size),
      c = gpu.alloc(4),
      d = gpu.alloc(4)
    assert(a && gpu.gpuBytes === base + 2 * size + 8)
    let w = new Uint32Array(memory.buffer)
    w[size / 4 - 1] = 3
    gpu.upload(a, 0, size)
    const bytes = new Uint8Array(size)
    bytes[size - 4] = 7
    await gpu.uploadStream(
      b,
      new ReadableStream({
        start(controller) {
          controller.enqueue(bytes.subarray(0, 3))
          controller.enqueue(bytes.subarray(3, size - 2))
          controller.enqueue(bytes.subarray(size - 2))
          controller.close()
        },
      }),
      size,
    )
    await rejects(
      () => gpu.uploadStream(c, new Blob([bytes.slice(0, 3)]).stream(), 4),
      /short/,
    )
    await rejects(
      () => gpu.uploadStream(c, new Blob([bytes.slice(0, 5)]).stream(), 4),
      /long/,
    )
    w.set([
      42,
      1,
      1,
      1,
      3,
      1,
      a,
      size - 4,
      4,
      b,
      size - 4,
      4,
      c,
      0,
      4,
      1,
      42,
      1,
      1,
      1,
      3,
      1,
      c,
      0,
      4,
      b,
      size - 4,
      4,
      d,
      0,
      4,
      2,
    ])
    await rejects(() => gpu.replay(0, 31), /truncated/)
    gpu.replay(0, 32)
    const group = gpu.slots[0].group
    const pending = gpu.read(d, 0, 4, 128)
    memory.grow(1)
    await rejects(() => gpu.read(d, 0, 4, 128), /pending/)
    await pending
    w = new Uint32Array(memory.buffer)
    assert(w[32] === 20)
    w[15] = 10
    await gpu.read(d, 0, 4, 128, 0, 32)
    assert(group === gpu.slots[0].group)
    assert(w[32] === 29)
    w[6] = b
    gpu.replay(0, 32)
    await gpu.read(d, 0, 4, 128)
    assert(w[32] === 33)
    gpu.free(a)
    await rejects(() => gpu.upload(a, 0, 4), /range/)
    assert(gpu.gpuBytes === base + size + 12)
    gpu.device.destroy()
    assert((await lost.promise).message.includes('device lost'))
    await rejects(() => gpu.alloc(4), /lost/)
    assert(gpu.gpuBytes === 0)
    return { vendor, architecture, tests: 'passed' }
  } finally {
    gpu.destroy()
  }
}

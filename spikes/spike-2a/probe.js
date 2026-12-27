export async function run() {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('WebGPU unavailable')
  const { vendor, architecture, description } = adapter.info
  if (!/apple/i.test(vendor + description))
    throw Error('Expected Apple GPU: ' + vendor + description)
  const {
    maxBufferSize,
    maxStorageBufferBindingSize,
    maxComputeWorkgroupSizeX,
  } = adapter.limits
  const d = await adapter.requestDevice()
  const {
    instance: { exports: w },
  } = await WebAssembly.instantiate(
    await (await fetch('probe.wasm')).arrayBuffer(),
    {},
  )
  const ptr = w.blood_alloc(28000, 16) >>> 0
  const words = new Uint32Array(w.memory.buffer, ptr, 7000)
  const buffers = [
    null,
    ...[1, 2, 3].map(() =>
      d.createBuffer({
        size: 256,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC,
      }),
    ),
  ]
  const read = d.createBuffer({
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  for (const j of [1, 2])
    d.queue.writeBuffer(
      buffers[j],
      0,
      Uint32Array.from({ length: 64 }, (_, i) => i * j + j),
    )
  const pipeline = await d.createComputePipelineAsync({
    layout: 'auto',
    compute: {
      entryPoint: 'add',
      module: d.createShaderModule({
        code: `
    @group(0) @binding(0) var<storage,read> a:array<u32>;
    @group(0) @binding(1) var<storage,read> b:array<u32>;
    @group(0) @binding(2) var<storage,read_write> c:array<u32>;
    @compute @workgroup_size(64) fn add(@builtin(local_invocation_index) i:u32){c[i]=a[i]+b[i];}`,
      }),
    },
  })
  const group = d.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers
      .slice(1)
      .map((buffer, binding) => ({ binding, resource: { buffer } })),
  })
  async function measure(n, separate, list) {
    d.queue.writeBuffer(buffers[3], 0, new Uint32Array(64))
    const start = performance.now()
    let encoder, pass
    if (list) w.record(ptr, 7000, n)
    for (let i = 0; i < n; i++) {
      if (!list) w.record(ptr, 7000, 1)
      const p = list ? 7 * i : 0
      if (
        words[p] !== 1 ||
        words[p + 1] !== 1 ||
        words[p + 2] !== 2 ||
        words[p + 3] !== 3
      )
        throw Error('invalid command')
      if (!i || separate) {
        encoder = d.createCommandEncoder()
        pass = encoder.beginComputePass()
      }
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(words[p + 4], words[p + 5], words[p + 6])
      if (separate || i === n - 1) {
        pass.end()
        if (i === n - 1) encoder.copyBufferToBuffer(buffers[3], 0, read, 0, 256)
        d.queue.submit([encoder.finish()])
      }
    }
    const submit = performance.now() - start
    await read.mapAsync(GPUMapMode.READ)
    const total = performance.now() - start
    if (
      !new Uint32Array(read.getMappedRange()).every((x, i) => x === 3 * (i + 1))
    )
      throw Error('wrong sum')
    read.unmap()
    return [submit, total]
  }
  const cases = [
    [1, true, false],
    [1000, true, false],
    [1000, false, false],
    [1000, false, true],
  ]
  const samples = cases.map(() => [])
  for (let r = 0; r < 10; r++)
    for (let j = 0; j < 4; j++) {
      const k = (j + r) % 4
      const pair = await measure(...cases[k])
      if (r) samples[k].push(pair)
    }
  function stats(a) {
    a.sort((x, y) => x - y)
    return [a[0], a[4], a[8]].map((x) => +x.toFixed(4))
  }
  const crossing = []
  for (let r = 0; r < 9; r++) {
    const t = performance.now()
    for (let i = 0; i < 100000; i++) w.record(ptr, 7000, 1)
    crossing.push((performance.now() - t) * 10)
  }
  d.destroy()
  return {
    vendor,
    architecture,
    description,
    maxBufferSize,
    maxStorageBufferBindingSize,
    maxComputeWorkgroupSizeX,
    features: [...adapter.features],
    recordNs: stats(crossing),
    ms: samples.map((a) => ({
      submit: stats(a.map((x) => x[0])),
      total: stats(a.map((x) => x[1])),
    })),
  }
}

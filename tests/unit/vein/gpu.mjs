const sourceRoot = new URL('../../../vein/kernels/', import.meta.url);
const usage = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export async function makeGpu(adapter, timing, features = []) {
  const timestamps = timing && adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: [...new Set([...features]), ...(timestamps ? ['timestamp-query'] : [])],
  });
  let failure;
  device.addEventListener('uncapturederror', event => { failure = event.error; });
  const manifest = await (await fetch(new URL('manifest.json', sourceRoot))).json();
  const pipelines = new Map();
  for (const spec of manifest) {
    if (spec.requires?.some(feature => !features.includes(feature)) ||
        spec.languageFeatures?.some(feature => !navigator.gpu.wgslLanguageFeatures.has(feature))) continue;
    const code = await (await fetch(new URL(spec.file, sourceRoot))).text();
    const module = device.createShaderModule({ label: spec.name, code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (errors.length) throw Error(`${spec.name}: ${errors.map(e => `${e.lineNum}: ${e.message}`).join('\n')}`);
    const pipeline = await device.createComputePipelineAsync({
      label: spec.name, layout: 'auto', compute: { module, entryPoint: spec.entry },
    });
    pipelines.set(spec.name, { spec, pipeline });
  }
  function buffer(data, flags = usage()) {
    const size = typeof data === 'number' ? data : data.byteLength;
    const result = device.createBuffer({ size, usage: flags, mappedAtCreation: typeof data !== 'number' });
    if (typeof data !== 'number') {
      new Uint8Array(result.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, size));
      result.unmap();
    }
    return result;
  }
  function command(name, buffers, values, counts) {
    const { pipeline, spec } = pipelines.get(name);
    if (buffers.length !== spec.bindings.length - 1 || Object.keys(values).length !== spec.params.length) {
      throw Error(`Bad binding or parameter count for ${name}`);
    }
    const bytes = new Uint8Array(spec.params.length * 4);
    const view = new DataView(bytes.buffer);
    for (const [i, { name: key, type }] of spec.params.entries()) {
      if (!(key in values)) throw Error(`Missing ${name}.${key}`);
      view[type === 'f32' ? 'setFloat32' : 'setUint32'](i * 4, values[key], true);
    }
    const uniform = buffer(bytes, GPUBufferUsage.UNIFORM);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...buffers, uniform].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return { pipeline, group, uniform, counts };
  }
  function submit(commands, stamp) {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass(stamp ? { timestampWrites: {
      querySet: stamp.queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1,
    } } : {});
    for (const { pipeline, group, counts } of commands) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...counts);
    }
    pass.end();
    if (stamp) {
      encoder.resolveQuerySet(stamp.queries, 0, 2, stamp.resolve, 0);
      encoder.copyBufferToBuffer(stamp.resolve, 0, stamp.readback, 0, 16);
    }
    device.queue.submit([encoder.finish()]);
  }
  async function read(source, type, bytes = source.size) {
    const dest = buffer(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, dest, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await dest.mapAsync(GPUMapMode.READ);
    const value = new type(dest.getMappedRange().slice(0));
    dest.destroy();
    if (failure) throw failure;
    return value;
  }
  async function time(commands, { repeat = 1, label = '', readToken } = {}) {
    if (!timing) return;
    const repeated = Array.from({ length: repeat }, () => commands).flat();
    const stamp = timestamps ? {
      queries: device.createQuerySet({ type: 'timestamp', count: 2 }),
      resolve: buffer(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC),
      readback: buffer(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
    } : undefined;
    const gpuTimes = [], wallTimes = [];
    for (let i = 0; i < 6; i++) {
      const start = performance.now();
      submit(repeated, stamp);
      if (readToken) await read(readToken, Uint32Array, 4);
      if (stamp) {
        await stamp.readback.mapAsync(GPUMapMode.READ);
        const [begin, end] = new BigUint64Array(stamp.readback.getMappedRange());
        if (i) gpuTimes.push(Number(end - begin) / repeat / 1000);
        stamp.readback.unmap();
      } else {
        await device.queue.onSubmittedWorkDone();
      }
      if (i) wallTimes.push((performance.now() - start) * 1000 / repeat);
    }
    function series(times) {
      const [min, , median, , max] = times.sort((a, b) => a - b);
      return `${median.toFixed(1)} [${min.toFixed(1)}–${max.toFixed(1)}]`;
    }
    console.log(`PROVISIONAL ${label}: ${stamp ? `GPU ${series(gpuTimes)} µs, ` : ''}wall ${series(wallTimes)} µs`);
    stamp?.queries.destroy();
    stamp?.resolve.destroy();
    stamp?.readback.destroy();
    if (failure) throw failure;
  }
  return { device, pipelines, buffer, command, submit, read, time };
}

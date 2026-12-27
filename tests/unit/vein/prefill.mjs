// Run under bench/step2/heavy-lock.sh. Arguments are alternative shaders. A first
// `// tile: R T` comment sets the rows x tokens one workgroup covers (default 32 32).
// Each line reports GFLOP/s and the largest absolute difference from the first shader.
import { readFileSync } from 'node:fs';
import { startServer } from '../../../bench/step2/lib/server.mjs';
import { launch, adapterInfo } from '../../../bench/step2/lib/browser.mjs';

const files = ['vein/kernels/matmul_q4_prefill.wgsl', ...process.argv.slice(2)];
const server = await startServer();
const browser = await launch();
try {
  const page = browser.page;
  await page.goto(server.origin + '/repo/tests/unit/vein/index.html');
  console.log(browser.version, (await adapterInfo(page)).vendor, files);
  console.log(await page.evaluate(async sources => {
    const { openGguf, splitBlocks } = await import('./gguf.mjs');
    const gguf = await openGguf({
      size: Number.MAX_SAFE_INTEGER,
      slice: (a, b) => ({ arrayBuffer: async () => {
        const res = await fetch('/models/qwen2.5-0.5b-instruct-q4_0.gguf',
          { headers: { Range: 'bytes=' + a + '-' + (b - 1) } });
        if (res.status !== 206) throw Error('GGUF range read failed');
        return res.arrayBuffer();
      }}),
    });
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice({
      requiredFeatures: ['shader-f16', 'subgroups'].filter(x => adapter.features.has(x)),
    });
    const pipelines = await Promise.all(sources.map(async (code, i) => {
      const module = device.createShaderModule({ code });
      const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
      if (errors.length) throw Error([i, ...errors.map(m => m.lineNum + ' ' + m.message)].join(' '));
      return device.createComputePipelineAsync({
        layout: 'auto', compute: { module, entryPoint: 'main' },
      });
    }));
    const results = { subgroup: [adapter.info.subgroupMinSize, adapter.info.subgroupMaxSize] };
    for (const projection of ['attn_q', 'attn_k', 'ffn_up', 'ffn_down']) {
      const name = 'blk.0.' + projection + '.weight';
      const { shape: [width, rows], type } = gguf.tensors[name];
      if (type !== 2) throw Error(name);
      const data = [...splitBlocks(await gguf.rows(name, 0, rows), 4),
        Float32Array.from({ length: 32 * width }, (_, i) => Math.sin(i)),
        new Float32Array(rows), new Float32Array(rows * 32),
        new Uint32Array([width, rows, 32, 0, rows, 0, 0])];
      const entries = data.map((array, binding) => {
        const buffer = device.createBuffer({ size: array.byteLength,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | (binding === 5 ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) });
        device.queue.writeBuffer(buffer, 0, array);
        return { binding, resource: { buffer } };
      });
      const groups = pipelines.map(p => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries }));
      const samples = pipelines.map(() => []);
      const repeats = Math.ceil(4e8 / (width * rows));
      const counts = sources.map(code => {
        const m = code.match(/\/\/ tile: (\d+) (\d+)/);
        const [r, t] = m ? [+m[1], +m[2]] : [32, 32];
        return [Math.ceil(rows / r), Math.ceil(32 / t)];
      });
      const output = entries[4].resource.buffer;
      const diffs = [];
      let reference;
      for (let i = 0; i < pipelines.length; i++) {
        const staging = device.createBuffer({ size: output.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = device.createCommandEncoder();
        encoder.clearBuffer(output);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipelines[i]);
        pass.setBindGroup(0, groups[i]);
        pass.dispatchWorkgroups(...counts[i]);
        pass.end();
        encoder.copyBufferToBuffer(output, 0, staging, 0, output.size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const got = new Float32Array(staging.getMappedRange().slice(0));
        staging.destroy();
        reference ??= got;
        diffs.push(Number(got.reduce((m, v, k) => Math.max(m, Math.abs(v - reference[k])), 0).toExponential(1)));
      }
      for (let round = 0; round < 8; round++) {
        for (let j = 0; j < pipelines.length; j++) {
          const i = (round + j) % pipelines.length;
          const encoder = device.createCommandEncoder();
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipelines[i]);
          pass.setBindGroup(0, groups[i]);
          for (let n = 0; n < repeats; n++) pass.dispatchWorkgroups(...counts[i]);
          pass.end();
          const command = encoder.finish();
          const start = performance.now();
          device.queue.submit([command]);
          await device.queue.onSubmittedWorkDone();
          const ms = performance.now() - start;
          if (round) samples[i].push(64 * width * rows * repeats / ms / 1e6);
        }
      }
      results[projection] = { gflops: samples.map(s => Math.round(s.sort((a, b) => a - b)[3])), diff: diffs };
      for (const e of entries) e.resource.buffer.destroy();
    }
    return results;
  }, files.map(file => readFileSync(file, 'utf8'))));
} finally {
  await browser.close();
  server.close();
}

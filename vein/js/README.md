# Capillary

Import `createDevice` from `./capillary.js`. Pass the Blood instance's exported WebAssembly.Memory. Each bridge owns one GPUDevice, one stream of commands and one outstanding read at most.

```js
const gpu = await createDevice(wasm.memory, { onLost: error => abort(error) })
try {
  const token = gpu.alloc(4)
  // Load weights, then give Blood the handles and reusable command/output storage.
  while (!signal.aborted) {
    const used = wasm.recordStep(listPtr, capacity, token) >>> 0
    if (!used) throw Error('recording failed')
    await gpu.read(token, 0, 4, resultPtr, listPtr, used)
    if (signal.aborted || wasm.consumeToken(resultPtr)) break
  }
} finally {
  gpu.destroy()
}
```

The two WASM export names above are illustrative integration hooks. JS owns the asynchronous loop. Blood records prefill or decode synchronously, returns the used word count, then yields to JS. The six-argument read encodes the list and final copy in one submission. Once mapping resolves, Blood can consume the token or sample from copied logits and update its state. Keep scratch pointers allocated until completion. Check cancellation between submissions. For a long prefill, replay complete chunks before the final read. Queue order preserves dependencies.

## Wire format

Create `vein.Device {}` per list, or reset its `used` cursor to zero. Call `device.dispatch(mut words, kernel, bindings, params, x, y, z)` with a mutable u32 slice, a slice of `vein.Binding { handle, offset, size }` and raw parameter words. False means insufficient space and leaves the list unchanged. Return device.used as a u32 after checking capacity. Use the same slice throughout recording.

Each command contains little-endian u32 words, without padding or a list header.

    id x y z storageCount paramCount
    (handle byteOffset byteSize) repeated storageCount times
    paramCount raw words, f32 bit patterns or u32

The bridge supplies the last uniform binding when params are present. See [fixture](test/manifest.json). The loader accepts an array or a kernels property, uses file relative to the manifest, entry, ordered bindings and params lengths, optional constants and optional requires (array of GPU features). Pipeline layout comes from WGSL. Use scalar fields in order, no explicit inter-field padding. Binding sizes must be positive multiples of four and offsets must satisfy gpu.limits.minStorageBufferOffsetAlignment. Split larger weights by rows upstream using gpu.limits.maxStorageBufferBindingSize.

## Operations

- `await createDevice(memory, { manifestUrl, maxCommands, features, onLost })` defaults to ../kernels/manifest.json relative to the module, 2048 commands and no optional features. Request shader-f16 only on supported adapters. Inspect gpu.device.features and gpu.limits. Device loss invalidates every handle and calls onLost. Recreate and reload before generating again. Uncaptured GPU errors also invalidate the bridge.
- `alloc(bytes)` returns a nonzero u32. `free(handle)` releases it. Normalize signed WASM pointer and handle results with >>> 0. Sizes and GPU copy offsets are multiples of four. `gpuBytes` counts requested live buffers including uniform and readback storage, excluding driver overhead.
- `upload(handle, ptr, bytes, offset = 0)` copies WASM bytes in chunks up to 4 MiB. `await uploadStream(handle, response.body, bytes, offset = 0)` accepts arbitrary chunk boundaries and requires exactly bytes. Discard partially written buffers on failure.
- `replay(listPtr, usedWords)` submits without waiting. `await read(handle, offset, bytes, dstPtr)` copies into WASM after prior submissions. Append listPtr and usedWords to fuse replay with readback. Pointers are byte addresses. Views refresh after growth, including across await.
- `destroy()` releases the device and invalidates the bridge. Bind groups are reused by command position and storage tuple. Changing uniforms does not rebuild them. Freeing any handle clears the cache.

## Tests

From the repository root with Playwright's Chromium revision 1254 cached and playwright-core resolvable by Node (NODE_PATH may point at an existing node_modules directory):

    . scripts/env.sh
    blood test vein
    blood check vein
    blood lint vein
    bash spikes/spike-2a/run.sh /vein/js/test/index.html

The Blood test checks serialization and atomic overflow. The headless Apple GPU test supplies matching hand-written records and exercises uploads, uniforms, chained dispatches, caching, memory growth, invalid ranges, readback, accounting and loss via explicit GPUDevice destruction. The actual model manifest and Pulse exports are integration dependencies.

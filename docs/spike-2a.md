# Spike 2a — yes with limits

> The code for this experiment was removed from the tree after commit `7b27acf`. To see it: `git show 7b27acf:spikes/spike-2a`.

Use Blood-recorded lists and one WebGPU compute pass and submission per dependency boundary. Batching dominates the savings. The two single-submit ranges overlap, so the list's smaller median alone is weak evidence. It also keeps the ABI small and synchronous, with JS awaiting only the final readback.

Provisional shared M4 results, headless Playwright Chromium 158.0.8127.18 with --enable-gpu and --enable-unsafe-webgpu. Adapter vendor apple, architecture metal-3 (hardware, excludes SwiftShader). Both maxBufferSize and maxStorageBufferBindingSize were 4,294,967,292 bytes, maxComputeWorkgroupSizeX 1,024. These are adapter ceilings. Request device limits explicitly. Features included shader-f16, timestamp-query, subgroups, subgroup-size-control, float32-filterable and chromium-experimental-subgroup-matrix. The page reports the full feature set.

Nine runs after one warmup per case, rotating order. Median [min–max] ms from before Blood recording through submit and through mapAsync respectively. The 0.1 ms clock rounds some samples to zero.

| Work | CPU through submit | Through readback |
|---|---:|---:|
| One call, one dispatch | 0 [0–0.1] | 0.3 [0.2–1.7] |
| 1,000 calls and submissions | 2.9 [2.8–4.2] | 62.1 [41.5–64.5] |
| 1,000 calls, one submission | 0.2 [0–0.5] | 2.4 [2.2–2.8] |
| One list of 1,000, one submission | 0.1 [0–0.2] | 2.1 [2–3] |

JS → Blood export → JS including seven u32 stores took 21 [16–22] ns per call over nine sets of 100,000. Blood writes kernel ID, three handles and XYZ into WASM. JS polls the export, checks the fixed binding tuple and reuses a group. Each dispatch adds two uploaded u32 arrays in one 64-thread workgroup. Each case clears output first and checks all 64 sums after one final copy. Repeated writes exercise submission overhead only. Model kernels, changing bindings and uniforms still need end-to-end measurement.

From repo root with playwright-core available to Node (or set NODE_PATH to its node_modules directory):

    . scripts/env.sh
    cd spikes/spike-2a
    blood build probe --target wasm32-unknown-unknown --emit cdylib -o probe.wasm
    bash run.sh

Safari 27.0.1 refused a WebDriver session because remote automation is disabled. No settings changed. For manual testing after building, reserve the shared machine lock per contract, run python3 -m http.server 8000 --bind 127.0.0.1 in that directory and visit http://127.0.0.1:8000/ in Safari. Release the lock afterwards. Output follows table order, triples are min, median, max. Safari correctness and timings remain unverified.

# Launch: more models and a new showcase site

Shared contract for the two builders. `main` stays as it is until the launch branch is verified.

## Models

All use the `qwen2` architecture, Q4_0 GGUF and the Qwen 2.5 vocabulary. Every URL is pinned to a revision.

| id | model | file | output layer | licence |
|---|---|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5-0.5B-Instruct | 0.43 GB (284 MB downloaded) | tied | Apache-2.0 |
| `qwen2.5-1.5b` | Qwen2.5-1.5B-Instruct | 1.07 GB | tied | Apache-2.0 |
| `qwen2.5-coder-1.5b` | Qwen2.5-Coder-1.5B-Instruct | 1.07 GB | tied | Apache-2.0 |
| `qwen2.5-7b` | Qwen2.5-7B-Instruct | 4.4 GB | separate | Apache-2.0 |
| `qwen2.5-coder-7b` | Qwen2.5-Coder-7B-Instruct | 4.43 GB | separate | Apache-2.0 |

Qwen2.5-3B is left out: its licence is for research only. A model is offered as working only after it has been run and checked here. Until then its catalogue entry has `status: "untested"` and the site does not offer it.

## Engine API (engine builder)

Existing calls keep their behaviour. New in `pulse.js`:

- `load({ signal })`: aborts a download or load, frees the GPU and rejects with an `AbortError`. Bytes already saved stay available for a resume.
- Downloads resume: a dropped connection or a closed tab continues from saved parts instead of starting again.
- `checkModel({ modelUrl, tiedOutput, contextLength, kernelsUrl, signal })` reads only the header and resolves with `{ ok, reason, name, contextLength, downloadBytes, gpuBytes, cachedBytes, storageFree }`. `reason` is `null` or one of `"no-webgpu"`, `"gpu-limits"`, `"storage"`, `"unsupported-model"`, `"network"`. It cannot know free GPU memory, so `gpuBytes` is for the page to show and compare.
- `listSavedModels()` resolves with `[{ url, tiedOutput, bytes, complete }]`; `deleteSavedModel(url)` deletes every saved copy of one model and resolves with `true` or `false`.
- `onProgress` keeps `{ stage, loaded, total }`; `loaded` includes resumed bytes.

## Site (site builder)

`demo-pulse/models.js` exports `MODELS`, an array of `{ id, name, size, use, modelUrl, tiedOutput, downloadBytes, gpuBytes, contextLength, licence, licenceUrl, status }`, `status` being `"ready"` or `"untested"`. The site calls only the API above, and its mock engine (`?mock=1`) implements the same API.

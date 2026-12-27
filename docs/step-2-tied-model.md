# Tied output layer: Qwen2.5-0.5B with 4-bit logits

`load()` computes logits with `token_embd.weight` (Q4_0) and never loads `output.weight` (Q8_0).
**This is the default** (`tiedOutput: true`), approved by Max. `tiedOutput: false` loads the separate 8-bit output layer
instead. The two give different logits. The quality cost of tying is measured in
[step-2-quality.md](step-2-quality.md). The step 2 reference answers are for the tied model.

## Sizes

| | 8-bit output | tied (default) |
|---|---|---|
| model download (`info().downloadBytes`) | 428,730,208 | 284,168,704 |
| weights on the GPU | 422,782,464 | 278,139,392 |
| all GPU buffers, context 4096 | 535,123,968 | 390,480,896 |

The saving is 144,643,072 bytes: `output.weight`'s 136,134,656 data and 8,508,416 scales.

**The tied download is slightly larger than WebLLM's 278.0 MB of weights: 284.2 MB.** It is 278,139,392 bytes of weights,
the 5,947,744-byte GGUF header (mostly the tokenizer tables, which Pulse does not use: it loads its own vocabulary file,
about 7 MB, in both variants and as WebLLM loads its tokenizer), and 81,568 bytes of `output.weight` that the last
header request runs into. The weights alone are about 0.1 MB above WebLLM's figure. Going lower needs a hosted file
without the tokenizer tables, or a parser that skips them with more Range requests.

## How it works

- `parse_gguf(prefix, size, tied_output)` drops `output.weight` from the tensor table. The plan, the loader, the CPU
  reference and the command recorder then see an ordinary tied model. No kernel changed. A file without
  `output.weight` is tied whatever the option says.
- The embedding lookup and the output projection bind the same GPU buffers. The projection uses the existing Q4
  decode kernels.
- Download: from the unmodified original file, with HTTP Range. The header comes first (5 MiB, then 256 KiB steps),
  then one request for the tensor ranges the layout asks for (here `bytes=150590816-428730207`).
- A server that answers 200 instead of 206 is handled: its stream is used from byte 0 and unneeded bytes are
  discarded (counted in `downloadBytes`). A 206 with the wrong `Content-Range` fails the load, as does a file whose
  size or ETag changes between requests.
- Weight cache: the partial copy is stored under its own key (the model URL plus `pulse-weights=tied`), so the 8-bit
  load can never read it. A tied load does reuse a cached copy of the whole file. `isWeightsCached(url, { tiedOutput })`
  follows the same rules.
- Cross-origin: from Chromium, two 100-byte Range requests to the Hugging Face URL returned 206 with a readable
  `Content-Range` and ETag. A complete tied load from Hugging Face has not been run.

## Standalone file

```sh
python3 -I pulse/scripts/tie_gguf.py model.gguf build/qwen2.5-0.5b-instruct-q4_0-tied.gguf
```

284,087,104 bytes, the same bytes on every run (SHA-256
`03cdcd62b864cafc1d3fa5c2880002d72aa04db106a7d7b228d5540a6c349af0`). Its logits in Pulse are bit-identical to the Range
path's. `pulse logits|generate|batch --tied-output` gives the CPU reference.

## Tests

```sh
tests/unit/pulse/tied.sh --reference   # CPU fixtures
tests/unit/pulse/tied.sh               # rebuilds, then loader/cache checks and the integration suite, tied
```

`tests/unit/pulse/run.sh` runs the integration suite with both values of `tiedOutput`, each against its own CPU fixtures.

On the Apple GPU (Chromium 158): the integration suite passes tied with and without subgroups, 128 MiB bindings and
`shader-f16`; the largest GPU to CPU logit difference was 0.000073 (limit 0.04). 32 MiB and 128 MiB bindings give the
same logits as one binding (at 32 MiB the shared embedding is split into three shards). Over four prompts, logits of
the two variants differ by up to 2.4, and their greedy text differs.

## Paired numbers

One M4, Low Power Mode on, load average 2.0 to 3.9, one machine lock held throughout, 2026-12-27. Samples alternate
between the two engines compared. Medians; brackets are the interval of the paired ratio. Absolute speeds are lower than
with Low Power Mode off, so compare within a table only.

### 8-bit output against tied

| after a 128 / 512 token prompt | 8-bit | tied | tied / 8-bit |
|---|---|---|---|
| decode, 128, tok/s | 126.6 | 134.7 | 1.064 [1.043, 1.094] |
| decode, 512, tok/s | 122.0 | 127.0 | 1.043 [1.041, 1.069] |
| first token, 128, ms | 104.8 | 108.2 | |
| first token, 512, ms | 469.3 | 460.0 | |
| load, ms | 1823.5 | 1412.5 | |
| peak memory, MB | 898.5 | 771.6 | |

### Tied against WebLLM

| | 128: tied | 128: WebLLM | 512: tied | 512: WebLLM |
|---|---|---|---|---|
| decode, tok/s | 142.0 | 74.8 (tied 1.90x) | 121.2 | 61.6 (tied 1.97x) |
| prefill, tok/s | 1188 | 1416 (tied 0.84x) | 1019 | 1533 (tied 0.67x) |

First token is 108 ms against WebLLM's 90 ms. Peak memory is 719 MB against 1255 MB. The download is 284.2 MB against
WebLLM's 278.0 MB: still a narrow miss. Prefill and first token remain behind WebLLM.

### 8-bit output against WebLLM

| decode, tok/s | 8-bit | WebLLM | 8-bit / WebLLM |
|---|---|---|---|
| after 128 tokens | 121.5 | 73.4 | 1.65x |
| after 512 tokens | 116.7 | 68.2 | 1.71x |

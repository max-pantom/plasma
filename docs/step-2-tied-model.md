# Tied output layer: Qwen2.5-0.5B with 4-bit logits

`load({ tiedOutput: true })` computes logits with `token_embd.weight` (Q4_0) and never loads `output.weight` (Q8_0).
**The default is unchanged** (`tiedOutput: false`, 8-bit output). It gives different logits, so the locked reference
answers do not apply to it. Making it the default, and locking new answers, waits for Max's approval after quality
and speed have been seen.

## Sizes

| | 8-bit output (default) | tied |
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

On the Apple GPU (Chromium 158): the integration suite passes tied with and without subgroups, 128 MiB bindings and
`shader-f16`; the largest GPU to CPU logit difference was 0.000073 (limit 0.04). 32 MiB and 128 MiB bindings give the
same logits as one binding (at 32 MiB the shared embedding is split into three shards). Over four prompts, logits of
the two variants differ by up to 2.4, and their greedy text differs.

## Paired numbers (provisional)

One M4, Chromium 158, loopback, `bench/step2`'s page code, adapter and workloads p128 and p512, 128 new tokens. The two
engines differ only in `tiedOutput`, and samples alternate. **The machine was busy** (a game on the same GPU and other
build jobs; load average 3.5 to 8, GPU utilisation 90 to 97% around the second run), so absolute speeds swing by about
2x. Median [min, max]; 5 cold loads per variant in each run.

Run 2, 11 speed samples per variant:

| | 8-bit | tied | tied / 8-bit, adjacent samples: median [quartiles] |
|---|---|---|---|
| decode after 128 tokens, tok/s | 100.7 [50.5, 116.4] | 109.4 [54.8, 125.1] | 1.10 [1.05, 1.13] |
| decode after 512 tokens, tok/s | 94.0 [44.0, 109.3] | 107.5 [65.6, 117.9] | 1.11 [1.05, 1.49] |
| prefill 128, tok/s | 884 [365, 1161] | 908 [376, 1175] | 1.08 [1.01, 1.23] |
| prefill 512, tok/s | 759 [449, 1007] | 895 [418, 1017] | 1.12 [0.96, 1.37] |
| first token 128, ms | 145 [110, 351] | 141 [109, 341] | 0.93 [0.82, 1.00] |
| first token 512, ms | 674 [508, 1142] | 572 [504, 1224] | 0.90 [0.80, 1.05] |
| load, ms | 3427 [2018, 6016] | 1776 [1483, 3985] | 0.43 [0.30, 1.25] |
| first token after load() ("ready"), ms | 3659 [2141, 6219] | 1986 [1604, 4183] | |
| peak browser memory, MB | 863 [842, 889] | 733 [714, 783] | 0.86 [0.85, 0.91] |

Run 1, 5 speed samples per variant:

| | 8-bit | tied |
|---|---|---|
| decode after 128 / 512, tok/s | 58.4 [55.7, 103.7] / 56.5 [56.1, 78.3] | 59.4 [52.6, 105.3] / 60.4 [54.5, 105.4] |
| prefill 128 / 512, tok/s | 759 [614, 899] / 661 [580, 850] | 768 [493, 860] / 685 [660, 833] |
| first token 128 / 512, ms | 169 [142, 209] / 775 [602, 882] | 167 [149, 260] / 747 [614, 776] |
| load, ms | 2582 [1987, 5246] | 1794 [1614, 4159] |
| peak browser memory, MB | 864 [861, 897] | 720 [715, 789] |

The memory and size differences repeat. The load time is lower in both runs. A speed gain of about 10% in decode is
suggested by run 2's adjacent samples but should be confirmed on a quiet machine. Prefill and first token do not use
the output layer until the last step, so the differences there are probably noise.

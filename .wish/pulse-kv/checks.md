# Pulse KV verification

Both final runs rebuilt WASM and used fresh Chromium profiles. Repeat medians were 10.2 and 10.8 ms. Each run had a slowest sample of about 17 ms. The 14 ms target applies to the median.

A separate five-round Chromium probe used 2,000 prompt tokens and 32 completion tokens. Median decode rates were 113.7 tokens/s before and 109.3 with defaults, with saving enabled at 132.5. These sequential samples do not isolate GPU clock variation. Single loads took 1,002 and 887 ms respectively. Default GPU allocation stayed at 390,480,900 bytes. The live token array adds 16 KiB at context 4,096.

Saving 2,031 computed positions used 49,924,275 bytes including metadata. Median time from result to save completion was 124.7 ms. A back-to-back repeat after a one-token generation took 54.7 ms compared with 11.8 ms after waiting. The copy shares the GPU queue. Each pending snapshot stages 24,576 bytes per position plus host copies. No disk completion is awaited by generate.

## Exact last lines

### bench/pulse-kv/run.sh --final

```text
metric=repeat2000_ttft_ms:10 disk2000_ttft_ms:108 chat_ttft_ms:46 new2000_ttft_ms:1519 repeat512_ttft_ms:8 repeat3900_ttft_ms:13 interleaved2000_ttft_ms:1410 new_vs_off:1.03 equivalence=PASS features=17/17 violations=0 cases=21/21 heldout=7/7
```

### bench/pulse-kv/run.sh --final --report build/final2.json

```text
metric=repeat2000_ttft_ms:11 disk2000_ttft_ms:109 chat_ttft_ms:43 new2000_ttft_ms:1560 repeat512_ttft_ms:8 repeat3900_ttft_ms:12 interleaved2000_ttft_ms:1392 new_vs_off:1.01 equivalence=PASS features=17/17 violations=0 cases=21/21 heldout=7/7
```

### bench/pulse-kv/selftest.sh

```text
selftest=PASS
```

### tests/locked/step2/run.sh

```text
correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=1/8 engine=/repo/pulse-wasm/js/pulse.js equivalence=PASS
```

### blood check

```text
ok: check
```

### blood lint

```text
ok: 0 lint findings
```

### BLOOD_NO_VERDICT_CACHE=1 blood test

```text
ok listed=0 picked=47 executed=47 passed=47 failed=0 skipped=0 refused=0
```

### tests/unit/vein/run.sh

```text
PASS {"embedding_q4":{"cases":6,"maxAbsError":0},"matmul_q4_decode":{"cases":6,"maxAbsError":8.912174962460995e-7},"matmul_q4_decode_subgroups":{"cases":6,"maxAbsError":1.6926787793636322e-7},"matmul_q4_prefill":{"cases":12,"maxAbsError":0.0000017722304619383067},"matmul_q4_prefill_f16":{"cases":12,"maxAbsError":0.0000020424668036866933},"matmul_q4_prefill_subgroups":{"cases":12,"maxAbsError":0.0000017722304619383067},"matmul_q4_prefill_f16_subgroups":{"cases":12,"maxAbsError":0.0000020424668036866933},"embedding_q8":{"cases":4,"maxAbsError":0},"matmul_q8_decode":{"cases":4,"maxAbsError":0.000009196422254831305},"matmul_q8_decode_subgroups":{"cases":4,"maxAbsError":0.000006045884219929576},"matmul_q8_prefill":{"cases":8,"maxAbsError":0.000019195107597624883},"matmul_q4_prefill_swiglu":{"cases":6,"maxAbsError":0.000013906718177025823},"matmul_q4_prefill_swiglu_f16":{"cases":6,"maxAbsError":0.000018695934400625447},"matmul_q4_prefill_swiglu_subgroups":{"cases":6,"maxAbsError":0.000013906718177025823},"matmul_q4_prefill_swiglu_f16_subgroups":{"cases":6,"maxAbsError":0.000018695934400625447},"rmsnorm":{"cases":4,"maxAbsError":8.214355962099518e-8},"bias_add":{"cases":4,"maxAbsError":2.384185791015625e-7},"swiglu":{"cases":4,"maxAbsError":8.812646674627445e-7},"residual_add":{"cases":4,"maxAbsError":2.384185791015625e-7},"rope_cache":{"cases":9,"maxAbsError":0.0010728761553764343},"attention":{"cases":9,"maxAbsError":1.568300686261015e-7},"attention_64":{"cases":6,"maxAbsError":1.1835678703775443e-7},"attention_64_prefill":{"cases":6,"maxAbsError":1.6448451312101042e-7},"attention_64_prefill_subgroups":{"cases":6,"maxAbsError":1.4307042850436602e-7},"select_tiles":{"cases":5,"maxAbsError":0},"select_merge":{"cases":5,"maxAbsError":0}}
```

### tests/unit/pulse/run.sh --demo

```text
Cached reload passed with model network access disabled
```

### tests/unit/pulse/run.sh --full

```text
integration suite passed, tiedOutput: true
```

### tests/unit/pulse/run.sh --full --subgroups --split

```text
integration suite passed, tiedOutput: true
```

### tests/unit/pulse/tied.sh

```text
tied output: all checks passed
```

### npx github:max-pantom/wish-kit viz pulse-kv

```text
wish-viz: wrote /Users/mac/.t3/worktrees/plasma/t3-f06c0202/.wish/pulse-kv/report.html
```

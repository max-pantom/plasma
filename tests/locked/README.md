# Locked acceptance tests

Locked by the wish lock commit; never edit (see AGENTS.md). Run everything with `tests/locked/run.sh`.

* `golden/<vocab>.json.gz` - reference ids (HF `tokenizers` 1.0.1 / `tiktoken` 0.14.0) per corpus case, written by `bench/reference/gen_golden.py`.
* `test_golden.py` - byte-identical ids (modes allow / text / no-add-special / tiktoken default error), round trip, large files.
* `test_differential.py` - 100,000 random strings per vocabulary vs the live reference.
* `test_batch_parity.py` - multi-thread == single-thread batch encoding.
* `test_errors.py` - unsupported tokenizer.json parts fail with a clear error naming the part.
* `test_wasm_parity.mjs` - WASM (Node) ids == native ids over the whole corpus.

## Contract with the CLI (`$PLASMA_TOK`, default `build/plasma-tok`)
`plasma-tok batch --vocab V [--special allow|text|deny] [--no-add-special] [--threads N] [--op encode|decode]` reads framed docs on
stdin (u32le count, then per doc u32le length + bytes) and writes framed results on stdout (encode: per doc u32le n + n u32le ids;
decode: input docs are u32le id arrays, output docs are bytes). `--special` defaults to `allow` for tokenizer.json and `deny`
(error) for .tiktoken, matching each reference's default.
Invalid UTF-8 rule: every byte that is not part of a valid UTF-8 prefix becomes its own piece (its single-byte token); valid runs are
encoded independently (see bench/reference/refs.py). No reference library accepts invalid UTF-8, so this part is Plasma's definition.
Reference limitations: o200k `long_spaces_1mb.txt` makes tiktoken itself fail (regex backtracking limit); that case is reported, not compared.

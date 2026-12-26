# Supported vocabulary formats

`plasma-tok` reads two formats. Anything outside what is listed below is rejected with an error that starts with `plasma-tok:` and names the part (tests: `tests/locked/test_errors.py`).

## Hugging Face `tokenizer.json`

| Part | Supported | Rejected (error names the part) |
|---|---|---|
| `model` | `type: "BPE"`, `vocab`, `merges` (`"a b"` strings or `["a","b"]` pairs), `ignore_merges` | other model types (`WordPiece`, `Unigram`…), `dropout`, `unk_token`, `byte_fallback`, `continuing_subword_prefix`, `end_of_word_suffix` |
| `normalizer` | none, `NFC`, or a `Sequence` of `NFC` | `Lowercase`, `NFD`, `NFKC`, `StripAccents`, … |
| `pre_tokenizer` | `ByteLevel` (GPT-2 pattern) or `Sequence[Split(Regex, Isolated), ByteLevel(use_regex: false)]` | `Whitespace`, `Metaspace`, `ByteLevel` with `add_prefix_space`, other `Split` behaviours, string patterns |
| `post_processor` | none, `ByteLevel`, `TemplateProcessing` whose `single` template only *prepends* special tokens (Llama 3 `<\|begin_of_text\|>`), or a `Sequence` of those | `BertProcessing`, `RobertaProcessing`, templates that append tokens |
| `added_tokens` | any, as long as `lstrip`, `rstrip` and `single_word` are false | tokens with `lstrip`, `rstrip` or `single_word` set |
| `decoder` | ignored: decoding always concatenates token bytes (byte-level) | |

Notes:
* Special-token matching: added tokens are matched literally in the text before pre-tokenization. `--special allow` (default for tokenizer.json) matches all of them; `text` matches only the non-`special` ones (this mirrors `encode_special_tokens=True` in `tokenizers` 1.0); `deny` fails if any appears.
* `add_special_tokens` maps to the post-processor prefix (`--no-add-special` turns it off). Encoding empty input with Llama 3 gives `[128000]`, like the reference.
* NFC uses tables generated from Python's `unicodedata` (Unicode 17.0.0 in `scripts/gen_unicode_tables.py`). The regex package that splits text uses UCD 16.0.0 tables. Both agreed with the references on every locked test.

## tiktoken `.tiktoken`

One `base64(token bytes) rank` per line. The pre-tokenizer pattern and the special tokens are not in the file, so they are chosen from the file name: names containing `gpt2`, `cl100k` or `o200k` select those encodings (patterns and special tokens come from tiktoken, see `scripts/gen_presets.py`). Other names are rejected. `--special` defaults to `deny` (the same as tiktoken's `encode`, which raises on special-token text); use `allow` or `text`.

## Invalid UTF-8

Neither reference accepts invalid UTF-8. Plasma's rule (the oracle in `bench/reference/refs.py`): every byte that is not part of a valid UTF-8 prefix becomes its own piece, encoded as that byte's single-byte token; valid runs are encoded independently; the post-processor prefix is added once at the start.

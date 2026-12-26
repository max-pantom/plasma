# Supported vocabulary formats

`plasma-tok` reads two formats. Anything outside what is listed below is rejected with an error that starts with `plasma-tok:` and names the part (tests: `tests/locked/test_errors.py`).

## Hugging Face `tokenizer.json`

| Part | Supported | Rejected (error names the part) |
|---|---|---|
| `model` | `type: "BPE"`, `vocab`, `merges` (`"a b"` strings or `["a","b"]` pairs), `ignore_merges` | other model types (`WordPiece`, `Unigram`…), `dropout`, `unk_token`, `byte_fallback`, `continuing_subword_prefix`, `end_of_word_suffix` |
| `normalizer` | none, `NFC`, or a `Sequence` of `NFC` | `Lowercase`, `NFD`, `NFKC`, `StripAccents`, … |
| `pre_tokenizer` | `ByteLevel` (GPT-2 pattern) or `Sequence[Split(Regex, Isolated), ByteLevel(use_regex: false)]` | `Whitespace`, `Metaspace`, `ByteLevel` with `add_prefix_space`, other `Split` behaviours, string patterns |
| `post_processor` | none, `ByteLevel`, `TemplateProcessing` whose `single` template only *prepends* special tokens (Llama 3 `<\|begin_of_text\|>`), or a `Sequence` of those. The prepended ids are `special_tokens[name].ids` (as `tokenizers` emits them); without such an entry the name must match exactly one added token | `BertProcessing`, `RobertaProcessing`, templates that append tokens |
| `added_tokens` | any, as long as `lstrip`, `rstrip` and `single_word` are false, ids are at most 4194303, and no id is assigned twice (an added token may repeat a `model.vocab` entry with the same id and content) | tokens with `lstrip`, `rstrip` or `single_word` set; `normalized: true` (or missing) while the normalizer is NFC; an id that `model.vocab` or another added token gives to different content; ids above 4194303 |
| `truncation`, `padding` | `null` or absent | anything else (error names `truncation` / `padding`) |
| `model.vocab` ids | 0..4194303, each id used once | ids above 4194303, duplicate ids |
| `decoder`, `version`, `fuse_unk`, `pair` template, `type_id`s, ByteLevel `trim_offsets` | ignored (they do not change encoded ids): decoding always concatenates token bytes (byte-level) | |

Notes:
* Special-token matching: added tokens are matched literally in the text before pre-tokenization. `--special allow` (default for tokenizer.json) matches all of them; `text` matches only the non-`special` ones (this mirrors `encode_special_tokens=True` in `tokenizers` 1.0); `deny` fails if any appears.
* `add_special_tokens` maps to the post-processor prefix (`--no-add-special` turns it off). Encoding empty input with Llama 3 gives `[128000]`, like the reference.
* NFC uses tables generated from Python's `unicodedata` (Unicode 17.0.0 in `scripts/gen_unicode_tables.py`). The regex package that splits text uses UCD 16.0.0 tables. Both agreed with the references on every locked test.

## tiktoken `.tiktoken`

One `base64(token bytes) rank` per line. Ranks must be unique and at most 4194303. The pre-tokenizer pattern and the special tokens are not in the file, so they are chosen from the file name: names containing `gpt2`, `cl100k` or `o200k` select those encodings (patterns and special tokens come from tiktoken, see `scripts/gen_presets.py`). Other names are rejected. `--special` defaults to `deny` (the same as tiktoken's `encode`, which raises on special-token text); use `allow` or `text`.

## Invalid UTF-8

Neither reference accepts invalid UTF-8. Plasma's rule (the oracle in `bench/reference/refs.py`): every byte that is not part of a valid UTF-8 prefix becomes its own piece, encoded as that byte's single-byte token; valid runs are encoded independently; the post-processor prefix is added once at the start.

## Id limit

Token tables are indexed by id (about 9 bytes per id), so ids above `MAX_TOKEN_ID` = 4194303 (2^22 - 1) are rejected before any table grows. Real vocabularies stay below 300,000 ids, so sparse ids keep more than 10x headroom. The limit also keeps ids clear of the 4294967295 `NONE` sentinel and of the `id + 1` slot encoding. `plasma-tok decode` accepts ids up to 4294967295 and fails on anything larger, negative or fractional.

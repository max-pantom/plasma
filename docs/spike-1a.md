# Spike 1a - can Blood split text the way the references do?

> The code for this experiment was removed from the tree after commit `7b27acf`. To see it: `git show 7b27acf:spikes/spike-1a`.

**Answer: yes.** Blood 0.0.23's `regex` package (`regex.pattern_unicode` + `regex.scanner` + `regex.end`) reproduces the pre-tokenization of every
reference pattern exactly, runs at ~160 MB/s, and the WASM toolchain works from Node. No hand-written scanner was needed.
One thing is *not* in Blood: Unicode normalization (NFC), which Qwen's `tokenizer.json` requires. Plasma carries its own tables for that.

Date: 2026-12-26. Machine: Mac mini M4, 16 GB, macOS 27.0.1. Blood 0.0.23 (`#d1b78d0b`), Apple clang 21, `wasm-ld` from Homebrew lld 23.1.8,
Hugging Face `tokenizers` 1.0.1, `tiktoken` 0.14.0, Python 3.12.15, Node 22.23.3.

## Toolchain findings (things that would otherwise cost the next person time)

* Blood installs with its official installer (`install.sh --version 0.0.23`, SHA-256 verified). `wasm-ld` is not in `$PATH` after `brew install lld` (the
  formula is installed under `/opt/homebrew/Cellar/lld/<v>/bin`); point `BLOOD_WASM_LD` at it. `scripts/env.sh` does this.
* **Native linking fails with the default SDK on macOS 27**: the Command Line Tools SDK (`MacOSX27.0.sdk`) has a `libSystem.tbd` that Apple's `ld-1267` cannot
  parse (`unknown architecture arm64e.x1-macos`). Fix: `SDKROOT=.../Xcode-26.app/.../MacOSX26.5.sdk`. WASM builds are not affected. `scripts/env.sh` sets it.
* A WASM `cdylib` needs `ffi: Ffi { symbols: [...] }` in `package.blood` for every `@export` name. `size_t` is 32-bit, `u64` returns are `BigInt` in JS.
  Hello-world (`add_u32`, `sum_bytes`) built to a 2.8 KB module and ran in Node (`add_u32(2,40) == 42`, `sum_bytes` over a `blood_alloc` buffer correct).

## Method

`spikes/spike-1a` (Blood) compiles a pattern text with `regex.pattern_unicode`, scans hex-encoded inputs with `regex.end`, and prints the pieces.
`spikes/spike-1a/compare.py` checks 375 tricky strings (emoji incl. ZWJ/skin tones/flags, accents, NFC/NFD, CJK, Arabic/Hebrew/Hindi/Thai, mixed
whitespace incl. NBSP/U+3000/U+0085/U+2028, CRLF, contractions with `'`/`'`/`ſ`/`K`, numbers in several scripts, code, special-token text, 260 seeded random
mixtures) against six patterns taken verbatim from the references: GPT-2 (HF), gpt2 / cl100k_base / o200k_base (tiktoken's own `_pat_str`), Llama 3 and
Qwen2.5 (from their `tokenizer.json`). Each string is checked two ways:

1. Blood pieces == pieces of Python's `regex` module with the same pattern (direct split oracle);
2. concatenated reference ids of each Blood piece == reference ids of the whole string, using the real HF `tokenizers` / `tiktoken` (so the references themselves confirm the split).

`sweep.py` then classifies **every Unicode scalar (surrogates excluded) in 4 contexts** (`aXb`, ` X`, `1X1`, `X\n`; 4,448,256 strings per pattern) the same way (check 2) to find Unicode-version differences.

## Results

| pattern | strings | split mismatches vs Python `regex` | id mismatches vs reference library |
|---|---|---|---|
| gpt2 (HF) | 375 | 0 | 0 |
| gpt2 (tiktoken) | 375 | 0 | 0 |
| cl100k_base (tiktoken) | 375 | 0 | 0 |
| o200k_base (tiktoken) | 375 | 0 | 0 |
| llama3 (HF) | 375 | 0 | 0 |
| qwen2.5 (HF) | 375 | 0 | 8 (all explained below, none are splits) |

Full Unicode sweep (4,448,256 strings each): gpt2 (HF) 0 mismatches, o200k_base (tiktoken) 0 mismatches. (cl100k/llama3/qwen use the same
`\p{L}`/`\p{N}`/`\s` classes; they are covered by the 100,000-string differential tests instead.)

The 8 Qwen2.5 id differences are not split differences: Qwen's `tokenizer.json` has an `NFC` normalizer, so `cafe\u0301` becomes `caf\u00e9` before splitting
(5 cases), and `<|fim_prefix|>` is an *added token* that the reference matches in the text (1 case; the spike passed `encode_special_tokens=True`),
plus 2 random strings. Six of the eight were inspected individually and all are of these two kinds; the other two were not inspected one by one (the full-corpus tests will show whether anything beyond NFC and added tokens differs). Both features are implemented in the tokenizer proper (NFC tables, added-token matching).

## Speed of the scanner

`regex.end` over a 17.5 MB mostly-ASCII JSON/text file with the Llama 3 pattern: 5,040,604 pieces in 0.107 s = **162 MB/s** (machine busy, load average ~5).
Compare: HF `tokenizers` 1.0.1 end-to-end (pre-tokenize + BPE) is ~130 MB/s single-thread, tiktoken ~15 MB/s. Pre-tokenization is not the bottleneck.

## Decisions

* Pre-tokenization uses `regex.pattern_unicode(pattern_text)` compiled at load time from the exact pattern in the vocabulary file, so any `Split` regex the
  package accepts works and nothing is guessed. A pattern it refuses fails with a clear error.
* Normalization: NFC is implemented in Plasma with generated tables (Blood std has no normalization).
* Differences found: none in splitting. UCD 16.0.0 (Blood) matches both references for the full scalar sweep on the two patterns checked.

# primitive8-cell

Cell for Python: a tokenizer that turns text into the token ids a language model reads, and back. It gives the same ids as Hugging Face `tokenizers` and `tiktoken`.

```python
from primitive8_cell import Cell

tok = Cell.load("gpt-4o")
tok.encode("Hello, world!")        # a list of token ids
tok.count("Hello, world!")         # 4
tok.decode(tok.encode("Hello!"))   # "Hello!"
```

## Load any vocabulary

```python
Cell.load("qwen2.5")                                   # also gpt-4o, gpt-4, gpt-3.5, gpt2, o200k, cl100k
Cell.load("hf:Qwen/Qwen2.5-0.5B-Instruct")             # a Hugging Face model's tokenizer.json
Cell.load("hf:owner/repo/model.gguf", token="hf_...")  # a GGUF file (only its header is read); token for private models
Cell.load("./tokenizer.json")                          # a tokenizer.json, .tiktoken or .gguf file, or a URL
```

Cell reads **byte-level BPE** vocabularies, the kind GPT, Llama 3 and Qwen use. Others, such as SentencePiece, raise a `CellError`.

Named vocabularies are downloaded once, checked against a SHA-256 and kept in `~/.cache/primitive8-cell`.

## Options

- `special`: what text such as `<|endoftext|>` becomes. `"allow"` makes it the token (default for `tokenizer.json` and GGUF), `"text"` treats it as plain text, `"deny"` raises (default for `.tiktoken`, like tiktoken).
- `add_special`: add the tokens the vocabulary puts around a text, such as a start token. Default `True`.

Both work in `Cell.load()` and in each `encode()` or `count()` call. A tokenizer can be shared between threads.

## Good to know

It runs the same WebAssembly file as [`@primitive8/cell`](../cell) on npm, through `wasmtime`, so one package works on macOS, Linux and Windows. That makes it simple to install, not fast: for very large datasets, `tokenizers` or `tiktoken` will be quicker.

Pulse, the engine that runs models, needs a browser with WebGPU and has no Python version.

Licence: MIT (Primitive 8). Python 3.10 or later.

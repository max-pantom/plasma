"""Rival table for benchmarks. Deliberately separate from refs.VOCABS: refs.py feeds the locked golden/differential tests, so adding vocabularies there
would change what those tests cover. Here a *rival id* names one (library, vocabulary file) pair; a *benchmark vocab id* (the Plasma vocab, as in refs.VOCABS)
maps to the list of rival ids it is compared against.

rival id      -> (kind, file under data/vocab, tiktoken encoding name or None)
  kind "hf": Hugging Face tokenizers 1.0.1 with a tokenizer.json;  kind "tt": tiktoken 0.14.0 with a .tiktoken file / built-in encoding.
The HF files for cl100k/o200k are Xenova community conversions (see bench/fetch_rival_vocabs.py); they are only used after bench/reference/rival_parity.py shows
their ids equal tiktoken's, and the harness records that parity result next to the timings."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import VOCABS, VOCAB_DIR, ROOT

RIVAL_VOCABS = dict(VOCABS)
RIVAL_VOCABS["cl100k-hf"] = ("hf", "cl100k.xenova-gpt-4.tokenizer.json", None)
RIVAL_VOCABS["o200k-hf"] = ("hf", "o200k.xenova-gpt-4o.tokenizer.json", None)

# benchmark vocab -> rival ids (every rival is timed; report.py compares Plasma with the faster one)
RIVALS = {"gpt2-json": ["gpt2-json", "gpt2-tt"], "gpt2-tt": ["gpt2-json", "gpt2-tt"],
          "cl100k": ["cl100k", "cl100k-hf"], "o200k": ["o200k", "o200k-hf"], "llama3": ["llama3"], "qwen2.5": ["qwen2.5"]}
# HF-format rivals whose ids are only comparable after parity was demonstrated (rival id -> tiktoken rival it must equal)
NEEDS_PARITY = {"cl100k-hf": "cl100k", "o200k-hf": "o200k"}
# rivals for the Node/WASM rows: the tool names bench/node/bench_node.mjs understands
WASM_VOCABS = {"gpt2-json": ["plasma-wasm", "hf-js", "js-tiktoken", "tiktoken-wasm"], "o200k": ["plasma-wasm", "js-tiktoken", "tiktoken-wasm"],
               "cl100k": ["plasma-wasm", "js-tiktoken", "tiktoken-wasm"], "qwen2.5": ["plasma-wasm", "hf-js"]}

def rival_path(rid):
    return os.path.join(VOCAB_DIR, RIVAL_VOCABS[rid][1])

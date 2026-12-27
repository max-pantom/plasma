#!/usr/bin/env python3
"""Fetches tiktoken's encodings (via tiktoken itself, into data/tiktoken_cache) and writes data/vocab/<name>.tiktoken (base64(token) rank per line)."""
import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import ROOT, VOCAB_DIR
import tiktoken
os.makedirs(VOCAB_DIR, exist_ok=True)
for name in ("gpt2", "cl100k_base", "o200k_base"):
    e = tiktoken.get_encoding(name)
    with open(os.path.join(VOCAB_DIR, name + ".tiktoken"), "w") as f:
        for tok, r in sorted(e._mergeable_ranks.items(), key=lambda kv: kv[1]):
            f.write(base64.b64encode(tok).decode() + " " + str(r) + "\n")
print("ok")

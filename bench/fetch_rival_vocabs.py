#!/usr/bin/env python3
"""Downloads the Hugging Face tokenizer.json files used ONLY as rivals for the cl100k and o200k rows (never by Plasma or the locked tests).
Pinned by repository revision (commit) and SHA-256; the files go to data/vocab/ (gitignored) and are not committed.
Usage: fetch_rival_vocabs.py            (stdlib only; skips files that already match their SHA-256)
Licence status (checked on the hub, 2026-12-26):
  Xenova/gpt-4   : no `license:` declared in the model card or hub metadata (card says "adapted from openai/tiktoken"). Used for local benchmarking only; not redistributed.
  Xenova/gpt-4o  : model card declares `license: mit`. Used for local benchmarking only; not redistributed.
  Both are community conversions of OpenAI's tiktoken vocabularies, not official OpenAI/Hugging Face releases. bench/reference/rival_parity.py proves (or disproves)
  that they produce the same ids as tiktoken before any timing uses them."""
import hashlib, os, sys, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    # (local name under data/vocab, repo, revision, sha256)
    ("cl100k.xenova-gpt-4.tokenizer.json", "Xenova/gpt-4", "1d9f1f1b1fae88c0e4df1dab0a397f8de6229075", "239eb2359f79c38497476671aaa835e01fb43d42743c612a8514a0dfa2ac93a2"),
    ("o200k.xenova-gpt-4o.tokenizer.json", "Xenova/gpt-4o", "7956d98f2a83b2751a98ea7136fdf7fe6cf54e69", "43a3ad4618a6a938f8c2614154ea10c31ad53a62d5683ae0b0e6133575cef07e"),
]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def main():
    d = os.path.join(ROOT, "data", "vocab"); os.makedirs(d, exist_ok=True); bad = 0
    for name, repo, rev, want in FILES:
        p = os.path.join(d, name)
        if os.path.exists(p) and sha(p) == want: print("ok (cached)", name); continue
        tmp = p + ".part"
        urllib.request.urlretrieve("https://huggingface.co/%s/resolve/%s/tokenizer.json" % (repo, rev), tmp)
        got = sha(tmp)
        if got != want: print("SHA-256 MISMATCH", name, got, "expected", want); os.remove(tmp); bad += 1; continue
        os.replace(tmp, p); print("fetched", name, got)
    sys.exit(1 if bad else 0)
main()

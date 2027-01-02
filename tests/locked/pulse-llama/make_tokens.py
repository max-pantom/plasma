#!/usr/bin/env python3
"""Writes golden/tokens.json.gz: expected token ids from Hugging Face `tokenizers`, never from Cell or Pulse.
Run by a human only, before the lock: make_tokens.py TOKENIZER_JSON GGUF_135M GGUF_360M
  TOKENIZER_JSON  HuggingFaceTB/SmolLM2-135M-Instruct tokenizer.json (sha256 recorded in the output)
The chat template is the one stored in the GGUF files, rendered with jinja2."""
import gzip, hashlib, json, os, sys

import jinja2
import tokenizers

import gguf_read

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def main(tok_path, *models):
    metas = [gguf_read.read(m)[0] for m in models]
    template = metas[0]["tokenizer.chat_template"].decode()
    for m in metas[1:]:
        assert m["tokenizer.chat_template"].decode() == template
        assert m["tokenizer.ggml.tokens"] == metas[0]["tokenizer.ggml.tokens"]
        assert m["tokenizer.ggml.merges"] == metas[0]["tokenizer.ggml.merges"]
    tok = tokenizers.Tokenizer.from_file(tok_path)
    assert tok.get_vocab_size(with_added_tokens=True) == len(metas[0]["tokenizer.ggml.tokens"])
    render = jinja2.Environment(keep_trailing_newline=True).from_string(template).render

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    def chat(messages):
        return ids(render(messages=messages, add_generation_prompt=True))

    out = {"tokenizersVersion": tokenizers.__version__,
           "tokenizerSha256": hashlib.sha256(open(tok_path, "rb").read()).hexdigest()}
    for split, name in (("dev", "tok_dev.json"), ("heldout", "tok_heldout.json")):
        out[split] = [{"text": t, "ids": ids(t), "chat": chat([{"role": "user", "content": t}])} for t in load(name)]
    data = json.dumps(out, separators=(",", ":"), ensure_ascii=True).encode()
    with open(os.path.join(HERE, "golden/tokens.json.gz"), "wb") as f:
        f.write(gzip.compress(data, 9, mtime=0))
    print({k: len(v) for k, v in out.items() if k in ("dev", "heldout")}, out["tokenizersVersion"], out["tokenizerSha256"])


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main(*sys.argv[1:])

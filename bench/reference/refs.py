"""Reference encoders (Hugging Face `tokenizers` 1.0.1, `tiktoken` 0.14.0) used for goldens, differential tests and benchmarks.

Vocabulary ids used everywhere: gpt2-json, gpt2-tt, cl100k, o200k, llama3, qwen2.5.

Invalid UTF-8: neither library accepts invalid UTF-8 text. Plasma's documented rule is: split the input at every
byte that is not part of a valid UTF-8 prefix (that single byte becomes its own piece = its single-byte token), and
encode each valid run independently. `encode_bytes` is that oracle, built from the real libraries (valid runs) plus
the single-byte token ids. The post-processor prefix (e.g. Llama 3 BOS) is added once at the start.
"""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(ROOT, "data", "tiktoken_cache"))
VOCAB_DIR = os.path.join(ROOT, "data", "vocab")

VOCABS = {
    "gpt2-json": ("hf", "gpt2.tokenizer.json", None),
    "gpt2-tt": ("tt", "gpt2.tiktoken", "gpt2"),
    "cl100k": ("tt", "cl100k_base.tiktoken", "cl100k_base"),
    "o200k": ("tt", "o200k_base.tiktoken", "o200k_base"),
    "llama3": ("hf", "llama3.tokenizer.json", None),
    "qwen2.5": ("hf", "qwen2.5.tokenizer.json", None),
}

def vocab_path(vid):
    return os.path.join(VOCAB_DIR, VOCABS[vid][1])

def versions():
    import tokenizers, tiktoken
    return {"tokenizers": tokenizers.__version__, "tiktoken": tiktoken.__version__}

def split_valid(b):
    """Yield ('valid', bytes) runs and ('bad', byte_value) singles."""
    out, i = [], 0
    while i < len(b):
        try:
            b[i:].decode("utf-8")
            out.append(("valid", b[i:])); break
        except UnicodeDecodeError as e:
            if e.start > 0:
                out.append(("valid", b[i:i + e.start]))
            out.append(("bad", b[i + e.start]))
            i += e.start + 1
    return out

class Ref:
    def __init__(self, vid):
        self.vid = vid
        self.kind = VOCABS[vid][0]
        if self.kind == "hf":
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(vocab_path(vid)).compile()
            self.prefix = self.tok.encode("", add_special_tokens=True).ids
            j = json.load(open(vocab_path(vid)))
            vocab = j["model"]["vocab"]
            b2u = self._bytes_to_unicode()
            self.byte_ids = [vocab[b2u[b]] for b in range(256)]
            self.specials = [a["content"] for a in j["added_tokens"]]
        else:
            import tiktoken
            self.enc = tiktoken.get_encoding(VOCABS[vid][2])
            self.prefix = []
            self.byte_ids = [self.enc.encode_single_token(bytes([b])) for b in range(256)]
            self.specials = list(self.enc.special_tokens_set)

    @staticmethod
    def _bytes_to_unicode():
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        return {b: chr(c) for b, c in zip(bs, cs)}

    def has_special(self, s):
        return any(sp in s for sp in self.specials)

    # --- text level (valid str)
    def encode_text(self, s, special="allow", add_special=True):
        if self.kind == "hf":
            return self.tok.encode(s, add_special_tokens=add_special, encode_special_tokens=(special == "text")).ids
        if special == "allow":
            return self.enc.encode(s, allowed_special="all")
        if special == "text":
            return self.enc.encode_ordinary(s)
        return self.enc.encode(s)  # default: raises on special tokens

    def encode_texts(self, strs, special="allow", add_special=True):
        if self.kind == "hf":
            return [e.ids for e in self.tok.encode_batch(strs, add_special_tokens=add_special, encode_special_tokens=(special == "text"))]
        if special == "allow":
            return self.enc.encode_batch(strs, allowed_special="all")
        return self.enc.encode_ordinary_batch(strs)

    # --- byte level (Plasma's invalid-UTF-8 rule)
    def encode_bytes(self, b, special="allow", add_special=True):
        try:
            return self.encode_text(b.decode("utf-8"), special, add_special)
        except UnicodeDecodeError:
            pass
        ids = list(self.prefix) if (self.kind == "hf" and add_special) else []
        for kind, v in split_valid(b):
            if kind == "bad":
                ids.append(self.byte_ids[v])
            else:
                ids += self.encode_text(v.decode("utf-8"), special, add_special=False)
        return ids

    def decode(self, ids):
        if self.kind == "hf":
            return self.tok.decode(ids, skip_special_tokens=False).encode("utf-8")
        return self.enc.decode_bytes(ids)

"""Builds small synthetic GPT-2-style tokenizer.json / .tiktoken files for the unit tests (no downloads needed)."""
import base64, json


def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()


def hf_tokenizer(extra_vocab=None, merges=None, added=None, **top):
    """A valid byte-level BPE tokenizer.json: ids 0..255 are the single bytes, then `extra_vocab` {token: id}."""
    vocab = {B2U[b]: b for b in range(256)}
    vocab.update(extra_vocab or {})
    j = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": added or [],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": merges or []},
    }
    j.update(top)
    return j


def added_token(content, id, special=True, normalized=False):
    return {"id": id, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": normalized, "special": special}


def template(names_ids, special_tokens=True):
    """TemplateProcessing that prepends the given [(name, ids)] and then the sequence."""
    single = [{"SpecialToken": {"id": n, "type_id": 0}} for n, _ in names_ids] + [{"Sequence": {"id": "A", "type_id": 0}}]
    st = {n: {"id": n, "ids": ids, "tokens": [n] * len(ids)} for n, ids in names_ids} if special_tokens else {}
    return {"type": "TemplateProcessing", "single": single, "pair": single, "special_tokens": st}


def tiktoken_file(lines):
    """lines: [(token bytes, rank)] plus raw string lines allowed."""
    out = []
    for l in lines:
        if isinstance(l, str): out.append(l)
        else: out.append("%s %d" % (base64.b64encode(l[0]).decode(), l[1]))
    return ("\n".join(out) + "\n").encode()


def tiktoken_base():
    return [(bytes([b]), b) for b in range(256)]

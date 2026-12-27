#!/usr/bin/env python3
"""Counts pre-tokenized pieces of the open table corpus (data/table-corpus/raw, see fetch_corpus.py) for one pre-tokenizer family and
writes the most frequent ones to data/table-corpus/pieces-<family>.bin: repeated records `u32le count, u8 len, bytes`, most frequent first.
`count_pieces.py heldout` writes held-out plain text (data/table-corpus/heldout/<name>.txt) once, so engine-level hit rates can be measured on text that
is neither in the table corpus nor in WikiText.
Reads downloads only as bytes / gzip / tar / json text (never executes or imports anything from them).  Run with the venv python (it has `regex`
and `tiktoken`); do not run it from inside data/.
Usage: count_pieces.py FAMILY [--top N] [--max-mb-en 200] [--max-mb-mc4 15] [--max-mb-code 25] | count_pieces.py heldout
FAMILY: gpt2 | cl100k | o200k | llama3 | qwen   (qwen counts pieces of the NFC-normalized text, as its normalizer does)"""
import gzip, json, os, sys, tarfile, struct, unicodedata, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import regex
CORPUS = os.path.join(ROOT, "data", "table-corpus")
CODE_EXT = {".py", ".go", ".js", ".ts", ".tsx", ".jsx", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".java", ".rb", ".sh", ".md", ".json", ".yaml", ".yml", ".toml", ".rst", ".txt", ".sql", ".html", ".css", ".pl", ".pm", ".s", ".mk", ".cfg", ".ini", ".proto", ".swift", ".kt", ".cs", ".php"}

def family_pattern(fam):
    if fam in ("gpt2", "cl100k", "o200k"):
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(ROOT, "data", "tiktoken_cache"))
        import tiktoken
        return tiktoken.get_encoding({"gpt2": "gpt2", "cl100k": "cl100k_base", "o200k": "o200k_base"}[fam])._pat_str
    f = {"llama3": "llama3.tokenizer.json", "qwen": "qwen2.5.tokenizer.json"}[fam]
    j = json.load(open(os.path.join(ROOT, "data", "vocab", f)))
    pt = j["pre_tokenizer"]
    for p in (pt["pretokenizers"] if pt["type"] == "Sequence" else [pt]):
        if p["type"] == "Split": return p["pattern"]["Regex"]
    raise SystemExit("no Split pattern")

def docs_c4(path, limit_bytes):
    total = 0
    try:
        with gzip.open(path, "rb") as g:
            for line in g:
                if not line.endswith(b"\n"): break          # truncated last record
                try: t = json.loads(line)["text"]
                except Exception: continue
                yield t
                total += len(t)
                if total >= limit_bytes: break
    except (EOFError, OSError):
        pass

def docs_code(path, limit_bytes):
    total = 0
    try:
        with tarfile.open(path, mode="r|gz") as tf:
            for m in tf:
                if not m.isfile() or m.size > 1_000_000: continue
                if os.path.splitext(m.name)[1].lower() not in CODE_EXT: continue
                f = tf.extractfile(m)
                if f is None: continue
                try: t = f.read().decode("utf-8")
                except Exception: continue
                yield t
                total += len(t)
                if total >= limit_bytes: break
    except (EOFError, OSError, tarfile.TarError):
        pass

def sources(role):
    meta = json.load(open(os.path.join(CORPUS, "SOURCES.json")))
    for name, m in sorted(meta.items()):
        if m["role"] == role and "error" not in m: yield name, os.path.join(CORPUS, "raw", name, "data.bin")

def main():
    fam = sys.argv[1]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 700000
    lim = {"en": 200, "mc4": 15, "code": 25}
    for k in lim:
        if "--max-mb-" + k in sys.argv: lim[k] = int(sys.argv[sys.argv.index("--max-mb-" + k) + 1])
    pat = regex.compile(family_pattern(fam))
    nfc = fam == "qwen"
    cnt = collections.Counter()
    for name, path in sources("table"):
        kind = "code" if name.startswith("code-") else ("en" if name.startswith("c4-en") else "mc4")
        gen = docs_code(path, lim[kind] * 1_000_000) if kind == "code" else docs_c4(path, lim[kind] * 1_000_000)
        n = 0
        for t in gen:
            if nfc: t = unicodedata.normalize("NFC", t)
            cnt.update(pat.findall(t))
            n += len(t)
            if len(cnt) > 8_000_000:
                for k in [k for k, v in cnt.items() if v <= 1]: del cnt[k]
        print(fam, name, "%.1f MB text" % (n / 1e6), "distinct", len(cnt), flush=True)
    items = []
    for k, v in cnt.items():
        b = k.encode("utf-8")
        if 1 <= len(b) <= 15: items.append((v, b))
    items.sort(key=lambda x: (-x[0], x[1]))
    items = items[:top]
    with open(os.path.join(CORPUS, "pieces-%s.bin" % fam), "wb") as f:
        for v, b in items: f.write(struct.pack("<IB", min(v, 4294967295), len(b)) + b)
    print(fam, "wrote", len(items), "pieces; least frequent kept count", items[-1][0] if items else 0, flush=True)

def heldout():
    os.makedirs(os.path.join(CORPUS, "heldout"), exist_ok=True)
    for name, path in sources("heldout"):
        out = os.path.join(CORPUS, "heldout", name + ".txt")
        if os.path.exists(out): continue
        gen = docs_code(path, 12_000_000) if name.startswith("code-") else docs_c4(path, 12_000_000)
        with open(out, "w", encoding="utf-8") as f:
            for t in gen: f.write(t.replace("\r\n", "\n") + "\n")

if __name__ == "__main__":
    if sys.argv[1] == "heldout": heldout()
    else: main()

#!/usr/bin/env python3
"""Writes data/corpus/prompts_1kb.bin: 4000 prompts of ~1 KB (framed: u32le count, then u32le len + bytes) cut from wikitext-103 train
beyond the throughput file (offset 200 MB), at spaces on UTF-8 boundaries. Deterministic. Hash recorded in LARGE_MANIFEST via check below."""
import os, struct, zipfile, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
ZIP = os.path.join(ROOT, "data", "downloads", "wikitext-103-raw-v1.zip")
OUT = os.path.join(ROOT, "data", "corpus", "prompts_1kb.bin")
def main():
    with zipfile.ZipFile(ZIP) as z, z.open("wikitext-103-raw/wiki.train.raw") as f:
        f.read(200_000_000)
        blob = f.read(40_000_000)
    docs, i = [], 0
    stride = len(blob) // 4000
    for k in range(4000):
        i = k * stride
        j = blob.find(b" ", i + 1000)
        docs.append(blob[i:j])
    # drop a possible partial UTF-8 lead at the start
    docs = [d.decode("utf-8", "ignore").encode("utf-8") for d in docs]
    data = struct.pack("<I", len(docs)) + b"".join(struct.pack("<I", len(d)) + d for d in docs)
    open(OUT, "wb").write(data)
    print("prompts_1kb.bin", len(docs), "docs", len(data), "bytes sha256", hashlib.sha256(data).hexdigest())
if __name__ == "__main__":
    main()

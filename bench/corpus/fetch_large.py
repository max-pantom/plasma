#!/usr/bin/env python3
"""Creates the large corpus files in data/corpus/ and checks them against LARGE_MANIFEST.sha256.

  * wikitext103-train-120MB.txt : first ~120 MB of wikitext-103-raw-v1 train (cut at a newline), the
    throughput file. The source zip is downloaded by scripts/setup.sh and hash-checked here.
  * long_*.txt : 1 MB synthetic single lines without spaces (stress for BPE on one huge piece), seeded.
Usage: python3 -I bench/corpus/fetch_large.py [--update]   (--update rewrites LARGE_MANIFEST.sha256)
"""
import hashlib, os, random, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "data", "corpus")
ZIP = os.path.join(ROOT, "data", "downloads", "wikitext-103-raw-v1.zip")
ZIP_SHA256 = "91c00ae287f0d699e18605c84afc9e45c192bc6b7797ff8837e5474655a33794"
WIKI_BYTES = 120_000_000
MANIFEST = os.path.join(HERE, "LARGE_MANIFEST.sha256")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def write(name, data):
    p = os.path.join(OUT, name)
    with open(p, "wb") as f:
        f.write(data)

def main():
    update = "--update" in sys.argv
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(ZIP):
        sys.exit(f"missing {ZIP}: run scripts/setup.sh first")
    if sha256_file(ZIP) != ZIP_SHA256:
        sys.exit("wikitext zip hash mismatch")
    with zipfile.ZipFile(ZIP) as z:
        with z.open("wikitext-103-raw/wiki.train.raw") as f:
            head = f.read(WIKI_BYTES + 4096)
    head = head[:WIKI_BYTES]
    head = head[: head.rindex(b"\n") + 1]
    write("wikitext103-train-120MB.txt", head)

    N = 1_000_000
    r = random.Random(20261226)
    lower = "abcdefghijklmnopqrstuvwxyz"
    write("long_letters_1mb.txt", "".join(r.choices(lower, k=N)).encode())
    write("long_a_1mb.txt", b"a" * N)
    write("long_digits_1mb.txt", "".join(r.choices("0123456789", k=N)).encode())
    cjk = [chr(c) for c in range(0x4E00, 0x9FA5)]
    write("long_cjk_1mb.txt", "".join(r.choices(cjk, k=N // 3)).encode())
    emoji = [chr(c) for c in range(0x1F600, 0x1F650)]
    write("long_emoji_1mb.txt", "".join(r.choices(emoji, k=N // 4)).encode())
    write("long_punct_1mb.txt", "".join(r.choices("!?.,;:-_=+*/\\|<>()[]{}~^%$#@&", k=N)).encode())
    write("long_spaces_1mb.txt", b" " * N)
    write("long_newlines_1mb.txt", b"\n" * N)
    mixed = list("abcXYZ0123456789!?.-_") + ["é", "ß", "я", "α", "中", "あ", "한", "ع", "א", "ह", "ก", "😀", "\u0301", "\u200d"]
    write("long_mixed_nospace_1mb.txt", "".join(r.choices(mixed, k=N // 2)).encode())
    sys.path.insert(0, HERE)
    import make_prompts; make_prompts.main()
    names = sorted(n for n in os.listdir(OUT) if n.endswith((".txt", ".bin")))
    got = {n: sha256_file(os.path.join(OUT, n)) for n in names}
    if update:
        with open(MANIFEST, "w") as f:
            for n in names:
                f.write(f"{got[n]}  {n}\n")
        print("manifest updated")
    want = dict(reversed(l.split("  ", 1)) for l in open(MANIFEST).read().split("\n") if l)
    bad = [n for n in names if want.get(n) != got[n]]
    missing = [n for n in want if n not in got]
    if bad or missing:
        sys.exit(f"hash mismatch: {bad} missing: {missing}")
    print(f"ok: {len(names)} large files match LARGE_MANIFEST.sha256")

if __name__ == "__main__":
    main()

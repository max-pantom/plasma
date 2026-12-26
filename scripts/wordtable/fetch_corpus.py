#!/usr/bin/env python3
"""Downloads the OPEN corpus the whole-word tables are built from (and the held-out text used to judge them).

Nothing here touches the locked benchmark data: no WikiText, no English Wikipedia, no tests/locked data, no benchmark prompts.
Sources (all openly licensed, URL + licence + SHA-256 recorded in data/table-corpus/SOURCES.json):
  * general English  : allenai/c4 `en` (ODC-By 1.0; web text filtered from Common Crawl), shard 00000 prefix for the table, shard 00200 prefix held out
  * other languages  : allenai/c4 `multilingual` (mC4, ODC-By 1.0), 16 languages, shard 00000 prefix for the table, shard 00001 prefix held out
  * code             : tagged source archives of permissively licensed GitHub projects (table set) and a disjoint set (held out)
Downloads are untrusted data: each goes to its own directory under data/table-corpus/raw/, is only ever read as bytes / gzip / tar by
`python -I` scripts (never executed, never imported) and nothing in it is trusted. Requests carry no user or project details.
Usage: python3 -I scripts/wordtable/fetch_corpus.py [--only NAME,...]   (total download kept under about 1.5 GB)"""
import hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "table-corpus", "raw")
UA = "plasma-corpus-fetch/1.0"
HF = "https://huggingface.co/datasets/allenai/c4/resolve/main/"
MB = 1_000_000
SOURCES = []   # (name, role, url, byte_limit, licence)
SOURCES.append(("c4-en-00000", "table", HF + "en/c4-train.00000-of-01024.json.gz", 150 * MB, "ODC-By 1.0 (allenai/c4, text from Common Crawl)"))
SOURCES.append(("c4-en-00200", "heldout", HF + "en/c4-train.00200-of-01024.json.gz", 30 * MB, "ODC-By 1.0 (allenai/c4, text from Common Crawl)"))
LANGS = ["de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko", "ar", "hi", "tr", "vi", "id", "nl", "pl"]
for l in LANGS:
    SOURCES.append(("mc4-%s-00000" % l, "table", HF + "multilingual/c4-%s.tfrecord-00000-of-{TOT}.json.gz" % l, 9 * MB, "ODC-By 1.0 (allenai/c4 multilingual = mC4)"))
    SOURCES.append(("mc4-%s-00001" % l, "heldout", HF + "multilingual/c4-%s.tfrecord-00001-of-{TOT}.json.gz" % l, 3 * MB, "ODC-By 1.0 (allenai/c4 multilingual = mC4)"))
GH = "https://codeload.github.com/%s/tar.gz/refs/tags/%s"
CODE_TABLE = [("python/cpython", "v3.13.0", "PSF-2.0"), ("golang/go", "go1.23.0", "BSD-3-Clause"), ("kubernetes/kubernetes", "v1.31.0", "Apache-2.0"),
              ("microsoft/vscode", "1.93.0", "MIT"), ("postgres/postgres", "REL_17_0", "PostgreSQL License"), ("rails/rails", "v7.2.0", "MIT"),
              ("nodejs/node", "v22.9.0", "MIT (+ third-party notices)"), ("rust-lang/rust", "1.81.0", "MIT OR Apache-2.0")]
CODE_HELD = [("numpy/numpy", "v2.1.0", "BSD-3-Clause"), ("rust-lang/cargo", "0.82.0", "MIT OR Apache-2.0"), ("django/django", "5.1", "BSD-3-Clause"),
             ("facebook/react", "v18.3.1", "MIT")]
for repo, tag, lic in CODE_TABLE: SOURCES.append(("code-" + repo.replace("/", "-"), "table", GH % (repo, tag), 60 * MB, lic))
for repo, tag, lic in CODE_HELD: SOURCES.append(("code-" + repo.replace("/", "-"), "heldout", GH % (repo, tag), 30 * MB, lic))

def fetch(name, url, limit):
    if "{TOT}" in url:   # mC4 shard totals differ per language (01024 or 02048); take the first that exists
        for tot in ("01024", "02048", "04096", "00512", "00256", "00128", "00064"):
            u = url.replace("{TOT}", tot)
            if subprocess.run(["curl", "-sIL", "--fail", "-A", UA, "-o", os.devnull, u]).returncode == 0: url = u; break
    d = os.path.join(RAW, name); os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "data.bin")
    if not os.path.exists(out):
        tmp = out + ".part"
        cmd = ["curl", "-sSL", "--fail", "-A", UA, "-r", "0-%d" % (limit - 1), "--max-time", "900", "-o", tmp, url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            # codeload answers range requests with the whole stream: retry without -r and cut at the limit
            cmd = ["curl", "-sSL", "--fail", "-A", UA, "--max-filesize", str(limit * 4), "--max-time", "900", "-o", tmp, url]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 and not os.path.exists(tmp): return {"error": r.stderr[-300:]}
        if os.path.getsize(tmp) > limit:
            with open(tmp, "r+b") as f: f.truncate(limit)
        os.rename(tmp, out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return {"bytes": os.path.getsize(out), "sha256": h.hexdigest(), "url": url}

def main():
    only = None
    if "--only" in sys.argv: only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    meta_path = os.path.join(ROOT, "data", "table-corpus", "SOURCES.json")
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for name, role, url, limit, lic in SOURCES:
        if only and name not in only: continue
        t0 = time.time(); r = fetch(name, url, limit)
        meta[name] = dict(role=role, url=r.pop("url", url), licence=lic, byte_limit=limit, truncated_prefix=True, **r)
        print(name, role, r.get("bytes"), "%.0fs" % (time.time() - t0), r.get("error", ""), flush=True)
        json.dump(meta, open(meta_path, "w"), indent=1)
main()

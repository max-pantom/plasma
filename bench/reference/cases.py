"""Enumerates corpus cases. A case id is the path under bench/corpus/cases; *.jsonl files hold many documents."""
import json, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(HERE, "corpus", "cases")
ROOT = os.path.dirname(HERE)
LARGE = os.path.join(ROOT, "data", "corpus")

def iter_cases():
    for dp, dn, fn in sorted(os.walk(CASES)):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            cid = os.path.relpath(p, CASES)
            if f.endswith(".jsonl"):
                docs = [json.loads(l).encode("utf-8") for l in open(p, encoding="utf-8").read().split("\n") if l]
            else:
                docs = [open(p, "rb").read()]
            yield cid, docs

def large_files():
    return sorted(n for n in os.listdir(LARGE) if n.endswith(".txt"))

def chunk_docs(data, n=65536):
    """Throughput chunking, identical in every tool: a chunk ends at the first b'\\n' at or after start+n (inclusive)."""
    docs, i = [], 0
    while i < len(data):
        j = data.find(b"\n", i + n)
        j = len(data) if j < 0 else j + 1
        docs.append(data[i:j]); i = j
    return docs

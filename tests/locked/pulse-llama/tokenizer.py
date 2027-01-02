#!/usr/bin/env python3
"""Cell against the Hugging Face token ids, through the plasma-tok command line and the vocabulary inside each GGUF.
usage: tokenizer.py PLASMA_TOK GGUF...   prints one summary line; held-out failures are counted, never shown."""
import gzip, json, os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def batch(tool, model, texts):
    stdin = struct.pack("<I", len(texts))
    for t in texts:
        b = t.encode("utf-8")
        stdin += struct.pack("<I", len(b)) + b
    p = subprocess.run([tool, "batch", "--vocab", model, "--special", "text"], input=stdin, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace").strip() or f"exit {p.returncode}")
    out, at = [], 4
    (count,) = struct.unpack_from("<I", p.stdout, 0)
    assert count == len(texts)
    for _ in range(count):
        (n,) = struct.unpack_from("<I", p.stdout, at)
        out.append(list(struct.unpack_from(f"<{n}I", p.stdout, at + 4)))
        at += 4 + 4 * n
    return out


def main(tool, *models):
    with gzip.open(os.path.join(HERE, "golden/tokens.json.gz")) as f:
        gold = json.load(f)
    totals = {"dev": [0, 0], "heldout": [0, 0]}
    for model in models:
        for split in totals:
            cases = gold[split]
            totals[split][1] += len(cases)
            try:
                got = batch(tool, model, [c["text"] for c in cases])
            except Exception as e:  # a vocabulary that does not load fails every case
                print(f"FAIL {os.path.basename(model)} {split}: {e}")
                continue
            bad = [c for c, g in zip(cases, got) if g != c["ids"]]
            totals[split][0] += len(cases) - len(bad)
            if split == "dev":
                for c in bad[:5]:
                    print(f"FAIL {os.path.basename(model)} {json.dumps(c['text'])}")
    ok = len(models) == 2 and all(a == b and b > 0 for a, b in totals.values())
    print(f"tokenizer={'PASS' if ok else 'FAIL'} dev={totals['dev'][0]}/{totals['dev'][1]} "
          f"heldout={totals['heldout'][0]}/{totals['heldout'][1]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(*sys.argv[1:])

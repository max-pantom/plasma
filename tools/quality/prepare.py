"""Prepare immutable scoring inputs from the pinned public datasets."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BLOCK = 256
SCORED = 128
SAMPLES = {"wiki": 32, "python": 8, "spanish": 8, "chinese": 8}
SEED = 20261227
PROMPTS = Path(__file__).with_name("prompts.json")


def tokenize(binary, model, texts):
    data = "".join(text.encode("utf-8").hex() + "\n" for text in texts)
    output = subprocess.run([binary, model, "tok"], input=data, text=True,
                            capture_output=True, check=True).stdout
    rows = [list(map(int, row.split())) for row in output.splitlines()]
    assert len(rows) == len(texts)
    return rows


def flores(archive, language):
    with tarfile.open(archive) as source:
        suffix = f"/{language}.devtest"
        members = [entry for entry in source.getmembers() if entry.name.endswith(suffix)]
        assert len(members) == 1 and members[0].isfile(), suffix
        with source.extractfile(members[0]) as stream:
            return stream.read().decode("utf-8")


def chat(text):
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")


def main(work, binary, a, b):
    expected_hashes = {
        "wiki.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
        "mbpp.parquet": "e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850",
        "flores.tar.gz": "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6",
        "arc.parquet": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    }
    for name, expected in expected_hashes.items():
        assert hashlib.sha256((work / name).read_bytes()).hexdigest() == expected, name
    rng = np.random.default_rng(SEED)
    wiki = pq.read_table(work / "wiki.parquet", columns=["text"])["text"].to_pylist()
    mbpp = pq.read_table(work / "mbpp.parquet").to_pylist()
    corpus = [
        "".join(wiki),
        "\n\n".join(row["code"] for row in sorted(mbpp, key=lambda row: row["task_id"])),
        flores(work / "flores.tar.gz", "spa_Latn"),
        flores(work / "flores.tar.gz", "zho_Hans"),
    ]

    arc = pq.read_table(work / "arc.parquet").to_pylist()
    arc.sort(key=lambda row: row["id"])
    arc = [arc[i] for i in sorted(rng.choice(len(arc), 300, replace=False))]
    questions = []
    gold = []
    for item in arc:
        choices = item["choices"]
        labels = "ABCDE"[:len(choices["text"])]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(labels, choices["text"]))
        questions.append(f"Question: {item['question']}\n{options}\nAnswer:")
        gold.append(choices["label"].index(item["answerKey"]))

    prompts = json.loads(PROMPTS.read_text())
    texts = corpus + questions + [chat(text) for _, text in prompts] + [" " + letter for letter in "ABCDE"]
    tokens = tokenize(binary, a, texts)
    assert tokens == tokenize(binary, b, texts), "A and B tokenizations differ on evaluation inputs"
    assert all(len(ids) == 1 for ids in tokens[-5:])
    assert tokenize(binary, a, ["Answer: " + letter for letter in "ABCDE"]) == [
        prefix + label for prefix, label in zip(tokenize(binary, a, ["Answer:"] * 5), tokens[-5:])
    ], "ARC label changes tokenization at the answer boundary"
    labels = [ids[0] for ids in tokens[-5:]]
    targets = {}
    chunks = {}

    def write(name, lines):
        chunks[name] = len(lines)
        (work / f"{name}.req").write_text("".join(line + "\n" for line in lines))

    def request(kind, ids):
        assert 0 < len(ids) <= BLOCK, (kind, len(ids))
        return f"{kind} {len(ids)} " + " ".join(map(str, ids))

    for (name, count), ids in zip(SAMPLES.items(), tokens[:4]):
        blocks = sorted(rng.choice(len(ids) // BLOCK, count, replace=False).tolist())
        selected = [ids[i * BLOCK:(i + 1) * BLOCK] for i in blocks]
        targets[name] = {"block_ids": blocks, "tokens": [part[-SCORED:] for part in selected]}
        for start in range(0, count, 4):
            write(f"{name}-{start//4}", [request("T", part) for part in selected[start:start + 4]])

    for start in range(0, len(arc), 50):
        lines = []
        for item, ids in zip(arc[start:start + 50], tokens[4 + start:4 + start + 50]):
            count = len(item["choices"]["text"])
            lines.append(f"{request('M', ids)} {count} " + " ".join(map(str, labels[:count])))
        write(f"arc-{start//50}", lines)
    for start in range(0, len(prompts), 5):
        write(f"chat-{start//5}", [request("C", ids) for ids in tokens[304 + start:304 + start + 5]])

    manifest = {
        "dataset_sha256": expected_hashes,
        "request_sha256": {name: hashlib.sha256((work / f"{name}.req").read_bytes()).hexdigest() for name in chunks},
        "targets": targets,
        "arc_ids": [row["id"] for row in arc],
        "arc_gold": gold,
        "chunks": chunks,
    }
    (work / "inputs.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("binary")
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()
    main(args.work, args.binary, args.a, args.b)

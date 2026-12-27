"""Aggregate full-vocabulary logits and paired outcomes from a complete run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PAIRS = ("AB", "AC", "BC", "CB")
MODELS = "ABC"
VOCAB = 151936
SCORED = 128
DRAWS = 10000
PROMPTS = Path(__file__).with_name("prompts.json")


def read_logits(run, model, name, count):
    path = run / f"{model}-{name}.f32"
    assert path.stat().st_size == count * VOCAB * 4, path
    return np.memmap(path, mode="r", dtype="<f4", shape=(count, VOCAB))


def log_softmax(logits):
    shifted = logits.astype(np.float64)
    assert np.isfinite(shifted).all()
    shifted -= shifted.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def block_metrics(logits, start, targets):
    totals = {}
    # Limit temporary arrays by evaluating 16 vocabulary rows at a time.
    for row in range(0, SCORED, 16):
        part = slice(start + row, start + row + 16)
        logs = {m: log_softmax(logits[m][part]) for m in MODELS}
        top = {m: logs[m].argmax(axis=1) for m in MODELS}
        values = {f"nll_{m}": -logs[m][np.arange(16), targets[row:row + 16]].mean()
                  for m in MODELS}
        for pair in PAIRS:
            p, q = pair
            values[f"kl_{pair}"] = (np.exp(logs[p]) * (logs[p] - logs[q])).sum(axis=1).mean()
            if pair != "CB":
                values[f"agree_{pair}"] = (top[p] == top[q]).mean()
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value / 8
    return totals


def interval(rows, resamples, transform=lambda x: x):
    mean = transform(rows.mean())
    lower, upper = np.quantile(transform(rows[resamples].mean(axis=1)), [0.025, 0.975])
    return [round(float(x), 8) for x in (mean, lower, upper)]


def text_metrics(run, name, targets, rng):
    blocks = []
    for start in range(0, len(targets), 4):
        subset = targets[start:start + 4]
        logits = {m: read_logits(run, m, f"{name}-{start//4}", len(subset) * SCORED)
                  for m in MODELS}
        for i, gold in enumerate(subset):
            blocks.append(block_metrics(logits, i * SCORED, gold))
    samples = rng.integers(len(blocks), size=(DRAWS, len(blocks)))
    rows = {key: np.array([b[key] for b in blocks]) for key in blocks[0]}
    metrics = {"tokens": len(blocks) * SCORED, "blocks": len(blocks)}
    metrics["ppl"] = {m: interval(rows[f"nll_{m}"], samples, np.exp) for m in MODELS}
    metrics["ppl_ratio"] = {
        q + "/" + p: interval(rows[f"nll_{q}"] - rows[f"nll_{p}"], samples, np.exp)
        for p, q in PAIRS[:3]
    }
    metrics["kl_nats"] = {pair: interval(rows[f"kl_{pair}"], samples) for pair in PAIRS}
    metrics["top1_agreement"] = {pair: interval(rows[f"agree_{pair}"], samples) for pair in PAIRS[:3]}
    metrics["kl_from_a_delta"] = interval(rows["kl_AC"] - rows["kl_AB"], samples)
    metrics["top1_with_a_delta"] = interval(rows["agree_AC"] - rows["agree_AB"], samples)
    return metrics


def arcs(run, gold, rng):
    predictions = {m: np.concatenate([np.loadtxt(run / f"{m}-arc-{i}.txt", dtype=int)
                                      for i in range(6)]) for m in MODELS}
    correct = {m: (predictions[m] == gold).astype(int) for m in MODELS}
    samples = rng.integers(len(gold), size=(DRAWS, len(gold)))
    return {
        "questions": len(gold),
        "correct": {m: int(correct[m].sum()) for m in MODELS},
        "accuracy": {m: interval(correct[m], samples) for m in MODELS},
        "paired": {
            q + "-" + p: {"delta": interval(correct[q] - correct[p], samples),
                          "gained": int((correct[q] > correct[p]).sum()),
                          "lost": int((correct[q] < correct[p]).sum()),
                          "different_choice": int((predictions[q] != predictions[p]).sum())}
            for p, q in PAIRS[:3]
        },
    }


def chats(run):
    prompts = json.loads(PROMPTS.read_text())
    rows = {m: [line for i in range(4) for line in (run / f"{m}-chat-{i}.txt").read_text().splitlines()]
            for m in MODELS}
    assert all(len(lines) == len(prompts) for lines in rows.values())
    answers = []
    for i, (category, prompt) in enumerate(prompts):
        item = {"category": category, "prompt": prompt}
        for m in MODELS:
            stop, encoded, ids = rows[m][i].split(" ")
            assert stop in ("stop", "length")
            item[m] = {"text": bytes.fromhex(encoded).decode("utf-8", errors="replace"),
                       "stop": stop, "ids": list(map(int, ids.split(","))) if ids else []}
        answers.append(item)
    changes = {
        p+q: {"text": sum(a[p]["text"] != a[q]["text"] for a in answers),
              "tokens": sum(a[p]["ids"] != a[q]["ids"] for a in answers)}
        for p, q in PAIRS[:3]
    }
    return answers, {"prompts": len(answers), "changed": changes,
                     "cap_hits": {m: sum(a[m]["stop"] == "length" for a in answers) for m in MODELS}}


def main(work, backend):
    run = work / backend
    inputs = work / "inputs.json"
    protocol = json.loads(inputs.read_bytes())
    rng = np.random.default_rng(20261227)
    for name, request_hash in protocol["request_sha256"].items():
        assert hashlib.sha256((work / f"{name}.req").read_bytes()).hexdigest() == request_hash
        assert all((run / f"{m}-{name}.done").is_file() for m in MODELS)
    texts = {name: text_metrics(run, name, target["tokens"], rng)
             for name, target in protocol["targets"].items()}
    arc = arcs(run, np.array(protocol["arc_gold"]), rng)
    answers, chat_stats = chats(run)
    models = {}
    for row in (work / "models.txt").read_text().splitlines()[:5]:
        sha256, size, filename = row.split()
        models[filename] = {"sha256": sha256, "bytes": int(size)}
    results = {
        "backend": backend,
        "interval_format": ["estimate", "ci95_lower", "ci95_upper"],
        "input_manifest_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "dataset_sha256": protocol["dataset_sha256"],
        "models": models,
        "text": texts,
        "arc_easy": arc,
        "chat": chat_stats,
    }
    for name, body in (("results", results), ("answers", answers)):
        (work / f"{name}.json").write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("backend", choices=["metal", "cpu"])
    args = parser.parse_args()
    main(args.work, args.backend)

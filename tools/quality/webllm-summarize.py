"""Add W (WebLLM's own model in its own engine) to the A/B/C comparison, paired on the same inputs.

usage: webllm-summarize.py QUALITY_DIR WEBLLM_DIR   (writes docs/step-2-quality-webllm*.{json,md})
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from report import cell, escape_answer, table, CORPORA  # noqa: E402
from summarize import DRAWS, SCORED, block_metrics, interval, read_logits  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main(quality, webllm):
    run = quality / "metal"
    inputs = json.loads((quality / "inputs.json").read_text())
    published = json.loads((REPO / "docs/step-2-quality-results.json").read_text())
    score = json.loads((webllm / "score.json").read_text())
    speed = json.loads((webllm / "speed.json").read_text())
    rng = np.random.default_rng(20261227)  # same draw order as summarize.py, so same resamples
    result = {"meta": score["meta"], "text": {}, "interval_format": ["estimate", "ci95_lower", "ci95_upper"]}
    for name, target in inputs["targets"].items():
        blocks, cuts = [], []
        for i, gold in enumerate(target["tokens"]):
            logits = {m: read_logits(run, m, f"{name}-{i//4}", 4 * SCORED) for m in "ABC"}
            block = block_metrics(logits, (i % 4) * SCORED, gold)
            entry = score["text"][f"{name}-{i}"]
            nll, kl, agree, nll_a = np.array(entry["rows"]).mean(axis=0)
            # The browser recomputed A from A's saved logits; a shifted position would break this.
            assert abs(nll_a - block["nll_A"]) < 1e-9, (name, i)
            block.update(nll_W=nll, kl_AW=kl, agree_AW=agree)
            blocks.append(block)
            cuts.append(entry["cut"])
        samples = rng.integers(len(blocks), size=(DRAWS, len(blocks)))
        rows = {k: np.array([b[k] for b in blocks]) for k in blocks[0]}
        data = {
            "tokens": len(blocks) * SCORED, "blocks": len(blocks), "shortest_prompt": min(cuts),
            "ppl": {m: interval(rows[f"nll_{m}"], samples, np.exp) for m in "ABCW"},
            "ppl_ratio": {f"W/{m}": interval(rows["nll_W"] - rows[f"nll_{m}"], samples, np.exp) for m in "ABC"},
            "kl_from_a": {m: interval(rows[f"kl_A{m}"], samples) for m in "BCW"},
            "top1_with_a": {m: interval(rows[f"agree_A{m}"], samples) for m in "BCW"},
        }
        for m in "BC":
            data[f"kl_delta_W-{m}"] = interval(rows["kl_AW"] - rows[f"kl_A{m}"], samples)
            data[f"top1_delta_W-{m}"] = interval(rows["agree_AW"] - rows[f"agree_A{m}"], samples)
        for m in "ABC":
            assert data["ppl"][m] == published["text"][name]["ppl"][m], (name, m)
        result["text"][name] = data

    gold = np.array(inputs["arc_gold"])
    predictions = {m: np.concatenate([np.loadtxt(run / f"{m}-arc-{i}.txt", dtype=int) for i in range(6)])
                   for m in "ABC"}
    predictions["W"] = np.array([score["arc"][str(i)] for i in range(len(gold))])
    correct = {m: (p == gold).astype(int) for m, p in predictions.items()}
    samples = rng.integers(len(gold), size=(DRAWS, len(gold)))
    result["arc_easy"] = {
        "questions": len(gold),
        "correct": {m: int(c.sum()) for m, c in correct.items()},
        "accuracy": {m: interval(correct[m], samples) for m in "ABCW"},
        "paired": {f"W-{m}": {"delta": interval(correct["W"] - correct[m], samples),
                              "gained": int((correct["W"] > correct[m]).sum()),
                              "lost": int((correct["W"] < correct[m]).sum())} for m in "ABC"},
    }

    answers = json.loads((quality / "answers.json").read_text())
    for i, item in enumerate(answers):
        item["W"] = score["chat"][str(i)]
    result["chat"] = {
        "cap_hits": {m: sum(a[m]["stop"] == "length" for a in answers) for m in "ABCW"},
        "identical_ids_to_W": {m: sum(a[m]["ids"] == a["W"]["ids"] for a in answers) for m in "ABC"},
    }

    paired = {}
    rng = np.random.default_rng(20261227)
    for name in ("p128", "p512"):
        result.setdefault("speed", {})[name] = entry = {}
        for metric in ("selfTps", "wallTps"):
            v = {k: np.array([s[metric] for s in speed["samples"] if s["workload"] == name and s["variant"] == k])
                 for k in ("default", "rp1")}
            paired = np.log(v["rp1"] / v["default"])
            samples = rng.integers(len(paired), size=(DRAWS, len(paired)))
            entry[metric] = {"runs": len(paired), "median": {k: float(np.median(x)) for k, x in v.items()},
                             "rp1_over_default": interval(paired, samples, np.exp)}

    docs = REPO / "docs"
    (docs / "step-2-quality-webllm-results.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    (webllm / "answers.json").write_text(json.dumps(answers, ensure_ascii=False) + "\n")

    print("## Perplexity (A, B, C exact F32 in llama.cpp; W in WebLLM, f16)\n")
    text = result["text"].items()
    table(["Corpus", "A", "B", "C", "W"], [[CORPORA[n], *(cell(d["ppl"][m]) for m in "ABCW")] for n, d in text])
    table(["Corpus", "W vs C PPL (%)", "W vs B PPL (%)"], [
        [CORPORA[n], *(cell(d["ppl_ratio"][p], 2, 100, -100, True) for p in ("W/C", "W/B"))] for n, d in text])
    print("## Closeness to A\n")
    table(["Corpus", "Top-1 B (%)", "Top-1 C (%)", "Top-1 W (%)", "W − C (pp)", "W − B (pp)"], [
        [CORPORA[n], *(cell(d["top1_with_a"][m], 1, 100) for m in "BCW"),
         *(cell(d[f"top1_delta_W-{m}"], 1, 100, signed=True) for m in "CB")] for n, d in text])
    table(["Corpus", "KL A→B", "KL A→C", "KL A→W", "W − C", "W − B"], [
        [CORPORA[n], *(cell(d["kl_from_a"][m], 4) for m in "BCW"),
         *(cell(d[f"kl_delta_W-{m}"], 4, signed=True) for m in "CB")] for n, d in text])
    arc = result["arc_easy"]
    print("## ARC-Easy\n")
    table(["Model", "Correct / 300", "Accuracy (%)"], [
        [m, arc["correct"][m], cell(arc["accuracy"][m], 1, 100)] for m in "ABCW"])
    table(["Comparison", "Accuracy change (pp)", "Only W correct", "Only the other correct"], [
        [p, cell(d["delta"], 2, 100, signed=True), d["gained"], d["lost"]] for p, d in arc["paired"].items()])
    print("## WebLLM decode speed: repetition_penalty 1 over shipped 1.1\n")
    table(["Workload", "Metric", "Runs each", "Default tok/s (median)", "Penalty 1 tok/s (median)", "Ratio"], [
        [w, k, d["runs"], f"{d['median']['default']:.1f}", f"{d['median']['rp1']:.1f}", cell(d["rp1_over_default"], 3)]
        for w, e in result["speed"].items() for k, d in e.items()])
    print("## All 20 greedy chat answers\n")
    print(f"Token-for-token matches with W: {result['chat']['identical_ids_to_W']}. "
          f"96-token cap hits: {result['chat']['cap_hits']}.\n")
    review = json.loads(Path(__file__).with_name("webllm-chat-review.json").read_text())
    assert len(review) == len(answers)
    for i, (item, judgment) in enumerate(zip(answers, review), 1):
        print(f"### {i}. {item['category'].capitalize()}\n")
        print(f"**Prompt**\n\n{item['prompt']}\n")
        print(f"**C against W** · {judgment}\n")
        print("<table><thead><tr><th>A · FP16</th><th>B · separate output</th>"
              "<th>C · tied output</th><th>W · WebLLM</th></tr></thead><tbody><tr>")
        for model in "ABCW":
            cap = "<p><em>96-token cap reached</em></p>" if item[model]["stop"] == "length" else ""
            print(f"<td><pre>{escape_answer(item[model]['text'])}</pre>{cap}</td>")
        print("</tr></tbody></table>")
        if i < len(answers):
            print()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

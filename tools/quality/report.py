"""Render the numerical tables and all chat answers from a completed run."""
import argparse
import html
import json
import re
from pathlib import Path

CORPORA = {"wiki": "WikiText-2", "python": "Python (MBPP)",
           "spanish": "Spanish (FLORES)", "chinese": "Chinese (FLORES)"}


def cell(triple, decimals=2, scale=1, offset=0, signed=False):
    fmt = f"{'+' if signed else ''}.{decimals}f"
    estimate, lower, upper = [format(x * scale + offset, fmt) for x in triple]
    return f"{estimate} [{lower}, {upper}]"


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def metrics(result):
    print("## Text prediction\n")
    print("Intervals in brackets are paired bootstrap 95% intervals. PPL is perplexity. "
          "A positive relative PPL change means the model assigned lower probability to the observed text.\n")
    text = result["text"]
    table(["Corpus", "Scored tokens", "A PPL", "B PPL", "C PPL", "C vs B PPL (%)"], [
        [CORPORA[name], data["tokens"], *(f"{data['ppl'][m][0]:.2f}" for m in "ABC"),
         cell(data["ppl_ratio"]["C/B"], 2, 100, -100, True)]
        for name, data in text.items()
    ])
    table(["Corpus", "B vs A PPL (%)", "C vs A PPL (%)"], [
        [CORPORA[name], *(cell(data["ppl_ratio"][pair], 2, 100, -100, True) for pair in ("B/A", "C/A"))]
        for name, data in text.items()
    ])
    print("KL uses natural logs and the full vocabulary. Lower values mean closer predicted distributions. "
          "The first model in each KL column supplies the reference distribution.\n")
    table(["Corpus", "KL A→B", "KL A→C", "KL B→C", "KL C→B", "Change vs A"], [
        [CORPORA[name], *(cell(data["kl_nats"][pair], 4) for pair in ("AB", "AC", "BC", "CB")),
         cell(data["kl_from_a_delta"], 4, signed=True)]
        for name, data in text.items()
    ])
    table(["Corpus", "A/B top-1 (%)", "A/C top-1 (%)", "B/C top-1 (%)", "Change vs A (pp)"], [
        [CORPORA[name], *(cell(data["top1_agreement"][pair], 1, 100) for pair in ("AB", "AC", "BC")),
         cell(data["top1_with_a_delta"], 2, 100, signed=True)]
        for name, data in text.items()
    ])
    print("## ARC-Easy\n")
    arc = result["arc_easy"]
    table(["Model", f"Correct / {arc['questions']}", "Accuracy (%)"], [
        [m, arc["correct"][m], cell(arc["accuracy"][m], 1, 100)] for m in "ABC"
    ])
    table(["Comparison", "Accuracy change (pp)", "Became correct", "Became incorrect", "Changed choice"], [
        [pair, cell(data["delta"], 2, 100, signed=True), data["gained"], data["lost"],
         data["different_choice"]]
        for pair, data in arc["paired"].items()
    ])


def escape_answer(text):
    return re.sub(r"[ \t]+(?=\n|$)",
                  lambda m: m[0].replace(" ", "&#32;").replace("\t", "&#9;"), html.escape(text))


def chats(answers, judgments):
    assert len(answers) == len(judgments)
    print("## All 20 greedy chat answers\n")
    for i, (item, judgment) in enumerate(zip(answers, judgments), 1):
        print(f"### {i}. {item['category'].capitalize()}\n")
        print(f"**Prompt**\n\n{item['prompt']}\n")
        print(f"**B → C review** · {judgment}\n")
        print("<table><thead><tr><th>A · FP16</th><th>B · separate output</th>"
              "<th>C · tied output</th></tr></thead><tbody><tr>")
        for model in "ABC":
            answer = item[model]
            cap = "<p><em>96-token cap reached</em></p>" if answer["stop"] == "length" else ""
            print(f"<td><pre>{escape_answer(answer['text'])}</pre>{cap}</td>")
        print("</tr></tbody></table>")
        if i < len(answers):
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("judgments", type=Path)
    args = parser.parse_args()
    metrics(json.loads((args.work / "results.json").read_text()))
    chats(json.loads((args.work / "answers.json").read_text()), json.loads(args.judgments.read_text()))

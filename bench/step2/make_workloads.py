#!/usr/bin/env python3
"""Writes workloads.json: benchmark prompts whose templated length is exact (reference tokenizer).
  build/d/venv/bin/python -I bench/step2/make_workloads.py"""
import json, os
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("PLASMA_MODELS", "/Users/mac/Desktop/code/plasma/data/models")
tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, "d-reference-tokenizer"))
SYS = {"role": "system", "content": "You are a helpful assistant."}
FILL = " ".join(f"In week {i} the river survey recorded {i * 7 % 23 + 4} herons near the old stone bridge." for i in range(1, 80))
WORDS = FILL.split(" ")


def ids(messages):
    return tok(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]


def sized(n):
    ask = "\n\nSummarise the survey notes above in a short paragraph."
    for words in range(len(WORDS), 0, -1):
        base = " ".join(WORDS[:words])
        for pad in range(12):
            m = [SYS, {"role": "user", "content": base + " ok" * pad + ask}]
            if len(ids(m)) == n:
                return m
    raise SystemExit(f"no prompt of {n} tokens")


def plain(text):
    return [SYS, {"role": "user", "content": text}]


W = [
    {"name": "p128", "messages": sized(128)},
    {"name": "p512", "messages": sized(512)},
    {"name": "code", "messages": plain("Write a Python class for a fixed-size ring buffer with push, pop and len, then explain it.")},
    {"name": "french", "messages": plain("Raconte-moi une courte histoire à propos d'un phare et de son gardien, en français.")},
]
for w in W:
    w["promptIds"] = ids(w["messages"])
    w["maxTokens"] = 128
    print(w["name"], len(w["promptIds"]))
with open(os.path.join(HERE, "workloads.json"), "w") as f:
    json.dump(W, f, ensure_ascii=False, separators=(",", ":"))
    f.write("\n")

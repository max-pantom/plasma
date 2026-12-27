#!/usr/bin/env python3
"""Writes prompts.json (dev) and heldout.json. Fixed text, no randomness.
Held-out prompts exist only for the proof run: never tune on them or branch on them."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = "You are a helpful assistant."

def p(name, user, system=SYS, turns=None, **kw):
    msgs = [{"role": "system", "content": system}] if system is not None else []
    msgs += turns or []
    msgs.append({"role": "user", "content": user})
    return {"name": name, "messages": msgs, "maxTokens": kw.get("maxTokens", 48),
            "ignoreEos": kw.get("ignoreEos", True), "logits": kw.get("logits", False)}

LOG = " ".join(
    f"Entry {i}: the harbour crane number {i} lifted {17 * i % 41 + 3} containers before noon and then paused for inspection."
    for i in range(1, 29))

DEV = [
    p("chat-basic", "What are three things to see in Lisbon?", logits=True),
    p("chat-no-system", "Explain why the sky is blue in two sentences.", system=None),
    p("chat-multi-turn", "And how long would that take by train instead?",
      turns=[{"role": "user", "content": "How far is Paris from Lyon?"},
             {"role": "assistant", "content": "Paris is roughly 465 kilometres from Lyon by road."}]),
    p("code-python", "Write a Python function that returns the n-th Fibonacci number iteratively.", logits=True),
    p("code-sql", "Write a SQL query that lists the 5 customers with the highest total order value.\nTables: customers(id, name), orders(id, customer_id, total)."),
    p("lang-french", "Peux-tu me donner une recette simple de crêpes ? Réponds en français."),
    p("lang-chinese", "请用中文简单介绍一下长城的历史。", logits=True),
    p("lang-mixed-script", "ترجم إلى اليابانية: أحب القراءة في المساء."),
    p("emoji", "I'm so happy 🎉🥳 we shipped! Reply with emojis 👩‍🚀🏳️‍🌈 and one short line.", logits=True),
    p("long-context", LOG + "\n\nQuestion: how many containers did crane number 7 lift? Answer briefly."),
    p("near-empty", "", system=None, logits=True),
    p("one-char", "a"),
    p("stops-by-itself", "Reply with exactly one word: what colour is a ripe banana?", maxTokens=48, ignoreEos=False),
]

HELD = [
    p("h-german", "Erkläre kurz, was ein Stapelspeicher ist."),
    p("h-hindi", "भारत की तीन प्रमुख नदियों के नाम बताइए।", logits=True),
    p("h-rust", "Show a Rust function that reverses a string without breaking UTF-8 characters."),
    p("h-whitespace", "Complete this YAML:\n\nservers:\n  - name: alpha\n    port: 80\n\t\t\n  - name:", logits=True),
    p("h-numbers", "Continue the sequence: 3, 9, 27, 81, 243,"),
    p("h-long", "Summarise the following notes in one sentence.\n" + " ".join(
        f"On day {i} the garden team planted {i % 9 + 2} rows of beans and watered bed {i % 5 + 1}." for i in range(1, 45))),
    p("h-question-mark", "?", system=None),
]

for name, data in (("prompts.json", DEV), ("heldout.json", HELD)):
    with open(os.path.join(HERE, name), "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(name, len(data))

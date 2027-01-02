#!/usr/bin/env python3
"""Writes prompts.json, heldout.json, tok_dev.json and tok_heldout.json (inputs only, no expected values).
Written before any engine change. The random texts are seeded, so a rerun gives the same files."""
import json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))


def u(text):
    return {"role": "user", "content": text}


def s(text):
    return {"role": "system", "content": text}


def a(text):
    return {"role": "assistant", "content": text}


def case(name, messages, maxTokens=40, ignoreEos=True):
    return {"name": name, "messages": messages, "maxTokens": maxTokens, "ignoreEos": ignoreEos}


STORY = ("The lighthouse keeper kept a log of every ship that passed the northern point. On calm days the entries were "
         "short: a name, a flag, an hour. On stormy nights they ran to pages, with notes on the wind, the swell and the "
         "sound the rocks made when the tide turned. ")

DEV = [
    case("capital", [u("What is the capital of France?")], 40, False),
    case("sky", [u("Explain why the sky is blue in two sentences.")]),
    case("system", [s("You are a terse assistant. Answer in one short sentence."), u("What does a CPU do?")], 40, False),
    case("multi-turn", [u("Name a large ocean."), a("The Pacific Ocean is the largest ocean."), u("Which continents border it?")]),
    case("python", [u("Write a Python function that returns the n-th Fibonacci number iteratively.")]),
    case("math", [u("What is 17 multiplied by 24? Show the steps.")]),
    case("digits", [u("Repeat this number exactly: 9081726354 and then 3.14159265.")]),
    case("unicode", [u("Translate 'good morning' into French, German and Japanese. Café, naïve, 東京 🚀")]),
    case("punct", [u("What do these mean in C: a->b, x!=y, i+=1, !!flag?")]),
    case("json", [s("Reply with JSON only."), u("Give me a person with a name and an age.")]),
    case("long", [u(STORY * 3 + "Summarise the passage above in one sentence.")]),
    case("long-multi", [s("You are a careful reader."), u(STORY * 5), a("I have read it."), u("What did the keeper write down on calm days?")]),
    case("control", [u("A line with a control\x04 byte and\ta tab.\n\nWhat character is missing\x13?")]),
]

HELD = [
    case("h-planet", [u("Which planet is closest to the Sun?")], 40, False),
    case("h-list", [u("List three healthy breakfast ideas.")]),
    case("h-system", [s("You speak like a pirate."), u("How do I make a cup of tea?")]),
    case("h-sql", [u("Write a SQL query that counts orders per customer since 2024-01-01.")]),
    case("h-turns", [u("I have 3 apples and buy 12 more."), a("You now have 15 apples."), u("I give away 7. How many are left?")], 40, False),
    case("h-long", [u("Here are my notes.\n" + "".join(f"{i}. Order {1000 + 7 * i} shipped on day {i % 28 + 1}.\n" for i in range(1, 25)) + "Which order number is listed first?")]),
    case("h-mixed", [u("Γειά σου! What language is this? Also: مرحبا, Привет, 안녕하세요 👋🏽")]),
]

TOK_DEV = [
    "", "Hello, world!", " leading space", "trailing space ", "  two  spaces  ", "1234567890", "3.14159e-10",
    "a1b2c3", "  42", "x=   7;", "\n", "\n\n\n", "line\r\nline\r\n", "    indented\n\tcode()\n", "!!!???...",
    "--------", "=\x04=", "!\x04!", "a\x04b", "\x04\x06\x13\x14\x16\x1d", "--\x06--", "\U00040000", "x\U00080000y",
    "don't I'm we've you'll they'd he's 'tis 123's", "'S'LL 'Re", "東京は日本の首都です。", "中文，标点。",
    "🚀👨‍👩‍👧‍👦🇫🇷", "½²Ⅻ１２３٣٤", "café naïve façade", "cafe\u0301", "def f(x):\n    return x**2  # square\n",
    "https://example.com/a?b=1&c=%20", "ALLCAPS CamelCase snake_case kebab-case", "\u00a0\u3000\u2003spaces",
    "   ", "\t\t", "user\n", "\nstarts with newline", "mixed123text456 789", "€100 £20 ¥3000",
]

TOK_HELD = [
    "Goodbye, moon?", "0x1F 0b101 1_000_000", "a   b    c     d", "9.11 > 9.9", "\n \n \n", "if (a<=b && c>=d) { e--; }",
    "..\x1d.", "==\x04", "\x04==", " \x04\x04!!", "ß ẞ İ ı ǅ", "Ünïcödé — “quotes” ‘single’ …", "한국어 텍스트 2024년",
    "ไทย ภาษา", "עברית ١٢٣", "🧑🏿‍🚀 ✅ ❌", "\x00\x7f\x1b[0m", "it's 5o'clock, ain't it?", "100%!", "\U000E0001\U00100000",
]

# Pieces for the random texts. No special-token strings: message content is always encoded as plain text by Pulse.
PIECES = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + list("!\"#$%&'()*+,-./:;=?@[\\]^_`{}~")
          + [" "] * 30 + ["\n"] * 6 + ["\t", "\r", "  ", "the ", " of", "ing", "def ", "return", "'s", "'t", "'re", "ll"]
          + ["é", "ñ", "ü", "ß", "Ω", "π", "д", "ж", "中", "文", "の", "한", "😀", "🚀", "\u200d", "\u0301", "²", "½", "١", "１",
             "\x04", "\x06", "\x13", "\x14", "\x16", "\x1d", "\x01", "\x0b", "\x0c", "\u00a0", "\u2028", "\U00040000", "€", "—"])


def fuzz(seed, count):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        # short runs of one piece as well as mixtures, so punctuation and whitespace runs get long
        parts = []
        for _ in range(rng.randint(1, 30)):
            piece = rng.choice(PIECES)
            parts.append(piece * (rng.randint(2, 5) if rng.random() < 0.1 else 1))
        out.append("".join(parts))
    return out


def write(name, value):
    with open(os.path.join(HERE, name), "w") as f:
        json.dump(value, f, ensure_ascii=True, indent=0)
        f.write("\n")


assert len(DEV) == 13 and len(HELD) == 7
write("prompts.json", DEV)
write("heldout.json", HELD)
write("tok_dev.json", TOK_DEV + fuzz(1, 250))
write("tok_heldout.json", TOK_HELD + fuzz(20270101, 250))

#!/usr/bin/env python3
"""Builds the fixed Plasma test corpus (small committed files + a MANIFEST.sha256).

Everything here is deterministic. Small cases are committed under bench/corpus/cases/. Large cases
(>= 1 MB: synthetic long lines and the wikitext-103 throughput file) are produced by fetch_large.py
into data/corpus/ and hash-checked against MANIFEST.sha256.

Case file conventions (see tests/locked/README.md):
  *.txt, *.md, *.json, *.bin, ... : one document = the raw bytes of the file
  *.jsonl                         : many documents, one JSON string per line (decoded to UTF-8 bytes)
Run:  python3 -I bench/corpus/build_corpus.py   (needs data/downloads/wikitext-extracted for the wikitext slice)
"""
import hashlib, json, os, random, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CASES = os.path.join(HERE, "cases")

def w(rel, data):
    p = os.path.join(CASES, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    with open(p, "wb") as f:
        f.write(data)

def jsonl(rel, docs):
    w(rel, "".join(json.dumps(d, ensure_ascii=True) + "\n" for d in docs))

# ---------------------------------------------------------------- English prose and wikitext
PROSE = """The harbour town woke slowly that morning. Fishing boats knocked against the quay, gulls argued over scraps, and somewhere behind the bakery a radio played an old song nobody could name. Mara walked down the cobbled hill with a bag of tools over her shoulder, counting the doors she passed, as she had every day since the spring.

"You're late," said Tomas, without looking up from the net he was mending. "Or I'm early. It's hard to tell when the fog sits this low."

She laughed and set the bag down. It wasn't a complicated job: replace the cracked rudder pin on the Alder, test it, and be done before the tide turned at noon. But nothing on this coast was ever only one job. The pin led to the hinge, the hinge to the stern plate, and the stern plate, as it turned out, to a rotten plank that had been hiding under three coats of paint since before either of them was born.

By ten o'clock they had the plank out. By eleven they had argued about whether to replace it with oak or larch, agreed on larch, and discovered that the yard had exactly one board left, slightly too short. "We could scarf it," Mara offered. Tomas shrugged, which in his language meant yes, and went to find the saw.

It's worth saying that neither of them was in a hurry. The tide would come, and the boat would float or it wouldn't, and the evening would arrive either way with its smell of woodsmoke and frying onions. They worked the way people work when the work is a kind of conversation: a handed tool, a raised eyebrow, a grunt that could mean "good" or "mind your fingers."

At 11:52, with eight minutes to spare, the Alder slid down the slipway and settled into the water like a sigh. Nobody clapped. Somebody, though, put a kettle on.
"""
w("text/english_prose.txt", PROSE)

def wikitext_slice():
    src = os.path.join(ROOT, "data/downloads/wikitext-extracted/wikitext-103-raw/wiki.test.raw")
    if not os.path.exists(src):
        return None
    with open(src, "rb") as f:
        data = f.read()
    return data[:70000].rsplit(b"\n", 1)[0] + b"\n"

ws = wikitext_slice()
if ws is not None:
    w("text/wikitext_slice.txt", ws)
elif not os.path.exists(os.path.join(CASES, "text/wikitext_slice.txt")):
    sys.exit("need data/downloads/wikitext-extracted (see scripts/setup.sh) to build the wikitext slice")

# ---------------------------------------------------------------- source code, JSON, Markdown
w("code/sample.py", '''#!/usr/bin/env python3
"""Tiny inventory helper."""
from __future__ import annotations
import argparse, dataclasses, json
from collections import defaultdict

@dataclasses.dataclass
class Item:
    sku: str
    qty: int = 0
    price: float = 0.0

    def total(self) -> float:
        return round(self.qty * self.price, 2)

def load(path: str) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item(**row) for row in json.load(f)]

def summarize(items):
    by_prefix = defaultdict(float)
    for it in items:
        by_prefix[it.sku[:3]] += it.total()
    return dict(sorted(by_prefix.items(), key=lambda kv: -kv[1]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    for prefix, total in summarize(load(args.path)).items():
        print(f"{prefix:>5}  {total:10.2f}")
''')
w("code/sample.rs", '''use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Word(&'a str),
    Number(f64),
    Punct(char),
}

impl<'a> fmt::Display for Token<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Token::Word(w) => write!(f, "{w}"),
            Token::Number(n) => write!(f, "{n:.3}"),
            Token::Punct(c) => write!(f, "{c}"),
        }
    }
}

pub fn count_words(src: &str) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for w in src.split_whitespace() {
        *counts.entry(w).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts() {
        let c = count_words("a b a");
        assert_eq!(c["a"], 2);
    }
}
''')
w("code/sample.js", '''// @ts-check
"use strict";
const { readFile } = require("node:fs/promises");

/** @param {string} path */
async function loadConfig(path) {
  const raw = await readFile(path, "utf8");
  const cfg = JSON.parse(raw);
  return { retries: 3, timeoutMs: 1500, ...cfg };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function withRetry(fn, { retries = 3, backoff = 100 } = {}) {
  let lastErr;
  for (let i = 0; i <= retries; i++) {
    try { return await fn(i); } catch (err) { lastErr = err; await sleep(backoff * 2 ** i); }
  }
  throw lastErr ?? new Error(`failed after ${retries} retries`);
}

module.exports = { loadConfig, withRetry };
''')
w("code/sample.ts", '''export interface User { id: number; name: string; email?: string }
type Handler<T> = (value: T) => void | Promise<void>;

export class Emitter<T> {
  private handlers: Handler<T>[] = [];
  on(h: Handler<T>): () => void {
    this.handlers.push(h);
    return () => { this.handlers = this.handlers.filter((x) => x !== h); };
  }
  async emit(v: T): Promise<void> {
    for (const h of this.handlers) await h(v);
  }
}

export const isUser = (x: unknown): x is User =>
  typeof x === "object" && x !== null && typeof (x as any).id === "number";
''')
w("code/sample.c", '''#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct node { int key; struct node *next; } node_t;

static node_t *push(node_t *head, int key) {
    node_t *n = malloc(sizeof *n);
    if (!n) { perror("malloc"); exit(1); }
    n->key = key; n->next = head;
    return n;
}

int main(int argc, char **argv) {
    node_t *list = NULL;
    for (int i = 1; i < argc; i++) list = push(list, atoi(argv[i]));
    for (node_t *p = list; p; p = p->next) printf("%d%s", p->key, p->next ? ", " : "\\n");
    return 0;
}
''')
w("code/sample.go", '''package main

import (
	"fmt"
	"sync"
)

func worker(id int, jobs <-chan int, results chan<- int, wg *sync.WaitGroup) {
	defer wg.Done()
	for j := range jobs {
		results <- j * j
	}
	_ = id
}

func main() {
	jobs, results := make(chan int, 8), make(chan int, 8)
	var wg sync.WaitGroup
	for w := 0; w < 3; w++ {
		wg.Add(1)
		go worker(w, jobs, results, &wg)
	}
	go func() { for i := 1; i <= 5; i++ { jobs <- i }; close(jobs) }()
	go func() { wg.Wait(); close(results) }()
	sum := 0
	for r := range results { sum += r }
	fmt.Println("sum of squares:", sum)
}
''')
w("code/Sample.java", '''package demo;

import java.util.*;
import java.util.stream.Collectors;

public final class Sample {
    record Point(int x, int y) { double dist() { return Math.sqrt(x * x + y * y); } }

    public static void main(String[] args) {
        List<Point> pts = List.of(new Point(3, 4), new Point(1, 1), new Point(-6, 8));
        String out = pts.stream()
            .sorted(Comparator.comparingDouble(Point::dist))
            .map(p -> String.format("(%d,%d)=%.2f", p.x(), p.y(), p.dist()))
            .collect(Collectors.joining(" | "));
        System.out.println(out);
    }
}
''')
w("code/sample.sql", '''-- monthly revenue by region
WITH monthly AS (
  SELECT region, date_trunc('month', created_at) AS month, SUM(amount_cents) / 100.0 AS revenue
  FROM orders
  WHERE status = 'paid' AND created_at >= NOW() - INTERVAL '12 months'
  GROUP BY 1, 2
)
SELECT region, month, revenue,
       revenue - LAG(revenue) OVER (PARTITION BY region ORDER BY month) AS delta
FROM monthly
ORDER BY region, month DESC;
''')
w("code/sample.html", '''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Tides &amp; Tools</title>
<style>body{font:16px/1.5 system-ui;margin:2rem auto;max-width:42rem}.note{color:#555}</style></head>
<body>
  <h1 id="top">Tides &amp; Tools</h1>
  <p class="note">Updated <time datetime="2026-12-26">26 Dec 2026</time>.</p>
  <ul>
    <li><a href="/boats?type=alder&amp;sort=asc">Alder</a></li>
    <li><a href="mailto:yard@example.com">yard@example.com</a></li>
  </ul>
  <script>document.querySelectorAll("li").forEach((li, i) => li.dataset.i = i);</script>
</body>
</html>
''')
w("code/sample.css", ''':root { --ink: #111; --paper: #fafaf7; --gap: clamp(8px, 2vw, 24px); }
*, *::before, *::after { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--paper); font: 400 1rem/1.6 "Geist", system-ui, sans-serif; }
.card { display: grid; gap: var(--gap); padding: calc(var(--gap) * 1.5); border: 1px solid #0002; border-radius: 12px; }
.card:hover { transform: translateY(-2px); transition: transform .15s ease-out; }
@media (max-width: 600px) { .card { padding: 12px; } }
''')
w("code/sample.sh", '''#!/usr/bin/env bash
set -euo pipefail
dir="${1:-.}"
shopt -s nullglob
for f in "$dir"/*.log; do
  n=$(grep -c "ERROR" "$f" || true)
  printf '%-40s %5d errors\\n' "$(basename "$f")" "$n"
done | sort -k2 -n -r | head -n 10
find "$dir" -type f -mtime +30 -name '*.tmp' -print0 | xargs -0 -r rm -v
''')
w("code/sample.blood", '''namespace sample

pub struct Counter { n: u64 }

pub fn Counter.bump(c: Counter, by: u64) -> Counter { Counter { n: c.n + by } }

pub fn sum_to(n: u64) -> u64 {
    loop (i: u64 = 0, acc: u64 = 0) {
        if i > n { break acc }
        continue(i + 1, acc + i)
    }
}

test "sum_to" { assert sum_to(10) == 55 }
''')
w("code/sample.cpp", '''#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <vector>

template <typename T>
std::vector<T> top_n(std::map<std::string, T> const& m, std::size_t n) {
    std::vector<std::pair<std::string, T>> v(m.begin(), m.end());
    std::partial_sort(v.begin(), v.begin() + std::min(n, v.size()), v.end(),
                      [](auto const& a, auto const& b) { return a.second > b.second; });
    std::vector<T> out;
    for (std::size_t i = 0; i < std::min(n, v.size()); ++i) out.push_back(v[i].second);
    return out;
}

int main() {
    std::map<std::string, int> m{{"a", 3}, {"b", 9}, {"c", 5}};
    for (int x : top_n(m, 2)) std::cout << x << ' ';
    std::cout << std::endl;
}
''')
# JSON, nested and with unicode/escapes
rnd = random.Random(7)
js = {"name": "plasma", "version": "0.1.0", "tags": ["tokenizer", "bpe", "blood", "wasm"],
      "nested": {"a": [1, 2.5, -3e10, True, None], "b": {"c": 'd\n\t"quoted"', "unicode": "caf\u00e9 \u4e2d\u6587 \U0001F600"}},
      "numbers": [rnd.randint(0, 10**12) for _ in range(20)], "empty": {}, "list": []}
w("data/sample.json", json.dumps(js, indent=2, ensure_ascii=False) + "\n")
w("data/sample_compact.json", json.dumps(js, separators=(",", ":"), ensure_ascii=True) + "\n")
w("data/sample.yaml", "name: plasma\nversion: 0.1.0\nsteps:\n  - tokenizer\n  - engine\nlimits: {cpu: 4, mem: 16Gi}\nnote: |\n  multi-line\n  text with: colons\n")
w("data/sample.csv", "id,name,amount,note\n1,\"Smith, Anna\",12.50,ok\n2,Ben,0,\"said \"\"hi\"\"\"\n3,Zo\u00eb,1e3,\n")
w("text/sample.md", """# Plasma notes

A **byte-level BPE** tokenizer, written in *Blood*.

## Steps
1. Load a vocabulary (`tokenizer.json` or `.tiktoken`).
2. Split text with the pre-tokenizer regex.
3. Merge pairs by rank.

> Correctness first, speed second.

| vocab | size |
|-------|-----:|
| gpt2  | 50,257 |
| o200k | 200,019 |

```rust
fn main() { println!("hello"); }
```

- [x] spike
- [ ] ship ([link](https://example.com/a_b?c=d&e=f#frag))

![img](x.png "title") Footnote[^1].

[^1]: Done.
""")

# ---------------------------------------------------------------- many languages and scripts
LANG = {
 "french": "Où est la bibliothèque ? Il était une fois, dans un petit village près de Besançon, un boulanger qui s'appelait Étienne. Ça fait très longtemps qu'il n'a pas vu l'été. « C'est l'œuvre d'un être cœur-à-cœur », disait-il.",
 "german": "Der Käfer fliegt über die Straße. Größe, Maß und Fußball sind schöne Wörter. Übermorgen fahren wir nach München, wenn das Wetter schön bleibt; dann essen wir Schweinebraten mit Knödeln.",
 "spanish": "¿Dónde está la biblioteca? Mañana por la mañana iré al mercado, compraré piñas, ñandúes y cañas. ¡Qué sorpresa! El niño comió jamón con melón.",
 "turkish": "İstanbul'da bugün hava çok güzel. Işık, ığdır ve şiş kebap; İyi akşamlar! Çocuklar okula gitti, ÇOCUKLAR OKULA GİTTİ. Ağaçlar yeşil, gökyüzü mavi.",
 "russian": "Привет, мир! Съешь же ещё этих мягких французских булок, да выпей чаю. Москва — столица России. Ёлка, ёж и юла: 1234 слова.",
 "greek": "Γεια σου κόσμε! Η γρήγορη καφέ αλεπού πηδάει πάνω από το τεμπέλικο σκυλί. ΣΟΦΙΑ και σοφία, ὁ λόγος ἦν πρὸς τὸν θεόν.",
 "arabic": "مرحبا بالعالم! اللغة العربية جميلة جدا. ١٢٣٤٥٦ كتاب على الطاولة، وقد قرأت «الكتاب» ثلاث مرات. السلام عليكم ورحمة الله.",
 "hebrew": "שלום עולם! העברית נכתבת מימין לשמאל. יש לי 123 ספרים, ו־45 מחברות. אֲנִי אוֹהֵב קָפֶה.",
 "hindi": "नमस्ते दुनिया! यह एक परीक्षण वाक्य है। हिन्दी भाषा में संयुक्ताक्षर जैसे क्षत्रिय, ज्ञान और श्रद्धा होते हैं। १२३४५ संख्या।",
 "thai": "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ ฉันชอบกินข้าวผัดกะเพราไก่ไข่ดาว วันนี้อากาศดีมาก ๑๒๓๔",
 "chinese": "你好，世界！这是一个测试句子。我们今天去北京大学参观，然后在王府井吃烤鸭。繁體中文也可以：這是一個測試。",
 "japanese": "こんにちは世界！これはテストです。東京タワーは高いですね。カタカナ、ひらがな、漢字が混ざります。ｈａｌｆｗｉｄｔｈ ｶﾀｶﾅ。",
 "korean": "안녕하세요 세계! 이것은 시험 문장입니다. 서울에서 부산까지 기차로 세 시간 걸립니다. 한글은 과학적인 문자입니다.",
 "vietnamese": "Xin chào thế giới! Tiếng Việt có nhiều dấu: ă, â, ê, ô, ơ, ư và các thanh điệu như sắc, huyền, hỏi, ngã, nặng.",
 "polish_czech": "Zażółć gęślą jaźń. Příliš žluťoučký kůň úpěl ďábelské ódy. Łódź, Šumava, Œuvre.",
 "mixed_scripts": "English, Русский, 中文, 日本語, 한국어, العربية, עברית, हिन्दी, ไทย, Ελληνικά — all in one line: a1b2 ж3з 中4文",
}
for k, v in LANG.items():
    w(f"languages/{k}.txt", v + "\n")

# ---------------------------------------------------------------- emoji, combining, normalization
EMOJI = {
 "emoji_basic": "😀😃😄😁😆😅🤣😂🙂🙃😉😊😇 🥰😍🤩😘 🐶🐱🐭🐹🐰🦊🐻🐼 🍎🍐🍊🍋🍌🍉🍇🍓 ⚽🏀🏈⚾ 🚗🚕🚙 ❤️💔✨🔥",
 "emoji_zwj": "👨‍👩‍👧‍👦 👩‍💻 👨‍🚀 🏳️‍🌈 🏴‍☠️ 👩🏽‍🤝‍👨🏻 🧑‍🤝‍🧑 👁️‍🗨️ 🐻‍❄️ 🧑🏿‍🦰",
 "emoji_skin_tones": "👍 👍🏻 👍🏼 👍🏽 👍🏾 👍🏿 🤙🏽 🙌🏿 👋🏻 🧑🏽 🧒🏿",
 "emoji_flags": "🇯🇵 🇺🇸 🇬🇧 🇫🇷 🇩🇪 🇳🇬 🇧🇷 🇮🇳 🇰🇷 🇨🇳 🏴󠁧󠁢󠁥󠁮󠁧󠁿 🏴󠁧󠁢󠁳󠁣󠁴󠁿 🇦🇨🇦🇩🇦🇪 🇺🇳",
 "emoji_keycaps_vs": "#️⃣ *️⃣ 0️⃣ 1️⃣ 2️⃣ 9️⃣ 🔟 ©️ ®️ ™️ ☺︎ ☺️ ✔︎ ✔️",
 "combining_marks": "e\u0301 a\u0300\u0301\u0302 n\u0303 o\u0308\u0304 z\u030c\u0323 a\u0361b \u0915\u094d\u0937 \u1100\u1161\u11a8 q\u0307\u0323 x\u0338 ",
 "nfc_vs_nfd": "caf\u00e9 | cafe\u0301 | \u00c5ngstr\u00f6m | A\u030angstro\u0308m | \u1e9b\u0323 | \u1e9b\u0323 | \ud55c | \u1112\u1161\u11ab | \u212b | \u2126 | \ufb01 | \u00e9\u0301",
}
for k, v in EMOJI.items():
    w(f"unicode/{k}.txt", v + "\n")
# the same sentence in NFC and NFD, and compat forms
sent = "Crème brûlée, jalapeño, naïve façade, Ångström, Dvořák, Łukasiewicz, 한국어, ǆ ǅ ℌ ① ㈱ ﬃ ｱｲｳ ½"
jsonl("unicode/nfc_nfd_nfkc_forms.jsonl", [unicodedata.normalize(f, sent) for f in ("NFC", "NFD", "NFKC", "NFKD")])
# one char from many general categories / planes
cats = {}
for cp in list(range(0, 0x3000)) + list(range(0x1F000, 0x1F700)) + [0x10000, 0x1D7D8, 0x20000, 0x2A6DF, 0xE0001, 0xF0000, 0x10FFFF]:
    if 0xD800 <= cp < 0xE000: continue
    cats.setdefault(unicodedata.category(chr(cp)), []).append(chr(cp))
cat_doc = []
for c in sorted(cats):
    chars = cats[c]
    pick = chars[:3] + chars[len(chars)//2:len(chars)//2+3] + chars[-3:]
    cat_doc.append("".join(pick))
jsonl("unicode/one_per_category.jsonl", cat_doc)
w("unicode/all_bmp_blocks_sample.txt", "".join(chr(cp) for cp in range(0x20, 0xD800, 37)) + "\n")

# ---------------------------------------------------------------- whitespace edge cases
WS = {
 "leading_trailing_spaces": "   leading and trailing spaces   ",
 "tabs": "\tone\ttwo\t\tthree\t\t\tfour\t",
 "newlines": "line1\nline2\n\nline4\n\n\nline7\n",
 "crlf": "line1\r\nline2\r\n\r\nline4\r\n",
 "cr_only": "a\rb\r\rc\r",
 "many_spaces": "a" + " " * 2 + "b" + " " * 3 + "c" + " " * 7 + "d" + " " * 31 + "e" + " " * 130 + "f",
 "nbsp": "a\u00a0b\u00a0\u00a0c \u00a0 d\u00a0",
 "ideographic_space": "日本\u3000語\u3000\u3000テスト\u3000",
 "unicode_spaces": "a\u2000b\u2001c\u2002d\u2003e\u2004f\u2005g\u2006h\u2007i\u2008j\u2009k\u200al\u202fm\u205fn\u3000o\u1680p\u0085q\u2028r\u2029s",
 "zero_width": "a\u200bb\u200cc\u200dd\u2060e\ufeff f\u00adg",
 "mixed_ws_runs": " \t \n \r\n\t  \n\n  \t\n",
 "only_spaces": " " * 20,
 "only_newlines": "\n" * 12,
 "space_then_newline": "a \nb  \nc   \n\nd \n \n e",
 "vertical_ws": "a\x0bb\x0cc\x1cd\x1de\x1ef\x1fg",
 "control_chars": "a\x00b\x01c\x02\x03\x04\x05\x06\x07\x08d\x0e\x0f\x10e\x7ff\x1bg",
}
for k, v in WS.items():
    w(f"whitespace/{k}.txt", v)
jsonl("whitespace/space_runs_1_to_64.jsonl", ["x" + " " * n + "y" for n in range(1, 65)] + [" " * n for n in range(1, 40)] + [" " * n + "\n" for n in range(1, 20)] + ["\n" + " " * n for n in range(1, 20)])

# ---------------------------------------------------------------- numbers, URLs, emails, hashtags
w("text/numbers.txt", "0 1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 0001 007 3.14159 2.71828e-10 -42 +7 1,000,000 1_000_000 0xDEADBEEF 0b1010 1e100 ١٢٣ १२३ ๑๒๓ １２３ ²³ ½ ⅓ Ⅻ ①②③ 2026-12-26 18:05:00 +234 803 000 0000\n")
w("text/urls_emails_tags.txt", """https://example.com/path/to/page?x=1&y=two#section
http://127.0.0.1:8080/api/v1/items/42?limit=10&offset=20
ftp://user:pass@ftp.example.org/files/readme.txt
mailto:first.last+tag@sub.example.co.uk
user@example.com, other_user@mail.example.org; "quoted name"@example.com
#hashtag #Plasma_AI #日本語タグ #emoji😀tag @mention @max_pantom @user.name
www.example.com/~user/%20spaced%20path/index.html
git@github.com:max-pantom/plasma.git  C:\\Users\\max\\Desktop\\file.txt  /usr/local/bin/blood  ../relative/./path
2001:0db8:85a3:0000:0000:8a2e:0370:7334 192.168.0.1/24 AA:BB:CC:DD:EE:FF
$HOME/${VAR:-default} %PATH% \\\\server\\share
""")
w("text/punctuation.txt", "!!!??? ... ,,, --- === +++ *** /// \\\\\\ ||| ((( ))) [[[ ]]] {{{ }}} <<< >>> ~~~ ^^^ $$$ %%% @@@ ### &&& ``` ''' \"\"\" ;;; ::: 'tis 'twas ''quoted'' a'b'c a''b it''s\n")
w("text/contractions.txt", "I'm you're he's she's it's we're they're I've you've we've they've I'll you'll he'll I'd you'd he'd don't can't won't isn't aren't wasn't weren't hasn't haven't hadn't doesn't didn't couldn't shouldn't wouldn't IT'S DON'T I'M WE'RE They'LL SHE'D it\u2019s don\u2019t \u02bcs 'S 'T 'RE 'VE 'M 'LL 'D 'sx 'tx 'rex\n")
w("text/camel_snake_case.txt", "camelCase PascalCase snake_case SCREAMING_SNAKE kebab-case HTTPServer parseURLFromHTML XMLHttpRequest getHTTPResponseCode iPhone iOS macOS eBay McDonald O'Brien ABCdef abcDEF aBc ÀÉÎõü ǅungla ǈubavǇ ʰello hellʷ\n")

# ---------------------------------------------------------------- special-token strings
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|endofprompt|>",
            "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|reserved_special_token_0|>",
            "<|reserved_special_token_250|>", "<tool_call>", "</tool_call>", "<|file_sep|>", "<|repo_name|>", "<|vision_start|>", "<|fim_pad|>"]
docs = []
for s in SPECIALS:
    docs += [s, "a" + s, s + "b", "a " + s + " b", s + s, s + " " + s, "x" + s + "y" + s + "z", "\n" + s + "\n"]
docs += ["<|endoftext", "endoftext|>", "<|endoftext|", "<|endoftext|>>", "<<|endoftext|>", "<| endoftext |>", "<|ENDOFTEXT|>", "<|endoftext|>\u00e9<|endoftext|>",
         "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\nHi there.<|im_end|>\n",
         "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>",
         "<|fim_prefix|>def f(x):<|fim_suffix|>\n    return y<|fim_middle|>", "<|reserved_special_token_1|><|reserved_special_token_12|>",
         "<|reserved_special_token_999|>", "<|reserved_special_token_|>", "<|", "|>", "<", ">", "<|>", "<||>", "<|endoftext|><|endoftext|><|endoftext|>",
         "caf\u00e9<|endoftext|>cafe\u0301", "e\u0301<|im_start|>\u0301", "<tool_call>{\"name\": \"f\"}</tool_call>", "<tool_call", "tool_call>"]
jsonl("special/special_token_strings.jsonl", docs)

# ---------------------------------------------------------------- empty, single characters
w("edge/empty.txt", b"")
jsonl("edge/single_ascii_chars.jsonl", [chr(c) for c in range(0, 128)])
singles = [chr(c) for c in (0xA0, 0xA9, 0xAD, 0xB2, 0xBD, 0xC0, 0xDF, 0xE9, 0xFF, 0x100, 0x131, 0x130, 0x17F, 0x1C5, 0x2B0, 0x300, 0x301, 0x370, 0x391, 0x3C3, 0x400, 0x5D0, 0x627, 0x660, 0x915, 0x93F, 0xE01, 0xE31,
           0x1100, 0x1E9E, 0x2000, 0x200B, 0x200D, 0x2028, 0x2160, 0x2460, 0x2603, 0x3000, 0x3042, 0x30AB, 0x3400, 0x4E2D, 0xAC00, 0xD7A3, 0xE000, 0xFB01, 0xFE0F, 0xFEFF, 0xFF21, 0xFF71, 0xFFFD,
           0x10000, 0x1D7D8, 0x1F600, 0x1F3FD, 0x1F1EF, 0x20000, 0xE0001, 0x10FFFF)]
jsonl("edge/single_unicode_chars.jsonl", singles)
jsonl("edge/two_char_combos.jsonl", [a + b for a in "a1 ,\n\u00e9\u4e2d\U0001F600" for b in "a1 ,\n\u00e9\u4e2d\U0001F600"])

# ---------------------------------------------------------------- invalid UTF-8 (binary files)
valid_mid = "valid text before ".encode() + b"%s" + " and after, 日本語 ok".encode()
BIN = {
 "lone_continuation": b"abc \x80 def \xbf ghi",
 "truncated_2byte": b"abc \xc3",
 "truncated_3byte": b"abc \xe2\x82",
 "truncated_4byte": b"abc \xf0\x9f\x98",
 "overlong": b"abc \xc0\xaf def \xe0\x80\xaf ghi \xf0\x80\x80\xaf",
 "surrogate_encoded": b"abc \xed\xa0\x80 def \xed\xbf\xbf",
 "above_max": b"abc \xf4\x90\x80\x80 \xf5\x80\x80\x80 \xf8\x88\x80\x80\x80",
 "ff_fe": b"\xff\xfe abc \xff",
 "invalid_inside_word": b"hel\xfflo wor\x80ld caf\xc3",
 "invalid_between_emoji": "😀".encode() + b"\xff" + "😀".encode() + b"\xf0\x9f" + "👍".encode(),
 "starts_with_invalid": b"\x80\x80\x80text",
 "ends_with_invalid": b"text\xff\xff\xff",
 "only_invalid": b"\xff\xfe\xfd\xfc\x80\x81",
 "mid_special_token": b"<|endoftext|>\xff<|endoftext|> \xc3<|im_start|>",
 "valid_mid_1": valid_mid % b"\xff",
 "valid_mid_2": valid_mid % b"\xe2\x82",
}
for k, v in BIN.items():
    w(f"invalid_utf8/{k}.bin", v)
r = random.Random(99)
w("invalid_utf8/random_binary_4k.bin", bytes(r.getrandbits(8) for _ in range(4096)))
w("invalid_utf8/mostly_text_with_noise.bin", bytes((b if r.random() > 0.02 else r.getrandbits(8)) for b in (PROSE.encode() * 2)))
w("invalid_utf8/nul_and_high_bytes.bin", bytes(list(range(256)) * 2))

# ---------------------------------------------------------------- manifest
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

lines = []
for dp, dn, fn in sorted(os.walk(CASES)):
    dn.sort()
    for f in sorted(fn):
        p = os.path.join(dp, f)
        lines.append(f"{sha(p)}  cases/{os.path.relpath(p, CASES)}")
with open(os.path.join(HERE, "MANIFEST.sha256"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} case files")

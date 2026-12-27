# Plasma notes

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

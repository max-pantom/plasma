#!/usr/bin/env python3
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

"""Cell: a byte-level BPE tokenizer with the same token ids as Hugging Face ``tokenizers`` and ``tiktoken``.

    from primitive8_cell import Cell

    tok = Cell.load("qwen2.5")
    tok.encode("Hello, world!")   # [9707, 11, 1879, 0]
"""
from ._cell import Cell, CellError, Special

__all__ = ["Cell", "CellError", "Special"]

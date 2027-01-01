"""Run after scripts/build-packages.sh: uv run --with pytest pytest packages/cell-python (downloads the vocabularies once)."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from primitive8_cell import Cell, CellError
from primitive8_cell._cell import ALIASES, VOCABULARIES

CELL = Path(__file__).resolve().parents[2] / "cell"
REFERENCE = json.loads((CELL / "test/reference-ids.json").read_text())


@pytest.mark.parametrize("name", list(REFERENCE))
def test_ids_match_tokenizers_and_tiktoken(name):
    tok = Cell.load(name)
    for text, ids in REFERENCE[name]:
        assert tok.encode(text, special="allow") == ids
        assert tok.count(text, special="allow") == len(ids)
        if "<|" not in text:
            assert tok.decode(ids) == text


def test_vocabularies_match_the_npm_package():
    source = (CELL / "src/vocabularies.js").read_text()
    assert re.findall(r'sha256: "(\w+)"', source) == [v.sha256 for v in VOCABULARIES.values()]
    assert re.findall(r'url: "([^"]+)"', source) == [v.url for v in VOCABULARIES.values()]
    assert dict(re.findall(r'"([\w.-]+)": "(\w+)"', source)) == ALIASES


def test_hugging_face_repo_and_gguf_header():
    expected = Cell.load("qwen2.5").encode("Hello 🙂 <|im_end|>")
    assert Cell.load("hf:Qwen/Qwen2.5-0.5B-Instruct").encode("Hello 🙂 <|im_end|>") == expected
    assert Cell.load("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf").encode("Hello 🙂 <|im_end|>") == expected


def test_special_options():
    tok = Cell.load("gpt2")
    assert 50256 in tok.encode("<|endoftext|>")
    assert 50256 not in tok.encode("<|endoftext|>", special="text")
    with pytest.raises(CellError):
        tok.encode("<|endoftext|>", special="deny")
    with pytest.raises(CellError):
        Cell.load("gpt-4").encode("<|endoftext|>")


def test_errors_and_edges():
    tok = Cell.load("gpt2")
    assert tok.encode("") == [] and tok.decode([]) == ""
    for bad in ([-1], [2**32], [1.5], [2**32 - 1]):
        with pytest.raises(CellError):
            tok.decode(bad)
    with pytest.raises(CellError, match="Names that work"):
        Cell.load("llama3")
    with pytest.raises(CellError, match="name="):
        Cell.load(b"\x01\x02")
    long = "Plasma 🙂 " * 40_000
    assert tok.decode(tok.encode(long)) == long


def test_threads_share_one_tokenizer():
    tok = Cell.load("gpt2")
    texts = [f"thread {i} " * 50 for i in range(64)]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(tok.encode, texts)) == [tok.encode(t) for t in texts]

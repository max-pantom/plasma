"""Runs cell.wasm, the same file the npm package ships, with wasmtime."""
from __future__ import annotations

import functools
import struct
import threading
from importlib.resources import files
from typing import Sequence

from wasmtime import Engine, Instance, Module, Store, WasmtimeError

FAILED = (1 << 64) - 1
ERR_CAP = 1024


class CellError(ValueError):
    """The vocabulary, the text or the ids were not acceptable. The message says why."""


@functools.lru_cache(maxsize=1)
def _module() -> tuple[Engine, Module]:
    engine = Engine()
    return engine, Module(engine, files(__package__).joinpath("cell.wasm").read_bytes())


class WasmTokenizer:
    """One vocabulary in one WebAssembly instance. A lock makes it safe to share between threads."""

    def __init__(self, vocabulary: bytes, name: str) -> None:
        engine, module = _module()
        self._store = Store(engine)
        self._exports = Instance(self._store, module, []).exports(self._store)
        self._memory = self._exports["memory"]
        self._lock = threading.Lock()
        try:
            self._exports["__wasm_call_ctors"](self._store)
        except KeyError:
            pass
        self._err = self._alloc(ERR_CAP)
        self._info = self._alloc(16)
        self._load(vocabulary, name.encode())

    def _call(self, name: str, *args: int) -> int:
        try:
            return self._exports[name](self._store, *args)
        except WasmtimeError as error:
            raise CellError(f"Cell: the engine stopped: {error}") from error

    def _alloc(self, size: int) -> int:
        pointer = self._call("blood_alloc", max(size, 1), 16) & 0xFFFFFFFF
        if not pointer:
            raise MemoryError("Cell: out of memory")
        return pointer

    def _free(self, pointer: int, size: int) -> None:
        self._call("blood_free", pointer, max(size, 1))

    def _put(self, data: bytes) -> tuple[int, int]:
        pointer = self._alloc(len(data))
        self._memory.write(self._store, data, pointer)
        return pointer, len(data)

    def _read(self, pointer: int, size: int) -> bytes:
        return bytes(self._memory.read(self._store, pointer, pointer + size))

    def _error(self, length: int) -> CellError:
        return CellError(self._read(self._err, min(length, ERR_CAP)).decode("utf-8", "replace").replace("plasma-tok:", "Cell:"))

    def _load(self, vocabulary: bytes, name: bytes) -> None:
        source, label, table = self._put(vocabulary), self._put(name), self._put(b"")
        sizes = self._alloc(48)
        try:
            status = self._call("plasma_pack", *source, *label, *table, 0, 0, 0, 0, 0, 0, 0, 0, sizes, 6, self._err, ERR_CAP)
            counts = struct.unpack("<6Q", self._read(sizes, 48))
            if status == 2:
                raise self._error(counts[4])
            # Four flat arrays (u64, u8, u32, u64) hold the whole vocabulary; every later call gets them back.
            self._parts = [v for n, width in zip(counts[:4], (8, 1, 4, 8)) for v in (self._alloc(n * width), n)]
            self._prefix = counts[5]
            status = self._call("plasma_pack", *source, *label, *table, *self._parts, sizes, 6, self._err, ERR_CAP)
            if status != 0:
                raise self._error(struct.unpack("<6Q", self._read(sizes, 48))[4]) if status == 2 else CellError("Cell: could not load the vocabulary")
        finally:
            for pointer, size in (source, label, table, (sizes, 48)):
                self._free(pointer, size)

    def _failure(self) -> CellError:
        return self._error(struct.unpack("<Q", self._read(self._info, 8))[0])

    def encode(self, data: bytes, mode: int) -> list[int]:
        with self._lock:
            text = self._put(data)
            capacity = len(data) + self._prefix + 16  # at most one id per byte, plus the ids every text starts with
            out = self._alloc(capacity * 4)
            try:
                count = self._call("plasma_encode", *self._parts, *text, mode, out, capacity, self._err, ERR_CAP, self._info, 2) & FAILED
                if count == FAILED:
                    raise self._failure()
                return list(struct.unpack(f"<{count}I", self._read(out, count * 4)))
            finally:
                self._free(*text)
                self._free(out, capacity * 4)

    def decode(self, ids: Sequence[int]) -> bytes:
        try:
            packed = struct.pack(f"<{len(ids)}I", *ids)
        except struct.error as error:
            raise CellError("Cell: token ids must be whole numbers from 0 to 4294967295") from error
        with self._lock:
            pointer, size = self._put(packed)
            capacity = len(ids) * 8 + 64
            try:
                while True:
                    out = self._alloc(capacity)
                    try:
                        count = self._call("plasma_decode", *self._parts, pointer, len(ids), out, capacity, self._err, ERR_CAP, self._info, 2) & FAILED
                        if count == FAILED:
                            raise self._failure()
                        if count <= capacity:
                            return self._read(out, count)
                    finally:
                        self._free(out, capacity)
                    capacity = count
            finally:
                self._free(pointer, size)

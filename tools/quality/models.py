"""Remove the first GGUF tensor and check the exact F32 expansions."""
import argparse
import hashlib
import shutil
import struct
from pathlib import Path

import gguf
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def drop_head(source, destination):
    model = gguf.GGUFReader(source)
    head, *rest = model.tensors
    assert (head.name, head.tensor_type.name, head.n_bytes, head.data_offset) == (
        "output.weight", "Q8_0", 144643072, 5947744
    )
    assert sha(source) == "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"
    assert destination.resolve() != source.resolve()
    alignment = model.alignment
    temp = destination.with_suffix(".part")
    with source.open("rb") as src, temp.open("wb") as dst:
        prefix = bytearray(src.read(head.field.offset))
        struct.pack_into("<Q", prefix, 8, len(rest))
        dst.write(prefix)
        for tensor in rest:
            offset = tensor.data_offset - head.data_offset
            assert offset >= head.n_bytes
            src.seek(tensor.field.offset)
            name_size = struct.unpack("<Q", src.read(8))[0]
            src.seek(tensor.field.offset)
            record = bytearray(src.read(8 + name_size + 4 + 8 * len(tensor.shape) + 4 + 8))
            struct.pack_into("<Q", record, len(record) - 8, offset - head.n_bytes)
            dst.write(record)
        dst.write(bytes(-dst.tell() % alignment))
        src.seek(head.data_offset + head.n_bytes)
        shutil.copyfileobj(src, dst, 8 << 20)
    temp.replace(destination)


def tensors(path):
    return {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}


def verify(a, b, c, b_expanded, c_expanded):
    q_b, q_c = tensors(b), tensors(c)
    f_b, f_c = tensors(b_expanded), tensors(c_expanded)
    assert set(q_b) == set(f_b) == set(q_c) | {"output.weight"}
    assert set(q_c) == set(f_c) and "output.weight" not in f_c
    assert q_c["token_embd.weight"].tensor_type.name == "Q4_0"
    for name, original in q_b.items():
        expanded = f_b[name]
        assert expanded.tensor_type.name == "F32"
        assert np.array_equal(original.shape, expanded.shape)
        if name in q_c:
            assert q_c[name].tensor_type == original.tensor_type
            assert np.array_equal(q_c[name].shape, original.shape)
            assert np.array_equal(f_c[name].shape, expanded.shape)
            assert f_c[name].tensor_type.name == "F32"
        for row in range(0, original.data.shape[0], 1024):
            section = slice(row, row + 1024)
            data = original.data[section]
            expected = gguf.dequantize(data, original.tensor_type)
            assert np.array_equal(expected, expanded.data[section]), name
            if name in q_c:
                assert np.array_equal(data, q_c[name].data[section]), name
                # Compare float bit patterns, including the sign of zero.
                assert np.array_equal(expanded.data[section].view(np.uint32),
                                      f_c[name].data[section].view(np.uint32)), name
    assert not np.array_equal(f_b["output.weight"].data, f_c["token_embd.weight"].data)
    assert all(t.tensor_type.name in {"F16", "F32"} for t in tensors(a).values())
    for path in (a, b, c, b_expanded, c_expanded):
        print(sha(path), path.stat().st_size, path.name)
    print(f"{len(f_c)} shared F32 tensors are bit-identical. C uses its verified embedding for output.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("drop").add_argument("files", nargs=2, type=Path)
    commands.add_parser("verify").add_argument("files", nargs=5, type=Path)
    args = parser.parse_args()
    if args.mode == "drop":
        drop_head(*args.files)
    else:
        verify(*args.files)

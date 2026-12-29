#!/usr/bin/env python3
"""Write a copy of a GGUF without output.weight, so that the output layer is tied to token_embd.weight.

    python3 -I pulse/scripts/tie_gguf.py model.gguf build/model-tied.gguf

Metadata is copied byte for byte and tensor data is copied unchanged; only the tensor count, the tensor offsets and the
alignment padding differ. The same input always gives the same output."""
import os
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# ggml type -> (bytes per block, weights per block)
TYPES = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 14: (210, 256), 8: (34, 32), 30: (2, 1)}


def tie(source, target):
    with open(source, "rb") as f:
        def take(n):
            b = f.read(n)
            if len(b) != n:
                raise SystemExit("truncated GGUF header")
            return b

        def num(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

        def string():
            return take(num("Q"))

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                element, count = num("I"), num("Q")
                if element in SIZES:
                    take(SIZES[element] * count)
                else:
                    for _ in range(count):
                        value(element)
                return None
            return take(SIZES[kind])

        magic, version, tensors, pairs = take(4), num("I"), num("Q"), num("Q")
        if magic != b"GGUF" or version not in (2, 3):
            raise SystemExit("not a GGUF v2/v3 file")
        metadata_at = f.tell()
        alignment = 32
        for _ in range(pairs):
            key, kind = string(), num("I")
            data = value(kind)
            if key == b"general.alignment":
                alignment = struct.unpack("<I", data)[0]
        metadata_end = f.tell()
        table = []
        for _ in range(tensors):
            name = string()
            dims = [num("Q") for _ in range(num("I"))]
            kind, offset = num("I"), num("Q")
            size, per = TYPES[kind]
            count = 1
            for d in dims:
                count *= d
            table.append((name, dims, kind, offset, count // per * size))
        pad = lambda n: (n + alignment - 1) // alignment * alignment
        data_at = pad(f.tell())
        keep = [t for t in table if t[0] != b"output.weight"]
        if len(keep) == len(table):
            raise SystemExit("the file has no output.weight: it is already tied")
        f.seek(metadata_at)
        metadata = take(metadata_end - metadata_at)

        keep.sort(key=lambda t: t[3])
        header = bytearray(magic + struct.pack("<IQQ", version, len(keep), pairs) + metadata)
        at = 0
        for name, dims, kind, _, length in keep:
            header += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(dims))
            header += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", kind, at)
            at += pad(length)
        header += bytes(pad(len(header)) - len(header))
        with open(target + ".part", "wb") as out:
            out.write(header)
            for name, _, _, offset, length in keep:
                f.seek(data_at + offset)
                left = length
                while left:
                    chunk = take(min(left, 1 << 22))
                    out.write(chunk)
                    left -= len(chunk)
                out.write(bytes(pad(length) - length))
    os.replace(target + ".part", target)
    print(f"{target}: {os.path.getsize(target)} bytes, {len(keep)} of {len(table)} tensors")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    if os.path.exists(sys.argv[2]) and os.path.samefile(sys.argv[1], sys.argv[2]):
        raise SystemExit("the output must not be the input")
    tie(sys.argv[1], sys.argv[2])

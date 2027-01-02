"""Small GGUF header reader for the key generators. Independent of the engine: no code shared with Pulse or Cell."""
import struct

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read(path):
    """Returns (metadata, tensors). A tensor is (name, ggml_type, dims, absolute file offset)."""
    with open(path, "rb") as f:
        def u(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(u("Q"))

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = u("I"), u("Q")
                return [value(et) for _ in range(n)]
            return u(SCALARS[t])

        assert f.read(4) == b"GGUF"
        u("I")
        n_tensors, n_kv = u("Q"), u("Q")
        meta = {}
        for _ in range(n_kv):
            key = string().decode()
            meta[key] = value(u("I"))
        tensors = []
        for _ in range(n_tensors):
            name = string().decode()
            dims = [u("Q") for _ in range(u("I"))]
            ty = u("I")
            tensors.append((name, ty, dims, u("Q")))
        align = meta.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    return meta, [(n, t, d, start + o) for n, t, d, o in tensors]

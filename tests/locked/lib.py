import os, struct, subprocess, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "bench", "reference"))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))

def frame(docs):
    return struct.pack("<I", len(docs)) + b"".join(struct.pack("<I", len(d)) + d for d in docs)

def unframe_ids(buf):
    (n,) = struct.unpack_from("<I", buf, 0); pos = 4; out = []
    for _ in range(n):
        (k,) = struct.unpack_from("<I", buf, pos); pos += 4
        out.append(list(struct.unpack_from("<%dI" % k, buf, pos))); pos += 4 * k
    if pos != len(buf): raise ValueError("trailing bytes in batch output")
    return out

def unframe_bytes(buf):
    (n,) = struct.unpack_from("<I", buf, 0); pos = 4; out = []
    for _ in range(n):
        (k,) = struct.unpack_from("<I", buf, pos); pos += 4
        out.append(bytes(buf[pos:pos + k])); pos += k
    return out

def run(args, data=b"", check=True):
    r = subprocess.run([PLASMA] + args, input=data, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError("plasma-tok %s failed (%d): %s" % (" ".join(args), r.returncode, r.stderr.decode(errors="replace")[:500]))
    return r

def batch_encode(vocab_path, docs, special="allow", add_special=True, threads=1):
    a = ["batch", "--vocab", vocab_path, "--special", special, "--threads", str(threads), "--op", "encode"]
    if not add_special: a.append("--no-add-special")
    return unframe_ids(run(a, frame(docs)).stdout)

def batch_decode(vocab_path, id_lists, threads=1):
    docs = [struct.pack("<%dI" % len(x), *x) for x in id_lists]
    return unframe_bytes(run(["batch", "--vocab", vocab_path, "--op", "decode", "--threads", str(threads)], frame(docs)).stdout)

def show_mismatch(case, doc_i, got, want):
    n = min(len(got), len(want)); pos = next((i for i in range(n) if got[i] != want[i]), n)
    lo = max(0, pos - 8)
    return "MISMATCH case=%s doc=%d first-diff-position=%d (lens got=%d want=%d)\n  got : %s\n  want: %s" % (
        case, doc_i, pos, len(got), len(want), got[lo:pos + 16], want[lo:pos + 16])

def ids_sha(ids):
    return hashlib.sha256(struct.pack("<%dI" % len(ids), *ids)).hexdigest()

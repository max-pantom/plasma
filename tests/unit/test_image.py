#!/usr/bin/env python3
"""Compiled vocabulary image (.pcv), whole-word table (.wwt) and loader consistency tests on small synthetic vocabularies (no downloads).
Run: python3 -I tests/unit/test_image.py   (needs build/plasma-tok)

  * Golden: the image of two fixed synthetic vocabularies (a tiktoken file with a table, an HF tokenizer.json with the NFC normalizer and a table) must hash to
    the values in tests/unit/image_golden.json, which also records ENGINE_FORMAT_VERSION and PACK_VERSION. Any change that alters an image's bytes (loader,
    vocabulary tables, NFC data, merge path that the table's ids come from, pack layout) fails here until plasma-tok/src/pack.blood's ENGINE_FORMAT_VERSION is
    bumped and the golden is regenerated together with it (`python3 -I tests/unit/test_image.py --update`). Bumping the version without touching the golden fails too.
  * Staleness: an image built by another engine version, from another table file (other length, newer file, a table that appeared later) or with another pack
    version is ignored with a notice and the same ids come out; `check-image` rebuilds an image from its sources and catches what the cheap load checks cannot.
  * Names: an identical .tiktoken file under another name gets the pattern its own name selects, or the parser's error, with or without an image.
  * Malformed whole-word tables fail clearly (id outside the vocabulary, bad id count, bad key length, wrong entry count)."""
import hashlib, json, os, shutil, struct, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tinyvocab import hf_tokenizer, tiktoken_file, tiktoken_base

ROOT = os.path.dirname(os.path.dirname(HERE))
PLASMA = os.environ.get("PLASMA_TOK", os.path.join(ROOT, "build", "plasma-tok"))
GOLDEN = os.path.join(HERE, "image_golden.json")
TD = tempfile.mkdtemp(prefix="plasma-image-")
fails = total = 0


def check(label, ok, detail=""):
    global fails, total
    total += 1
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + label + ("" if ok else "   -> " + str(detail)[:600]), flush=True)


def run(args, data=b"", tables=None):
    env = dict(os.environ)
    if tables is not None: env["PLASMA_TABLES"] = tables
    r = subprocess.run([PLASMA] + args, input=data, capture_output=True, env=env, cwd=ROOT, timeout=120)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def sha(b): return hashlib.sha256(b).hexdigest()


# ---- synthetic vocabularies --------------------------------------------------------------------------------------------------------------
WORDS = [b"th", b"he", b"the", b" t", b" th", b" the", b"in", b"ing", b"er", b" a", b"an", b"and", b" an", b" and", b"ll", b"hel", b"hell", b"hello",
         b" w", b"wo", b" wo", b"or", b"orl", b"orld", b" wor", b" worl", b" world", b"ti", b"on", b"tion", b"at", b"ation", b"re", b"es", b"st", b"34", b"45", b"56"]


def tiktoken_vocab():
    lines = tiktoken_base() + [(w, 256 + i) for i, w in enumerate(WORDS)]
    return tiktoken_file(lines)


def hf_vocab():
    from tinyvocab import B2U
    def u(w): return "".join(B2U[b] for b in w)
    extra = {u(w): 256 + i for i, w in enumerate(WORDS)}
    merges = []
    for w in WORDS:
        if len(w) >= 2:
            # a valid merge for the token: its longest vocabulary prefix + the rest (or single bytes)
            for k in range(len(w) - 1, 0, -1):
                if w[:k] in WORDS or k == 1:
                    right = w[k:]
                    if right in WORDS or len(right) == 1: merges.append(u(w[:k]) + " " + u(right)); break
    return json.dumps(hf_tokenizer(extra, merges, normalizer={"type": "NFC"})).encode()


def pieces_file(pieces):
    return b"".join(struct.pack("<IB", 1000 - i, len(p)) + p for i, p in enumerate(pieces))


PIECES_A = [b"the", b" the", b"ing", b"hello", b" world", b"tion", b" and", b"ation", b"hell", b"and", b"orld", b"on"]
PIECES_B = [b"in", b"er", b" a", b"an", b" t", b" th", b"he", b"th", b"at", b"re", b"es", b"st"]       # same count, other content: same file length


def build(dirpath, name, vocab, pieces, tdir):
    """Writes the vocabulary under `name`, a table for `pieces` into `tdir` and the image next to it. Returns (vocab path, vocab sha, image path, table path)."""
    vp = os.path.join(dirpath, name)
    open(vp, "wb").write(vocab)
    vs = sha(vocab)
    os.makedirs(tdir, exist_ok=True)
    pp = os.path.join(dirpath, "pieces-" + name + ".bin")
    open(pp, "wb").write(pieces_file(pieces))
    tp = os.path.join(tdir, vs + ".wwt"); ip = os.path.join(tdir, vs + ".pcv")
    rc, out, err = run(["mktable", "--vocab", vp, "--pieces", pp, "--out", tp, "--top", str(len(pieces)), "--load", "70", "--lam", "20"], tables=tdir)
    assert rc == 0, err
    rc, out, err = run(["compile", "--vocab", vp, "--out", ip], tables=tdir)
    assert rc == 0, err
    return vp, vs, ip, tp


T_OK = os.path.join(TD, "tables")
TT_PATH, TT_SHA, TT_IMG, TT_WWT = build(TD, "gpt2-unit.tiktoken", tiktoken_vocab(), PIECES_A, T_OK)
HF_PATH, HF_SHA, HF_IMG, HF_WWT = build(TD, "unit.tokenizer.json", hf_vocab(), PIECES_A, T_OK)
EMPTY = os.path.join(TD, "empty"); os.makedirs(EMPTY)
NAME_TEXT = b"call 3456 now, 3456 times"     # digits split differently under the gpt2 and cl100k patterns
TEXT = ("the hello world and the thing in the nation, héllo wörld " * 8).encode()


def encode(path, tables, name_as=None, data=TEXT):
    return run(["encode", "--vocab", path, "--special", "text", "--json", "-"], data, tables)


def compiled(path, tables):
    rc, out, err = run(["bench", "--vocab", path, "--mode", "load", "--repeat", "1", "--warmup", "0", "--json"], tables=tables)
    return rc == 0 and '"compiled_image": true' in out, err


def version_of(img):
    d = open(img, "rb").read()
    return struct.unpack_from("<Q", d, 0)[0] >> 32, struct.unpack_from("<Q", d, 40)[0], d


# ---- 1. golden -------------------------------------------------------------------------------------------------------------------------------
cur = {}
for key, img in (("tiktoken_gpt2_table", TT_IMG), ("hf_nfc_table", HF_IMG)):
    pv, ev, d = version_of(img)
    cur[key] = sha(d); cur["pack_version"] = pv; cur["engine_format_version"] = ev
if "--update" in sys.argv:
    if os.path.exists(GOLDEN):
        old = json.load(open(GOLDEN))
        changed = any(cur[k] != old.get(k) for k in ("tiktoken_gpt2_table", "hf_nfc_table"))
        if changed and cur["engine_format_version"] == old["engine_format_version"] and cur["pack_version"] == old["pack_version"]:
            print("refusing to update: the image bytes changed but neither ENGINE_FORMAT_VERSION nor PACK_VERSION (plasma-tok/src/pack.blood) did. Bump one, rebuild build/plasma-tok, run again.")
            sys.exit(2)
    json.dump({"note": "Regenerate with: python3 -I tests/unit/test_image.py --update, after bumping ENGINE_FORMAT_VERSION in plasma-tok/src/pack.blood", **cur}, open(GOLDEN, "w"), indent=1)
    print("golden written:", cur); sys.exit(0)
gold = json.load(open(GOLDEN))
why = ("Image bytes changed. If the change is intended, bump ENGINE_FORMAT_VERSION in plasma-tok/src/pack.blood (so every installed image built by the old engine is "
       "refused), rebuild, and run `python3 -I tests/unit/test_image.py --update`.")
for key in ("tiktoken_gpt2_table", "hf_nfc_table"):
    check("golden image hash: " + key, cur[key] == gold[key], why + " got " + cur[key])
check("golden records the engine format version in use", cur["engine_format_version"] == gold["engine_format_version"] and cur["pack_version"] == gold["pack_version"],
      "image says pack %s / engine %s, golden says %s / %s: bump or update both together" % (cur["pack_version"], cur["engine_format_version"], gold["pack_version"], gold["engine_format_version"]))

# ---- 2. header records what the image was built from -----------------------------------------------------------------------------------------
pv, ev, d = version_of(TT_IMG)
wwt = open(TT_WWT, "rb").read()
check("header: table file length and SHA-256 are recorded", struct.unpack_from("<Q", d, 80)[0] == len(wwt) and d[48:80] == hashlib.sha256(wwt).digest())
check("header: vocabulary SHA-256 is recorded", d[8:40] == hashlib.sha256(tiktoken_vocab()).digest())

# ---- 3. a current image is used, and gives the same ids as the parse path ---------------------------------------------------------------------
for label, vp in (("tiktoken", TT_PATH), ("tokenizer.json", HF_PATH)):
    ok, err = compiled(vp, T_OK)
    check(label + ": a current image is used (and says nothing)", ok and err == "", err)
    a = encode(vp, T_OK); b = encode(vp, EMPTY)
    check(label + ": image, runtime parse + table, and no table all give the same ids", a[0] == 0 and a[1] == b[1] and a[1].strip() != "" and a[2] == "", (a[2], b[2]))
rc, out, err = run(["check-image", "--vocab", TT_PATH], tables=T_OK)
check("check-image: a freshly built image is identical to a rebuild", rc == 0 and '"identical": true' in out, out + err)

# ---- 4. stale images are ignored (with a notice), never served --------------------------------------------------------------------------------
def fresh(label):
    d = os.path.join(TD, "case-" + label); shutil.copytree(T_OK, d); return d


def ignored(label, tables, needle, vp=TT_PATH, ids_from=None):
    a = encode(vp, tables)
    ok, _ = compiled(vp, tables)
    good = a[0] == 0 and a[1] == encode(vp, EMPTY)[1] if ids_from is None else a[0] == 0
    check(label + ": image ignored with a notice", (not ok) and needle in a[2] and "ignoring compiled vocabulary image" in a[2], a[2])
    check(label + ": ids still equal the parse path", good, a[1][:80])

# (a) engine format version of the image differs
t = fresh("engine"); img = os.path.join(t, TT_SHA + ".pcv"); b = bytearray(open(img, "rb").read()); b[40] ^= 0x7f; open(img, "wb").write(b)
ignored("engine format version differs", t, "another version of the engine")
# (b) table replaced by one of the same length but other content, so it is newer than the image
t = fresh("replaced")
other = os.path.join(TD, "other-table"); build(TD, "gpt2-unit.tiktoken", tiktoken_vocab(), PIECES_B, other)
check("(setup) the replacement table has the same length and other content", os.path.getsize(os.path.join(other, TT_SHA + ".wwt")) == len(wwt) and open(os.path.join(other, TT_SHA + ".wwt"), "rb").read() != wwt)
now = time.time()
os.utime(os.path.join(t, TT_SHA + ".pcv"), (now - 100, now - 100))
shutil.copy(os.path.join(other, TT_SHA + ".wwt"), os.path.join(t, TT_SHA + ".wwt")); os.utime(os.path.join(t, TT_SHA + ".wwt"), (now, now))
ignored("table file replaced after the image was built", t, "newer than it")
rc, out, err = run(["check-image", "--vocab", TT_PATH], tables=t)
check("check-image catches the replaced table", rc != 0 and '"identical": false' in out, out + err)
# (c) a table of another length
t = fresh("length"); bigger = os.path.join(TD, "bigger"); build(TD, "gpt2-unit.tiktoken", tiktoken_vocab(), PIECES_A[:6], bigger)
shutil.copy(os.path.join(bigger, TT_SHA + ".wwt"), os.path.join(t, TT_SHA + ".wwt"))
ignored("table file with another length", t, "another length")
# (d) a table appeared that the image was built without
t = os.path.join(TD, "case-late"); os.makedirs(t); late_vocab = tiktoken_vocab()
rc, out, err = run(["compile", "--vocab", TT_PATH, "--out", os.path.join(t, TT_SHA + ".pcv")], tables=t); assert rc == 0, err
shutil.copy(TT_WWT, os.path.join(t, TT_SHA + ".wwt"))
ignored("table appeared after an image built without one", t, "built without")
# (e) an image of another pack version
t = fresh("pack"); img = os.path.join(t, TT_SHA + ".pcv"); b = bytearray(open(img, "rb").read()); b[4] ^= 0x01; open(img, "wb").write(b)
ignored("image of another pack version", t, "another pack version")
# (f) honest limit of the cheap load check: a same-length table that is OLDER than the image is not noticed at load, check-image notices
t = fresh("backdated"); shutil.copy(os.path.join(other, TT_SHA + ".wwt"), os.path.join(t, TT_SHA + ".wwt")); os.utime(os.path.join(t, TT_SHA + ".wwt"), (now - 1000, now - 1000))
rc, out, err = run(["check-image", "--vocab", TT_PATH], tables=t)
check("check-image catches a same-length table with a back-dated time that the load check cannot see", rc != 0 and '"identical": false' in out, out + err)
# (g) the image is self-contained: without the table file it still loads
t = fresh("notable"); os.remove(os.path.join(t, TT_SHA + ".wwt")); ok, err = compiled(TT_PATH, t)
check("image without its table file still loads from the image", ok and err == "", err)

# ---- 5. file names: the image path and the parser agree --------------------------------------------------------------------------------------
same_bytes = os.path.join(TD, "cl100k-copy.tiktoken"); shutil.copy(TT_PATH, same_bytes)       # identical bytes, a name that selects another pattern
a = encode(same_bytes, T_OK, data=NAME_TEXT); b = encode(same_bytes, EMPTY, data=NAME_TEXT)
check("identical .tiktoken under another name: the name's pattern is used, not the image's", a[0] == 0 and a[1] == b[1] and a[2].count("ignoring compiled vocabulary image") == 1 and "pre-tokenizer" in a[2], a[2])
# the two patterns differ, so the same text splits differently under gpt2-unit and cl100k-copy (otherwise this test would prove nothing)
check("(setup) the two names give different ids on this text", encode(TT_PATH, EMPTY, data=NAME_TEXT)[1] != b[1])
mystery = os.path.join(TD, "mystery.tiktoken"); shutil.copy(TT_PATH, mystery)
r_img = encode(mystery, T_OK); r_no = encode(mystery, EMPTY)
check("unknown .tiktoken name fails with the parser's error even when an image exists", r_img[0] != 0 and r_no[0] != 0 and r_img[1] == "" and "cannot infer the pre-tokenizer" in r_img[2] and r_img[2] == r_no[2], (r_img, r_no))
renamed = os.path.join(TD, "renamed.tokenizer.json"); shutil.copy(HF_PATH, renamed)
a = encode(renamed, T_OK); b = encode(renamed, EMPTY)
check("tokenizer.json: the name does not matter (same bytes, same image, same ids, no notice)", a[0] == 0 and a[1] == b[1] and a[2] == "" and compiled(renamed, T_OK)[0], a[2])

# ---- 6. malformed whole-word tables ------------------------------------------------------------------------------------------------------------
def table_variant(label, edit):
    t = os.path.join(TD, "bad-" + label); os.makedirs(t)
    d = bytearray(wwt); n, m, nb = struct.unpack_from("<QQQ", d, 40); base = 64 + 4 * nb
    slot = next(s for s in range(m) if struct.unpack_from("<Q", d, base + 32 * s + 8)[0] != 0)
    edit(d, base + 32 * slot, n)
    open(os.path.join(t, TT_SHA + ".wwt"), "wb").write(d)      # no image: the runtime path parses the table
    rc, out, err = encode(TT_PATH, t)
    return rc, out, err

def set_u64(d, at, x): struct.pack_into("<Q", d, at, x & (2**64 - 1))
def get_u64(d, at): return struct.unpack_from("<Q", d, at)[0]
cases = [
    ("id-out-of-vocabulary", lambda d, e, n: set_u64(d, e + 16, (get_u64(d, e + 16) & 0xFFFFFFFF00000000) | 99999), "not in the vocabulary"),
    ("zero-id-count", lambda d, e, n: set_u64(d, e + 8, get_u64(d, e + 8) & ~(7 << 60)), "id count"),
    ("five-ids", lambda d, e, n: set_u64(d, e + 8, (get_u64(d, e + 8) & ~(7 << 60)) | (5 << 60)), "id count"),
    ("zero-key-length", lambda d, e, n: set_u64(d, e + 8, get_u64(d, e + 8) & ~(15 << 56)), "key length"),
    ("key-bytes-past-length", lambda d, e, n: set_u64(d, e, get_u64(d, e) | (0xFF << 56)), "beyond its length"),
    ("id-past-count", lambda d, e, n: set_u64(d, e + 24, 7), "beyond its id count"),
    ("entry-count", lambda d, e, n: set_u64(d, 40, n + 1), "entries"),
]
for label, edit, needle in cases:
    rc, out, err = table_variant(label, edit)
    check("malformed table (%s) fails clearly" % label, rc != 0 and out == "" and "corrupt whole-word table" in err and needle in err, (rc, err))
rc, out, err = table_variant("control", lambda d, e, n: None)
check("(control) the unedited table loads through the same path", rc == 0 and out.strip() != "", err)

print("image tests: %d checks, %d failures" % (total, fails))
shutil.rmtree(TD, ignore_errors=True)
sys.exit(1 if fails else 0)

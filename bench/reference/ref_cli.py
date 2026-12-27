#!/usr/bin/env python3
"""A stand-in `plasma-tok` built from the reference libraries. It proves the locked harness passes for a correct tokenizer
(and, with REF_CLI_BREAK=1, fails for a deliberately broken one). Only `batch` and `encode` are implemented."""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import Ref, VOCABS, VOCAB_DIR

def main():
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "--version":
        print("ref-cli stand-in (HF tokenizers / tiktoken)"); return
    if cmd in ("bench", "count"):
        o = dict(zip(a[1::2], a[2::2])) if cmd == "bench" else {}
        if cmd == "count": return
        vp = o["--vocab"]; vid = next(k for k, v in VOCABS.items() if os.path.basename(vp) == v[1])
        if o["--mode"] == "allocs":
            print('{"allocs_per_call": 0, "buffer_copies_per_call": 0}'); return
        args = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rival_bench.py"), "--vocab", vid, "--mode", o["--mode"],
                "--threads", "1" if o.get("--threads", "1") == "1" else "default", "--repeat", o["--repeat"], "--warmup", o["--warmup"]]
        if "--limit-bytes" in o: args += ["--limit-bytes", o["--limit-bytes"]]
        os.execv(sys.executable, args)
    opt = {}
    i = 1
    flags = {"--no-add-special", "--json"}
    while i < len(a):
        if a[i] in flags: opt[a[i]] = True; i += 1
        elif a[i] == "-": opt["-"] = True; i += 1
        else: opt[a[i]] = a[i + 1]; i += 2
    vp = opt["--vocab"]
    vid = next((k for k, v in VOCABS.items() if os.path.basename(vp) == v[1]), None)
    if vid is None:
        sys.stderr.write("plasma-tok: unsupported vocabulary in stand-in: %s\n" % vp); sys.exit(2)
    ref = Ref(vid)
    special = opt.get("--special", "allow" if ref.kind == "hf" else "deny")
    add = "--no-add-special" not in opt
    data = sys.stdin.buffer.read()
    if cmd == "encode":
        s = data
        try: txt = s.decode("utf-8")
        except UnicodeDecodeError: txt = None
        if special == "deny" and txt is not None and ref.has_special(txt):
            sys.stderr.write("plasma-tok: input contains a special token (use --special allow|text)\n"); sys.exit(3)
        print(" ".join(map(str, ref.encode_bytes(s, "allow" if special == "deny" else special, add))))
        return
    (n,) = struct.unpack_from("<I", data, 0); pos = 4; docs = []
    for _ in range(n):
        (k,) = struct.unpack_from("<I", data, pos); pos += 4; docs.append(data[pos:pos + k]); pos += k
    out = [struct.pack("<I", n)]
    if opt.get("--op", "encode") == "encode":
        for d in docs:
            ids = ref.encode_bytes(d, "allow" if special == "deny" else special, add)
            if os.environ.get("REF_CLI_BREAK") and len(ids) > 3: ids[len(ids) // 2] ^= 1
            out.append(struct.pack("<I", len(ids)) + struct.pack("<%dI" % len(ids), *ids))
    else:
        for d in docs:
            ids = list(struct.unpack("<%dI" % (len(d) // 4), d)); b = ref.decode(ids)
            out.append(struct.pack("<I", len(b)) + b)
    sys.stdout.buffer.write(b"".join(out))

main()

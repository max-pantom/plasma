#!/usr/bin/env python3
"""Writes golden/<size>.json and golden/logits/<size>/<case>.f16.gz with exact.py, then cross-checks against llama.cpp.
Run by a human only, before the lock: make_key.py TOKENIZER_JSON REF_LLAMA_BINARY SCRATCH_DIR SIZE GGUF
The key is exact.py's. llama.cpp only validates it: its F32 expansion of the file must hold bit-for-bit the weights exact.py
decodes, and its CPU run on that file (F32 KV cache, Flash Attention off) must pass the step 2 limits against the key."""
import gzip, hashlib, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jinja2
import tokenizers

import exact
import gguf_read

EOG = [2, 0]


def main(tok_path, ref, scratch, size, path):
    tok = tokenizers.Tokenizer.from_file(tok_path)
    model = exact.Model(path)
    render = jinja2.Environment(keep_trailing_newline=True).from_string(model.meta["tokenizer.chat_template"].decode()).render
    with open(os.path.join(HERE, "../step2/tolerance.json")) as f:
        tol = json.load(f)
    cases = []
    for split, name in (("dev", "prompts.json"), ("heldout", "heldout.json")):
        with open(os.path.join(HERE, name)) as f:
            cases += [dict(c, split=split) for c in json.load(f)]
    os.makedirs(os.path.join(HERE, "golden/logits", size), exist_ok=True)
    first = {}
    for c in cases:
        c["promptIds"] = tok.encode(render(messages=c["messages"], add_generation_prompt=True), add_special_tokens=False).ids
        kv = model.cache(len(c["promptIds"]) + c["maxTokens"])
        ids, top, reason = [], [], "length"
        for step in range(c["maxTokens"]):
            if step == 0:
                logits = first[c["name"]] = model.forward(c["promptIds"], kv, 0)
            else:
                logits = model.forward(ids[-1:], kv, len(c["promptIds"]) + step - 1)
            order = np.argsort(-logits, kind="stable")[:16]
            top.append([[int(i), round(float(logits[i]), 5)] for i in order])
            ids.append(int(order[0]))
            if not c["ignoreEos"] and ids[-1] in EOG:
                reason = "stop"
                break
        c.update(ids=ids, top=top, finishReason=reason,
                 text=tok.decode(ids[:-1] if reason == "stop" else ids, skip_special_tokens=False))
        with open(os.path.join(HERE, "golden/logits", size, c["name"] + ".f16.gz"), "wb") as f:
            f.write(gzip.compress(first[c["name"]].astype(np.float16).tobytes(), 9, mtime=0))
        print(size, c["name"], len(c["promptIds"]), reason, flush=True)

    # ---- independent check: llama.cpp on its own expansion of the same weights ----
    os.makedirs(scratch, exist_ok=True)
    wide = os.path.join(scratch, size + "-f32.gguf")
    subprocess.run(["llama-quantize", "--allow-requantize", path, wide, "F32"], check=True, capture_output=True)
    _, tensors = gguf_read.read(wide)
    big = np.memmap(wide, mode="r", dtype=np.uint8)
    assert {t[0] for t in tensors} == set(model.w)
    for name, ty, dims, offset in tensors:
        assert ty == 0, name
        theirs = np.frombuffer(big, "<u4", model.w[name].size, offset)
        assert np.array_equal(theirs, model.w[name].reshape(-1).view("<u4")), "decoded weights differ: " + name
    requests = os.path.join(scratch, size + "-requests")
    with open(requests, "w") as f:
        for c in cases:
            f.write(" ".join(map(str, [c["name"], c["maxTokens"], int(c["ignoreEos"]), *c["promptIds"]])) + "\n")
    out = subprocess.run([ref, wide, "f32", requests, scratch], check=True, capture_output=True, text=True).stdout
    worst = {"top50MaxAbs": 0.0, "rmse": 0.0, "pearson": 1.0, "regret": 0.0}
    steps = disagreements = 0
    for c, line in zip(cases, out.splitlines(), strict=True):
        r = json.loads(line)
        assert r["name"] == c["name"]
        theirs = np.fromfile(os.path.join(scratch, c["name"] + ".f32"), dtype=np.float32)
        ours = first[c["name"]]
        d = theirs - ours
        best = np.argsort(-ours)[:50]
        worst["top50MaxAbs"] = max(worst["top50MaxAbs"], float(np.abs(d[best]).max()))
        worst["rmse"] = max(worst["rmse"], float(np.sqrt(np.mean(d * d))))
        worst["pearson"] = min(worst["pearson"], float(np.corrcoef(theirs, ours)[0, 1]))
        for i, (got, want) in enumerate(zip(r["ids"], c["ids"])):
            steps += 1
            if got != want:
                disagreements += 1
                at = dict(c["top"][i])
                worst["regret"] = max(worst["regret"], c["top"][i][0][1] - at.get(got, -1e30))
                break
        else:
            assert len(r["ids"]) == len(c["ids"]), c["name"]
    print(size, "llama.cpp check", steps, "steps", disagreements, "disagreements", worst, flush=True)
    assert worst["top50MaxAbs"] <= tol["logits"]["top50MaxAbsDiff"] and worst["rmse"] <= tol["logits"]["rmseAllVocab"]
    assert worst["pearson"] >= tol["logits"]["minPearsonAllVocab"] and worst["regret"] <= tol["greedy"]["maxRegret"]
    os.remove(wide)

    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    version = subprocess.run(["llama-cli", "--version"], capture_output=True, text=True)
    meta = {"model": os.path.basename(path), "modelSha256": sha, "eogIds": EOG, "vocabSize": len(ours), "numpy": np.__version__,
            "llamaCppCheck": dict(worst, steps=steps, disagreements=disagreements,
                                  version=(version.stdout + version.stderr).strip().splitlines()[:2])}
    with open(os.path.join(HERE, "golden", size + ".json"), "w") as f:
        json.dump({"meta": meta, "cases": cases}, f, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

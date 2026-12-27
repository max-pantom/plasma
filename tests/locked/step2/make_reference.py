#!/usr/bin/env python3
"""Builds golden/reference.json and golden/logits/*.f16.gz. Run via make_reference.sh.

The model is the engine's default: the output layer is tied to the 4-bit token embedding, so the
shared file's output.weight is removed first (pulse/scripts/tie_gguf.py).

PRIMARY   llama.cpp (CPU, F32 KV cache) on the tied Q4_0 weights expanded to F32 by
          `llama-quantize --allow-requantize in.gguf out.gguf F32`. Same weight values as the
          shared Q4_0 file (checked bit for bit here), f32 activations like the engine's kernels.
CHECK     exact: Transformers on CPU, every GGUF tensor dequantized to f32, teacher-forced on
          the primary ids.
SECONDARY llama.cpp on the tied Q4_0 file itself (Metal and CPU). Information only: the CPU path
          rounds activations to 8 bits, so it is not a strict reference.

The tolerance in tolerance.json was chosen from PRIMARY against CHECK, before any step 2 engine existed.
"""
import gzip, hashlib, json, os, subprocess, sys

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
MODELS = os.environ.get("PLASMA_MODELS", "/Users/mac/Desktop/code/plasma/data/models")
GGUF = os.path.join(MODELS, "qwen2.5-0.5b-instruct-q4_0.gguf")
TOKDIR = os.path.join(MODELS, "d-reference-tokenizer")
TIED = os.path.join(ROOT, "build/d/qwen2.5-0.5b-instruct-q4_0-tied.gguf")
F32 = os.path.join(MODELS, "d-f32/qwen2.5-0.5b-instruct-f32-from-q4_0-tied.gguf")
BIN = os.path.join(ROOT, "build/d/ref_llama")
WORK = os.path.join(ROOT, "build/d/ref")
GOLD = os.path.join(HERE, "golden")


def load_prompts():
    out = []
    for split, fn in (("dev", "prompts.json"), ("heldout", "heldout.json")):
        for p in json.load(open(os.path.join(HERE, fn))):
            out.append(dict(p, split=split))
    return out


def run_llama(backend, reqfile, model=GGUF, tag=None):
    d = os.path.join(WORK, tag or backend)
    os.makedirs(d, exist_ok=True)
    out = subprocess.run([BIN, model, backend, reqfile, d], check=True, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        r = json.loads(line)
        r["first"] = np.fromfile(os.path.join(d, r["name"] + ".f32"), dtype=np.float32)
        res[r["name"]] = r
    return res


def exact_model():
    cfg = Qwen2Config.from_pretrained(TOKDIR)
    cfg.tie_word_embeddings = True  # logits come from token_embd (Q4_0); output.weight (Q8_0) is not used
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    names = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
    part = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
            "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj"}
    state = {}
    for t in GGUFReader(GGUF).tensors:
        if t.name == "output.weight":
            continue
        stem, kind = t.name.rsplit(".", 1)
        if stem.startswith("blk."):
            _, i, what = stem.split(".")
            key = f"model.layers.{i}.{part[what]}.{kind}"
        else:
            key = f"{names[stem]}.{kind}"
        arr = t.data if t.tensor_type.name == "F32" else dequantize(t.data, t.tensor_type)
        shape = [int(x) for x in t.shape][::-1]
        state[key] = torch.from_numpy(np.array(arr, dtype=np.float32).reshape(shape))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected and missing == ["lm_head.weight"], (missing, unexpected)
    model.lm_head.weight = model.model.embed_tokens.weight
    # buffers created on the meta device must be rebuilt
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    model.model.rotary_emb = Qwen2RotaryEmbedding(cfg)
    return model.eval()


def top16(v):
    idx = np.argpartition(v, -16)[-16:]
    idx = idx[np.argsort(-v[idx], kind="stable")]
    return [[int(i), round(float(v[i]), 5)] for i in idx]


def compare(ref_first, other_first):
    t50 = np.argsort(-ref_first)[:50]
    d = other_first - ref_first
    return {"top50MaxAbs": float(np.abs(d[t50]).max()), "top50MeanAbs": float(np.abs(d[t50]).mean()),
            "rmse": float(np.sqrt(np.mean(d * d))),
            "pearson": float(np.corrcoef(ref_first, other_first)[0, 1])}


def check_expansion():
    """The F32 file must hold exactly the dequantized Q4_0 file, or it is not the same model.
    It has no output.weight, so its output is its token_embd, checked here like every other tensor."""
    big = {t.name: t for t in GGUFReader(F32).tensors}
    source = [t for t in GGUFReader(GGUF).tensors if t.name != "output.weight"]
    assert sorted(big) == sorted(t.name for t in source) and "token_embd.weight" in big, "F32 file is not the tied model"
    for t in source:
        a = t.data if t.tensor_type.name == "F32" else dequantize(t.data, t.tensor_type)
        b = big[t.name]
        assert b.tensor_type.name == "F32" and np.array_equal(
            np.asarray(a, np.float32).reshape(-1), np.asarray(b.data).reshape(-1)), t.name


def main():
    os.makedirs(os.path.dirname(TIED), exist_ok=True)
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "pulse/scripts/tie_gguf.py"), GGUF, TIED], check=True)
    if not os.path.exists(F32):
        os.makedirs(os.path.dirname(F32), exist_ok=True)
        subprocess.run(["llama-quantize", "--allow-requantize", TIED, F32, "F32"], check=True, capture_output=True)
    check_expansion()
    os.makedirs(os.path.join(GOLD, "logits"), exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    prompts = load_prompts()
    for p in prompts:
        p["text"] = tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True)
        p["promptIds"] = tok(p["text"], add_special_tokens=False)["input_ids"]
        tf = os.path.join(WORK, "text.txt")
        open(tf, "w").write(p["text"])
        ll = subprocess.run([BIN, GGUF, "tokenize", tf], check=True, capture_output=True, text=True).stdout
        assert [int(x) for x in ll.split()] == p["promptIds"], f"tokenizers disagree on {p['name']}"
    req = os.path.join(WORK, "requests.txt")
    with open(req, "w") as f:
        for p in prompts:
            f.write(" ".join(map(str, [p["name"], p["maxTokens"], int(p["ignoreEos"]), *p["promptIds"]])) + "\n")
    runs = {"f32": run_llama("f32", req, F32), "metal": run_llama("metal", req, TIED), "cpu": run_llama("cpu", req, TIED)}

    torch.set_num_threads(4)
    model = exact_model()
    eos = tok.eos_token_id
    exact = {}
    for p in prompts:
        n = len(p["promptIds"])
        forced = runs["f32"][p["name"]]["ids"]
        seq = torch.tensor([p["promptIds"] + forced[:-1]])
        with torch.inference_mode():
            lg = model(seq, use_cache=False, logits_to_keep=len(forced)).logits[0].numpy().astype(np.float32)
        exact[p["name"]] = {"top": [top16(row) for row in lg], "first": lg[0].copy(), "all": lg}
        print("exact", p["name"], n, len(forced), flush=True)
    assert eos == 151645

    # ---- calibration: how far apart are three correct implementations? ----
    cal = {}
    first_diff = {"metal": {}, "cpu": {}}
    for other in ("f32", "metal", "cpu"):
        steps = agree = 0
        regrets, logit = [], []
        for p in prompts:
            name = p["name"]
            forced, got = runs["f32"][name]["ids"], runs[other][name]["ids"]
            logit.append(compare(exact[name]["first"], runs[other][name]["first"]))
            diff = next((i for i, (a, b) in enumerate(zip(forced, got)) if a != b), None)
            if other != "f32":
                first_diff[other][name] = diff
            # compare up to and including the first difference (same history until there)
            for i in range(len(forced) if diff is None else diff + 1):
                steps += 1
                agree += i != diff and int(exact[name]["all"][i].argmax()) == forced[i]
                v = exact[name]["all"][i]
                regrets.append(float(v.max() - v[got[i]]))
        label = {"f32": "exact-vs-primary", "metal": "exact-vs-q4Metal", "cpu": "exact-vs-q4Cpu"}[other]
        cal[label] = {
            "steps": steps, "greedyAgree": int(agree), "maxRegret": max(regrets),
            **{k: (min if k == "pearson" else max)(m[k] for m in logit) for k in logit[0]}}
    print(json.dumps(cal, indent=1))

    def save(name, v):
        path = os.path.join(GOLD, "logits", name + ".f16.gz")
        with open(path, "wb") as f:
            f.write(gzip.compress(v.astype(np.float16).tobytes(), 9, mtime=0))

    cases = []
    for p in prompts:
        name = p["name"]
        m, x = runs["f32"][name], exact[name]
        if p["logits"]:
            save(name + ".primary", m["first"])
            save(name + ".exact", x["first"])
        cases.append({
            "name": name, "split": p["split"], "messages": p["messages"], "maxTokens": p["maxTokens"],
            "ignoreEos": p["ignoreEos"], "logits": p["logits"], "templated": p["text"],
            "promptIds": p["promptIds"], "ids": m["ids"], "finishReason": m["finishReason"],
            "text": tok.decode(m["ids"][:-1] if m["finishReason"] == "stop" else m["ids"],
                               skip_special_tokens=False, clean_up_tokenization_spaces=False),
            "top": m["top"], "exactTop": x["top"], "secondary": {b: {"ids": runs[b][name]["ids"], "firstDiff": first_diff[b][name]}
                          for b in ("metal", "cpu")}})

    def sha(path):
        return hashlib.sha256(open(path, "rb").read()).hexdigest()

    import transformers, gguf
    meta = {"model": os.path.basename(GGUF), "modelSha256": sha(GGUF), "primaryModel": os.path.basename(F32), "primaryModelSha256": sha(F32),
            "llamaCpp": subprocess.run(["llama-server", "--version"], capture_output=True, text=True).stderr.splitlines()[0:2],
            "torch": torch.__version__, "transformers": transformers.__version__,
            "eogIds": [151645, 151643], "vocabSize": len(runs["f32"][prompts[0]["name"]]["first"]),
            "calibration": cal}
    with open(os.path.join(GOLD, "reference.json"), "w") as f:
        json.dump({"meta": meta, "cases": cases}, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()

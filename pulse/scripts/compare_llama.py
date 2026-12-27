#!/usr/bin/env python3
"""Greedy output of the Blood CPU reference (build/pulse) against llama.cpp on the same GGUF and the same prompt ids.

Starts its own llama-server (CPU only, temperature 0), tokenizes the prompts there, runs both, and writes a markdown
report. Standard library only; talks to 127.0.0.1 only.

usage: python3 -I pulse/scripts/compare_llama.py MODEL.gguf [--bin build/pulse] [--n 32] [--report FILE]
                                                [--server llama-server] [--port 8767] [--llama-model F32.gguf]
"""
import argparse, json, subprocess, sys, tempfile, time, urllib.request, os

SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"


def chat(user):
    return SYS + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"


PROMPTS = [
    ("plain", "The capital of France is"),
    ("chat-fact", chat("What is the capital of Japan? Answer in one sentence.")),
    ("chat-math", chat("What is 17 * 24? Show the steps.")),
    ("chat-code", chat("Write a Python function that reverses a linked list.")),
    ("code-completion", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("chinese", chat("请用中文介绍一下长城。")),
    ("unicode", "Émile Zola wrote «J'accuse…!» in 1898 — the letter 📰 was about"),
    ("chat-story", chat("Tell me a very short story about a lighthouse keeper.")),
    ("chat-list", chat("List five fruits that are rich in vitamin C.")),
    ("json", "{\"name\": \"Ada Lovelace\", \"born\": 1815, \"occupation\": \""),
    ("long", "The water cycle describes how water moves through the Earth's systems. Energy from the sun heats "
             "the oceans, lakes and rivers, turning liquid water into vapor. Plants release vapor too, in a process "
             "called transpiration. The warm, moist air rises and cools, and the vapor condenses into tiny droplets "
             "that form clouds. When the droplets grow heavy enough they fall as rain, snow or hail. Some of that "
             "water runs over the land into streams, some soaks into the ground and recharges aquifers, and some "
             "is stored for thousands of years in glaciers and ice sheets. In short, the three main stages are"),
    ("chat-translate", chat("Translate into German: 'The train leaves at seven tomorrow morning.'")),
]


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def wait_ready(port, proc):
    for _ in range(600):
        if proc.poll() is not None:
            sys.exit("llama-server exited early")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    sys.exit("llama-server did not become ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--llama-model", help="GGUF for the llama.cpp side (default: the same file), e.g. an F32 dequantization")
    ap.add_argument("--bin", default="build/pulse")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--report")
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--port", type=int, default=8767)
    a = ap.parse_args()

    log = tempfile.NamedTemporaryFile(delete=False, suffix=".log")
    srv = subprocess.Popen([a.server, "-m", a.llama_model or a.model, "--device", "none", "-ngl", "0", "-c", "2048", "-np", "1",
                            "--host", "127.0.0.1", "--port", str(a.port)], stdout=log, stderr=log)
    try:
        wait_ready(a.port, srv)
        ids = [post(a.port, "/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
               for _, p in PROMPTS]
        ref = []
        for t in ids:
            r = post(a.port, "/completion", {"prompt": t, "n_predict": a.n, "temperature": 0, "seed": 1,
                                             "n_probs": 5, "cache_prompt": False, "return_tokens": True})
            steps = r.get("completion_probabilities", [])
            ref.append((r["tokens"], steps))
        version = subprocess.run([a.server, "--version"], capture_output=True, text=True)
        version = (version.stdout + version.stderr).strip().splitlines()[0]
    finally:
        srv.terminate()
        srv.wait()
        os.unlink(log.name)

    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
        f.write("".join(",".join(map(str, t)) + "\n" for t in ids))
    try:
        longest = max(len(t) for t in ids) + a.n
        out = subprocess.run([a.bin, "batch", a.model, f.name, "--n", str(a.n), "--top", "5",
                              "--max-seq", str(max(512, longest))], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(f.name)
    mine = [json.loads(line) for line in out.splitlines() if line.strip()]

    rows, notes, matched = [], [], 0
    for i, (name, _) in enumerate(PROMPTS):
        got, tops = mine[i]["ids"], mine[i]["top"]
        want, steps = ref[i]
        # llama-server drops the end-of-turn token from its list; compare the common form
        strip = lambda s: s[:-1] if s and s[-1] == 151645 else s
        g, w = strip(got), strip(want)
        first = next((k for k in range(min(len(g), len(w))) if g[k] != w[k]), None)
        if first is None and len(g) != len(w):
            first = min(len(g), len(w))
        upto = len(g) if first is None else first
        worst = 0.0
        for k in range(min(upto, len(steps))):
            theirs = steps[k]["logprob"]
            ourlp = {t[0]: t[2] for t in tops[k]}[g[k]]
            worst = max(worst, abs(theirs - ourlp))
        ok = first is None
        matched += ok
        rows.append(f"| {i} | {name} | {len(ids[i])} | {len(g)} | {'identical' if ok else f'differs at token {first}'}"
                    f" | {worst:.4f} |")
        if not ok:
            note = [f"### {i} {name}: first difference at generated token {first}", ""]
            if first < len(tops) and first < len(steps):
                note.append("| rank | llama.cpp id | logprob | Pulse id | logprob |")
                note.append("|---|---|---|---|---|")
                theirs = steps[first].get("top_logprobs", [])
                for r in range(5):
                    l = theirs[r] if r < len(theirs) else {"id": "-", "logprob": float("nan")}
                    note.append(f"| {r + 1} | {l['id']} | {l['logprob']:.4f} | {tops[first][r][0]} | {tops[first][r][2]:.4f} |")
            else:
                note.append(f"lengths: llama.cpp {len(w)}, Pulse {len(g)}")
            notes.append("\n".join(note))

    report = "\n".join([
        "# Pulse CPU reference vs llama.cpp (greedy)", "",
        f"Model: {os.path.basename(a.model)} (llama.cpp side: {os.path.basename(a.llama_model or a.model)}). {version}, CPU only (`--device none -ngl 0`), temperature 0, "
        f"up to {a.n} new tokens. Last column: largest |logprob difference| of the chosen token over the matching steps.", "",
        "| # | prompt | prompt tokens | new tokens | result | max logprob diff |", "|---|---|---|---|---|---|",
        *rows, "", f"Identical: {matched} of {len(PROMPTS)}.", "", *notes])
    print(report)
    if a.report:
        with open(a.report, "w") as f:
            f.write(report + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate integration fixtures from the Blood CPU reference and the llama.cpp tokenization."""
import argparse
import json
import pathlib
import runpy
import subprocess
import socket

ROOT = pathlib.Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("model", type=pathlib.Path)
parser.add_argument("--tied-output", action="store_true", help="fixtures with logits from token_embd.weight")
args = parser.parse_args()

out = ROOT / ("build/pulse-reference-tied" if args.tied_output else "build/pulse-reference")
tied = ["--tied-output"] if args.tied_output else []
out.mkdir(parents=True, exist_ok=True)
compare = runpy.run_path(str(ROOT / "pulse/scripts/compare_llama.py"))
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
with (out / "tokenizer.log").open("w") as log:
    server = subprocess.Popen(["llama-server", "-m", str(args.model), "--device", "none", "-ngl", "0",
                               "-c", "512", "-np", "1", "--host", "127.0.0.1", "--port", str(port)],
                              stdout=log, stderr=log)
    try:
        compare["wait_ready"](port, server)
        rows = [{"name": name, "ids": compare["post"](port, "/tokenize", {
            "content": text, "add_special": False, "parse_special": True})["tokens"]}
                for name, text in compare["PROMPTS"]]
    finally:
        server.terminate()
        server.wait()
ids = [",".join(map(str, row["ids"])) for row in rows]
(out / "ids.txt").write_text("\n".join(ids) + "\n")
binary = str(ROOT / "build/pulse")
model = str(args.model)
result = subprocess.check_output([binary, "batch", model, str(out / "ids.txt"), "--n", "32", *tied], text=True)
if len(result.splitlines()) != len(rows):
    raise RuntimeError("CPU reference returned an unexpected number of cases")
for i, (row, line) in enumerate(zip(rows, result.splitlines())):
    entry = json.loads(line)
    row["greedy"] = entry["ids"]
    row["top"] = entry["top"]
    subprocess.run([binary, "logits", model, "--ids", ids[i], "--out", str(out / f"logits-{i}.f32"), *tied],
                   stdout=subprocess.DEVNULL, check=True)
subprocess.run([binary, "dump", model, "--ids", ids[0], "--out", str(out / "trace"), *tied], check=True)
(out / "cases.json").write_text(json.dumps(rows))

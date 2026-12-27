#!/usr/bin/env python3
"""Download the pinned model files and verify SHA-256. Standard library only.

  python3 bench/step2/fetch_models.py            # fetch what is missing, verify all
  python3 bench/step2/fetch_models.py --check    # verify only, no network

The shared GGUF is never downloaded here (the contract makes it read-only and shared).
No credentials or personal details are sent: plain GETs with a generic User-Agent.
"""
import concurrent.futures
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "models.json")))
LOCK = os.path.join(HERE, "models.lock.json")
ROOT = os.environ.get("PLASMA_MODELS", SPEC["root"])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def url_of(group, name):
    if "url_prefix" in group:
        return group["url_prefix"] + name
    return f"https://huggingface.co/{group['repo']}/resolve/{group['revision']}/{name}"


def one(key, group, name, want, check_only):
    path = os.path.join(ROOT, group["dir"], name)
    url = url_of(group, name)
    if not os.path.exists(path):
        if check_only or group.get("shared"):
            raise SystemExit(f"missing: {path}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "plasma-bench"})
        with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as out:
            for block in iter(lambda: r.read(1 << 20), b""):
                out.write(block)
        os.replace(path + ".part", path)
    got = sha256(path)
    if want and got != want:
        raise SystemExit(f"SHA-256 mismatch: {path}\n  want {want}\n  got  {got}")
    rel = os.path.join(group["dir"], name)
    return rel, {"sha256": got, "bytes": os.path.getsize(path), "url": url, "license": group["license"]}


def main():
    check_only = "--check" in sys.argv
    old = json.load(open(LOCK)) if os.path.exists(LOCK) else {}
    jobs = []
    for key, group in SPEC["groups"].items():
        for name, want in group["files"].items():
            want = want or old.get(os.path.join(group["dir"], name), {}).get("sha256")
            jobs.append((key, group, name, want, check_only))
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        result = dict(ex.map(lambda j: one(*j), jobs))
    if not check_only:
        with open(LOCK, "w") as f:
            json.dump(dict(sorted(result.items())), f, indent=1)
            f.write("\n")
    print(f"models=OK files={len(result)} bytes={sum(v['bytes'] for v in result.values())}")


if __name__ == "__main__":
    main()

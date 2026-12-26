#!/usr/bin/env python3
"""Checks that the rival wheels installed in the benchmark venv are the official PyPI release builds.
For tiktoken and tokenizers it records: installed version, wheel tag, INSTALLER, direct_url.json (absent = installed from an index, not a local path/VCS),
then downloads the matching wheel from PyPI into a fresh temp directory, checks its sha256 against the digest PyPI publishes, and compares the sha256
of every installed file listed in the wheel's own RECORD (which includes the compiled extension) with the downloaded wheel's contents.
Usage: verify_wheels.py [--json OUT]   (run with the benchmark venv's python; needs network)"""
import base64, hashlib, importlib.metadata as md, json, os, sys, tempfile, urllib.request, zipfile, sysconfig

def b64(h): return base64.urlsafe_b64encode(h).rstrip(b"=").decode()

def check(name):
    d = md.distribution(name); ver = d.version
    wheel = d.read_text("WHEEL") or ""; tag = [l.split(": ", 1)[1] for l in wheel.splitlines() if l.startswith("Tag: ")]
    out = {"name": name, "version": ver, "wheel_tags": tag, "installer": (d.read_text("INSTALLER") or "").strip(), "direct_url_json_present": d.read_text("direct_url.json") is not None}
    meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/%s/%s/json" % (name, ver)))
    cand = [u for u in meta["urls"] if u["packagetype"] == "bdist_wheel" and any(u["filename"].endswith("-%s.whl" % t) for t in tag)]
    if not cand: out["verdict"] = "NO matching wheel on PyPI for tags %s" % tag; return out
    u = cand[0]; out.update(pypi_filename=u["filename"], pypi_sha256=u["digests"]["sha256"], pypi_yanked=u.get("yanked"), pypi_upload=u["upload_time_iso_8601"])
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, u["filename"]); urllib.request.urlretrieve(u["url"], p)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest(); out["downloaded_sha256"] = got; out["download_matches_pypi_digest"] = got == u["digests"]["sha256"]
        z = zipfile.ZipFile(p); rec = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")][0]
        site = sysconfig.get_paths()["purelib"]; checked = bad = missing = 0; so = []
        for line in z.read(rec).decode().splitlines():
            f, h, _ = (line.split(",") + ["", ""])[:3]
            if not h: continue
            checked += 1
            data = z.read(f); assert "sha256=" + b64(hashlib.sha256(data).digest()) == h, "wheel RECORD disagrees with its own contents: " + f
            ip = os.path.join(site, f)
            if not os.path.exists(ip): missing += 1; continue
            if hashlib.sha256(open(ip, "rb").read()).digest() != hashlib.sha256(data).digest(): bad += 1; so.append(f)
            elif f.endswith((".so", ".dylib")): so.append(f + " OK")
        out.update(files_checked=checked, installed_missing=missing, installed_differ=bad, native_files=so)
        out["verdict"] = "OFFICIAL" if out["download_matches_pypi_digest"] and bad == 0 and missing == 0 and not out["direct_url_json_present"] else "MISMATCH - investigate"
    return out

if __name__ == "__main__":
    res = [check(n) for n in ("tiktoken", "tokenizers")]
    for r in res: print(json.dumps(r, indent=1))
    if "--json" in sys.argv: json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    sys.exit(0 if all(r["verdict"] == "OFFICIAL" for r in res) else 1)

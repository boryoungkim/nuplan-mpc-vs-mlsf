#!/usr/bin/env python3
"""Download the released run logs (the simulations behind every table and GIF) and unpack them into runs/.

The logs are a release asset of this repository (setup/release.json: URL, size, sha256), not part of the git tree.
Standard library only.

    python3 setup/fetch_logs.py --dest released      # -> released/runs/{final,baseline,gif}
    python3 setup/fetch_logs.py --file logs.tar.xz   # use an already downloaded copy

Contents: runs/final/{kmpc,pcd}_<scene>_<cell>_s0_r0.json (+ .pre.json = registered preflight record) and driver.log
(timestamps of the registered Validation-set run), runs/baseline/base_*.json, runs/gif/<scene>/<role>.{run,scene,map}.json.
"""
import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = json.loads((ROOT / "setup" / "release.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "released"))
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    f = Path(a.file) if a.file else ROOT / "downloads" / REL["asset"]
    if not (f.exists() and sha256(f) == REL["sha256"]):
        if a.file:
            raise SystemExit(f"{f}: sha256 differs from setup/release.json")
        f.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {REL['url']} ({REL['bytes'] / 1e6:.0f} MB)", flush=True)
        tmp = f.with_name(f.name + ".part")
        with urllib.request.urlopen(REL["url"], timeout=300) as r, open(tmp, "wb") as out:
            while True:
                b = r.read(4 << 20)
                if not b:
                    break
                out.write(b)
        if sha256(tmp) != REL["sha256"]:
            raise SystemExit("downloaded file: sha256 differs from setup/release.json")
        tmp.replace(f)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(f) as t:
        t.extractall(dest, filter="data")
    print(f"unpacked into {dest / 'runs'}")


if __name__ == "__main__":
    main()

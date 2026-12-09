#!/usr/bin/env python3
"""Download the released run logs (the simulations behind every table and GIF) and unpack them into <dest>/runs/.

The logs are release assets of this repository (setup/release.json: URL, size, sha256), not part of the git tree.
Standard library only.

    python3 setup/fetch_logs.py --dest released                 # both archives -> released/runs/{final,baseline,gif,dev}
    python3 setup/fetch_logs.py --dest released --asset dev     # dev set only
    python3 setup/fetch_logs.py --asset final --file logs.tar.xz   # use an already downloaded copy

final  runs/final/{kmpc,pcd}_<scene>_<cell>_s0_r0.json (+ .pre.json = registered preflight record) and driver.log
       (timestamps of the registered Validation-set run), runs/baseline/base_*.json,
       runs/gif/<scene>/<role>.{run,scene,map}.json
dev    runs/dev/<planner>/<scene>_<cell>.json: the dev set (752 cases x 5 planners, dev/cases.json)
"""
import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = json.loads((ROOT / "setup" / "release.json").read_text())["assets"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(rel, file=None):
    f = Path(file) if file else ROOT / "downloads" / rel["asset"]
    if f.exists() and sha256(f) == rel["sha256"]:
        return f
    if file:
        raise SystemExit(f"{f}: sha256 differs from setup/release.json")
    f.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {rel['url']} ({rel['bytes'] / 1e6:.0f} MB)", flush=True)
    tmp = f.with_name(f.name + ".part")
    with urllib.request.urlopen(rel["url"], timeout=300) as r, open(tmp, "wb") as out:
        while True:
            b = r.read(4 << 20)
            if not b:
                break
            out.write(b)
    if sha256(tmp) != rel["sha256"]:
        raise SystemExit(f"downloaded {rel['asset']}: sha256 differs from setup/release.json")
    tmp.replace(f)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "released"))
    ap.add_argument("--asset", nargs="+", default=list(REL), choices=list(REL))
    ap.add_argument("--file", default=None, help="local copy of the archive (with exactly one --asset)")
    a = ap.parse_args()
    if a.file and len(a.asset) != 1:
        raise SystemExit("--file needs exactly one --asset")
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in a.asset:
        f = fetch(REL[name], a.file)
        with tarfile.open(f) as t:
            t.extractall(dest, filter="data")
        print(f"{name}: unpacked into {dest / 'runs'}")


if __name__ == "__main__":
    main()

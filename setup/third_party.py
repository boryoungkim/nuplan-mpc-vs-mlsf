#!/usr/bin/env python3
"""Clone the upstream planners at their pinned commits and download the Diffusion Planner checkpoint.

Everything is pinned in setup/third_party.json. Standard library + git only. Re-running is safe: a clone already at the
pinned commit and a checkpoint file with the right sha256 are left alone.

    python3 setup/third_party.py            # clones into third_party/, checkpoint into checkpoints/
    python3 setup/third_party.py --check    # only verify commits and hashes
"""
import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "setup" / "third_party.json").read_text())


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True).stdout.strip()


def head(path):
    try:
        return git("rev-parse", "HEAD", cwd=path)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def repos(check_only):
    ok = True
    for r in SPEC["repos"]:
        dest = ROOT / "third_party" / r["name"]
        if head(dest) != r["commit"]:
            if check_only:
                print(f"  {r['name']}: not at {r['commit'][:7]}")
                ok = False
                continue
            if not dest.exists():
                print(f"  clone {r['url']}")
                git("clone", "--quiet", r["url"], str(dest))
            git("fetch", "--quiet", "origin", cwd=dest, check=False)
            git("-c", "advice.detachedHead=false", "checkout", "--quiet", r["commit"], cwd=dest)
        for sub, commit in r.get("submodules", {}).items():
            sdest = dest / sub
            if head(sdest) != commit:
                if check_only:
                    print(f"  {r['name']}/{sub}: not at {commit[:7]}")
                    ok = False
                    continue
                git("submodule", "update", "--init", "--quiet", sub, cwd=dest)
                git("-c", "advice.detachedHead=false", "checkout", "--quiet", commit, cwd=sdest)
        if head(dest) == r["commit"]:
            print(f"  {r['name']} @ {r['commit'][:7]} ok")
    return ok


def checkpoint(check_only):
    ck = SPEC["checkpoint"]
    d = ROOT / ck["dir"]
    d.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, want in ck["files"].items():
        f = d / name
        if f.exists() and sha256(f) == want:
            print(f"  checkpoint {name} ok")
            continue
        if check_only:
            print(f"  checkpoint {name}: missing or wrong sha256")
            ok = False
            continue
        url = f"https://huggingface.co/{ck['hf_repo']}/resolve/{ck['revision']}/{name}"
        print(f"  download {url}")
        tmp = f.with_name(name + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as out:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                out.write(b)
        got = sha256(tmp)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != {want}")
        tmp.replace(f)
        print(f"  checkpoint {name} ok")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ok = repos(a.check) & checkpoint(a.check)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

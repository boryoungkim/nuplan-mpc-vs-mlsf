#!/usr/bin/env python3
"""Compare reproduced result tables with the committed ones in results/.

    python3 repro/check_results.py --new reproduced --ref results

Exact comparison of gate_v4.json (without its 'registration' path), nuplan_score_v4.json, table_3way.json,
tables.md and episodes.csv (Validation set), and of dev_tables.json, dev_tables.md and dev_episodes.csv (dev set).
On a mismatch it prints the first differing values. Exit code 0 = all tables identical.
GIFs are compared byte-wise for information only: with the locked matplotlib / pillow they come out identical, but a
different image encoder changes the bytes without changing the content.
"""
import argparse
import json
import sys
from pathlib import Path


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                yield f"{path}/{k}: only in {'new' if k in a else 'committed'}"
            else:
                yield from diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from diff(x, y, f"{path}[{i}]")
    elif a != b:
        yield f"{path}: new {a!r} vs committed {b!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    new, ref = Path(a.new), Path(a.ref)
    bad = 0
    for name in ("gate_v4.json", "nuplan_score_v4.json", "table_3way.json", "dev_tables.json", "dev_tables_ext.json"):
        x, y = json.loads((new / name).read_text()), json.loads((ref / name).read_text())
        x.pop("registration", None)
        y.pop("registration", None)
        d = list(diff(x, y))
        print(f"{'identical' if not d else 'DIFFERENT'}  {name}")
        for line in d[:10]:
            print("    " + line)
        bad += bool(d)
    for name in ("tables.md", "episodes.csv", "dev_tables.md", "dev_episodes.csv", "dev_tables_ext.md"):
        same = (new / name).read_bytes() == (ref / name).read_bytes()
        print(f"{'identical' if same else 'DIFFERENT'}  {name}")
        bad += not same
    for g in sorted((ref / "gifs").glob("*.gif")):
        n = new / "gifs" / g.name
        state = "missing" if not n.exists() else ("identical" if n.read_bytes() == g.read_bytes() else "differs")
        print(f"{state:9s}  gifs/{g.name} (information only)")
    print("all result tables identical" if not bad else f"{bad} result files differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

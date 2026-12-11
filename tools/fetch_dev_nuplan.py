#!/usr/bin/env python3
"""Download the nuPlan logs of the dev set (20 val logs, dev/dev_jobs.json) next to the Validation-set data.

Uses setup/fetch_nuplan.py (HTTP range requests out of the official val zip, CRC checked); only the log list differs.
By downloading you accept the nuPlan dataset terms (https://www.nuplan.org, non-commercial use).

    python3 tools/fetch_dev_nuplan.py --dest data/nuplan                 # 20 dev logs (+ maps if missing)
    python3 tools/fetch_dev_nuplan.py --dest data/nuplan --only 5b12     # logs whose name or scene token matches
    python3 tools/fetch_dev_nuplan.py --dest data/nuplan --dry-run
"""
import argparse
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_nuplan", ROOT / "setup/fetch_nuplan.py")
fn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-maps", action="store_true", help="skip the maps (default: download them only if missing)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser().resolve()
    jobs = json.loads((ROOT / "dev/dev_jobs.json").read_text())["jobs"]
    logs = sorted({j["token"].split(":")[0] for j in jobs
                   if not a.only or any(s in j["token"] for s in a.only)})
    spec_val = fn.LISTS["sets"]["final"]       # same zip, member prefix and destination as the Validation set
    url = fn.LISTS["base_url"] + spec_val["zip"]
    names = {i.filename: i for i in fn.zip_for(url).infolist()}
    tasks = []
    for log in logs:
        member = spec_val["member_prefix"] + log + ".db"
        if member not in names:
            raise SystemExit(f"{member} not in {spec_val['zip']}")
        tasks.append((url, member, dest / spec_val["dest"] / f"{log}.db", names[member].file_size))
    if not a.no_maps and not (dest / "maps").exists():
        murl = fn.LISTS["base_url"] + fn.MAPS_ZIP
        for info in fn.zip_for(murl).infolist():
            if info.is_dir() or info.filename == "LICENSE":
                continue
            rel = Path(info.filename)
            rel = Path(*rel.parts[1:]) if rel.parts[0].startswith("nuplan-maps") else rel
            tasks.append((murl, info.filename, dest / "maps" / rel, info.file_size))
    print(f"{len(logs)} dev logs, {len(tasks)} files, {sum(t[3] for t in tasks) / 1e9:.2f} GB -> {dest}", flush=True)
    if a.dry_run:
        for _, _, p, s in tasks:
            print(f"  {p.relative_to(dest)}  {s / 1e6:.0f} MB")
        return
    tasks.sort(key=lambda t: -t[3])
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        list(ex.map(lambda t: fn.extract(t[0], t[1], t[2]), tasks))
    print(f"NUPLAN_DATA_ROOT={dest}")
    print(f"NUPLAN_MAPS_ROOT={dest / 'maps'}")


if __name__ == "__main__":
    main()

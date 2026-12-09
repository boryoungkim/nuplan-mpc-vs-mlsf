#!/usr/bin/env python3
"""Download only the nuPlan files this repository uses, straight out of the official zips (HTTP range requests).

nuPlan may not be redistributed, so it is not in this repository. The official val zip is 97 GB; this script reads
the zip's index over HTTP and pulls only the 20 Validation-set logs listed in setup/data_logs.json plus the maps
(7.1 GB after extraction). Standard library only: it runs with the system python3, before the venv exists.
By downloading you accept the nuPlan dataset terms (https://www.nuplan.org, non-commercial use).

    python3 setup/fetch_nuplan.py --dest data/nuplan             # maps + Validation-set logs
    python3 setup/fetch_nuplan.py --dest data/nuplan --dry-run   # list only

Result layout (= NUPLAN_DATA_ROOT):
    <dest>/maps/<city>/...                    NUPLAN_MAPS_ROOT
    <dest>/nuplan-v1.1/splits/val/<log>.db

Every file is checked against the zip's CRC32 and size. Re-running skips files that are already complete.
"""
import argparse
import json
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LISTS = json.loads((HERE / "data_logs.json").read_text())
MAPS_ZIP = LISTS["maps_zip"]
BLOCK = 16 << 20  # bytes per HTTP range request


class HTTPRangeFile:
    """Read-only, seekable file object over an HTTP URL that supports Range requests."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "") != "bytes":
                raise SystemExit(f"server does not support range requests: {url}")
        self.pos = 0
        self._buf_start, self._buf = -1, b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, start, end):  # inclusive end
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
                raise IOError(f"short read {len(data)} of {end - start + 1}")
            except Exception as e:  # noqa: BLE001  (network hiccups: retry with backoff)
                wait = min(60, 2 ** attempt)
                print(f"  retry {attempt + 1}/8 after {e!r} (wait {wait}s)", file=sys.stderr)
                time.sleep(wait)
        raise SystemExit("download failed 8 times in a row; re-run the script to resume")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            b0 = self._buf_start
            if not (b0 <= self.pos < b0 + len(self._buf)):
                end = min(self.size, self.pos + max(n, BLOCK)) - 1
                self._buf_start, self._buf = self.pos, self._get(self.pos, end)
                b0 = self._buf_start
            chunk = self._buf[self.pos - b0: self.pos - b0 + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def crc32_file(p):
    c = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return c & 0xFFFFFFFF
            c = zlib.crc32(b, c)


_local = threading.local()


def zip_for(url):
    """One ZipFile per thread and zip URL (a ZipFile over one file object is not thread-safe)."""
    cache = getattr(_local, "zips", None)
    if cache is None:
        cache = _local.zips = {}
    if url not in cache:
        cache[url] = zipfile.ZipFile(HTTPRangeFile(url))
    return cache[url]


def extract(url, member, dest):
    zf = zip_for(url)
    info = zf.getinfo(member)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == info.file_size and crc32_file(dest) == info.CRC:
        print(f"  ok (already there) {dest.name}", flush=True)
        return 0
    tmp = dest.with_name(dest.name + ".part")
    t0 = time.time()
    with zf.open(info) as src, open(tmp, "wb") as dst:  # zipfile checks the CRC at the end of the read
        shutil.copyfileobj(src, dst, 4 << 20)
    tmp.replace(dest)
    mb = info.compress_size / 1e6
    print(f"  done {dest.name}  {info.file_size / 1e6:.0f} MB  ({mb / max(time.time() - t0, 1e-3):.1f} MB/s)", flush=True)
    return info.compress_size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="dataset root (becomes NUPLAN_DATA_ROOT)")
    ap.add_argument("--sets", nargs="+", default=["final"], choices=sorted(LISTS["sets"]))
    ap.add_argument("--only", nargs="*", default=None, help="download only these logs of the chosen sets")
    ap.add_argument("--no-maps", action="store_true")
    ap.add_argument("--jobs", type=int, default=4, help="files downloaded at the same time (default 4)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser().resolve()

    jobs = {}  # zip -> [(member, dest path)]
    for s in a.sets:
        spec = LISTS["sets"][s]
        for log in spec["logs"]:
            if a.only is not None and log not in a.only:
                continue
            jobs.setdefault(spec["zip"], []).append((spec["member_prefix"] + log + ".db", dest / spec["dest"] / f"{log}.db"))

    tasks = []  # (url, member, dest path, size)
    if not a.no_maps:
        url = LISTS["base_url"] + MAPS_ZIP
        for info in zip_for(url).infolist():
            if info.is_dir() or info.filename == "LICENSE":
                continue
            rel = Path(info.filename)
            rel = Path(*rel.parts[1:]) if rel.parts[0].startswith("nuplan-maps") else rel
            tasks.append((url, info.filename, dest / "maps" / rel, info.file_size))
    for z, items in jobs.items():
        url = LISTS["base_url"] + z
        names = {i.filename: i for i in zip_for(url).infolist()}
        for member, path in items:
            if member not in names:
                raise SystemExit(f"{member} not in {z}")
            tasks.append((url, member, path, names[member].file_size))
    print(f"{len(tasks)} files, {sum(t[3] for t in tasks) / 1e9:.2f} GB after extraction -> {dest}", flush=True)
    if a.dry_run:
        for _, _, path, size in tasks:
            print(f"  {path.relative_to(dest)}  {size / 1e6:.0f} MB")
        return
    tasks.sort(key=lambda t: -t[3])  # largest first, so the pool ends evenly
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        total = sum(ex.map(lambda t: extract(t[0], t[1], t[2]), tasks))
    print(f"finished. downloaded {total / 1e9:.2f} GB (compressed).")
    print(f"NUPLAN_DATA_ROOT={dest}")
    print(f"NUPLAN_MAPS_ROOT={dest / 'maps'}")


if __name__ == "__main__":
    main()

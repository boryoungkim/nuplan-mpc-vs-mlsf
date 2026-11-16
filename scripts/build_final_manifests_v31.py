"""v3.1 FINAL manifests (planner-free): the FINAL reserve in its registered order (sha256 hash order, order_key),
bundle A = ranks 1-20, bundle B extra = ranks 21-n_sel. Each entry carries the S2/S3 units excluded by the planner-free
geometry rule (protocol/v301/geometry_final_reserve.json). Ranks above n_sel stay untouched.

    .venv/bin/python scripts/build_final_manifests_v31.py 100 protocol/v31/manifests
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N_A = 20


def main():
    n_sel, out_dir = int(sys.argv[1]), Path(sys.argv[2])
    res_p = ROOT / "protocol/v3/manifests/final_reserve_v3.json"
    geo_p = ROOT / "protocol/v301/geometry_final_reserve.json"
    res, geo = json.loads(res_p.read_text()), json.loads(geo_p.read_text())
    entries = res["entries"]
    assert [e["order_key"] for e in entries] == sorted(e["order_key"] for e in entries), "reserve not in registered order"
    assert N_A <= n_sel <= len(entries)
    cls = {r["token"]: r for r in geo["entries"]}
    rows = []
    for rank, e in enumerate(entries[:n_sel], start=1):
        ex = [u for u in ("S2L1", "S2L2", "S3L1", "S3L2") if cls[e["token"]][u]["class"] == "exclude"]
        rows.append(dict(e, rank=rank, excluded_units=ex))
    meta = {"data": res["data"], "source_manifest": str(res_p.relative_to(ROOT)),
            "source_manifest_sha256": hashlib.sha256(res_p.read_bytes()).hexdigest(),
            "geometry": str(geo_p.relative_to(ROOT)), "geometry_sha256": hashlib.sha256(geo_p.read_bytes()).hexdigest(),
            "order": "registered FINAL reserve order (order_key = sha256(salt + log name), ascending)", "n_sel": n_sel,
            "no_planner_run": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part, note in (("final_A_v31.json", rows[:N_A], f"bundle A: ranks 1-{N_A} (also the first {N_A} logs of bundle B)"),
                             ("final_B_v31.json", rows[N_A:], f"bundle B extra logs: ranks {N_A + 1}-{n_sel}")):
        (out_dir / name).write_text(json.dumps(dict(meta, set=note, entries=part), indent=1))
        n_ex = {u: sum(u in r["excluded_units"] for r in part) for u in ("S2L1", "S2L2", "S3L1", "S3L2")}
        print(name, len(part), "logs; excluded units", n_ex)


if __name__ == "__main__":
    main()

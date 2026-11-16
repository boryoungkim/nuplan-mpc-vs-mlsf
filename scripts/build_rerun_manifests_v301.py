"""v3.0.1 rerun manifests: one per S2/S3 level, the discovery entries whose unit class is "rerun" in the planner-free
geometry file (scripts/event_geometry_v301.py). No planner output is read.

    .venv/bin/python scripts/build_rerun_manifests_v301.py protocol/v301/geometry_discovery.json protocol/v301/manifests
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    geo_p, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    geo = json.loads(geo_p.read_text())
    man_p = ROOT / "protocol/v3/manifests/discovery_v3.json"
    man = json.loads(man_p.read_text())
    cls = {r["token"]: r for r in geo["entries"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    for unit in ("S2L1", "S2L2", "S3L1", "S3L2"):
        entries = [e for e in man["entries"] if cls[e["token"]][unit]["class"] == "rerun"]
        m = {"data": man["data"], "set": f"v3.0.1 rerun of vuln_search unit {unit}",
             "source_manifest": str(man_p.relative_to(ROOT)),
             "source_manifest_sha256": hashlib.sha256(man_p.read_bytes()).hexdigest(),
             "rule": str(geo_p), "rule_sha256": hashlib.sha256(geo_p.read_bytes()).hexdigest(),
             "no_planner_run": True, "entries": entries}
        (out_dir / f"rerun_{unit}.json").write_text(json.dumps(m, indent=1))
        print(unit, len(entries), [e["token"] for e in entries])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare re-simulated dev-version runs (tools/run_dev_versions.py) with the released logs, run by run.

    .venv/bin/python tools/compare_dev_versions.py --new runs/dev_resim --ref released/runs/dev

For every <new>/<version>/<file> that has a released counterpart: at-fault collision, comfort violation, road
departure and abnormal stop (scripts/final_gate_v4.py metrics), progress and nuPlan score, and the largest ego
position difference over the trace. MPC runs on other hardware can drift by floating-point rounding (see README).
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import final_gate_v4 as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True); ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.new).glob("*/*.json")):
        if f.name.endswith(".kmpc.json"):
            continue
        r = Path(a.ref) / f.parent.name / f.name
        if not r.exists():
            continue
        dn, dr = json.loads(f.read_text()), json.loads(r.read_text())
        mn, mr = G.metrics(dn), G.metrics(dr)
        tn, tr = dn.get("trace") or [], dr.get("trace") or []
        dx = max((math.hypot(p["x"] - q["x"], p["y"] - q["y"]) for p, q in zip(tn, tr)), default=None)
        same = all(mn[k] == mr[k] for k in G.BIN)
        rows.append({"run": f"{f.parent.name}/{f.name}", "outcomes_equal": same,
                     **{k: [mn[k], mr[k]] for k in G.BIN},
                     "progress_diff": round(mn["prog"] - mr["prog"], 4),
                     "score": [mn.get("score"), mr.get("score")],
                     "max_pos_diff_m": None if dx is None else round(dx, 3)})
        print(json.dumps(rows[-1]))
    print(json.dumps({"runs": len(rows), "outcomes_equal": sum(r["outcomes_equal"] for r in rows),
                      "max_pos_diff_m": max((r["max_pos_diff_m"] or 0 for r in rows), default=None)}))


if __name__ == "__main__":
    main()

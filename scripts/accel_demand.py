"""How much acceleration each baseline actually used under the native (frictionless) nuPlan plant, and for which
mu a friction circle would have bound. Reads native_run / run_pilot JSON traces only.

a_lon = ego rear-axle longitudinal accel from the state (applied accel after nuPlan's lag; for pred2plan with
perfect tracking it is the planned accel). a_lat = v * yaw_rate, yaw rate from heading (or xy) differences; set to 0 below 1 m/s.

    python3 scripts/accel_demand.py out/dev_v1.0
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

G = 9.81
MUS = [0.9, 0.7, 0.5, 0.35, 0.2]


def series(r):
    tr = r["trace"]
    if "h" in tr[0]:
        h = np.unwrap([t["h"] for t in tr])
        v = np.array([t["v"] for t in tr])
        a = np.array([t["a"] for t in tr])
    else:
        x = np.array([t["ego_x"] for t in tr])
        y = np.array([t["ego_y"] for t in tr])
        h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        v = np.array([t["ego_v"] for t in tr])
        a = np.array([t["ego_a"] for t in tr])
    if "ego_h" in tr[0]:                       # recorded state heading (pilot runs from 2026-11-15 on).
        h = np.unwrap([t["ego_h"] for t in tr])  # not the state yaw rate: perfect tracking leaves it at 0
    yaw = np.gradient(h, 0.1)
    alat = np.where(v > 1.0, v * yaw, 0.0)   # heading from xy is meaningless near standstill
    return a, alat


def summarize(name, r):
    a, alat = series(r)
    tot = np.hypot(a, alat)
    row = {"run": name, "steps": len(a), "a_lon_min": round(float(a.min()), 2), "a_lon_max": round(float(a.max()), 2),
           "a_lat_absmax": round(float(np.abs(alat).max()), 2), "a_tot_p99": round(float(np.percentile(tot, 99)), 2),
           "a_tot_max": round(float(tot.max()), 2)}
    for mu in MUS:
        row[f"steps>mu{mu}"] = int((tot > mu * G).sum())
    return row


def main():
    d = Path(sys.argv[1])
    rows = []
    for f in sorted((d / "native").glob("*.json")):
        rows.append(summarize(f"native/{f.stem}", json.loads(f.read_text())))
    for sub in ["pilot_p2p", "pilot_pcd"]:
        for f in sorted((d / sub).glob("*_gap*_delay*.json")):
            r = json.loads(f.read_text())
            if r["outcome"]["status"] == "ok":
                rows.append(summarize(f"{sub}/{f.stem}", r))
    keys = list(rows[0].keys())
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")
    (d / "accel_demand.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

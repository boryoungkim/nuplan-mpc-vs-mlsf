"""v3.0.1 identity check, planner-free: replay the scripted S2 / S3 vehicles of finished v3 runs from the ego trajectory
recorded in each run, with the v3 and the v301 adjacent-lane geometry.

  replay_v3_matches_record   the v3 replay reproduces the recorded event_trace (validates the replay)
  v301_identical             the v301 replay equals the v3 replay at every step (the fix does not touch this run)
  first_diff_t               first time the two differ (None if identical)

Reads run files only for their ego trace, event_trace and condition; outcomes are not read.
"""
import argparse
import glob
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint  # noqa: E402

from formal_run_v3 import EVENT_LEVELS, VEH, build_event_v3, load_scenario, manifest_entry  # noqa: E402

DT = 0.1


@lru_cache(maxsize=4)
def scenario(token):
    return load_scenario(token)


def ego_at(row, t_us):
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(row["x"], row["y"], row["h"]), rear_axle_velocity_2d=StateVector2D(row["v"], 0.0),
        rear_axle_acceleration_2d=StateVector2D(row["a"], 0.0), tire_steering_angle=0.0,
        time_point=TimePoint(int(t_us)), vehicle_parameters=VEH)


def replay(sc, cond, side, trace, n, policy):
    ev, _ = build_event_v3(sc, cond["event"], cond["level"], side, None, EVENT_LEVELS, adj_policy=policy)
    for k in range(n):       # the simulation steps with the log's own time deltas (not exactly 0.1 s)
        t_k, t_k1 = sc.get_time_point(k), sc.get_time_point(k + 1)
        ev.step(ego_at(trace[k], t_k.time_us), (t_k1 - t_k).time_s)
    return [{key: (list(v) if isinstance(v, tuple) else v) for key, v in row.items()} for row in ev.trace], ev


def close(a, b, tol=0.0101):
    if a.keys() != b.keys():
        return False
    for k in a:
        if k == "t":
            if abs(a[k] - b[k]) > 1e-6:
                return False
        elif any(abs(x - y) > tol for x, y in zip(a[k], b[k])):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with v3 vuln_search run files")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.runs, "*_S[23]L*.json")) if not f.endswith(".pre.json"))
    files.sort(key=lambda f: json.load(open(f))["token"])
    rows = []
    for f in files:
        d = json.load(open(f))
        rec, trace = d.get("event_trace") or [], d.get("trace") or []
        if not rec:
            rows.append({"run": os.path.basename(f), "skip": "no event_trace"})
            continue
        sc = scenario(d["token"])
        side = manifest_entry(a.manifest, d["token"])["side"]
        n = len(rec)
        r3, _ = replay(sc, d["condition"], side, trace, n, "v3")
        r1, ev1 = replay(sc, d["condition"], side, trace, n, "v301")
        match = all(close(x, y) for x, y in zip(r3, rec)) and len(r3) == len(rec)
        diff = next((x["t"] for x, y in zip(r3, r1) if x != y), None)
        rows.append({"run": os.path.basename(f), "token": d["token"].split(":")[1], "event": d["condition"]["event"],
                     "level": d["condition"]["level"], "replay_v3_matches_record": match,
                     "v301_identical": diff is None, "first_diff_t": diff,
                     "adj_clamp_first_t": ev1.rec.get("adj_clamp_first_t")})
        print(json.dumps(rows[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

"""v3.0.1 planner-free event-geometry classification (no planner, no metric, no run result is read).

For every manifest entry and every S2 / S3 level, with the v301 adjacent-lane valid interval [lo, hi]
(envctl/events_v3.py adjacent_valid_interval, around the ego front position at t = 0):

  critical stretch  the s-range of the vehicle centre while the event itself happens
    S2  [s0, s0 + v0 * 2 * t_nom],  t_nom = gap0_extra / rel_v + t_lc  (nominal trigger with the ego at its t = 0 speed,
        plus the lane change; factor 2 covers a slower ego, which delays the trigger)
    S3  [s_r, s_r + v_A * (t_lc + dt)],  s_r = max(A.s0, B.s - LEN - v_A * ttc_reveal)  (A's cut-out; A's motion does
        not depend on the ego)
  reach             the farthest centre position in 20 s: S2 s0 + v0 * 20 (the vehicle never speeds up), S3 A.s0 + v_A * 20

  class
    exclude    the critical stretch is not inside [lo, hi] (or the adjacent lane is invalid at the ego): the event cannot
               be staged on this log; the (log, event, level) is removed from every cell, for both planners
    rerun      critical stretch inside, reach beyond [lo, hi]: v3 and v301 can differ after the event; all runs of the
               (log, event, level) are rerun with v301, both planners, every environment
    unchanged  reach inside [lo, hi]: v3 and v301 are bit-identical for any ego motion; the v3 runs are kept

Report only (not used by the class): where the expert ego path leaves the ego lane path (|d| > 1.5 m), relative to
the ego start, for the second issue in the incident note.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from envctl.events_v3 import LEN  # noqa: E402
from formal_run_v3 import EVENT_LEVELS, build_event_v3, load_scenario  # noqa: E402

DT, T_RUN, FACTOR_S2 = 0.1, 20.0, 2.0


def classify(ev, kind):
    lo, hi = ev._adj_iv
    if kind == "S2":
        C = ev.vehs[0]
        t_nom = ev.p["gap0_extra_m"] / ev.p["rel_v_mps"] + ev.p["t_lc_s"]
        crit = (C.s0, C.s0 + C.v0 * FACTOR_S2 * t_nom)
        reach = C.s0 + C.v0 * T_RUN
    else:
        A, B = ev.vehs
        s_r = max(A.s0, B.s0 - LEN - A.v0 * ev.p["ttc_reveal_s"])
        crit = (s_r, s_r + A.v0 * (ev.p["t_lc_s"] + DT))
        reach = A.s0 + A.v0 * T_RUN
    if crit[0] < lo or crit[1] > hi:
        cls = "exclude"
    elif reach > hi:
        cls = "rerun"
    else:
        cls = "unchanged"
    return {"class": cls, "valid": [round(lo, 1), round(hi, 1)], "critical": [round(crit[0], 1), round(crit[1], 1)],
            "reach": round(reach, 1)}


def expert_departure(sc, lane):
    s0 = None
    for i in range(sc.get_number_of_iterations()):
        c = sc.get_ego_state_at_iteration(i).center
        s, d = lane.project(c.x, c.y)
        s0 = s if s0 is None else s0
        if abs(d) > 1.5:
            return {"t_s": round(i * DT, 1), "ahead_of_ego_start_m": round(s - s0, 1)}
    return None


def one(entry):
    sc = load_scenario(f"{entry['log']}:{entry['token']}")
    row = {"log": entry["log"], "token": entry["token"], "side": entry["side"]}
    lane = None
    for kind in ("S2", "S3"):
        for lv in ("L1", "L2"):
            try:
                ev, _ = build_event_v3(sc, kind, lv, entry["side"], None, EVENT_LEVELS, adj_policy="v301")
            except ValueError as e:
                row[f"{kind}{lv}"] = {"class": "exclude", "reason": str(e)}
                continue
            lane = ev.lane
            row[f"{kind}{lv}"] = classify(ev, kind)
    if lane is None:
        ev, _ = build_event_v3(sc, "S1", "L1", entry["side"], None, EVENT_LEVELS)
        lane = ev.lane
    row["report_expert_leaves_lane_path"] = expert_departure(sc, lane)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    rows = []
    for e in man["entries"]:
        rows.append(one(e))
        print(json.dumps({k: (v["class"] if isinstance(v, dict) and "class" in v else v) for k, v in rows[-1].items()
                          if k != "log"}), flush=True)
    summary = {}
    for k in ("S2L1", "S2L2", "S3L1", "S3L2"):
        summary[k] = {c: sum(1 for r in rows if r[k]["class"] == c) for c in ("unchanged", "rerun", "exclude")}
    out = {"rule": "scripts/event_geometry_v301.py docstring", "manifest": a.manifest,
           "constants": {"dt": DT, "t_run_s": T_RUN, "factor_s2": FACTOR_S2},
           "summary": summary, "entries": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

"""Apply selection_rule_v0.json to the nuPlan mini split (scene properties only, no planner runs).

    NUPLAN_VERSION=nuplan-v1.0 ../.venv/bin/python ../scripts/select_scenarios.py --out ../out/selection_v0_<ver>.json
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType  # noqa: E402
from nuplan.common.maps.maps_datatypes import SemanticMapLayer  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from envctl.events import LanePath, lanes_from_nuplan_map  # noqa: E402
from envctl.nuplan_data import data_dirs, load_scenarios  # noqa: E402

RULE = ROOT / "selection_rule_v0.json"


def check(sc):
    e = sc.initial_ego_state
    v = e.dynamic_car_state.speed
    if v < 8.0:
        return None, f"speed {v:.1f} < 8"
    pt = Point2D(e.center.x, e.center.y)
    lane = sc.map_api.get_one_map_object(pt, SemanticMapLayer.LANE)
    if lane is None:
        return None, "ego not on LANE"
    left, right = lane.adjacent_edges
    side, adj = ("left", left) if left is not None else ("right", right)
    if adj is None:
        return None, "no adjacent lane"
    poly = adj.polygon
    for o in sc.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE):
        if math.hypot(o.center.x - e.center.x, o.center.y - e.center.y) <= 30.0 and poly.contains(Point(o.center.x, o.center.y)):
            return None, "vehicle in adjacent lane within 30 m"
    try:
        ego_xy, adj_xy, _, _ = lanes_from_nuplan_map(sc.map_api, e, side, ahead_m=150.0, behind_m=60.0)
    except Exception as ex:  # noqa: BLE001
        return None, f"lane chain failed: {type(ex).__name__}"
    ego_path, adj_path = LanePath(ego_xy), LanePath(adj_xy)
    s_e, _ = ego_path.project(e.center.x, e.center.y)
    s_a, _ = adj_path.project(e.center.x, e.center.y)
    if ego_path.length - s_e < 150.0 or adj_path.length - s_a < 150.0:
        return None, "lane chain < 150 m ahead"
    # geometry sanity of the chained centre lines (no backtracking, plausible lane offset)
    from envctl.events import lateral_offset_profile
    dh = [abs(math.remainder(h2 - h1, 2 * math.pi)) for h1, h2 in zip(ego_path.heading_seg[:-1], ego_path.heading_seg[1:])]
    sg, dg = lateral_offset_profile(ego_path, adj_xy)
    win = (sg > s_e - 20) & (sg < s_e + 150)
    geom = {"max_heading_jump_rad": round(max(dh), 3) if dh else 0.0,
            "adj_offset_m_median": round(float(np.median(dg[win])), 2) if win.any() else None,
            "adj_offset_m_range": [round(float(dg[win].min()), 2), round(float(dg[win].max()), 2)] if win.any() else None}
    if geom["max_heading_jump_rad"] > 0.5 or geom["adj_offset_m_median"] is None or not 2.5 <= abs(geom["adj_offset_m_median"]) <= 5.0:
        return None, "lane geometry check failed"
    return {"side": side, "ego_lane": lane.id, "adj_lane": adj.id, "ego_v0": round(v, 2),
            "ahead_m": [round(ego_path.length - s_e, 1), round(adj_path.length - s_a, 1)], "geometry": geom}, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rule = json.loads(RULE.read_text())
    scs = sorted(load_scenarios(), key=lambda s: (s.log_name, s.token))
    reasons, picked, used_logs = Counter(), [], set()
    for sc in scs:
        if sc.log_name in used_logs:
            continue
        info, why = check(sc)
        reasons[why if info is None else "ok"] += 1
        if info is not None:
            picked.append({"token": f"{sc.log_name}:{sc.token}", "type": sc.scenario_type,
                           "map": sc.map_api.map_name, **info})
            used_logs.add(sc.log_name)
            if len(picked) >= rule["take"]["native_reproduction"]:
                break
    ver, split = data_dirs()[3:5]
    out = {"rule_id": rule["rule_id"], "rule_sha256": hashlib.sha256(RULE.read_bytes()).hexdigest(),
           "data": {"version": ver, "split": split}, "scenarios_total": len(scs),
           "checked_reasons": dict(reasons), "picked": picked}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Load scenarios from nuPlan DB file(s) with the official devkit and report what planners depend on:
route roadblocks, mission goal, expert goal, traffic lights, tracked objects, ego state. Read-only.

    ../.venv/bin/python ../scripts/probe_nuplan_db.py <db or dir> [max_scenarios]
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

src = Path(sys.argv[1])
n_max = int(sys.argv[2]) if len(sys.argv) > 2 else 20
dbs = [str(src)] if src.is_file() else sorted(str(p) for p in src.glob("*.db"))
b = NuPlanScenarioBuilder(data_root=str(src if src.is_dir() else src.parent),
                          map_root=os.environ.get("NUPLAN_MAPS_ROOT", "/data/jadebr/nuplan/dataset/maps"),
                          sensor_root=None, db_files=dbs, map_version="nuplan-maps-v1.0", verbose=False)
f = ScenarioFilter(scenario_types=None, scenario_tokens=None, log_names=None, map_names=None,
                   num_scenarios_per_type=None, limit_total_scenarios=n_max, timestamp_threshold_s=15.0,
                   ego_displacement_minimum_m=None, expand_scenarios=False, remove_invalid_goals=True, shuffle=False)
scs = b.get_scenarios(f, Sequential())
out = {"dbs": len(dbs), "scenarios_loaded": len(scs), "types": Counter(s.scenario_type for s in scs).most_common(), "rows": []}
for s in scs:
    r = {"token": s.token, "log": s.log_name, "type": s.scenario_type, "map": s.map_api.map_name}
    try:
        rb = s.get_route_roadblock_ids()
        r["route_roadblocks"] = len(rb)
        found = sum(1 for i in rb if s.map_api.get_map_object(i, SemanticMapLayer.ROADBLOCK)
                    or s.map_api.get_map_object(i, SemanticMapLayer.ROADBLOCK_CONNECTOR))
        r["route_roadblocks_in_map"] = found
    except Exception as e:  # noqa: BLE001
        r["route_error"] = f"{type(e).__name__}: {e}"[:200]
    for k, fn in [("mission_goal", s.get_mission_goal), ("expert_goal", s.get_expert_goal_state)]:
        try:
            g = fn()
            r[k] = None if g is None else [round(g.x, 1), round(g.y, 1)]
        except Exception as e:  # noqa: BLE001
            r[k] = f"ERR {type(e).__name__}"
    e0 = s.initial_ego_state
    r["ego_v0"] = round(e0.dynamic_car_state.speed, 2)
    r["iterations"] = s.get_number_of_iterations()
    r["n_tracked_t0"] = len(s.initial_tracked_objects.tracked_objects)
    try:
        r["n_tl_t0"] = len(list(s.get_traffic_light_status_at_iteration(0)))
    except Exception as e:  # noqa: BLE001
        r["n_tl_t0"] = f"ERR {type(e).__name__}"
    out["rows"].append(r)
print(json.dumps(out, indent=1))

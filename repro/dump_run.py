"""Run one simulation with the unchanged runner and also save the full simulation history and the map around it (GIFs).

    .venv/bin/python repro/dump_run.py --dump <scene.json> --script <scripts/formal_run_v3.py | mpc_plus/dev_variant.py> \
        <runner arguments>

The runner is not edited. formal_run_v3.Simulation is wrapped only to keep a handle on the simulation object. After the
run two files are written next to <scene.json>:
  <scene.json>  every 0.1 s: ego rear-axle and centre pose, speed, accel; every tracked object within RADIUS m of the
                ego centre (token, type, centre, heading, size, velocity). Event vehicles (envctl/events_v3.py) have
                tokens starting with "event_". This is nuPlan's simulation history (true state, not the delayed
                planner input).
  map.json      lanes and lane connectors (polygon, centre line, in_route), intersections and crosswalks within the
                ego's travelled area + MARGIN m, from the nuPlan map.
"""
import json
import math
import runpy
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "scripts"), str(R)]
RADIUS = 120.0
MARGIN = 60.0

argv = sys.argv[1:]
i = argv.index("--dump")
dump = Path(argv[i + 1])
del argv[i:i + 2]
i = argv.index("--script")
script = Path(argv[i + 1])
del argv[i:i + 2]

import formal_run_v3 as fr  # noqa: E402

CAP = []


class CapturingSimulation(fr.Simulation):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        CAP.append(self)


fr.Simulation = CapturingSimulation
sys.argv = [str(script)] + argv
if script.name == "dev_variant.py":
    runpy.run_path(str(script), run_name="dev_variant")
else:
    fr.main()

sim = CAP[-1]
hist = sim.history.data
vp = hist[0].ego_state.car_footprint.vehicle_parameters
r3 = lambda x: round(float(x), 3)  # noqa: E731
ego, objs = [], []
for k, s in enumerate(hist):
    e = s.ego_state
    c = e.center
    ego.append({"i": k, "t": round(k * 0.1, 1), "rear_x": r3(e.rear_axle.x), "rear_y": r3(e.rear_axle.y),
                "x": r3(c.x), "y": r3(c.y), "heading": round(c.heading, 5), "v": r3(e.dynamic_car_state.speed),
                "a": r3(e.dynamic_car_state.rear_axle_acceleration_2d.x)})
    row = []
    for o in s.observation.tracked_objects.tracked_objects:
        oc = o.center
        if math.hypot(oc.x - c.x, oc.y - c.y) > RADIUS:
            continue
        vel = getattr(o, "velocity", None)
        row.append({"token": o.track_token, "type": o.tracked_object_type.name, "event": o.track_token.startswith("event_"),
                    "x": r3(oc.x), "y": r3(oc.y), "heading": round(oc.heading, 5), "length": r3(o.box.length),
                    "width": r3(o.box.width), "vx": r3(vel.x) if vel is not None else 0.0,
                    "vy": r3(vel.y) if vel is not None else 0.0})
    objs.append({"i": k, "t": round(k * 0.1, 1), "objects": row})
dump.parent.mkdir(parents=True, exist_ok=True)
dump.write_text(json.dumps({
    "note": "map frame coordinates (m). ego x/y = vehicle centre; rear_x/rear_y = rear axle (the run JSON trace uses the "
            "rear axle). objects within %.0f m of the ego centre. event=true: scripted event vehicle." % RADIUS,
    "dt": 0.1, "n_steps": len(hist),
    "ego_size": {"length": vp.length, "width": vp.width, "rear_axle_to_center": vp.rear_axle_to_center},
    "ego": ego, "objects": objs}, ensure_ascii=False))
print("dump", dump, len(hist), "steps")

# ---- map around the travelled area (same for every planner of a scene up to the radius; each run writes its own)
from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L  # noqa: E402

sc = sim.scenario
m = sc.map_api
route = list(sc.get_route_roadblock_ids())
x0, y0 = ego[0]["x"], ego[0]["y"]
rad = max(math.hypot(q["x"] - x0, q["y"] - y0) for q in ego) + MARGIN
found = m.get_proximal_map_objects(Point2D(x0, y0), rad, [L.LANE, L.LANE_CONNECTOR, L.INTERSECTION, L.CROSSWALK])


def xy(path):
    return [[round(p.x, 3), round(p.y, 3)] for p in path]


def poly(o):
    return [[round(a, 3), round(b, 3)] for a, b in o.polygon.exterior.coords]


lanes = [{"id": o.id, "layer": name, "roadblock_id": o.get_roadblock_id(), "in_route": o.get_roadblock_id() in route,
          "centerline": xy(o.baseline_path.discrete_path), "polygon": poly(o)}
         for layer, name in ((L.LANE, "lane"), (L.LANE_CONNECTOR, "lane_connector")) for o in found[layer]]
(dump.parent / f"{dump.name.split('.')[0]}.map.json").write_text(json.dumps({
    "note": "map frame coordinates (m). in_route = the lane's roadblock is on the scenario route.",
    "center": [x0, y0], "radius_m": round(rad, 1), "lanes": lanes,
    "intersections": [poly(o) for o in found[L.INTERSECTION]], "crosswalks": [poly(o) for o in found[L.CROSSWALK]]}))
print("map", len(lanes), "lanes/connectors")

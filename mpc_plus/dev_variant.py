"""Development run of an MPC+ variant (not a registered run): scripts/formal_run_v3.py in dev mode with the pred2plan
planner changed by mpc_plus/patches.py. Usage: same arguments as formal_run_v3.py plus --variant name[,name...]
(--planner must be p2p_mpcc). The pred2plan cache tag gets the variant name so parallel variants never share a cache."""
import json
import os
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "scripts"), str(R)]

args = sys.argv[1:]
variant = []
if "--variant" in args:
    i = args.index("--variant")
    variant = [x for x in args[i + 1].split(",") if x]
    args = args[:i] + args[i + 2:]

import formal_run_v3 as fr  # noqa: E402
import run_pilot  # noqa: E402
from mpc_plus import patches  # noqa: E402

_build = run_pilot.build_planner


def build(name, scenario, cache_tag="native", solver_policy="official"):
    tag = f"{cache_tag}_mp_{'+'.join(variant) or 'none'}"
    planner, tracker, versions = _build(name, scenario, cache_tag=tag, solver_policy=solver_policy)
    if name == "p2p_mpcc":
        versions = dict(versions, mpc_plus_variant=patches.apply(planner, variant))
        if os.environ.get("MPC_PLUS_TRAJ_PROBE"):
            install_traj_probe()
        if os.environ.get("MPC_PLUS_OBS_PROBE"):
            from mpc_plus import probe_obs
            probe_obs.install(planner)
    return planner, tracker, versions


fr.build_planner = build

def install_traj_probe():
    """dev probe (MPC_PLUS_TRAJ_PROBE=<file>): per step, ego signed speed, solver flags and the first output-trajectory
    states (ego frame)"""
    import math
    import simulation.modular_planner as mp
    _cpt = mp.ModularPlanner.compute_planner_trajectory
    _probe = open(os.environ["MPC_PLUS_TRAJ_PROBE"], "a")

    def cpt(self, current_input):
        traj = _cpt(self, current_input)
        ego = current_input.history.current_state[0]
        x0, y0, h0 = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading
        st = traj.get_sampled_trajectory()[:12]
        rel = [round((s.rear_axle.x - x0) * math.cos(h0) + (s.rear_axle.y - y0) * math.sin(h0), 3) for s in st]
        pl = self.planner
        _probe.write(json.dumps({"t": ego.time_point.time_us, "v_signed": ego.dynamic_car_state.rear_axle_velocity_2d.x,
                                 "speed": ego.dynamic_car_state.speed, "fail_streak": getattr(pl, "_fail_streak", None),
                                 "emergency": getattr(pl, "_emergency_mode", None), "traj_lon": rel,
                                 "traj_v": [round(s.dynamic_car_state.rear_axle_velocity_2d.x, 3) for s in st]}) + "\n")
        _probe.flush()
        return traj
    mp.ModularPlanner.compute_planner_trajectory = cpt


sys.argv = ["formal_run_v3.py"] + args
fr.main()

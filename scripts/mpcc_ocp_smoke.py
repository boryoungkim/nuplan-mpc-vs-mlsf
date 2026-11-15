"""pred2plan SCMPCC (official `planner=mpcc` core) standalone OCP smoke test.

No nuPlan data. Synthetic straight reference path, constant-velocity obstacles built with
pred2plan's own Obstacle class. This checks that the official optimisation core builds and
solves on this machine and how long it takes. It is a functional test, not a planner result.

Run from nuplan_poc/build (SCMPCC writes its generated C code / .so into the CWD):
    cd nuplan_poc/build && ../.venv/bin/python ../scripts/mpcc_ocp_smoke.py
"""
import json
import os
import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
P2P = ROOT / "third_party" / "pred2plan"
sys.path.insert(0, str(P2P))

from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint  # noqa: E402
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType  # noqa: E402
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration  # noqa: E402

from planner.planning_model.SCMPCC import SCMPCC  # noqa: E402
from planner.planning_utils.obstacles import Obstacle  # noqa: E402


def hsl_available(solver_name: str) -> dict:
    x = ca.SX.sym("x")
    nlp = {"x": x, "f": (x - 1) ** 2}
    try:
        s = ca.nlpsol("t", "ipopt", nlp, {"ipopt.linear_solver": solver_name, "ipopt.print_level": 0,
                                         "print_time": 0})
        s(x0=0)
        st = s.stats()
        return {"solver": solver_name, "success": bool(st["success"]), "status": st["return_status"]}
    except Exception as e:  # noqa: BLE001
        return {"solver": solver_name, "success": False, "status": f"{type(e).__name__}: {e}"[:300]}


def make_cfg(linear_solver: str):
    cfg = OmegaConf.load(P2P / "configs/planner/mpcc.yaml")["modular_planner"]["planner"]
    cfg = OmegaConf.to_container(cfg, resolve=True)
    cfg.pop("_target_")
    cfg.pop("_convert_")
    cfg["solver"]["ipopt.linear_solver"] = linear_solver
    if linear_solver != "ma57":
        cfg["solver"].pop("ipopt.ma57_pre_alloc", None)
    cfg["solver"]["ipopt.print_level"] = 0
    return cfg


def straight_path(M, s_final):
    s = np.linspace(0, s_final, M)
    return np.stack([s, np.zeros_like(s), np.zeros_like(s)]).T


def dummy(S, N, dt):
    o = Obstacle(x=-1000, y=-1000, psi=0, l=6, w=2, v=0, obj_num="dummy", obj_type=TrackedObjectType.VEHICLE,
                 S=S, is_dummy=True)
    o.prediction(N, dt)
    return o


def cv_obstacle(x, y, v, S, N, dt, oid):
    o = Obstacle(x=x, y=y, psi=0.0, l=4.8, w=2.0, v=v, obj_num=oid, obj_type=TrackedObjectType.VEHICLE, S=S)
    o.v_hist = np.full(21, v)  # moving: use pred2plan's CV branch of Obstacle.prediction
    o.prediction(N, dt)
    return o


def ego_state(x, v):
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(x, 0.0, 0.0), rear_axle_velocity_2d=StateVector2D(v, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0), tire_steering_angle=0.0,
        time_point=TimePoint(0), vehicle_parameters=get_pacifica_parameters())


def _bumper_gap(lead, x_full, N, dt):
    """Longitudinal bumper gap over nodes where the ego rear axle is laterally within 1.75 m of the lead."""
    veh = get_pacifica_parameters()
    front = veh.front_length  # rear axle -> front bumper
    xl = lead[0] + lead[1] * dt * np.arange(N)
    same = np.abs(x_full[:N, 1]) < 1.75
    if not same.any():
        return None
    return float(np.min((xl - 4.8 / 2 - (x_full[:N, 0] + front))[same]))


def run_case(mpc, name, v0, lead, n_repeat=5):
    S, N, dt = mpc.S, mpc.N, mpc.dt
    path = straight_path(mpc.M, mpc.s_final)
    wl = np.full(mpc.M, 1.75 + 3.5)  # ego lane + one lane on the left
    wr = np.full(mpc.M, 1.75)
    hard = [] if lead is None else [cv_obstacle(lead[0], 0.0, lead[1], S, N, dt, "lead")]
    hard += [dummy(S, N, dt) for _ in range(mpc.num_hard_obs - len(hard))]
    soft = [dummy(S, N, dt) for _ in range(mpc.num_soft_obs)]
    mpc.x_opt, mpc.u_opt = None, None  # cold start
    rows = []
    for k in range(n_repeat):
        x0 = np.array([0.0, 0.0, 0.0, v0, 0.0, 0.0, 0.0]).reshape(-1, 1)
        t0 = time.perf_counter()
        traj, u_full, x_full, success, cost = mpc.solve(
            x0=x0, xref=np.zeros((7, 1)), hard_obs=hard, soft_obs=soft, path=path, wl=wl, wr=wr,
            vmax=13.0, ego_state=ego_state(0.0, v0), iteration=SimulationIteration(TimePoint(0), k + 3))
        ms = (time.perf_counter() - t0) * 1e3
        st = mpc.solver.stats()
        rows.append({"repeat": k, "warm": k > 0, "success": bool(success), "status": st["return_status"],
                     "iter": int(st["iter_count"]), "wall_ms": round(ms, 1),
                     "a_1s": float(x_full[10, 4]), "v_5s": float(x_full[min(50, len(x_full) - 1), 3]),
                     "y_max_m": float(np.max(x_full[:N, 1])), "y_min_m": float(np.min(x_full[:N, 1])),
                     "min_gap_m": None if lead is None else float(np.min(
                         lead[0] + lead[1] * dt * np.arange(N) - x_full[:N, 0])),
                     "min_bumper_gap_same_lane_m": None if lead is None else _bumper_gap(lead, x_full, N, dt)})
    return {"case": name, "v0": v0, "lead": lead, "rows": rows}


def main():
    out = {"hsl_check": [hsl_available("ma57"), hsl_available("mumps")], "casadi": ca.__version__}
    ls = "ma57" if out["hsl_check"][0]["success"] else "mumps"
    out["linear_solver_used"] = ls
    t0 = time.perf_counter()
    mpc = SCMPCC(**make_cfg(ls))
    out["build_s"] = round(time.perf_counter() - t0, 1)
    out["N"], out["dt"], out["S"] = mpc.N, mpc.dt, mpc.S
    out["cases"] = [
        run_case(mpc, "free_road", 10.0, None),
        run_case(mpc, "lead_cv_30m_5mps", 10.0, (30.0, 5.0)),
        run_case(mpc, "lead_cv_15m_5mps", 10.0, (15.0, 5.0)),
        # 15.0 m puts the rear axle of the constant-speed warm start exactly on the obstacle centre at
        # t = 3.0 s (10 t = 15 + 5 t); this case moves the obstacle by 0.37 m to separate an exact-coincidence
        # numerical singularity from the close-following behaviour itself.
        run_case(mpc, "lead_cv_15.37m_5mps", 10.0, (15.37, 5.0)),
        run_case(mpc, "lead_cv_10.37m_5mps", 10.0, (10.37, 5.0)),
    ]
    dst = ROOT / "out" / "mpcc_ocp_smoke.json"
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()

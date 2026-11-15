"""Native (no environment intervention) closed-loop run of one baseline on one nuPlan scenario.

Official controller per stack unless --controller is given:
    p2p_mpcc     -> PerfectTrackingController (pred2plan configs/simulator/defaults.yaml)
    pcd          -> TwoStageController(ActionReplayTracker, KinematicBicycleModel)  (pc_diffuser.sh)
    pcd_cbf_off  -> TwoStageController(LQRTracker, KinematicBicycleModel)            (vanilla.sh)
Observation: TracksObservation (log replay, closed_loop_nonreactive_agents) or IDMAgents (--reactive).

    NUPLAN_VERSION=nuplan-v1.0 ../.venv/bin/python ../scripts/native_run.py --planner p2p_mpcc \
        --token <log>:<token> --steps 30 --out ../out/native/<name>.json
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController  # noqa: E402
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController  # noqa: E402
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation  # noqa: E402
from nuplan.planning.simulation.simulation import Simulation  # noqa: E402
from nuplan.planning.simulation.simulation_setup import SimulationSetup  # noqa: E402
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (  # noqa: E402
    StepSimulationTimeController,
)

from envctl.nuplan_data import data_dirs, load_scenario  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from run_pilot import VEH, build_planner, lqr  # noqa: E402


class StepLimit(StepSimulationTimeController):
    def __init__(self, scenario, n):
        super().__init__(scenario)
        self._n = n

    def reached_end(self):
        return super().reached_end() or self.current_iteration_index >= self._n


def wrap_mpcc_status(planner, log):
    """Record SCMPCC solver status per call (ModularPlanner discards it)."""
    mpc = planner.planner
    orig = mpc.solve

    def solve(*a, **k):
        t0 = time.perf_counter()
        out = orig(*a, **k)
        st = mpc.solver.stats()
        log.append({"success": bool(out[3]), "status": st["return_status"], "iter": int(st["iter_count"]),
                    "solve_ms": (time.perf_counter() - t0) * 1e3, "fail_streak": mpc._fail_streak,
                    "emergency": bool(mpc._emergency_mode)})
        return out
    mpc.solve = solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True, choices=["p2p_mpcc", "pcd", "pcd_cbf_off"])
    ap.add_argument("--token", required=True)
    ap.add_argument("--steps", type=int, default=100000, help="cap on iterations; default = whole scenario")
    ap.add_argument("--controller", choices=["official", "two_stage"], default="official")
    ap.add_argument("--reactive", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--envctl-off", action="store_true",
                    help="insert DelayedObservationPlanner(delay 0) + ControlledKinematicBicycleModel(all OFF, recording) "
                         "for the no-op regression; default is the pure devkit KinematicBicycleModel and no wrapper")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    sc = load_scenario(a.token)
    planner, tracker, versions = build_planner(a.planner, sc)
    if a.planner == "p2p_mpcc" and a.controller == "official":
        ctrl, ctrl_name = PerfectTrackingController(sc), "PerfectTrackingController"
    else:
        tr = tracker if a.controller == "official" else lqr()
        if a.envctl_off:
            mm, mm_name = ControlledKinematicBicycleModel(VEH, record=True), "ControlledKinematicBicycleModel[all OFF]"
        else:
            from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
            mm, mm_name = KinematicBicycleModel(VEH), "KinematicBicycleModel"
        ctrl = TwoStageController(sc, tr, mm)
        ctrl_name = f"TwoStageController({type(tr).__name__}, {mm_name})"
    if a.envctl_off:
        from envctl.obs_delay import DelayedObservationPlanner
        planner = DelayedObservationPlanner(planner, delay_steps=0, native_buffer_size=22)
    if a.reactive:
        from nuplan.planning.simulation.observation.idm_agents import IDMAgents
        obs = IDMAgents(target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0,
                        decel_max=2.0, scenario=sc,
                        open_loop_detections_types=["PEDESTRIAN", "BARRIER", "CZONE_SIGN", "TRAFFIC_CONE",
                                                    "GENERIC_OBJECT"], minimum_path_length=20, radius=100)
    else:
        obs = TracksObservation(sc)
    setup = SimulationSetup(time_controller=StepLimit(sc, a.steps), observations=obs, ego_controller=ctrl,
                            scenario=sc)
    sim = Simulation(setup, simulation_history_buffer_duration=2.0)
    mpcc_log = []
    if a.planner == "p2p_mpcc":
        wrap_mpcc_status(planner.inner if a.envctl_off else planner, mpcc_log)
    planner.initialize(sim.initialize())
    wall, status, err = [], "ok", None
    try:
        while sim.is_simulation_running():
            pi = sim.get_planner_input()
            t0 = time.perf_counter()
            traj = planner.compute_trajectory(pi)
            wall.append((time.perf_counter() - t0) * 1e3)
            sim.propagate(traj)
    except Exception as e:  # noqa: BLE001
        status, err = "exception", traceback.format_exc()[-1500:]
    metrics = None
    if status == "ok" and not a.no_metrics:
        from envctl import nuplan_metrics
        try:
            metrics = nuplan_metrics.compute(sim, sc, a.planner, reactive=a.reactive, out_dir=str(ROOT / "build" / "metrics_tmp"))
        except Exception:  # noqa: BLE001
            metrics = {"error": traceback.format_exc()[-800:]}
    hist = sim.history.data
    trace = [{"i": i, "x": s.ego_state.rear_axle.x, "y": s.ego_state.rear_axle.y, "h": s.ego_state.rear_axle.heading,
              "v": s.ego_state.dynamic_car_state.speed,
              "a": s.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x} for i, s in enumerate(hist)]
    ver, split = data_dirs()[3:5]
    out = {"planner": a.planner, "controller": ctrl_name, "envctl_off_wrappers": a.envctl_off, "observation": type(obs).__name__, "token": a.token,
           "data": {"version": ver, "split": split}, "scenario_type": sc.scenario_type, "map": sc.map_api.map_name,
           "dt": sc.database_interval, "scenario_iterations": sc.get_number_of_iterations(), "steps_run": len(hist),
           "versions": versions, "status": status, "error": err,
           "planner_wall_ms": {"first": wall[0] if wall else None, "mean_after_first": float(np.mean(wall[1:])) if len(wall) > 1 else None,
                               "p95": float(np.percentile(wall, 95)) if wall else None,
                               "scope": "planner.compute_trajectory incl. pre/post-processing, prediction, MPC or model+CBF; single process"},
           "nuplan_metrics": metrics, "mpcc_solver": mpcc_log, "trace": trace}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    summ = {k: out[k] for k in ["planner", "controller", "status", "steps_run", "dt", "scenario_type"]}
    summ["wall_ms"] = out["planner_wall_ms"]
    if mpcc_log:
        summ["mpcc_success"] = f"{sum(r['success'] for r in mpcc_log)}/{len(mpcc_log)}"
        summ["mpcc_statuses"] = sorted({r["status"] for r in mpcc_log})
    summ["v_first_last"] = [round(trace[0]["v"], 2), round(trace[-1]["v"], 2)] if trace else None
    if metrics and "scenario_score" in metrics:
        summ["nuplan_score"] = round(metrics["scenario_score"], 4)
        summ["nuplan_metric_scores"] = {k: (None if v is None else round(v, 3)) for k, v in metrics["metric_scores"].items()}
    elif metrics:
        summ["nuplan_metrics_error"] = metrics.get("error", "")[-300:]
    print(json.dumps(summ, default=str))
    if err:
        print(err)


if __name__ == "__main__":
    main()

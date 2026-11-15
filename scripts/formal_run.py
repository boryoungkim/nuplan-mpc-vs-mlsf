"""Registered run: one planner x one scenario x one condition x seed x rep per process (D10).

    OMP_NUM_THREADS=4 NUPLAN_VERSION=nuplan-v1.1 ../.venv/bin/python scripts/formal_run.py \
        --protocol-stage vuln_search --registration protocol/prereg_v1.json --planner p2p_mpcc \
        --token <log>:<token> --condition '<json cell>' --seed 0 --rep 0 --out out/formal_v1/...json

Without --protocol-stage it is a development run (dev-exposed tokens only by convention; --steps allowed) and records
"development (no protocol check)" instead of a protocol manifest.

Condition (one registered cell, every key required):
    event            "none" (S6, no event) | "S2_cutin"
    trigger_gap_m    null | bumper gap at which the cut-in lane change starts [m] (S2 only)
    mu               null (no friction limit) | friction coefficient of the ego friction circle
    obs_delay_steps  added observation delay of other agents [0.1 s steps]
    actuation        "native"        nuPlan bicycle as is (no dead time, accel lag 0.2 s)
                     "dead1_tau0.3"  1 step (0.1 s) command dead time, accel lag 0.3 s (Design Doc upper bound)
    controller       "native"  official ego controller and solver settings of each stack:
                               MPC = PerfectTrackingController, Ipopt max_wall_time 30 s (official pred2plan);
                               PC-Diffuser = TwoStageController(ActionReplayTracker, bicycle) (official pc_diffuser.sh)
                     "common"  comparison setting (D2/A1, D8/A9): MPC = first-control replay through the common plant,
                               Ipopt iteration cap only; PC-Diffuser unchanged (action replay through the common plant)
    threads          OMP_NUM_THREADS of this process (must match the environment)
S2 event (fixed, must equal registration conditions.events.S2_cutin.fixed): target starts in the manifest entry's
adjacent lane at speed v_ego(0) - 3.0 m/s, gap0 = trigger_gap + 10 m, lane change 2.0 s, then brakes 2.0 m/s^2 for
1.5 s, then holds speed.

Outcome status: ok | planner_exception | planner_timeout (a step > 600 s) | invalid_output (non-finite / too short
trajectory) | runner_error (anything else, incl. metric failure). Planner-side statuses are failures of that planner.
"""
import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from dataclasses import asdict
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

from envctl.abnormal_stop import abnormal_stop  # noqa: E402
from envctl.events import (CutInAgent, CutInParams, EventObservation, EventScenario, LanePath,  # noqa: E402
                           check_conflicts, lanes_from_nuplan_map, lateral_offset_profile)
from envctl.nuplan_data import data_dirs, load_scenario  # noqa: E402
from envctl.obs_delay import DelayedObservationPlanner  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from native_run import StepLimit, wrap_mpcc_status  # noqa: E402
from run_pilot import VEH, build_planner  # noqa: E402

STEP_TIMEOUT_S = 600
COND_KEYS = ("event", "trigger_gap_m", "mu", "obs_delay_steps", "actuation", "controller", "threads")
ACTUATION = {"native": {"dead_time_steps": 0, "accel_tau_s": None},
             "dead1_tau0.3": {"dead_time_steps": 1, "accel_tau_s": 0.3}}
S2_FIXED = {"rel_v0_mps": -3.0, "gap0_minus_trigger_m": 10.0, "trigger": "gap", "t_lc_s": 2.0,
            "brake_decel_mps2": 2.0, "brake_duration_s": 1.5, "length_m": 4.8, "width_m": 2.0}
EGO_FRONT_M = VEH.front_length - VEH.rear_axle_to_center      # ego centre -> front bumper
EGO_REAR_M = VEH.rear_length + VEH.rear_axle_to_center


class PlannerTimeout(RuntimeError):
    pass


def _alarm(signum, frame):
    raise PlannerTimeout(f"planner step exceeded {STEP_TIMEOUT_S} s")


def s2_params(trigger_gap_m, ego_v0, side):
    f = S2_FIXED
    return CutInParams(gap0_m=trigger_gap_m + f["gap0_minus_trigger_m"], v0_mps=max(ego_v0 + f["rel_v0_mps"], 0.0),
                       trigger=f["trigger"], trigger_value=trigger_gap_m, t_lc_s=f["t_lc_s"],
                       brake_decel_mps2=f["brake_decel_mps2"], brake_duration_s=f["brake_duration_s"], side=side,
                       length_m=f["length_m"], width_m=f["width_m"])


def build_event(sc, trigger_gap_m, side):
    """Planner-free; also used by build_manifests.py for the placement check."""
    ego_xy, adj_xy, lane_id, adj_id = lanes_from_nuplan_map(sc.map_api, sc.initial_ego_state, side)
    ego_lane = LanePath(ego_xy)
    sg, dg = lateral_offset_profile(ego_lane, adj_xy)
    params = s2_params(trigger_gap_m, float(sc.initial_ego_state.dynamic_car_state.speed), side)
    agent = CutInAgent(params, ego_lane, sg, dg, ego_length_front_m=EGO_FRONT_M, ego_length_rear_m=EGO_REAR_M)
    agent.place(sc.initial_ego_state)
    agent.rec.conflict_at_t0 = check_conflicts(agent, sc.get_tracked_objects_at_iteration(0))
    return agent, ego_lane, {"ego_lane": lane_id, "adj_lane": adj_id}


def traj_valid(traj):
    st = traj.get_sampled_trajectory()
    if len(st) < 2:
        return False
    for s in st[: min(len(st), 11)]:
        vals = (s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, s.dynamic_car_state.speed)
        if not all(math.isfinite(v) for v in vals):
            return False
    return True


def manifest_entry(manifest_path, token):
    m = json.loads(Path(manifest_path).read_text())
    for e in m["entries"]:
        if f'{e["log"]}:{e["token"]}' == token:
            return e
    raise SystemExit(f"token {token} not in {manifest_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True, choices=["p2p_mpcc", "pcd"])
    ap.add_argument("--token", required=True)
    ap.add_argument("--condition", required=True, help="JSON cell with keys " + ",".join(COND_KEYS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--protocol-stage", default=None)
    ap.add_argument("--registration", default=None)
    ap.add_argument("--manifest", default=None, help="dev runs: manifest with the entry (side); formal: from registration")
    ap.add_argument("--side", default=None, help="dev runs without manifest")
    ap.add_argument("--steps", type=int, default=None, help="dev only: iteration cap")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cond = json.loads(a.condition)
    if sorted(cond) != sorted(COND_KEYS):
        raise SystemExit(f"condition keys must be exactly {COND_KEYS}")
    if cond["threads"] != os.environ.get("OMP_NUM_THREADS"):
        raise SystemExit(f"condition threads {cond['threads']} != OMP_NUM_THREADS {os.environ.get('OMP_NUM_THREADS')}")
    if cond["controller"] == "native" and (cond["mu"] is not None or cond["actuation"] != "native"
                                           or cond["obs_delay_steps"] != 0):
        raise SystemExit("controller native = official path: mu null, actuation native, no added delay")
    if (cond["event"] == "none") != (cond["trigger_gap_m"] is None):
        raise SystemExit("trigger_gap_m is set iff event is S2_cutin")
    reg = None
    pre = None
    entry = None
    if a.protocol_stage:
        if a.steps is not None:
            raise SystemExit("--steps is for development runs only")
        from protocol.check import ProtocolError, preflight
        try:
            pre = preflight(ROOT, Path(a.registration), a.protocol_stage,
                            {"planner": a.planner, "token": a.token, "condition": cond, "seed": a.seed, "rep": a.rep})
        except ProtocolError as e:
            print(str(e))
            raise SystemExit(2)
        reg = json.loads(Path(a.registration).read_text())
        fixed = reg["conditions"]["events"]["S2_cutin"]["fixed"]
        if fixed != S2_FIXED:
            raise SystemExit(f"registered S2 fixed values {fixed} != runner {S2_FIXED}")
        entry = manifest_entry(ROOT / reg["datasets"][pre["dataset"]]["manifest"], a.token)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(str(a.out) + ".pre.json").write_text(json.dumps(pre))    # lets the stage driver log a hard kill
    elif a.manifest:
        entry = manifest_entry(a.manifest, a.token)
    side = entry["side"] if entry else a.side

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sc = load_scenario(a.token)
    agent = ego_lane = None
    lanes = {}
    if cond["event"] == "S2_cutin":
        if side not in ("left", "right"):
            raise SystemExit("S2 needs the adjacent-lane side (manifest entry or --side)")
        agent, ego_lane, lanes = build_event(sc, float(cond["trigger_gap_m"]), side)
        world_sc = EventScenario(sc, agent)
        obs = EventObservation(TracksObservation(sc), agent, t0_us=sc.get_time_point(0).time_us)
    elif cond["event"] == "none":
        world_sc, obs = sc, TracksObservation(sc)
    else:
        raise SystemExit(f"unknown event {cond['event']}")

    solver_policy = "official" if cond["controller"] == "native" else "iter_only"
    # pred2plan caches its scenario conversion by scenario name; one cache dir per run avoids races between processes
    tag = (f"formal_{a.protocol_stage or 'dev'}_{a.token.split(':')[1]}_{cond['event']}_{cond['trigger_gap_m']}_"
           f"{cond['mu']}_{cond['obs_delay_steps']}_{cond['actuation']}_{cond['controller']}_s{a.seed}_r{a.rep}")
    planner, tracker, versions = build_planner(a.planner, world_sc, cache_tag=tag, solver_policy=solver_policy)
    act = ACTUATION[cond["actuation"]]
    plant = ControlledKinematicBicycleModel(VEH, mu=cond["mu"], dead_time_steps=act["dead_time_steps"],
                                            accel_tau_s=act["accel_tau_s"], record=True)
    fc = None
    if a.planner == "p2p_mpcc" and cond["controller"] == "native":
        ctrl, ctrl_name = PerfectTrackingController(world_sc), "PerfectTrackingController (official pred2plan)"
        plant = None
    elif a.planner == "p2p_mpcc":
        from envctl.fc_replay import FirstControlReplayTracker
        fc = FirstControlReplayTracker()
        ctrl = TwoStageController(world_sc, fc, plant)
        ctrl_name = "TwoStageController(FirstControlReplayTracker, ControlledKinematicBicycleModel) [A1]"
    else:
        ctrl = TwoStageController(world_sc, tracker, plant)
        ctrl_name = f"TwoStageController({type(tracker).__name__}, ControlledKinematicBicycleModel)"
    cbf = None
    if a.planner == "pcd":
        from envctl.diag import CBFLogger
        cbf = CBFLogger()
        cbf.install()
    mpcc_log = []
    if a.planner == "p2p_mpcc":
        wrap_mpcc_status(planner, mpcc_log)
    if cond["controller"] == "common":
        wplanner = DelayedObservationPlanner(planner, delay_steps=cond["obs_delay_steps"], native_buffer_size=22)
        buf_s = 2.0 + 0.1 * cond["obs_delay_steps"] + 0.05
    else:
        wplanner, buf_s = planner, 2.0
    tc = StepLimit(world_sc, a.steps if a.steps is not None else 10 ** 9)
    sim = Simulation(SimulationSetup(time_controller=tc, observations=obs, ego_controller=ctrl, scenario=world_sc),
                     simulation_history_buffer_duration=buf_s)
    wplanner.initialize(sim.initialize())
    signal.signal(signal.SIGALRM, _alarm)
    wall, status, err, step = [], "ok", None, 0
    try:
        while sim.is_simulation_running():
            pi = sim.get_planner_input()
            if cbf:
                cbf.begin_step(step)
            t0 = time.perf_counter()
            signal.alarm(STEP_TIMEOUT_S)
            try:
                traj = wplanner.compute_trajectory(pi)
            except PlannerTimeout:
                status = "planner_timeout"
                raise
            except Exception:  # noqa: BLE001
                status = "planner_exception"
                raise
            finally:
                signal.alarm(0)
            wall.append((time.perf_counter() - t0) * 1e3)
            if cbf:
                cbf.end_step()
            if not traj_valid(traj):
                status = "invalid_output"
                raise RuntimeError("invalid planner output (non-finite or < 2 states)")
            sim.propagate(traj)
            step += 1
    except Exception:  # noqa: BLE001
        status = status if status != "ok" else "runner_error"
        err = traceback.format_exc()[-1500:]
    metrics, astop = None, None
    if status == "ok":
        from envctl import nuplan_metrics
        try:
            metrics = nuplan_metrics.compute(sim, sc, a.planner, out_dir=str(ROOT / "build" / "metrics_tmp"))
            astop = abnormal_stop(sim.history, sc, EGO_FRONT_M)
        except Exception:  # noqa: BLE001
            status, err = "runner_error", "metrics: " + traceback.format_exc()[-1200:]
    hist = sim.history.data
    trace = [{"i": i, "x": s.ego_state.rear_axle.x, "y": s.ego_state.rear_axle.y, "h": s.ego_state.rear_axle.heading,
              "v": s.ego_state.dynamic_car_state.speed, "a": s.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x,
              "d": s.ego_state.tire_steering_angle} for i, s in enumerate(hist)]
    collision_t = None
    if agent is not None:
        for i, s in enumerate(hist):
            tgt = [o for o in s.observation.tracked_objects.tracked_objects if o.track_token == agent.p.track_token]
            if tgt and s.ego_state.car_footprint.geometry.intersects(tgt[0].box.geometry):
                collision_t = round(i * 0.1, 2)
                break
    ver, split = data_dirs()[3:5]
    n_at_fault = None
    if metrics and "statistics" in metrics:
        n_at_fault = metrics["statistics"].get("no_ego_at_fault_collisions", {}).get("number_of_all_at_fault_collisions")
    out = {
        "planner": a.planner, "token": a.token, "condition": cond, "seed": a.seed, "rep": a.rep,
        "data": {"version": ver, "split": split}, "manifest_entry": entry, "scenario_type": sc.scenario_type,
        "map": sc.map_api.map_name, "scenario_iterations": sc.get_number_of_iterations(), "steps_run": len(hist),
        "ego_controller": ctrl_name, "solver_policy": solver_policy if a.planner == "p2p_mpcc" else None,
        "plant": asdict(plant.cfg) if plant else "none (perfect tracking)", "history_buffer_s": buf_s,
        "observation": type(obs).__name__, "lanes": lanes,
        "protocol": pre or {"stage": "development (no protocol check)"},
        "env": {"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                "cpu_affinity": sorted(os.sched_getaffinity(0)), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "host": os.uname().nodename},
        "versions": versions,
        "outcome": {"status": status, "error": err, "n_at_fault_collisions": n_at_fault,
                    "at_fault": (n_at_fault >= 1) if n_at_fault is not None else None,
                    "event_occurred": agent.rec.triggered if agent else None,
                    "runner_contact_with_event_target_t_s": collision_t,
                    "abnormal_stop": astop["abnormal_stop"] if astop else None},
        "nuplan_metrics": metrics, "abnormal_stop": astop,
        "event_record": {k: v for k, v in asdict(agent.rec).items() if k != "trace"} if agent else None,
        "event_trace": agent.rec.trace if agent else None,
        "planner_wall_ms": {"first": wall[0] if wall else None,
                            "p50": float(np.percentile(wall, 50)) if wall else None,
                            "p95": float(np.percentile(wall, 95)) if wall else None,
                            "max": float(np.max(wall)) if wall else None, "per_step": wall,
                            "role": "report only (synchronous simulation, no deadline); hang cap 600 s per step"},
        "mpcc_solver": mpcc_log, "trace": trace,
        "plant_log": [asdict(x) for x in plant.log] if plant else None,
        "fc_replay_log": [asdict(x) for x in fc.log] if fc else None,
        "delay_log": [asdict(x) for x in wplanner.log] if isinstance(wplanner, DelayedObservationPlanner) else None,
        "cbf_log": cbf.steps if cbf else None,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, default=str))
    if pre:
        from protocol.check import record_usage
        record_usage(ROOT, Path(a.registration), pre, status, str(Path(a.out).resolve()))
    ms = (metrics or {}).get("metric_scores", {})
    print(json.dumps({"planner": a.planner, "token": a.token, "status": status, "steps": len(hist),
                      "at_fault": out["outcome"]["at_fault"], "event": out["outcome"]["event_occurred"],
                      "drivable": ms.get("drivable_area_compliance"), "progress": ms.get("ego_progress_along_expert_route"),
                      "abnormal_stop": out["outcome"]["abnormal_stop"],
                      "wall_p50_ms": out["planner_wall_ms"]["p50"]}, default=str))
    if err:
        print(err)


if __name__ == "__main__":
    main()

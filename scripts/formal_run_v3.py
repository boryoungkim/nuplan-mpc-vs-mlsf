"""v3 registered run: one planner x one scenario x one condition x seed x rep per process (D10).

Condition (one registered cell, every key required):
    event            "none" (S6 reference) | "S1" | "S2" | "S3" | "S4" | "S5"   (envctl/events_v3.py)
    level            null (event none) | "L1" | "L2"   severity level; values from the registration
                     (conditions.events_v3.<event>.<level>), which must equal EVENT_LEVELS below
    mu               null (no friction limit) | ego friction coefficient (also caps scripted-vehicle accelerations)
    obs_delay_steps  added observation delay of other agents [0.1 s steps]
    actuation        "native" | "dead1_tau0.3"
    traffic          "nonreactive" (log replay) | "reactive" (nuPlan IDM, also reacting to scripted vehicles)
    controller       "native" (official ego controller + solver settings) | "common" (MPC first-control replay +
                     Ipopt iteration cap; PC-Diffuser unchanged)
    threads          OMP_NUM_THREADS of this process
Outcome status: ok | planner_exception | planner_timeout | invalid_output | runner_error (as in v1).
Extra v3 outputs: first at-fault collision step, progress until the first at-fault collision, S3-S5 pass outcome
(collision / stuck / complete), crash_at_first_step (planner_exception before any step completed).

Planner kmpc (v4): KMPC Ver4 (kmpc_ver4/, team code, unchanged) on the MPC execution path (same as p2p_mpcc: log view,
first-control replay, solver-status log). Its settings come from the registration (baselines.kmpc.cfg) in formal runs
and from --kmpc-cfg in development runs. p2p_mpcc and pcd are unchanged.

Without --protocol-stage: development run (dev-exposed logs by convention; --steps allowed; event levels may be given
with --levels-json).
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
from envctl.events import LanePath, lanes_from_nuplan_map, lateral_offset_profile  # noqa: E402
from envctl.events_v3 import EVENTS, MultiEventObservation, MultiEventScenario, pass_outcome  # noqa: E402
from envctl.nuplan_data import data_dirs, load_scenario  # noqa: E402
from envctl.obs_delay import DelayedObservationPlanner  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from formal_run import (ACTUATION, EGO_FRONT_M, EGO_REAR_M, STEP_TIMEOUT_S, PlannerTimeout, _alarm,  # noqa: E402
                        manifest_entry, traj_valid)
from native_run import StepLimit, wrap_mpcc_status  # noqa: E402
from run_pilot import VEH, build_planner  # noqa: E402

COND_KEYS = ("event", "level", "mu", "obs_delay_steps", "actuation", "traffic", "controller", "threads")
# Severity levels (v3). Sources: protocol/v3/EVENT_PARAMS.md
#   mini = planner-free nuPlan v1.1 mini statistics (scripts/event_stats.py; mini is not used for evaluation)
#   NCAP = Euro NCAP Assisted Driving protocol v2.2 (2024) ACC performance / v1.1 (2025) safety back-up
EVENT_LEVELS = {
    "S1": {"L1": {"thw_s": 2.0, "decel": 2.0, "hold_s": 2.0, "accel": 1.0, "t_trigger_s": 2.0},   # mini THW p25, decel p95
           "L2": {"thw_s": 1.4, "decel": 4.0, "hold_s": 2.0, "accel": 1.0, "t_trigger_s": 2.0}},  # mini THW p5, NCAP CCRb
    "S2": {"L1": {"rel_v_mps": 3.5, "t_lc_s": 3.7, "ttc_end_s": 1.5, "gap0_extra_m": 10.0,          # NCAP TTC 1.5
                  "brake_decel": 2.0, "brake_s": 1.5},
           "L2": {"rel_v_mps": 3.5, "t_lc_s": 3.7, "ttc_end_s": 0.5, "gap0_extra_m": 10.0,          # NCAP back-up TTC 0.5
                  "brake_decel": 2.0, "brake_s": 1.5}},
    "S3": {"L1": {"thw_s": 2.0, "dist_b_m": 70.0, "ttc_reveal_s": 3.0, "t_lc_s": 3.7},              # NCAP cut-out TTC 3.0
           "L2": {"thw_s": 2.0, "dist_b_m": 70.0, "ttc_reveal_s": 2.0, "t_lc_s": 3.7}},             # NCAP back-up TTC 2.0
    "S4": {"L1": {"gap0_m": 45.0, "rel_v_mps": 4.0, "v_min_mps": 1.0},                              # mini deficit p75
           "L2": {"gap0_m": 45.0, "rel_v_mps": 8.0, "v_min_mps": 1.0}},                             # mini deficit p95
    "S5": {"L1": {"dist_m": 70.0}, "L2": {"dist_m": 50.0}},                                          # P-3 (50-70 m)
}


def build_event_v3(sc, event, level, side, mu=None, levels=EVENT_LEVELS, adj_policy="v3"):
    """Planner-free; also used by the v3 manifest builder for the placement check.
    mu caps the scripted vehicles' accelerations; the formal runs pass None (friction applies to the ego only, D5).
    adj_policy: adjacent-lane geometry (envctl/events_v3.py; "v3" frozen v3 behaviour, "v301" valid-interval clamp)."""
    ego0 = sc.initial_ego_state
    ego_xy, adj_xy, lane_id, adj_id = lanes_from_nuplan_map(sc.map_api, ego0, side)
    lane = LanePath(ego_xy)
    sg, dg = lateral_offset_profile(lane, adj_xy)
    ev = EVENTS[event](levels[event][level], lane, sg, dg, EGO_FRONT_M, EGO_REAR_M, mu=mu, adj_policy=adj_policy)
    ev.place(ego0)
    conflicts = ev.place_check(sc.get_tracked_objects_at_iteration(0).tracked_objects.tracked_objects)
    ev.rec["conflict_at_t0"] = conflicts
    return ev, {"ego_lane": lane_id, "adj_lane": adj_id}


KMPC_DIR = ROOT / "kmpc_ver4"


def build_kmpc(cfg, log_path):
    """KMPC Ver4 (team code in kmpc_ver4/, unchanged). Tracker: the MPC path's first-control replay (set in main)."""
    import hashlib
    import importlib.util
    if str(KMPC_DIR) not in sys.path:
        sys.path.insert(0, str(KMPC_DIR))  # for its own "from ocp / world import" (no other module has these names)
    # loaded by file: a top-level "planner" package also exists in third_party/pred2plan
    spec = importlib.util.spec_from_file_location("kmpc_ver4_planner", KMPC_DIR / "planner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    KMPCPlanner = mod.KMPCPlanner
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(KMPC_DIR.glob("*.py"))}
    return KMPCPlanner(cfg=dict(cfg), log_path=log_path), None, \
        {"planner": "KMPC Ver4 (kmpc_ver4/)", "cfg": cfg, "env_KMPC_CFG": os.environ.get("KMPC_CFG"), "sha256": sha}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True, choices=["p2p_mpcc", "pcd", "kmpc"])
    ap.add_argument("--token", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--protocol-stage", default=None)
    ap.add_argument("--registration", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--side", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--levels-json", default=None, help="dev only: event level values")
    ap.add_argument("--no-logview", action="store_true", help="dev only: regression check without envctl/log_view.py")
    ap.add_argument("--event-geometry", choices=["v3", "v301"], default=None,
                    help="dev only: adjacent-lane geometry (default v301); formal runs take it from the registration")
    ap.add_argument("--kmpc-cfg", default=None, help="dev only: KMPC settings JSON (formal runs: baselines.kmpc.cfg)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mpc_path = a.planner in ("p2p_mpcc", "kmpc")      # kmpc takes the MPC execution path (v4)
    kmpc_cfg = None
    cond = json.loads(a.condition)
    if sorted(cond) != sorted(COND_KEYS):
        raise SystemExit(f"condition keys must be exactly {COND_KEYS}")
    if cond["threads"] != os.environ.get("OMP_NUM_THREADS"):
        raise SystemExit("condition threads != OMP_NUM_THREADS")
    if cond["controller"] == "native" and (cond["mu"] is not None or cond["actuation"] != "native"
                                           or cond["obs_delay_steps"] != 0):
        raise SystemExit("controller native = official path: mu null, actuation native, no added delay")
    if (cond["event"] == "none") != (cond["level"] is None):
        raise SystemExit("level is set iff an event is set")
    levels = EVENT_LEVELS
    pre = entry = None
    if a.protocol_stage:
        if a.steps is not None or a.levels_json or a.no_logview or a.event_geometry or a.kmpc_cfg:
            raise SystemExit("--steps / --levels-json / --no-logview / --event-geometry / --kmpc-cfg are for "
                             "development runs only")
        from protocol.check import ProtocolError, preflight
        try:
            pre = preflight(ROOT, Path(a.registration), a.protocol_stage,
                            {"planner": a.planner, "token": a.token, "condition": cond, "seed": a.seed, "rep": a.rep})
        except ProtocolError as e:
            print(str(e))
            raise SystemExit(2)
        reg = json.loads(Path(a.registration).read_text())
        if reg["conditions"]["events_v3"] != EVENT_LEVELS:
            raise SystemExit("registered event levels differ from the runner's EVENT_LEVELS")
        entry = manifest_entry(ROOT / reg["datasets"][pre["dataset"]]["manifest"], a.token)
        geometry = reg["conditions"].get("event_geometry", "v3")      # v3 registrations predate the field
        if a.planner == "kmpc":
            if os.environ.get("KMPC_CFG"):
                raise SystemExit("KMPC_CFG is set; formal kmpc runs take their settings from the registration only")
            kmpc_cfg = reg["baselines"]["kmpc"]["cfg"]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(str(a.out) + ".pre.json").write_text(json.dumps(pre))
    else:
        if a.manifest:
            entry = manifest_entry(a.manifest, a.token)
        if a.levels_json:
            levels = json.loads(Path(a.levels_json).read_text())
        geometry = a.event_geometry or "v301"
        if a.planner == "kmpc":
            kmpc_cfg = json.loads(a.kmpc_cfg) if a.kmpc_cfg else {}
    side = entry["side"] if entry else a.side

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sc = load_scenario(a.token)
    ev, lanes = None, {}
    if cond["event"] != "none":
        ev, lanes = build_event_v3(sc, cond["event"], cond["level"], side, None, levels,
                                   adj_policy=geometry)   # ego-only friction (D5)
        world_sc = MultiEventScenario(sc, ev)
    else:
        world_sc = sc
    if cond["traffic"] == "reactive":
        from envctl.idm_events import EventAwareIDMAgents
        inner = EventAwareIDMAgents(scenario=sc)
    elif cond["traffic"] == "nonreactive":
        inner = TracksObservation(sc)
    else:
        raise SystemExit(f"unknown traffic {cond['traffic']}")
    obs = MultiEventObservation(inner, ev, t0_us=sc.get_time_point(0).time_us) if ev else inner

    solver_policy = "official" if cond["controller"] == "native" else "iter_only"
    tag = (f"v3_{a.protocol_stage or 'dev'}_{a.token.split(':')[1]}_{cond['event']}_{cond['level']}_{cond['mu']}_"
           f"{cond['obs_delay_steps']}_{cond['actuation']}_{cond['traffic']}_{cond['controller']}_s{a.seed}_r{a.rep}"
           f"{'_nolv' if a.no_logview else ''}{'_g301' if geometry == 'v301' else ''}")    # the converted log view differs with / without envctl/log_view.py; separate cache per geometry
    planner_sc, logview = world_sc, None
    if mpc_path and not a.no_logview:
        # pred2plan track table also lists tracks seen only before t = 0 (observation-delay crash fix, envctl/log_view.py)
        from envctl.log_view import PastTracksLogView
        planner_sc = logview = PastTracksLogView(world_sc, past_horizon_s=3.0)
    if a.planner == "kmpc":
        planner, tracker, versions = build_kmpc(kmpc_cfg, str(a.out).replace(".json", ".kmpc.json"))
    else:
        planner, tracker, versions = build_planner(a.planner, planner_sc, cache_tag=tag, solver_policy=solver_policy)
    act = ACTUATION[cond["actuation"]]
    plant = ControlledKinematicBicycleModel(VEH, mu=cond["mu"], dead_time_steps=act["dead_time_steps"],
                                            accel_tau_s=act["accel_tau_s"], record=True)
    fc = None
    if mpc_path and cond["controller"] == "native":
        ctrl, ctrl_name, plant = PerfectTrackingController(world_sc), "PerfectTrackingController (official)", None
    elif mpc_path:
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
    if mpc_path:
        wrap_mpcc_status(planner, mpcc_log)
    if cond["controller"] == "common":
        wplanner = DelayedObservationPlanner(planner, delay_steps=cond["obs_delay_steps"], native_buffer_size=22)
        buf_s = 2.0 + 0.1 * cond["obs_delay_steps"] + 0.05
    else:
        wplanner, buf_s = planner, 2.0
    sim = Simulation(SimulationSetup(time_controller=StepLimit(world_sc, a.steps if a.steps else 10 ** 9),
                                     observations=obs, ego_controller=ctrl, scenario=world_sc),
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
    metrics = astop = passed = None
    if status == "ok":
        from envctl.nuplan_metrics_v3 import compute_v3
        try:
            metrics = compute_v3(sim, sc, a.planner, reactive=cond["traffic"] == "reactive",
                                 out_dir=str(ROOT / "build" / "metrics_tmp"))
            astop = abnormal_stop(sim.history, sc, EGO_FRONT_M)
            if ev is not None:
                passed = pass_outcome(ev, sim.history, metrics["v3"]["first_at_fault_step"])
        except Exception:  # noqa: BLE001
            status, err = "runner_error", "metrics: " + traceback.format_exc()[-1200:]
    hist = sim.history.data
    overlap = None
    if ev is not None:
        # scripted vehicle boxes overlapping background objects (recorded only; no exclusion after the fact)
        ev_tokens = {v.token for v in ev.vehs}
        steps_ov, first_ov, toks = 0, None, set()
        for i, s_ in enumerate(hist):
            objs = s_.observation.tracked_objects.tracked_objects
            evs = [o for o in objs if o.track_token in ev_tokens]
            hit = [(e.track_token, o.track_token) for e in evs for o in objs
                   if o.track_token not in ev_tokens and e.box.geometry.intersects(o.box.geometry)]
            if hit:
                steps_ov += 1
                first_ov = round(i * 0.1, 2) if first_ov is None else first_ov
                toks.update(hit)
        overlap = {"steps": steps_ov, "first_t_s": first_ov, "pairs": sorted(f"{a}|{b}" for a, b in toks)[:20]}
    n_at_fault = None
    if metrics and "statistics" in metrics:
        n_at_fault = metrics["statistics"].get("no_ego_at_fault_collisions", {}).get("number_of_all_at_fault_collisions")
    ver, split = data_dirs()[3:5]
    out = {
        "planner": a.planner, "token": a.token, "condition": cond, "seed": a.seed, "rep": a.rep,
        "data": {"version": ver, "split": split}, "manifest_entry": entry, "scenario_type": sc.scenario_type,
        "map": sc.map_api.map_name, "scenario_iterations": sc.get_number_of_iterations(), "steps_run": len(hist),
        "ego_controller": ctrl_name, "solver_policy": solver_policy if mpc_path else None,
        "plant": asdict(plant.cfg) if plant else "none (perfect tracking)", "history_buffer_s": buf_s,
        "observation": type(inner).__name__, "lanes": lanes, "event_levels": levels.get(cond["event"], {}).get(cond["level"]) if ev else None,
        "protocol": pre or {"stage": "development (no protocol check)"},
        "env": {"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                "cpu_affinity": sorted(os.sched_getaffinity(0)), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "host": os.uname().nodename},
        "versions": versions,
        "outcome": {"status": status, "error": err, "n_at_fault_collisions": n_at_fault,
                    "at_fault": (n_at_fault >= 1) if n_at_fault is not None else None,
                    "crash_at_first_step": status == "planner_exception" and not wall,
                    "first_at_fault_step": (metrics or {}).get("v3", {}).get("first_at_fault_step"),
                    "progress_until_first_at_fault": (metrics or {}).get("v3", {}).get("progress_until_first_at_fault"),
                    "pass_outcome": (passed or {}).get("outcome"),
                    "abnormal_stop": astop["abnormal_stop"] if astop else None},
        "nuplan_metrics": metrics, "abnormal_stop": astop, "pass_detail": passed,
        "event_record": ev.record() if ev else None, "event_trace": ev.trace if ev else None,
        "event_background_overlap": overlap,
        "logview_added_tracks": logview.added_tokens if logview else None,
        "planner_wall_ms": {"first": wall[0] if wall else None,
                            "p50": float(np.percentile(wall, 50)) if wall else None,
                            "p95": float(np.percentile(wall, 95)) if wall else None,
                            "max": float(np.max(wall)) if wall else None, "per_step": wall,
                            "role": "report only; hang cap 600 s per step"},
        "mpcc_solver": mpcc_log,
        "trace": [{"i": i, "x": s.ego_state.rear_axle.x, "y": s.ego_state.rear_axle.y, "h": s.ego_state.rear_axle.heading,
                   "v": s.ego_state.dynamic_car_state.speed,
                   "a": s.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x} for i, s in enumerate(hist)],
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
    print(json.dumps({"planner": a.planner, "token": a.token, "event": cond["event"], "level": cond["level"],
                      "traffic": cond["traffic"], "status": status, "steps": len(hist), "at_fault": out["outcome"]["at_fault"],
                      "pass": out["outcome"]["pass_outcome"], "progress_trunc": out["outcome"]["progress_until_first_at_fault"],
                      "drivable": ms.get("drivable_area_compliance"), "wall_p50_ms": out["planner_wall_ms"]["p50"]},
                     default=str))
    if err:
        print(err)


if __name__ == "__main__":
    main()

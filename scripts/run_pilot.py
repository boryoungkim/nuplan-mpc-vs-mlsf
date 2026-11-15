"""Paired pilot runner: one S2 event parameter x one environment variable, same scenario / seeds / baseline.

    # harness dry run (no nuPlan data): synthetic straight world + nuPlan SimplePlanner stand-in
    ../.venv/bin/python ../scripts/run_pilot.py --world synthetic --planner simple --out ../out/pilot_dryrun

    # intended pilot (needs nuPlan maps + DB, NOT RUN on this server):
    NUPLAN_DATA_ROOT=... NUPLAN_MAPS_ROOT=... ../.venv/bin/python ../scripts/run_pilot.py --world nuplan \
        --planner p2p_mpcc --token <log_name>:<scenario_token> --out ../out/pilot_p2p
    ... --planner pcd ...

Grid (fixed before running; edit GRID only with a new run id):
    event:  S2 cut-in, gap0_m in {GAP_LEVELS}; everything else fixed (CutInParams below)
    env:    added observation delay in {DELAY_LEVELS} steps (0.1 s each); plant native (mu off, no dead time)
Per run a JSON with: manifest (scenario, initial ego state, target agent, event set/actual values, env config,
traffic mode, seeds, baseline versions, code hashes), per-step trace (ego, target, gap, command, applied
accel, observation age, planner wall time), event record, outcome (runner-level collision check, min gap).
nuPlan's own metric engine is not called here (needs maps); see docs for the metric mapping.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController  # noqa: E402
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation  # noqa: E402
from nuplan.planning.simulation.simulation import Simulation  # noqa: E402
from nuplan.planning.simulation.simulation_setup import SimulationSetup  # noqa: E402
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (  # noqa: E402
    StepSimulationTimeController,
)

from envctl.events import (  # noqa: E402
    CutInAgent, CutInParams, EventObservation, EventScenario, LanePath, check_conflicts, lanes_from_nuplan_map,
    lateral_offset_profile)
from envctl.obs_delay import DelayedObservationPlanner  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from protocol.check import no_protocol_manifest  # noqa: E402

VEH = get_pacifica_parameters()
GAP_LEVELS = [8.0, 16.0]          # m, ego front bumper -> target rear bumper at t = 0
DELAY_LEVELS = [0, 3]             # simulation steps of added observation delay (0 / 0.3 s)
BASE_EVENT = dict(v0_mps=6.0, trigger="gap", trigger_value=6.0, t_lc_s=2.0, brake_decel_mps2=3.0,
                  brake_duration_s=1.5, side="left")
NATIVE_BUFFER_S = 2.0


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def code_hashes():
    return {str(p.relative_to(ROOT)): sha_file(p) for p in sorted((ROOT / "envctl").glob("*.py"))} | {
        "scripts/run_pilot.py": sha_file(__file__)}


def git_head(p):
    try:
        return os.popen(f"git -C {p} rev-parse HEAD").read().strip()
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------- worlds
def synthetic_world(n_future):
    from synth import MovingAgentScenario
    sc = MovingAgentScenario(ego_v=10.0, with_agent=False, n_future=n_future)
    xs = np.linspace(-300, 1500, 1801)
    ego_lane = LanePath(np.stack([xs, np.zeros_like(xs)], 1))
    adj = np.stack([xs, np.full_like(xs, 3.5)], 1)
    return sc, ego_lane, adj, {"world": "synthetic", "token": "synthetic_straight", "log": None}


def nuplan_world(token_arg, side):
    """nuPlan scenario (challenge extraction: 0.1 s steps) + ego / adjacent lane centre lines from the map."""
    from envctl.nuplan_data import data_dirs, load_scenario
    sc = load_scenario(token_arg)
    ego_xy, adj_xy, lane_id, adj_id = lanes_from_nuplan_map(sc.map_api, sc.initial_ego_state, side)
    log, tok = token_arg.split(":")
    _, _, _, ver, split = data_dirs()
    return sc, LanePath(ego_xy), adj_xy, {"world": "nuplan", "data_version": ver, "split": split, "token": tok,
                                          "log": log, "ego_lane": lane_id, "adj_lane": adj_id}


# ------------------------------------------------------------------------------------------- planners
def lqr():
    from synth import lqr_tracker
    return lqr_tracker()


def build_planner(name, scenario, cache_tag="native", solver_policy="official"):
    """Returns (planner, tracker, versions)."""
    if name == "simple":
        from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
        return (SimplePlanner(horizon_seconds=8.0, sampling_time=0.1, acceleration=np.array([0.0, 0.0]),
                              max_velocity=15.0), lqr(), {"planner": "nuplan SimplePlanner (harness stand-in)"})
    if name in ("pcd", "pcd_cbf_off"):
        from envctl import pcd_shims
        pcd_shims.install()
        import nuplan.planning.simulation.controller.tracker.action_replay_tracker as art
        from diffusion_planner.planner.planner import DiffusionPlanner
        from diffusion_planner.planner.vis_config import VisConfig
        from diffusion_planner.utils.config import Config
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        sys.path.insert(0, str(ROOT / "scripts"))
        from pcd_forward_smoke import CBF_DEFAULT, CKPT_DIR, PCD_FLAGS, SAFE_DIFF
        cbf = {**CBF_DEFAULT, **(PCD_FLAGS if name == "pcd" else {})}
        cfg = Config(args_file=str(CKPT_DIR / "args.json"), guidance_fn=None, cbf=cbf, safe_diffuser=SAFE_DIFF,
                     sampler=dict(steps=10), use_single_step=False)
        p = DiffusionPlanner(config=cfg, ckpt_path=str(CKPT_DIR / "model.pth"),
                             past_trajectory_sampling=TrajectorySampling(num_poses=20, time_horizon=2),
                             future_trajectory_sampling=TrajectorySampling(num_poses=80, time_horizon=8),
                             device="cuda", vis=VisConfig(enabled=False), scenario=scenario)
        tracker = art.ActionReplayTracker() if name == "pcd" else lqr()
        return p, tracker, {"planner": f"PC-Diffuser DiffusionPlanner cbf={cbf}",
                            "pc_diffuser": git_head(ROOT / "third_party/PC-Diffuser"),
                            "dp_cbf": git_head(ROOT / "third_party/PC-Diffuser/diffusion-planner-cbf"),
                            "ckpt_model_sha256_16": sha_file(CKPT_DIR / "model.pth")}
    if name == "p2p_mpcc":
        from envctl import p2p_shims
        p2p_shims.install()
        sys.path.insert(0, str(ROOT / "third_party/pred2plan"))
        from hydra import compose, initialize_config_dir
        from hydra.core.hydra_config import HydraConfig
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        ov = ["simulator=nuplan_nonreactive", "planner=mpcc", "predictor/model=constvel",
              "predictor/data=marginal_all", "+predictor.metrics={}", "+predictor.model.uncertainty=False",
              "+predictor.data.trust_far_observations=False",
              f"paths.cache_root={ROOT / 'build' / 'p2p_cache' / cache_tag}", f"paths.logs_path={ROOT / 'build' / 'p2p_logs'}"]
        with initialize_config_dir(config_dir=str(ROOT / "third_party/pred2plan/configs"), version_base=None):
            cfg = compose(config_name="simulation", overrides=ov, return_hydra_config=True)
            HydraConfig.instance().set_config(cfg)
        OmegaConf.set_struct(cfg, False)
        # A2: HSL MA57 is not installed here -> MUMPS (key contains a dot, so it is set after composing)
        solver = cfg.planner.modular_planner.planner.solver
        solver["ipopt.linear_solver"] = "mumps"
        solver.pop("ipopt.ma57_pre_alloc", None)
        ov = ov + ["(post-compose) solver['ipopt.linear_solver']='mumps', drop ipopt.ma57_pre_alloc"]
        from envctl.diag import apply_solver_policy
        ov = ov + [f"(post-compose) solver policy {apply_solver_policy(solver, solver_policy)}"]
        cfg.planner.modular_planner.predictor = cfg.predictor
        p = instantiate(cfg.planner.modular_planner, scenario=scenario)
        return p, lqr(), {"planner": "pred2plan ModularPlanner + SCMPCC (S=1) + ConstVel", "overrides": ov,
                          "pred2plan": git_head(ROOT / "third_party/pred2plan"),
                          "ego_controller_change": "perfect_tracking -> two_stage(LQR) [approval item A1]"}
    raise ValueError(name)


# ------------------------------------------------------------------------------------------- one run
def run_one(args, gap0, delay, model_seed, mu=None, pre=None):
    sc, ego_lane, adj_xy, wmeta = (synthetic_world(args.n_future) if args.world == "synthetic"
                                   else nuplan_world(args.token, args.side))
    sg, dg = lateral_offset_profile(ego_lane, adj_xy)
    params = CutInParams(gap0_m=gap0, **{**BASE_EVENT, "side": args.side})
    agent = CutInAgent(params, ego_lane, sg, dg, ego_length_front_m=VEH.front_length - VEH.rear_axle_to_center,
                       ego_length_rear_m=VEH.rear_length + VEH.rear_axle_to_center)
    agent.place(sc.initial_ego_state)
    conflicts = check_conflicts(agent, sc.get_tracked_objects_at_iteration(0))
    agent.rec.conflict_at_t0 = conflicts
    esc = EventScenario(sc, agent)
    obs = EventObservation(TracksObservation(sc), agent, t0_us=sc.get_time_point(0).time_us)
    plant = ControlledKinematicBicycleModel(VEH, mu=mu)   # mu None = native plant (bit-identical)
    torch.manual_seed(model_seed)                         # model sampling RNG (the event has no RNG)
    np.random.seed(model_seed)
    # pred2plan caches its scenario conversion by scenario name only; the event placeholder track depends on the
    # event placement, so each (token, event setting) gets its own cache directory
    planner, tracker, versions = build_planner(args.planner, esc, cache_tag=f"event_{wmeta['token']}_gap{gap0:g}_{args.side}",
                                               solver_policy=args.solver_policy)
    fc = None
    if args.planner == "p2p_mpcc" and args.controller == "official":
        from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
        ctrl, ctrl_name = PerfectTrackingController(esc), "PerfectTrackingController (official pred2plan)"
        versions["ego_controller_change"] = "none (official perfect tracking; plant/friction/actuation do not apply)"
    else:
        if args.controller == "fc_replay":
            from envctl.fc_replay import FirstControlReplayTracker
            tr = fc = FirstControlReplayTracker()
        else:
            tr = tracker if args.controller == "official" else lqr()
        ctrl = TwoStageController(esc, tr, plant)
        ctrl_name = f"TwoStageController({type(ctrl._tracker).__name__}, ControlledKinematicBicycleModel)"
        if args.planner == "p2p_mpcc":
            versions["ego_controller_change"] = f"perfect_tracking -> {ctrl_name} [approval item A1]"
    cbf = None
    if args.cbf_log and args.planner.startswith("pcd"):
        from envctl.diag import CBFLogger
        cbf = CBFLogger()
        cbf.install()
    mpcc_log = []
    if args.planner == "p2p_mpcc":
        from native_run import wrap_mpcc_status
        wrap_mpcc_status(planner, mpcc_log)
    wplanner = DelayedObservationPlanner(planner, delay_steps=delay, native_buffer_size=22)
    setup = SimulationSetup(time_controller=StepSimulationTimeController(esc), observations=obs,
                            ego_controller=ctrl, scenario=esc)
    sim = Simulation(setup, simulation_history_buffer_duration=NATIVE_BUFFER_S + 0.1 * delay + 0.05)
    wplanner.initialize(sim.initialize())
    trace, wall, plans = [], [], []
    status, err = "ok", None
    step = 0
    try:
        while sim.is_simulation_running():
            pi = sim.get_planner_input()
            if cbf:
                cbf.begin_step(step)
            t0 = time.perf_counter()
            try:
                traj = wplanner.compute_trajectory(pi)
            except Exception:  # noqa: BLE001
                status = "planner_exception"
                raise
            wall.append(time.perf_counter() - t0)
            if cbf:
                cbf.end_step()
            if args.log_plans:
                from envctl.diag import plan_nodes
                plans.append(plan_nodes(traj))
            sim.propagate(traj)
            step += 1
    except Exception as e:  # noqa: BLE001  (FAIL, kept in results)
        status = status if status != "ok" else "runner_error"
        err = f"{type(e).__name__}: {e}"[:500]
    # outcome from the evaluation history (current world state, not the delayed planner input)
    min_gap, collision_t = None, None
    for i, s in enumerate(sim.history.data):
        ego = s.ego_state
        tgt = [o for o in s.observation.tracked_objects.tracked_objects if o.track_token == params.track_token]
        others = s.observation.tracked_objects.tracked_objects
        if collision_t is None and any(ego.car_footprint.geometry.intersects(o.box.geometry) for o in others):
            collision_t = i * 0.1
        if tgt and collision_t is None:            # gap is meaningful only until the first contact
            sg_e, _ = ego_lane.project(ego.center.x, ego.center.y)
            gap = ego_lane.project(tgt[0].center.x, tgt[0].center.y)[0] - params.length_m / 2 - (
                sg_e + VEH.front_length - VEH.rear_axle_to_center)
            min_gap = gap if min_gap is None else min(min_gap, gap)
        trace.append({"t": round(i * 0.1, 2), "ego_x": ego.rear_axle.x, "ego_y": ego.rear_axle.y,
                      "ego_h": ego.rear_axle.heading, "ego_yaw_rate": ego.dynamic_car_state.angular_velocity,
                      "ego_v": ego.dynamic_car_state.speed, "ego_a": ego.dynamic_car_state.rear_axle_acceleration_2d.x,
                      "ego_d": ego.tire_steering_angle,
                      "tgt_x": tgt[0].center.x if tgt else None, "tgt_y": tgt[0].center.y if tgt else None})
    metrics = None
    if args.world == "nuplan" and status == "ok":
        from envctl import nuplan_metrics
        try:
            metrics = nuplan_metrics.compute(sim, sc, args.planner, out_dir=str(ROOT / "build" / "metrics_tmp"))
        except Exception as e:  # noqa: BLE001
            metrics = {"error": f"{type(e).__name__}: {e}"[:500]}
    e0 = sc.initial_ego_state
    return {
        "manifest": {
            "run_id": args.run_id, "world": wmeta, "planner_name": args.planner, "versions": versions,
            "nuplan_devkit": git_head(ROOT / "third_party/nuplan-devkit"), "code_sha256_16": code_hashes(),
            "initial_ego": {"x": e0.rear_axle.x, "y": e0.rear_axle.y, "heading": e0.rear_axle.heading,
                            "v": e0.dynamic_car_state.speed},
            "target_agent": params.track_token, "event_set": asdict(params),
            "ego_controller": ctrl_name,
            "env": {"obs_delay_steps": delay, "plant": asdict(plant.cfg),
                    "history_buffer_s": NATIVE_BUFFER_S + 0.1 * delay + 0.05, "traffic_light_delay": "none"},
            "traffic_mode": "log replay (TracksObservation) + scripted event agent",
            "seeds": {"model_sampling_torch_numpy": model_seed, "event_rng": "none (deterministic script)"},
            "solver_policy": args.solver_policy, "rep": args.rep,
            "protocol": pre or no_protocol_manifest(ROOT),
            "exec_env": {"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                         "cpu_affinity": sorted(os.sched_getaffinity(0)), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
        },
        "event_record": {k: v for k, v in asdict(agent.rec).items() if k != "trace"},
        "event_trace": agent.rec.trace,
        "delay_log": [asdict(x) for x in wplanner.log],
        "plant_log": [asdict(x) for x in plant.log],
        "fc_replay_log": [asdict(x) for x in fc.log] if fc else None,
        "plans": plans or None, "cbf_log": cbf.steps if cbf else None,
        "trace": trace,
        "mpcc_solver": mpcc_log,
        "nuplan_metrics": metrics,
        "outcome": {"status": status, "error": err, "runner_collision_t_s": collision_t,
                    "min_gap_target_before_contact_m": min_gap, "event_occurred": agent.rec.triggered,
                    "planner_wall_ms": {"mean": float(np.mean(wall) * 1e3) if wall else None,
                                        "max": float(np.max(wall) * 1e3) if wall else None,
                                        "p95": float(np.percentile(wall, 95) * 1e3) if wall else None,
                                        "scope": "DelayedObservationPlanner.compute_trajectory: buffer rebuild + "
                                                 "full planner call (pre/post-processing, model, SF/CBF); single "
                                                 "process; synchronous simulator (no deadline enforced)"}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["synthetic", "nuplan"], default="synthetic")
    ap.add_argument("--planner", choices=["simple", "pcd", "pcd_cbf_off", "p2p_mpcc"], default="simple")
    ap.add_argument("--token", default=None, help="<log_name>:<scenario_token> for --world nuplan")
    ap.add_argument("--side", default="left", choices=["left", "right"], help="adjacent lane the target starts in")
    ap.add_argument("--controller", default="official", choices=["official", "two_stage", "fc_replay"])
    ap.add_argument("--gaps", default=None, help="comma list of gap0_m (default GAP_LEVELS)")
    ap.add_argument("--delays", default=None, help="comma list of obs delay steps (default DELAY_LEVELS)")
    ap.add_argument("--mus", default=None, help="comma list of mu, 'off' = no limit (default: off only, old file names)")
    ap.add_argument("--solver-policy", default="official", choices=["official", "iter_only"])
    ap.add_argument("--log-plans", action="store_true")
    ap.add_argument("--cbf-log", action="store_true")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--protocol-stage", default=None)
    ap.add_argument("--registration", default=None)
    ap.add_argument("--n-future", type=int, default=150)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--run-id", default="pilot-s2gap-x-obsdelay-v0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    gaps = [float(x) for x in args.gaps.split(",")] if args.gaps else GAP_LEVELS
    delays = [int(x) for x in args.delays.split(",")] if args.delays else DELAY_LEVELS
    mus = [None if x == "off" else float(x) for x in args.mus.split(",")] if args.mus else [None]
    cells = [(g, d, m) for g in gaps for d in delays for m in mus]
    if args.protocol_stage and len(cells) > 1:
        # PC-Diffuser results depend on earlier runs in the same process (protocol/diag/RESULTS_P1P2A9.md 1.3)
        raise SystemExit("registered runs need one scenario x condition per process (D10): give one gap/delay/mu")
    for gap0, delay, mu in cells:
        pre = None
        if args.protocol_stage:
            from protocol.check import ProtocolError, preflight
            tok = args.token if args.world == "nuplan" else "synthetic"
            cond = {"event": "S2_cutin", "gap0_m": gap0, "obs_delay_steps": delay, "mu": mu,
                    "controller": args.controller, "solver_policy": args.solver_policy,
                    "threads": os.environ.get("OMP_NUM_THREADS")}
            try:
                pre = preflight(ROOT, Path(args.registration), args.protocol_stage,
                                {"planner": args.planner, "token": tok, "condition": cond, "seed": args.model_seed,
                                 "rep": args.rep})
            except ProtocolError as e:
                print(str(e))
                raise SystemExit(2)
        r = run_one(args, gap0, delay, args.model_seed, mu=mu, pre=pre)
        mtag = "" if not args.mus else f"_mu{'off' if mu is None else f'{mu:g}'}"
        rtag = f"_rep{args.rep}" if args.rep else ""
        name = f"{args.planner}_gap{gap0:g}_delay{delay}{mtag}{rtag}.json"
        (out / name).write_text(json.dumps(r, indent=1, default=str))
        if pre:
            from protocol.check import record_usage
            record_usage(ROOT, Path(args.registration), pre, r["outcome"]["status"], str((out / name).resolve()))
        o, ev = r["outcome"], r["event_record"]
        summary.append({"gap0_m": gap0, "delay_steps": delay, "mu": mu, "status": o["status"],
                        "event_occurred": o["event_occurred"], "t_trigger_s": ev["t_trigger_s"],
                        "gap_at_trigger_m": ev["gap_at_trigger_m"], "min_gap_target_before_contact_m": o["min_gap_target_before_contact_m"],
                        "runner_collision_t_s": o["runner_collision_t_s"], "conflict_at_t0": ev["conflict_at_t0"],
                        "planner_wall_ms_mean": o["planner_wall_ms"]["mean"], "file": name})
        m = r["nuplan_metrics"] or {}
        if "metric_scores" in m:
            ms = m["metric_scores"]
            summary[-1].update({"nuplan_score": m["scenario_score"], "no_at_fault": ms.get("no_ego_at_fault_collisions"),
                                "drivable": ms.get("drivable_area_compliance"), "ttc_ok": ms.get("time_to_collision_within_bound"),
                                "progress": ms.get("ego_progress_along_expert_route"),
                                "comfortable": ms.get("ego_is_comfortable"),
                                "n_at_fault": m["statistics"].get("no_ego_at_fault_collisions", {}).get("number_of_all_at_fault_collisions")})
        if r["mpcc_solver"]:
            summary[-1]["mpcc_success"] = f'{sum(x["success"] for x in r["mpcc_solver"])}/{len(r["mpcc_solver"])}'
        summary[-1]["ego_controller"] = r["manifest"]["ego_controller"]
        print(json.dumps(summary[-1]))
    (out / "summary.json").write_text(json.dumps({"run_id": args.run_id, "grid": {
        "gap0_m": gaps, "obs_delay_steps": delays, "mu": mus, "fixed_event": BASE_EVENT}, "rows": summary}, indent=1))


if __name__ == "__main__":
    main()

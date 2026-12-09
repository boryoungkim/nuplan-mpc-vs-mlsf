"""PC-Diffuser (ML + CBF safety correction) construction and forward smoke test on this GPU. No nuPlan data.

- loads the local Diffusion Planner HF checkpoint (sha256 checked against setup/third_party.json)
  into PC-Diffuser's Diffusion_Planner class, strict;
- runs one forward on a synthetic straight 3-lane input (ego 10 m/s, one car 20 m ahead at 5 m/s) for
  (a) vanilla DP config and (b) the official pc_diffuser.sh flags (lqr_cbf + shield_every_step + selective_CBF);
- checks that (b) hands a first-step (accel, steering rate) to the action replay tracker and that the tracker
  turns it into a DynamicCarState for nuPlan's motion model.
Functional test only; the synthetic input is not a nuPlan scene.

    CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python ../scripts/pcd_forward_smoke.py
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envctl import pcd_shims  # noqa: E402

SHIMS = pcd_shims.install()

from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint  # noqa: E402
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402

import nuplan.planning.simulation.controller.tracker.action_replay_tracker as art  # noqa: E402
from diffusion_planner.model.diffusion_planner import Diffusion_Planner  # noqa: E402
from diffusion_planner.utils.config import Config  # noqa: E402

# Diffusion Planner weights (setup/third_party.json "checkpoint"). The results were produced with the same files at
# ../baseline_feasibility/checkpoints/diffusion_planner_hf (same sha256); only the default location changed.
CKPT_DIR = Path(os.environ.get("DP_CKPT_DIR") or ROOT / "checkpoints" / "diffusion_planner_hf")
# Expected checkpoint hashes. Originally read from ../baseline_feasibility/PROVENANCE.json (outside this repository);
# the same sha256 values are pinned in setup/third_party.json.
PROV = {"checkpoints": {f"checkpoints/diffusion_planner_hf/{k}": {"sha256": v} for k, v in
                        json.loads((ROOT / "setup" / "third_party.json").read_text())["checkpoint"]["files"].items()}}

CBF_DEFAULT = dict(enabled=False, mpc_cbf=False, lqr_cbf=False, lqr_cbf_one_step=False, selective_CBF=False,
                   shield_every_step=False, profile_before_and_after=False, scale_slack=False,
                   control_neighbors=False, use_lqr_for_neighbors=False, nbr_weight=1.0)
PCD_FLAGS = dict(enabled=True, lqr_cbf=True, shield_every_step=True, selective_CBF=True)   # scripts/methods/pc_diffuser.sh
SAFE_DIFF = dict(enabled=False, version="time-varying", cbf_gamma=0.7, n_strict=3, c_gamma=50)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def synthetic_inputs(cfg, ego_v=10.0, lead_x=20.0, lead_v=5.0):
    L = cfg.lane_len
    lanes = np.zeros((cfg.lane_num, L, cfg.lane_state_dim), np.float32)
    k = 0
    for y in (-3.5, 0.0, 3.5):
        for x0 in (-30.0, 20.0):
            c = np.stack([np.linspace(x0, x0 + 50, L), np.full(L, y)], 1)
            vec = np.zeros_like(c)
            vec[:-1] = c[1:] - c[:-1]
            lft = np.tile([0.0, 1.75], (L, 1))
            rgt = np.tile([0.0, -1.75], (L, 1))
            lanes[k] = np.concatenate([c, vec, lft, rgt, np.tile([0, 0, 0, 1], (L, 1))], 1)   # TL unknown
            k += 1
    sl = np.zeros((cfg.lane_num, 1), np.float32); sl[:k] = 15.0
    hs = np.zeros((cfg.lane_num, 1), bool); hs[:k] = True
    route = np.zeros((cfg.route_num, L, cfg.route_state_dim), np.float32)
    route[:2] = lanes[2:4]                     # ego lane (y = 0) pieces
    rsl = np.zeros((cfg.route_num, 1), np.float32); rsl[:2] = 15.0
    rhs = np.zeros((cfg.route_num, 1), bool); rhs[:2] = True
    nb = np.zeros((cfg.agent_num, cfg.time_len, cfg.agent_state_dim), np.float32)
    t = np.arange(-(cfg.time_len - 1), 1) * 0.1
    nb[0, :, 0] = lead_x + lead_v * t - ego_v * t * 0   # positions in the current ego frame
    nb[0, :, 2], nb[0, :, 4] = 1.0, lead_v
    nb[0, :, 6], nb[0, :, 7] = 2.0, 4.8
    nb[0, :, 8] = 1.0
    raw = dict(ego_current_state=np.array([[0, 0, 1, 0, ego_v, 0, 0, 0, 0, 0]], np.float32),
               neighbor_agents_past=nb[None],
               static_objects=np.zeros((1, cfg.static_objects_num, cfg.static_objects_state_dim), np.float32),
               lanes=lanes[None], lanes_speed_limit=sl[None], lanes_has_speed_limit=hs[None],
               route_lanes=route[None], route_lanes_speed_limit=rsl[None], route_lanes_has_speed_limit=rhs[None])
    return raw


def build(cbf, device):
    cfg = Config(args_file=str(CKPT_DIR / "args.json"), guidance_fn=None, cbf={**CBF_DEFAULT, **cbf},
                 safe_diffuser=SAFE_DIFF, sampler=dict(steps=10), use_single_step=False)
    model = Diffusion_Planner(cfg)
    sd = torch.load(CKPT_DIR / "model.pth", map_location="cpu")["ema_state_dict"]
    sd = {k[len("module."):]: v for k, v in sd.items() if k.startswith("module.")}
    res = model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return cfg, model, res


def run(cbf, device, seed=0):
    cfg, model, res = build(cbf, device)
    torch.manual_seed(seed)
    art.set_latest_action(None)
    raw = synthetic_inputs(cfg)
    inp = cfg.observation_normalizer({k: torch.as_tensor(v, device=device) for k, v in raw.items()})
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        _, out = model(inp)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    plan = out["prediction"][0, 0].detach().cpu().numpy()
    act = art.get_latest_action()
    rec = {"cbf": cbf, "strict_load": {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)},
           "forward_ms_incl_cbf": round(ms, 1), "plan_x_1s": float(plan[9, 0]), "plan_x_3s": float(plan[29, 0]),
           "plan_x_8s": float(plan[79, 0]), "plan_y_3s": float(plan[29, 1]),
           "latest_action": None if act is None else [float(a) for a in act]}
    if act is not None:
        ego = EgoState.build_from_rear_axle(StateSE2(0, 0, 0), rear_axle_velocity_2d=StateVector2D(10.0, 0),
                                            rear_axle_acceleration_2d=StateVector2D(0, 0), tire_steering_angle=0.0,
                                            time_point=TimePoint(0), vehicle_parameters=get_pacifica_parameters())
        dcs = art.ActionReplayTracker().track_trajectory(None, None, ego, None)
        rec["action_replay_dcs"] = {"accel": dcs.rear_axle_acceleration_2d.x, "steer_rate": dcs.tire_steering_rate}
        rec["action_consumed"] = art.get_latest_action() is None
    return rec


def main():
    device = "cuda"
    out = {"shims": SHIMS, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "ckpt_sha256_ok": {
               "args.json": sha(CKPT_DIR / "args.json") == PROV["checkpoints"]["checkpoints/diffusion_planner_hf/args.json"]["sha256"],
               "model.pth": sha(CKPT_DIR / "model.pth") == PROV["checkpoints"]["checkpoints/diffusion_planner_hf/model.pth"]["sha256"]},
           "runs": []}
    for cbf in ({}, PCD_FLAGS, PCD_FLAGS):          # second CBF run: warm (singleton tracker already built)
        out["runs"].append(run(cbf, device))
    (ROOT / "out" / "pcd_forward_smoke.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

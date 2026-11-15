"""Logging-only hooks for the measurement-system diagnostics (P1, P2, A9). No baseline arithmetic is changed.

solver_policy   pred2plan IPOPT time policy: "official" (max_iter 1000 + max_wall_time 30 s, as published) or
                "iter_only" (max_wall_time removed; max_iter 1000 and every tolerance unchanged). Diagnostic option for A9.
plan_nodes      planned states at nodes 0..k of a returned trajectory (for plan-vs-execution comparison).
CBFLogger       wraps PC-Diffuser's LQRTrackerCBF.__call__ / CBFAccelFilter.filter_accel / DPM_Solver._apply_lqr_cbf
                at class level and records, per denoising call, the denoising time t, the CBF input (LQR desired
                accel) and output (safe accel) at horizon step k=0, QP statuses and the action handed to the tracker.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

SOLVER_POLICIES = ("official", "iter_only")


def apply_solver_policy(solver_cfg, policy: str) -> str:
    if policy not in SOLVER_POLICIES:
        raise ValueError(policy)
    if policy == "iter_only":
        solver_cfg.pop("ipopt.max_wall_time", None)
        return "iter_only: ipopt.max_wall_time removed; ipopt.max_iter and tolerances as published"
    return "official: ipopt.max_iter 1000 + ipopt.max_wall_time 30 s (wall clock) as published"


def plan_nodes(traj, kmax: int = 10) -> List[Dict[str, float]]:
    out = []
    for s in traj.get_sampled_trajectory()[: kmax + 1]:
        out.append({"t_us": s.time_point.time_us, "x": s.rear_axle.x, "y": s.rear_axle.y, "h": s.rear_axle.heading,
                    "v": s.dynamic_car_state.rear_axle_velocity_2d.x,
                    "a": s.dynamic_car_state.rear_axle_acceleration_2d.x, "d": s.tire_steering_angle})
    return out


class CBFLogger:
    """Class-level wrappers; install() once per process after PC-Diffuser is importable."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []     # one entry per planner call
        self._cur: Optional[Dict[str, Any]] = None
        self._t: Optional[float] = None
        self._filter_calls: Optional[List[tuple]] = None

    def install(self) -> None:
        from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm
        from diffusion_planner.safety.pc_diffuser import lqr_tracker_cbf_modular as m
        log = self
        orig_apply = dpm.DPM_Solver._apply_lqr_cbf
        orig_call = m.LQRTrackerCBF.__call__
        orig_filter = m.CBFAccelFilter.filter_accel

        def apply_lqr_cbf(self_, x, inputs, neighbor_dims, valid_mask, t):
            try:
                log._t = float(t.reshape(-1)[0]) if hasattr(t, "reshape") else float(t)
            except Exception:  # noqa: BLE001
                log._t = None
            return orig_apply(self_, x, inputs, neighbor_dims, valid_mask, t)

        def filter_accel(self_, accel_des, *a, **k):
            res = orig_filter(self_, accel_des, *a, **k)
            if log._filter_calls is not None:
                log._filter_calls.append((float(accel_des), float(res[0]), int(res[2]), str(res[3])))
            return res

        def call(self_, *a, **k):
            log._filter_calls = []
            x_opt, u_hist, status = orig_call(self_, *a, **k)
            fc, log._filter_calls = log._filter_calls, None
            rec = {"denoise_t": log._t, "global_status": str(status), "n_qp": len(fc),
                   "a_des_k0": fc[0][0] if fc else None, "a_safe_k0": fc[0][1] if fc else None,
                   "a_safe_min": min(f[1] for f in fc) if fc else None, "a_safe_max": max(f[1] for f in fc) if fc else None,
                   "n_slack_steps": sum(f[2] for f in fc), "qp_fail": [f[3] for f in fc if "Succeeded" not in f[3]
                                                                     and "Success" not in f[3]][:3],
                   "action": [float(u_hist[0, 0, 0]), float(u_hist[0, 0, 1])]}
            if log._cur is not None:
                log._cur["calls"].append(rec)
            return x_opt, u_hist, status

        dpm.DPM_Solver._apply_lqr_cbf = apply_lqr_cbf
        m.LQRTrackerCBF.__call__ = call
        m.CBFAccelFilter.filter_accel = filter_accel

    def begin_step(self, i: int) -> None:
        self._cur = {"i": i, "calls": []}
        self.steps.append(self._cur)

    def end_step(self) -> None:
        self._cur = None

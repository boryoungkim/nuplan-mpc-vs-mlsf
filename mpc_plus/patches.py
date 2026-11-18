"""MPC+ candidate changes for pred2plan (development; no external safety filter: registration rule
"MPC+ carries no safety filter"). Every change acts inside the MPC: its prediction inputs, its obstacle geometry or its
corridor bounds. apply(planner, names) is called right after the planner is built, before the first step.

How pred2plan predicts obstacles (needed to read the prediction changes):
  1. ObstacleSelector.select_obstacles builds Obstacle objects and calls Obstacle.prediction() at once. The obstacle
     history (v_hist) is still all zeros then, so this first prediction is always the "stationary" branch: every
     obstacle is held at its current position. The history is filled later in the same call.
  2. ModularPlanner.refine_obstacle_predictions replaces the predictions with the ConstVel predictor (multimodal,
     first mode +1.5 m/s, used alone since S = 1) and marks them pred_available.
  3. SCMPCC.build_mpc_param_values (the class used, planner=mpcc) calls obs.prediction() again for the hard and soft
     obstacles. With pred_available the stored predictions are kept; otherwise they are recomputed, now with the
     filled history: constant velocity (single mode), or stationary when every speed of the last 2 s is below 0.3 m/s.
  The hard/soft split (ObstacleSelector.filter_obstacles_in_driving_corridor) runs inside select_obstacles on the
  step-1 predictions, so it is the same for every variant below.
  (Corrected 2026-11-17 after round 3; earlier text named RBMPCC, which is not used. Code unchanged; round-3 code is
  out/dev_improve/screen/patches_r3_snapshot.py.)

  pred_nobias  ConstVel predictor without its multimodal speed/heading offsets
  pred_raw     skip step 2: constraints use constant velocity from the observed speed, or a hold (step 3)
  pred_cv      pred_raw, and the selected obstacles' predictions are recomputed right after the history is filled.
               Step 3 recomputes the same prediction, so pred_cv behaves like pred_raw (out/dev_improve/screen/NOTE_r1.md)
  pred_ca      (needs pred_cv) constant deceleration for hard-obstacle vehicles that are slowing down: acceleration from
               the observed speeds of the last 0.5 s, used while it is below -0.3 m/s^2, speed floored at 0, along the
               current heading; marked pred_available so step 3 keeps it.
               Round 1 had an earlier pred_ca that step 3 overwrote: it changed nothing (out/dev_improve/screen/NOTE_r1.md)
  pred_ca_keep (round 4) the pred_ca rule applied after the original ConstVel refinement, so the original
               predictor stays for every other obstacle (W2 only; W1 offset untouched, WEAKNESS_CLASSES.md)
  gap_lead     the in-lane leader's box is lengthened so the MPC keeps about T_GAP s of headway
  gap_lead_mv  gap_lead only while the leader moves (observed speed >= V_LEAD_MIN); a stopped obstacle keeps its own box
               (round 3: gap_lead on stopped vehicles came with lost passes in S3/S5, out/dev_improve/screen/NOTE_r2.md)
  brake_auth   (round 5 candidate) planning braking bound widened from -4.05 to A_EMERG = -6.0 m/s^2 (W4)
  fail_stop    (attribution only, pred2plan-specific W12) pred2plan's emergency stop after >3 failed solves at any speed
  gap_lead_cap (S1 study) gap_lead_mv with the lengthened box capped so it never reaches the ego's current collision
               reference point (gap_lead_mv put a delayed ego inside the box: collision slack saturated, lead ignored)
  w14_brake    (S1 study, W14 = pred2plan-specific: defect fix, labelled separately) when a successful solve saturates a
               hard-obstacle collision slack (the plan admits a collision), brake along the planned path, ramping to
               a_min at the jerk bound, instead of following that plan
  fail_stop2   fail_stop, but only after at least one successful solve (fail_stop also fired at start-up, before any
               solved plan existed: protocol/v311/ATTRIB_FIX_FAILSTOP.md)
  no_reverse   standstill hold: no backward rolling and no strong braking command at standstill (see the function)
  lane_keep    lateral corridor bounds capped at LANE_KEEP_M from the reference line (no swerving into other lanes)

MPC_PLUS_DEBUG=<file> appends one JSON line per pred_ca activation (time, token, acceleration) and per no_reverse hold.
"""
from __future__ import annotations

import json
import os

import numpy as np

T_GAP = 1.0          # s, gap_lead headway
LANE_KEEP_M = 2.5    # m, lane_keep corridor half-width cap
CA_WINDOW = 5        # steps (0.5 s) for pred_ca
CA_MIN = -0.3        # m/s^2, pred_ca threshold
V_HOLD = 0.3         # m/s, no_reverse: below this forward speed the hold may apply
REV_TOL = 0.05       # m/s, no_reverse: backward speed that is always corrected
HOLD_DISP_M = 0.5    # m, no_reverse: a plan moving less than this over its horizon "wants to stay"
K_STOP = 1.0         # 1/s, no_reverse: a = -K_STOP * v
A_HOLD_MAX = 2.0     # m/s^2, no_reverse: cap of the hold command
V_LEAD_MIN = 1.0     # m/s, gap_lead_mv: leader speed below which the box is not lengthened
A_EMERG = -6.0       # m/s^2, brake_auth: planning braking bound (Apollo planning default; pred2plan config comment "#-6.0")
GAP_CAP_MARGIN = 1.0 # m, gap_lead_cap: clearance kept between the capped box and the ego's collision reference point
OFF_FRONT = 3.0      # m, pred2plan collision reference point ahead of the rear axle (SCMPCC off_front)
S_SAT = 0.9          # w14_brake: collision slack above which the plan admits a collision (phi is about 0.37 at the boundary)

NAMES = ("pred_nobias", "pred_raw", "pred_cv", "pred_ca", "pred_ca_keep", "gap_lead", "gap_lead_mv", "no_reverse", "lane_keep",
         "brake_auth", "fail_stop", "fail_stop2",
         "gap_lead_cap", "w14_brake")
REQUIRES = {"pred_ca": "pred_cv"}
EXCLUSIVE = [("gap_lead", "gap_lead_mv"), ("pred_raw", "pred_nobias"), ("pred_ca", "pred_ca_keep"), ("pred_raw", "pred_ca_keep"),
             ("pred_cv", "pred_ca_keep"), ("fail_stop", "fail_stop2"),
             ("gap_lead_cap", "gap_lead"), ("gap_lead_cap", "gap_lead_mv")]


def _modular():
    import simulation.modular_planner as mp
    from planner.planning_utils.obstacle_selection import ObstacleSelector
    return mp.ModularPlanner, ObstacleSelector


def _nd(planner):
    p = planner.planner.flattened_params
    return int(p["N"]), float(p["dt"])


def _wrap_select(post):
    """Run post(hard, soft, leader, ego_state, history) after the original select_obstacles (class-level patch)."""
    _, OS = _modular()
    sel0 = OS.select_obstacles

    def sel(self, ego_state, obstacles, stop_lines, history):
        hard, soft, leader = sel0(self, ego_state, obstacles, stop_lines, history)
        post(hard, soft, leader, ego_state, history)
        return hard, soft, leader
    OS.select_obstacles = sel


def pred_nobias(planner):
    from predictor.models.constvel.constvel import ConstVel
    init0 = ConstVel.__init__

    def init(self, config):
        init0(self, config)
        self.multimodality = False
    ConstVel.__init__ = init


def pred_raw(planner):
    MP, _ = _modular()

    def refine(self, obstacles, iteration, history):
        self.timestep_logs[iteration] = {"predicted_trajectory": [], "predicted_probability": [], "predicted_object_ids": [],
                                         "predicted_track_difficulty": [], "predicted_track_type": [],
                                         "ego_track_difficulty": [], "current_velocity": []}
        self.timestep_logs["metadata"]["iterations"] += 1
    MP.refine_obstacle_predictions = refine


def pred_cv(planner):
    pred_raw(planner)
    n, dt = _nd(planner)

    def post(hard, soft, leader, ego_state, history):
        for o in list(hard) + list(soft):
            if getattr(o, "is_dummy", False) or getattr(o, "pred_available", False):
                continue
            o.prediction(n, dt)
    _wrap_select(post)


def _speeds(history, token, n):
    out = []
    for frame in list(history.observation_buffer)[-(n + 1):]:
        o = next((a for a in frame.tracked_objects if a.metadata.track_token == token), None)
        out.append(None if o is None else float(o.velocity.magnitude()))
    return out


def pred_ca(planner):
    n, dt = _nd(planner)
    dbg = os.environ.get("MPC_PLUS_DEBUG")

    def post(hard, soft, leader, ego_state, history):
        for o in hard:
            if getattr(o, "is_dummy", False) or not getattr(o, "x_preds", None):
                continue
            v = _speeds(history, o.obj_num, CA_WINDOW)
            if len(v) < CA_WINDOW + 1 or any(x is None for x in v):
                continue
            a = (v[-1] - v[0]) / (CA_WINDOW * dt)
            if a >= CA_MIN:
                continue
            vk = np.maximum(float(o.v) + a * dt * np.arange(n + 1), 0.0)
            s = np.cumsum(np.concatenate([[0.0], vk[:-1] * dt]))
            x, y = o.x + s * np.cos(o.psi), o.y + s * np.sin(o.psi)
            for m in range(len(o.x_preds)):
                o.x_preds[m], o.y_preds[m] = x.copy(), y.copy()
                if m < len(o.psi_preds):
                    o.psi_preds[m] = np.full(n + 1, o.psi)
                if m < len(o.v_preds):
                    o.v_preds[m] = vk.copy()
            o.pred_available = True
            if dbg:
                with open(dbg, "a") as f:
                    f.write(json.dumps({"t": int(ego_state.time_point.time_us), "tok": str(o.obj_num), "a": round(a, 3),
                                        "v": round(float(o.v), 3)}) + "\n")
    _wrap_select(post)


def pred_ca_keep(planner):
    """W2 (MPC-general, out/dev_improve/WEAKNESS_CLASSES.md): constant-deceleration prediction for decelerating hard
    obstacles, applied right after the original ConstVel refinement. Every other obstacle keeps the original predictor
    (its +1.5 m/s first-mode offset is pred2plan-specific, W1, and is not changed here). Same CA rule as pred_ca."""
    MP, _ = _modular()
    n, dt = _nd(planner)
    dbg = os.environ.get("MPC_PLUS_DEBUG")
    ref0 = MP.refine_obstacle_predictions

    def refine(self, obstacles, iteration, history):
        out = ref0(self, obstacles, iteration, history)
        for o in obstacles:
            if getattr(o, "is_dummy", False) or not getattr(o, "x_preds", None):
                continue
            v = _speeds(history, o.obj_num, CA_WINDOW)
            if len(v) < CA_WINDOW + 1 or any(x is None for x in v):
                continue
            a = (v[-1] - v[0]) / (CA_WINDOW * dt)
            if a >= CA_MIN:
                continue
            vk = np.maximum(float(o.v) + a * dt * np.arange(n + 1), 0.0)
            s = np.cumsum(np.concatenate([[0.0], vk[:-1] * dt]))
            x, y = o.x + s * np.cos(o.psi), o.y + s * np.sin(o.psi)
            for m in range(len(o.x_preds)):
                o.x_preds[m], o.y_preds[m] = x.copy(), y.copy()
                if m < len(o.psi_preds):
                    o.psi_preds[m] = np.full(n + 1, o.psi)
                if m < len(o.v_preds):
                    o.v_preds[m] = vk.copy()
            o.pred_available = True
            if dbg:
                with open(dbg, "a") as f:
                    f.write(json.dumps({"keep": 1, "it": int(iteration), "tok": str(o.obj_num), "a": round(a, 3),
                                        "v": round(float(o.v), 3)}) + "\n")
        return out
    MP.refine_obstacle_predictions = refine


def gap_lead(planner, v_lead_min=None):
    def post(hard, soft, leader, ego_state, history):
        if leader is None:
            return
        v = float(ego_state.dynamic_car_state.speed)
        for o in hard:
            if o.obj_num == leader.obj_num and not getattr(o, "is_dummy", False):
                if v_lead_min is not None and abs(float(o.v)) < v_lead_min:
                    continue
                # pred2plan's longitudinal clearance uses 0.6 * l (l/2 + l/10): lengthen by T_GAP * v / 0.6
                o.l = o.l + T_GAP * v / 0.6
    _wrap_select(post)


def gap_lead_mv(planner):
    gap_lead(planner, v_lead_min=V_LEAD_MIN)


def no_reverse(planner):
    """Standstill hold. pred2plan gives the MPC the ego speed as a magnitude (dynamic_car_state.speed), so a car that
    rolls backwards is planned as if it moved forwards, and the plan's braking (replayed as the first control) speeds
    up the backward motion. Near standstill pred2plan's emergency branch also forces a_min into the plan. Both were seen
    in the discovery runs (out/dev_improve/debug/reverse_scan.json). Here, after the MPC has planned:
      - signed rear-axle speed < -REV_TOL: output a hold trajectory (current pose) whose command is a = -K_STOP * v,
        capped at A_HOLD_MAX, i.e. brake the backward motion;
      - 0 <= speed < V_HOLD and the plan moves less than HOLD_DISP_M over its horizon (the MPC wants to stay): the same
        hold trajectory (a = -K_STOP * v), so no strong braking command is issued at standstill.
    Otherwise the MPC plan is passed unchanged (a stopped car whose plan moves on starts again)."""
    import math
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    MP, _ = _modular()
    cpt0 = MP.compute_planner_trajectory
    dbg = os.environ.get("MPC_PLUS_DEBUG")

    def cpt(self, current_input):
        traj = cpt0(self, current_input)
        ego = current_input.history.current_state[0]
        v = float(ego.dynamic_car_state.rear_axle_velocity_2d.x)
        states = traj.get_sampled_trajectory()
        if v >= V_HOLD:
            return traj
        if v >= -REV_TOL:
            x0, y0, h0 = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading
            disp = max((s.rear_axle.x - x0) * math.cos(h0) + (s.rear_axle.y - y0) * math.sin(h0) for s in states)
            if disp >= HOLD_DISP_M:
                return traj
        a_hold = float(np.clip(-K_STOP * v, -A_HOLD_MAX, A_HOLD_MAX))
        dt_us = states[1].time_point.time_us - states[0].time_point.time_us
        pose = StateSE2(ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
        a_meas = float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
        out = []
        for i in range(len(states)):
            vi = v if i == 0 else max(v + a_hold * dt_us * 1e-6 * i, 0.0) if v >= 0 else min(v + a_hold * dt_us * 1e-6 * i, 0.0)
            out.append(EgoState.build_from_rear_axle(
                rear_axle_pose=pose, rear_axle_velocity_2d=StateVector2D(vi, 0.0),
                rear_axle_acceleration_2d=StateVector2D(a_meas if i == 0 else (a_hold if i == 1 else 0.0), 0.0),
                tire_steering_angle=float(ego.tire_steering_angle),
                time_point=TimePoint(ego.time_point.time_us + i * dt_us),
                vehicle_parameters=ego.car_footprint.vehicle_parameters))
        if dbg:
            with open(dbg, "a") as f:
                f.write(json.dumps({"hold_t": int(ego.time_point.time_us), "v": round(v, 3), "a_hold": round(a_hold, 3)}) + "\n")
        return InterpolatedTrajectory(out)
    MP.compute_planner_trajectory = cpt


def lane_keep(planner):
    solve0 = planner.planner.solve

    def solve(*a, **k):
        for key in ("wl", "wr"):
            if key in k and k[key] is not None:
                k[key] = np.minimum(np.asarray(k[key], float), LANE_KEEP_M)
        return solve0(*a, **k)
    planner.planner.solve = solve


def brake_auth(planner):
    """W4 (MPC-general, WEAKNESS_CLASSES.md): the planning braking bound a_min = -4.05 m/s^2 (the nuPlan comfort
    threshold) is widened to A_EMERG at run time, without recompiling the solver:
    - state lower bound on a_x at every node (lbx);
    - the constant term of the two braking half-spaces of the g-g diamond (ubg of rows 3 and 4 of each group of 4 in
      gg_ineq), i.e. -a_x -+ a_min*a_y/ay_max + a_min <= a_min - A_EMERG.
    Costs are unchanged, so braking beyond -4.05 is chosen only when the other costs (collision slack) require it."""
    import casadi as ca
    pl = planner.planner
    d = float(pl.a_min) - A_EMERG
    nc = pl.nonlinear_constraints
    off = int(nc["ic_eq"].shape[0] + nc["dynamics_eq"].shape[0])
    n_gg = int(nc["gg_ineq"].shape[0])
    ubg = ca.DM(pl.ubg)
    for r in range(n_gg):
        if r % 4 in (2, 3):
            ubg[off + r] = d
    pl.ubg = ubg
    upd0 = pl.update_box_constraints
    nu, ns = pl.n_controls * pl.N_edges, pl.n_states

    def upd(vmax, iteration):
        lbx, ubx = upd0(vmax, iteration)
        for k in range(pl.N_nodes):
            i = nu + k * ns + 4
            lbx[i] = min(float(lbx[i]), A_EMERG)
        return lbx, ubx
    pl.update_box_constraints = upd


def fail_stop(planner):
    """W12 fix: pred2plan-specific, so it is used only for cause attribution and is never part of MPC+
    (protocol/v311/ATTRIB_RESELECT.md). pred2plan's own emergency stop (BaseMPCC.solve: straight line, constant a_min,
    Warmstart const_ax) after more than 3 consecutive failed solves, at any speed. The original applies it only below
    0.3 m/s and otherwise keeps following the shifted previous plan with its last input repeated."""
    pl = planner.planner
    solve0 = pl.solve
    named = ("x0", "xref", "hard_obs", "soft_obs", "path", "wl", "wr", "iteration", "vmax")

    def solve(*a, **k):
        r = solve0(*a, **k)
        traj, u_full, x_full, success, cost = r
        x0 = np.array(k["x0"], float).reshape(-1).copy()
        # the original already applied its emergency stop when fail_streak > 3 and v < 0.3 (BaseMPCC.solve)
        if success or pl._fail_streak <= 3 or x0[3] < 0.3:
            return r
        vmax = k.get("vmax")
        if vmax is None:
            vmax = pl.config["controller"]["v_max"]
        x0[4] = pl.a_min
        x0[5] = 0.0
        x_full = np.array(x_full, float).copy()
        x_full[:pl.N, :] = pl.warmstarter.generate(x0, vmax=vmax, N=pl.N, dt=pl.dt).T
        pl._emergency_mode = True
        rest = {key: v for key, v in k.items() if key not in named}
        traj = pl.transform_state_to_trajectory(x_full=x_full, iteration=k["iteration"], **rest)
        return traj, u_full, x_full, success, cost
    pl.solve = solve


def fail_stop2(planner):
    """fail_stop that fires only after at least one successful solve (protocol/v311/ATTRIB_FIX_FAILSTOP.md).
    W12 is following a stale solved plan; at start-up no solved plan exists yet, and fail_stop braked hard there after
    cold-start failures that the original MPC recovers from. Identical to fail_stop once a solve has succeeded."""
    pl = planner.planner
    solve0 = pl.solve
    named = ("x0", "xref", "hard_obs", "soft_obs", "path", "wl", "wr", "iteration", "vmax")
    seen = {"ok": False}

    def solve(*a, **k):
        r = solve0(*a, **k)
        traj, u_full, x_full, success, cost = r
        if success:
            seen["ok"] = True
            return r
        x0 = np.array(k["x0"], float).reshape(-1).copy()
        # the original already applied its emergency stop when fail_streak > 3 and v < 0.3 (BaseMPCC.solve)
        if not seen["ok"] or pl._fail_streak <= 3 or x0[3] < 0.3:
            return r
        vmax = k.get("vmax")
        if vmax is None:
            vmax = pl.config["controller"]["v_max"]
        x0[4] = pl.a_min
        x0[5] = 0.0
        x_full = np.array(x_full, float).copy()
        x_full[:pl.N, :] = pl.warmstarter.generate(x0, vmax=vmax, N=pl.N, dt=pl.dt).T
        pl._emergency_mode = True
        rest = {key: v for key, v in k.items() if key not in named}
        traj = pl.transform_state_to_trajectory(x_full=x_full, iteration=k["iteration"], **rest)
        return traj, u_full, x_full, success, cost
    pl.solve = solve


def gap_lead_cap(planner):
    """W3 (C), S1 study (out/s1_study/S1_STUDY.md 4): gap_lead_mv with a cap. The leader box is lengthened towards
    T_GAP s of headway only while the leader moves, and never so far that it reaches the ego's current collision
    reference point (rear axle + OFF_FRONT): its clearance 0.6 * l stays at least GAP_CAP_MARGIN short of the current
    longitudinal distance, after pred2plan's ego radius term. Without the cap a delayed ego was already inside the box,
    the collision slack saturated from the start and the MPC ignored the lead."""
    import math
    ego_r = float(planner.planner.width) / 2.0

    def post(hard, soft, leader, ego_state, history):
        if leader is None:
            return
        v = float(ego_state.dynamic_car_state.speed)
        ra = ego_state.rear_axle
        fx, fy = ra.x + OFF_FRONT * math.cos(ra.heading), ra.y + OFF_FRONT * math.sin(ra.heading)
        for o in hard:
            if o.obj_num != leader.obj_num or getattr(o, "is_dummy", False) or abs(float(o.v)) < V_LEAD_MIN:
                continue
            dist = -((fx - o.x) * math.cos(o.psi) + (fy - o.y) * math.sin(o.psi))   # leader centre ahead of the point
            l_want = o.l + T_GAP * v / 0.6
            l_cap = (dist - ego_r * (1.0 + 0.12 * v) - GAP_CAP_MARGIN) / 0.6
            o.l = max(o.l, min(l_want, l_cap))
    _wrap_select(post)


def w14_brake(planner):
    """W14 (pred2plan-specific, out/dev_improve/WEAKNESS_CLASSES.md): pred2plan's collision term is bounded (phi <= 1,
    one slack per obstacle for the whole horizon, linear cost), so once a collision is unavoidable the slack saturates
    and braking harder no longer lowers the cost: the plan drives through the obstacle. Defect fix, labelled separately.
    When a successful solve has a hard-obstacle collision slack above S_SAT, the output follows the planned path with a
    braking profile instead: acceleration from the current value down to a_min at the jerk bound, held until standstill."""
    pl = planner.planner
    named = ("x0", "xref", "hard_obs", "soft_obs", "path", "wl", "wr", "iteration", "vmax")
    last = {}

    class _Tap:
        _w14 = True

        def __init__(self, f):
            self.f = f

        def __call__(self, *a, **k):
            res = self.f(*a, **k)
            last["x"] = np.asarray(res["x"]).ravel()
            return res

        def __getattr__(self, k):
            return getattr(self.f, k)

    def tapped(f):
        while f is not None:
            if getattr(type(f), "_w14", False):
                return True
            f = f.__dict__.get("f") if hasattr(f, "__dict__") else None
        return False

    solve0 = pl.solve

    def solve(*a, **k):
        if pl.solver is not None and not tapped(pl.solver):
            pl.solver = _Tap(pl.solver)
        last.pop("x", None)
        r = solve0(*a, **k)
        traj, u_full, x_full, success, cost = r
        xs = last.get("x")
        if not success or xs is None:
            return r
        n = pl.num_hard_obs * pl.S
        hard = list(k.get("hard_obs") or [])
        sl = xs[-n:]
        if not any(sl[o] > S_SAT for o in range(min(len(hard), n)) if not getattr(hard[o], "is_dummy", False)):
            return r
        X = np.array(x_full, float)
        seg = np.hypot(np.diff(X[:, 0]), np.diff(X[:, 1]))
        s_path = np.concatenate([[0.0], np.cumsum(seg)])
        if s_path[-1] < 0.5 or np.any(seg <= 0):
            return r
        x0 = np.array(k["x0"], float).reshape(-1)
        dt, m = pl.dt, X.shape[0]
        acc = np.maximum(min(float(x0[4]), 0.0) - float(pl.j_max) * dt * np.arange(m), float(pl.a_min))
        v, s = np.zeros(m), np.zeros(m)
        v[0] = max(float(x0[3]), 0.0)
        for i in range(1, m):
            v[i] = max(v[i - 1] + acc[i - 1] * dt, 0.0)
            s[i] = s[i - 1] + 0.5 * (v[i - 1] + v[i]) * dt
        acc[v <= 0.0] = 0.0
        s = np.minimum(s, s_path[-1])
        Xn = X.copy()
        psi = np.unwrap(X[:, 2])
        for c in range(X.shape[1]):
            Xn[:, c] = np.interp(s, s_path, psi if c == 2 else X[:, c])
        Xn[:, 3], Xn[:, 4] = v, acc
        rest = {key: val for key, val in k.items() if key not in named}
        traj = pl.transform_state_to_trajectory(x_full=Xn, iteration=k["iteration"], **rest)
        return traj, u_full, Xn, success, cost
    pl.solve = solve


PATCHES = {"pred_nobias": pred_nobias, "pred_raw": pred_raw, "pred_cv": pred_cv, "pred_ca": pred_ca,
           "pred_ca_keep": pred_ca_keep,
           "gap_lead": gap_lead, "gap_lead_mv": gap_lead_mv, "no_reverse": no_reverse, "lane_keep": lane_keep,
           "brake_auth": brake_auth, "fail_stop": fail_stop,
           "fail_stop2": fail_stop2, "gap_lead_cap": gap_lead_cap, "w14_brake": w14_brake}


def apply(planner, names):
    for n in names:
        if n not in PATCHES:
            raise ValueError(f"unknown MPC+ change {n}; known: {NAMES}")
        if n in REQUIRES and REQUIRES[n] not in names:
            raise ValueError(f"{n} needs {REQUIRES[n]}")
    for a, b in EXCLUSIVE:
        if a in names and b in names:
            raise ValueError(f"{a} and {b} cannot be combined")
    for n in names:
        PATCHES[n](planner)
    return list(names)

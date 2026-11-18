"""Dev probe (MPC_PLUS_OBS_PROBE=<file>, used by dev_variant.py). It only reads; behaviour is unchanged.

One JSON line per planner step:
- obstacle selection: hard and soft lists (within 30 m), the leader, and the non-moving objects within 30 m that
  remove_non_participating_obstacles dropped (outside the route drivable polygon, so the MPC never sees them)
- ego projection on the reference path (progress, lateral offset)
- corridor half-widths wl/wr at the ego and 10..50 m ahead (route roadblock polygon, SCMPCC parameters)
- solver slacks: path slack (one scalar per solve, cost q_ps * s^2, bound +-box_scale) and collision slacks of the
  hard obstacles (cost q_ho * s)
- the plan: every 10th node of the solution (x, y, vx)"""
import json
import os

import numpy as np


def install(planner):
    from planner.planning_utils.obstacle_selection import ObstacleSelector as OS
    out = open(os.environ["MPC_PLUS_OBS_PROBE"], "a")
    st = {}
    pl = planner.planner

    rm0 = OS.remove_non_participating_obstacles

    def rm(self, ego_token, obstacles):
        part, non = rm0(self, ego_token, obstacles)
        st["removed"] = [(o.track_token[:8], o.tracked_object_type.name, round(o.center.x, 2), round(o.center.y, 2),
                          round(o.box.length, 1), round(o.box.width, 1)) for o in non if o.track_token != ego_token]
        return part, non
    OS.remove_non_participating_obstacles = rm

    sel0 = OS.select_obstacles

    def sel(self, ego_state, obstacles, stop_lines, history):
        hard, soft, leader = sel0(self, ego_state, obstacles, stop_lines, history)
        ex, ey = ego_state.center.x, ego_state.center.y
        _, _, _, prog, lat = self.compute_projection_to_ref(ex, ey)

        def near(x, y):
            return (x - ex) ** 2 + (y - ey) ** 2 < 30 ** 2

        def desc(o):
            return (str(o.obj_num)[:8], getattr(o.obj_type, "name", str(o.obj_type)), round(float(o.x), 2), round(float(o.y), 2),
                    round(float(o.v), 2), round(float(o.l), 2), round(float(o.w), 2))
        st["sel"] = {"t": ego_state.time_point.time_us, "ego": [round(ex, 2), round(ey, 2), round(float(ego_state.dynamic_car_state.speed), 2)],
                     "prog": round(float(prog), 2), "lat": round(float(lat), 3),
                     "hard": [desc(o) for o in hard if not getattr(o, "is_dummy", False)],
                     "soft": [desc(o) for o in soft if not getattr(o, "is_dummy", False) and near(o.x, o.y)],
                     "removed_near": [r for r in st.get("removed", []) if near(r[2], r[3])],
                     "leader": str(leader.obj_num)[:8] if leader else None}
        return hard, soft, leader
    OS.select_obstacles = sel

    class Solver:
        def __init__(self, f):
            self.f = f

        def __call__(self, *a, **k):
            res = self.f(*a, **k)
            x = np.asarray(res["x"]).ravel()
            n, s = pl.num_hard_obs * pl.S, pl.S
            st["slack"] = {"path": [round(float(v), 3) for v in x[-(n + s):-n]], "coll": [round(float(v), 3) for v in x[-n:]]}
            return res

        def __getattr__(self, k):
            return getattr(self.f, k)

    solve0 = pl.solve

    def solve(*a, **k):
        if not isinstance(pl.solver, Solver):
            pl.solver = Solver(pl.solver)
        r = solve0(*a, **k)
        rec = dict(st.get("sel", {}), slack=st.get("slack"), success=bool(r[3]))
        x0 = np.asarray(k.get("x0")).ravel() if k.get("x0") is not None else None
        if x0 is not None:
            rec["x0_v_a_delta"] = [round(float(x0[3]), 3), round(float(x0[4]), 3), round(float(x0[5]), 4)]
        rec["vmax"] = None if k.get("vmax") is None else round(float(k["vmax"]), 3)
        osel = getattr(planner, "obstacle_selector", None)
        rec["dense"] = bool(getattr(osel, "traffic_is_dense", False))
        vt = getattr(osel, "v_traffic", None)
        rec["v_traffic"] = None if vt is None else round(float(vt), 3)
        wl, wr = k.get("wl"), k.get("wr")
        if wl is not None and "prog" in rec:
            su = np.linspace(0, pl.s_final, pl.M)
            ds = [0, 10, 20, 30, 40, 50]
            rec["wl"] = [round(float(np.interp(rec["prog"] + d, su, np.asarray(wl, float))), 2) for d in ds]
            rec["wr"] = [round(float(np.interp(rec["prog"] + d, su, np.asarray(wr, float))), 2) for d in ds]
        if getattr(pl, "x_opt", None) is not None:
            xo = np.asarray(pl.x_opt)
            rec["plan"] = [[round(float(v), 2) for v in xo[i, [0, 1, 3]]] for i in range(0, xo.shape[0], 10)]
            # (S1 study, 2026-11-18) planned acceleration: nodes 0-10 and every 10th node
            try:
                rec["plan_a"] = [round(float(xo[i, 4]), 2) for i in list(range(0, 11)) + list(range(20, xo.shape[0], 10))]
            except Exception:
                pass
        # (S1 study) predictions the MPC received for its hard obstacles: (x, y, v) at nodes 0, 10, ..., 50
        try:
            preds = []
            for o in k.get("hard_obs") or []:
                if getattr(o, "is_dummy", False) or not getattr(o, "x_preds", None):
                    continue
                xp, yp = np.asarray(o.x_preds[0], float), np.asarray(o.y_preds[0], float)
                vp = np.asarray(o.v_preds[0], float) if getattr(o, "v_preds", None) else np.full_like(xp, np.nan)
                idx = [i for i in range(0, len(xp), 10)]
                preds.append([str(o.obj_num)[:8], [[round(float(xp[i]), 2), round(float(yp[i]), 2), round(float(vp[i]), 2)] for i in idx]])
            rec["hard_pred"] = preds
        except Exception as ex:
            rec["hard_pred_err"] = repr(ex)[:120]
        out.write(json.dumps(rec) + "\n")
        out.flush()
        return r
    pl.solve = solve

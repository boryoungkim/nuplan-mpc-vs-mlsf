"""KMPC: 목적함수와 제약만으로 움직이는 MPC planner (nuPlan AbstractPlanner).

한 스텝:
  1. 측정 -> 추정기 갱신 (구동 dead time / tau, 마찰 mu, 관측 지연)
  2. 후보 차로 (유지 / 왼쪽 / 오른쪽) 마다 같은 최적화 문제(ocp.py)를 푼다.
     주변 물체는 관측 지연 + dead time 만큼 앞으로 굴린 뒤 가감속을 반영해 예측한다.
  3. 비용(+ 차로를 바꾸는 값 + 경로 이탈 값)이 가장 작은 후보를 고른다.
  4. 첫 명령을 궤적 노드 1 에 실어 낸다 (팀 실행기의 FirstControlReplayTracker 가 읽는 자리).
"""
import atexit
import json
import math
import os
import time
from types import SimpleNamespace
from typing import List, Type

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from ocp import LC, LF, LR, WB, EW, Ocp
from world import Estimator, LaneGraph, Tracks, predict, wrap

DT = 0.1


class KMPCPlanner(AbstractPlanner):
    requires_scenario = False

    def __init__(self, cfg=None, log_path=None):
        cfg = dict(cfg or {})
        if os.environ.get("KMPC_CFG"):
            cfg.update(json.loads(os.environ["KMPC_CFG"]))
        self.use_lc = bool(cfg.pop("lane_change", True))
        import world as _w
        _w.MU_LO0 = cfg.get("mu_lo0")
        self.use_est = bool(cfg.pop("estimate", True))
        self.use_lw = bool(cfg.pop("use_lane_width", True))      # 차로 폭을 지도에서 읽어 옆 여유를 정한다
        # solver: "ipopt"(기본) | "fatrop" | "ipopt2"(fatrop 과 같은 꼴을 IPOPT 로).  parallel: 후보 차로를 동시에 푼다
        kind = cfg.pop("solver", "ipopt")
        self.parallel = bool(cfg.pop("parallel", False))

        def make():
            if kind == "ipopt":
                return Ocp(cfg)
            from ocp2 import Ocp2
            return Ocp2(dict(cfg, solver="fatrop" if kind == "fatrop" else "ipopt"))
        self.ocps = [make() for _ in range(3)]              # 후보마다 solver 하나 (동시에 풀 수 있게)
        self.ocp = self.ocps[0]
        self.pool = None
        if self.parallel:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=3)
        self.solver_kind = kind
        self.c = self.ocp.c
        self.planner = self                       # 팀의 wrap_mpcc_status 가 planner.planner.solve 를 감싼다
        self.solver = SimpleNamespace(stats=lambda: self._stats)
        self._stats = {"return_status": "-", "iter_count": 0}
        self._fail_streak, self._emergency_mode = 0, False
        self.klog = []
        self.log_path = log_path or os.environ.get("KMPC_LOG")
        if self.log_path:
            atexit.register(self.dump)

    def __getstate__(self):
        # nuPlan 표준 시뮬레이션은 끝날 때 planner 를 통째로 저장(pickle)한다. solver 객체는 저장할 수 없으므로 이름만 남긴다
        return {"planner_name": "KMPC"}

    def __setstate__(self, state):
        pass

    def name(self) -> str:
        return "KMPC"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self.graph = LaneGraph(initialization.map_api, initialization.route_roadblock_ids)
        self.est, self.tracks = Estimator(DT), Tracks()
        self.active, self.u_hist, self.last_plan, self.step_no = None, [], None, 0

    def dump(self):
        with open(self.log_path, "w") as f:
            json.dump({"cfg": self.c, "solver": self.solver_kind, "parallel": self.parallel, "lane_change": self.use_lc, "estimate": self.use_est, "steps": self.klog}, f)

    def compute_planner_trajectory(self, current_input: PlannerInput):
        return self.solve(current_input)[0]

    # ------------------------------------------------------------------
    def _obstacles(self, path, objs, s_ego, d_ego, t_lead, d_lo, d_hi):
        ocp, c = self.ocp, self.c
        N, M = ocp.N, ocp.M
        so = np.full((M, N + 1), s_ego + 1e3); do = np.zeros((M, N + 1)); vo = np.zeros((M, N + 1))
        ob = np.zeros((M, 4)); ob[:, 0], ob[:, 1] = 2.5, 1.0
        cand = []
        sc = s_ego + LC
        for o in objs:
            dx, dy = o.center.x - self._xy[0], o.center.y - self._xy[1]
            if dx * dx + dy * dy > 120.0 ** 2:
                continue
            p = predict(path, o, self._opath.get(o.track_token), self.tracks.accel(o.track_token), t_lead, ocp.t_nodes, s_ego)
            # 뒤쪽은 90 m 까지 본다: 옆 차로에서 10 m/s 넘게 빨리 오는 차는 45 m 뒤에서도 차선변경을 막아야 한다
            if not (-90.0 < p["s0"] - sc < 115.0) or (abs(p["d0"]) > 7.5 and np.min(np.abs(p["do"])) > 5.0):
                continue
            ahead = p["so"][0] > sc
            c0 = abs(d_ego - p["do"][0]) - (p["hw"] + EW / 2 + c["m_lat"])
            if not ahead and c0 < 0:
                continue                  # 내 차로의 뒤차: 뒤차 몫이다 (옮겨 갈 차로의 뒤차만 내가 책임진다)
            p["ahead"] = ahead
            # 우선순위: 자차가 달릴 옆 범위(d_lo~d_hi)와 차체가 겹칠 수 있는 물체 먼저, 그다음 가까운 순
            reach = p["hw"] + EW / 2
            clear = float(np.min(np.maximum(p["do"] - (d_hi + reach), (d_lo - reach) - p["do"])))
            cand.append((0 if clear < 0 else 1, abs(p["so"][0] - sc) * (1.0 if ahead else 1.5), p))
        # 경로(route)를 벗어나는 차로는 벗어나는 지점을 '막힌 끝'으로 본다: 그 전에 돌아오거나 서야 한다
        if math.isfinite(path.s_off) and 0.0 < path.s_off - sc < 115.0:
            n = len(ocp.t_nodes)
            cand.append((0, path.s_off - sc, dict(so=np.full(n, path.s_off + 1.0), do=np.zeros(n), vo=np.zeros(n), hl=1.0,
                                                  hw=0.6, s0=path.s_off + 1.0, d0=0.0, v0=0.0, acc=0.0, token="route_end",
                                                  ahead=True)))
        cand.sort(key=lambda x: x[:2])
        used = []
        for j, (_, _, p) in enumerate(cand[:M]):
            so[j], do[j], vo[j] = p["so"], p["do"], p["vo"]
            ob[j] = (p["hl"], p["hw"], 1.0 if p["ahead"] else 0.0, 0.0 if p["ahead"] else 1.0)
            used.append(p)
        return so, do, vo, ob, used

    def solve(self, current_input: PlannerInput):
        t_wall = time.perf_counter()
        ego, obs = current_input.history.current_state
        ocp, c, est = self.ocp, self.c, self.est
        N = ocp.N
        ra = ego.rear_axle
        v, a = ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_acceleration_2d.x
        dl = ego.tire_steering_angle
        self._xy = (ego.center.x, ego.center.y)
        objs = list(obs.tracked_objects.tracked_objects)
        t_now = ego.time_point.time_us * 1e-6
        ts = [o.metadata.timestamp_us * 1e-6 for o in objs]
        age = float(np.clip(t_now - max(ts), 0.0, 1.0)) if ts else 0.0
        self.tracks.update(objs)
        if self.use_est:
            est.age = age
            est.measure(a, v, dl, ego.dynamic_car_state.angular_velocity, WB)
        e = est.as_dict()
        dead = est.dead
        pend = self.u_hist[-dead:] if dead else []          # 이미 보냈지만 아직 적용되지 않은 명령
        pend = [(0.0, 0.0)] * (dead - len(pend)) + pend
        u_prev = self.u_hist[-1][0] if self.u_hist else a
        e["sr_prev"] = self.u_hist[-1][1] if self.u_hist else 0.0     # 직전 조향 속도 명령 (comfort_mode=constraint 에서 쓴다)

        cands = self.graph.candidates(ego.center.x, ego.center.y, ra.heading,
                                      prefer=self.active.ids if self.active else ())
        if not self.use_lc:
            cands = cands[:1]
        self._opath = {}
        for o in objs:
            if (o.center.x - self._xy[0]) ** 2 + (o.center.y - self._xy[1]) ** 2 < 120.0 ** 2:
                vel = getattr(o, "velocity", None)
                if vel is None or math.hypot(vel.x, vel.y) < 0.5:
                    continue                                   # 서 있는 물체는 차로 경로가 필요 없다
                try:
                    self._opath[o.track_token] = self.graph.obj_path(o)
                except Exception:  # noqa: BLE001
                    self._opath[o.track_token] = None
        if self.active is not None and cands and not any(p is self.active for _, p in cands):
            heads = [p for _, p in cands if set(p.ids) & set(self.active.ids)]
            self.active = heads[0] if heads else None
        results, jobs = [], []
        for name, path in cands:
            s0, d0 = path.project(ra.x, ra.y)
            e0 = wrap(ra.heading - float(path.theta(s0)))
            if abs(e0) > 1.0 or abs(d0) > 6.0:
                continue
            x0 = np.array([s0, d0, e0, v, a, dl])
            for u in pend:
                x0 = ocp.step_np(x0, u, float(path.kappa(x0[0])), DT, est.tau)
            guess = None
            if path.ws is not None:
                Xw, Uw = path.ws
                tq = np.minimum(ocp.t_nodes + DT, ocp.t_nodes[-1])
                guess = (np.array([np.interp(tq, ocp.t_nodes, r) for r in Xw]),
                         np.array([np.interp(tq[:-1], ocp.t_nodes[:-1], r) for r in Uw]))
                guess[0][0] += Xw[3, -1] * np.maximum(ocp.t_nodes + DT - ocp.t_nodes[-1], 0.0)
                s_g = guess[0][0]
            else:
                s_g = x0[0] + max(v, 0.0) * ocp.t_nodes
            kap = path.kappa(s_g)
            v_lim = min(c["v_cap"], path.speed_limit or 1e9)
            # 곡선 속도: 편안한 옆 가속과 '추정 마찰의 일부' 중 작은 쪽으로 정한다 (미끄러운 길에서는 곡선 전에 줄인다)
            ay_use = min(c["ay_comf"], c["mu_use_curve"] * est.mu * 9.81)
            vref = np.minimum(v_lim, np.sqrt(ay_use / np.maximum(np.abs(kap), 1e-4)))
            dc0 = x0[1] + LC * math.sin(x0[2])
            # 달릴 수 있는 옆 범위 = 이 후보 차로 중심 ~ 자차(중심, 앞 끝)의 지금 위치.
            # 지도에 있는 후보 차로들 사이(span)에서는 자차를 따라 넓어져도 되지만, 그 밖으로는 줄어들기만 한다
            # (자차가 차로 밖으로 밀려나도 범위가 따라 넓어지지 않는다).
            # 차로 안에서 옆으로 쓸 수 있는 여유 = 차로 반폭 - 차체 반폭 - 0.1 m (지도에서 잰 폭; 없으면 기본값)
            fr_of = lambda q: c["lane_half_free"] if not (q.half_w and self.use_lw) else float(np.clip(q.half_w - EW / 2 - c["edge_margin"], 0.05, c["lane_half_free"]))
            free = fr_of(path)
            df0 = x0[1] + LF * math.sin(x0[2])
            dme = path.project(ego.center.x, ego.center.y, s0)[1]
            offs = [dme - q.project(ego.center.x, ego.center.y)[1] for _, q in cands]
            d_lo, d_hi = min(dc0, df0, 0.0) - free, max(dc0, df0, 0.0) + free
            prev = path.corr if (path.corr and path.corr[2] == self.step_no - 1) else None
            d_lo = max(d_lo, min(prev[0] if prev else d_lo, min(offs) - free))
            d_hi = min(d_hi, max(prev[1] if prev else d_hi, max(offs) + free))
            path.corr = (d_lo, d_hi, self.step_no)
            frs = [fr_of(q) for _, q in cands]
            e_lo = min(d_lo, min(o - f for o, f in zip(offs, frs)))                      # 도로 끝 = 후보 차로들의 바깥쪽 가장자리
            e_hi = max(d_hi, max(o + f for o, f in zip(offs, frs)))
            so, do, vo, ob, used = self._obstacles(path, objs, x0[0], dc0, age + dead * DT, d_lo, d_hi)
            jobs.append((name, path, x0, used, (x0, u_prev, kap, vref, so, do, vo, ob, e, d_lo, d_hi), guess, (e_lo, e_hi)))

        def run(i):
            o, args, guess, (e_lo, e_hi) = self.ocps[i], jobs[i][4], jobs[i][5], jobs[i][6]
            r = o.solve(*args, guess, e_lo, e_hi)
            if not r["ok"] and guess is not None:           # warm start 가 나빴으면 처음부터 한 번 더
                r2 = o.solve(*args, None, e_lo, e_hi)
                r2["ms"] += r["ms"]
                r = r2 if (r2["ok"] or r2["eq_viol"] < r["eq_viol"]) else r
            return r
        t_sol = time.perf_counter()
        sols = list(self.pool.map(run, range(len(jobs)))) if (self.pool and len(jobs) > 1) else [run(i) for i in range(len(jobs))]
        t_sol = (time.perf_counter() - t_sol) * 1e3
        for (name, path, x0, used, _, _, _), r in zip(jobs, sols):
            switch = 0.0 if (self.active is None and name == "keep") or path is self.active else c["W_SWITCH"]
            dist_off = path.s_off - x0[0]
            route = c["W_OFFROUTE"] * max(0.0, 1.0 - dist_off / c["ROUTE_D"]) if math.isfinite(dist_off) else 0.0
            r.update(name=name, path=path, total=r["cost"] + switch + route + (0.0 if r["ok"] else 1e7),
                     switch=switch, route=route, used=used, x0=x0)
            results.append(r)

        good = [r for r in results if r["ok"]]
        usable = [r for r in results if np.isfinite(r["X"]).all() and r["eq_viol"] < 0.3]
        best = min(good or usable, key=lambda r: r["total"]) if (good or usable) else None
        success = bool(good)
        self._fail_streak = 0 if success else self._fail_streak + 1
        b = min(-c["a_min"], est.mu * 9.81) if not c.get("a_emerg") else min(float(c["a_emerg"]), est.mu * 9.81)   # [F1]
        if best is not None:
            self.active = best["path"]
            for r in results:
                r["path"].ws = (r["X"], r["U"]) if r["ok"] else None
            ua, sr = float(best["U"][0, 0]), float(best["U"][1, 0])
            X, path = best["X"], best["path"]
            self._stats = {"return_status": best["status"], "iter_count": best["iter"]}
            self._emergency_mode = False
        else:
            # 어느 후보도 풀리지 않았다: 직전 계획의 다음 명령을 쓰고, 그것도 없으면 낼 수 있는 최대 제동
            self._emergency_mode = True
            self._stats = {"return_status": "no_candidate_solved", "iter_count": 0}
            lp = self.last_plan
            if lp is not None and lp["k"] + 1 < lp["U"].shape[1] and self._fail_streak <= 5:
                lp["k"] += 1
                ua, sr = float(lp["U"][0, lp["k"]]), float(lp["U"][1, lp["k"]])
            else:
                # 낼 수 있는 최대 제동. 조향각은 0 쪽으로 푼다 (옆 힘이 마찰을 다 쓰면 제동이 안 걸린다)
                ua = -b if v > 0.05 else 0.0
                sr = float(np.clip(-dl / (c["steer_c2"] * DT), -c["sr_max"], c["sr_max"]))
            X = path = None
        if best is not None:
            self.last_plan = {"U": best["U"], "k": 0}
        self.u_hist.append((ua, sr))
        est.command(ua, sr)
        self.step_no += 1

        # ---- 출력 궤적: 노드 0 = 측정 상태, 노드 1 의 가속/조향 칸 = 이번 명령 ----
        vp = ego.car_footprint.vehicle_parameters
        t0 = ego.time_point.time_us
        st: List[EgoState] = [ego_state(ra.x, ra.y, ra.heading, v, a, dl, t0, vp)]
        if X is not None:
            px, py, pth = path.pose(X[0], X[1])
            tt = dead * DT + ocp.t_nodes
            for k in range(N + 1):
                if tt[k] < DT - 1e-6:
                    continue
                if not st[1:] and tt[k] > DT + 1e-6:        # dead >= 2: t+0.1 노드를 사이에 넣는다
                    f = DT / tt[k]
                    st.append(ego_state(ra.x + f * (px[k] - ra.x), ra.y + f * (py[k] - ra.y), ra.heading,
                                        max(v + a * DT, 0.0), ua, dl + sr * DT, t0 + int(DT * 1e6), vp))
                first = not st[1:]
                st.append(ego_state(px[k], py[k], pth[k] + X[2, k], max(X[3, k], 0.0), ua if first else X[4, k],
                                    dl + sr * DT if first else X[5, k], t0 + int(round(tt[k] * 1e6)), vp))
        else:
            x, y, h, vv = ra.x, ra.y, ra.heading, v
            for k in range(1, 31):
                x, y = x + vv * math.cos(h) * DT, y + vv * math.sin(h) * DT
                vv = max(vv + ua * DT, 0.0)
                st.append(ego_state(x, y, h, vv, ua, dl + sr * DT if k == 1 else dl, t0 + int(k * DT * 1e6), vp))

        lead = None
        if best is not None:
            fr = [p for p in best["used"] if p["ahead"] and abs(p["do"][0] - (best["x0"][1] + LC * math.sin(best["x0"][2])))
                  < p["hw"] + EW / 2 + c["m_lat"]]
            if fr:
                p = min(fr, key=lambda q: q["so"][0])
                lead = dict(gap=float(p["so"][0] - best["x0"][0] - p["hl"] - LF), v=p["v0"], acc=p["acc"])
        self.klog.append(dict(
            i=current_input.iteration.index, t=t_now, v=v, a=a, ua=ua, sr=sr, chosen=best["name"] if best else None,
            success=success, fail_streak=self._fail_streak, est=e, lead=lead, n_obj=len(objs),
            cands=[dict(name=r["name"], ok=r["ok"], status=r["status"], iter=r["iter"], ms=round(r["ms"], 1),
                        total=round(r["total"], 2), switch=r["switch"], route=round(r["route"], 1),
                        eps_max=round(r["eps_max"], 3), d0=round(float(r["x0"][1]), 2),
                        terms={k: round(x, 2) for k, x in r["terms"].items()}) for r in results],
            objs=[] if best is None else [dict(tok=q["token"][:6], ds=round(q["s0"] - float(best["x0"][0]), 1),
                                                d=round(q["d0"], 2), v=round(q["v0"], 1), acc=round(q["acc"], 1),
                                                ahead=bool(q["ahead"]), d_end=round(float(q["do"][-1]), 2))
                                           for q in best["used"]],
            lanes=[] if best is None else best["path"].ids[:8],
            solve_ms=round(t_sol, 1), wall_ms=round((time.perf_counter() - t_wall) * 1e3, 1)))
        return InterpolatedTrajectory(st), None, None, success


def ego_state(x, y, h, v, a, dl, t_us, vp):
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(float(x), float(y), float(h)), rear_axle_velocity_2d=StateVector2D(float(v), 0.0),
        rear_axle_acceleration_2d=StateVector2D(float(a), 0.0), tire_steering_angle=float(dl),
        time_point=TimePoint(int(t_us)), vehicle_parameters=vp)

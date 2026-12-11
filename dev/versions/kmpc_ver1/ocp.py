"""KMPC 최적화 문제 (CasADi + IPOPT).

차로 중심선 기준 좌표(s = 진행 거리, d = 옆 offset, e = 방향 오차)에서 푼다.
    상태 x = [s, d, e, v, a, delta]      입력 u = [ua (가속 명령), sr (조향 속도 명령)]
    구동 지연은 모델에 들어 있다:  a+ = a + dt/(dt+tau) * (ua - a)   (tau = 추정값)
조건문 보정은 없다. 안전은 모두 아래 식으로 들어간다.
    (1) 차간 안전 제약   gap >= d0 + t_react*v + max(v^2 - vo^2, 0) / (2 b)     [앞 차]
                          gap >= d0r + T_r*max(vo - v, 0) + max(vo^2 - v^2, 0) / (2 b_o)   [옮겨 갈 차로의 뒤차]
        옆으로 충분히 떨어져 있으면(옆 여유 c > 0) 풀린다:  h = gap - safe + G * max(c, 0) >= -eps_k
        eps_k 는 시점마다 따로 두고 선형 + 2차 벌점을 준다 (위반이 클수록 벌점이 계속 커진다 = 포기하지 않는다).
    (2) 마찰 한계        a^2 + (v^2 tan(delta) / L)^2 <= (mu g)^2      (mu = 추정값)
    (2') 승차감 한계(jerk, yaw 가속, 옆 가속)는 한계 안쪽에서는 0, 넘는 만큼 2차 벌점 (급할 때만 넘는다)
    (3) 편안한 차간 비용 w_h * max(d0 + T_h v - gap, 0)^2   (같은 옆 여유로 풀림)
t_react = 관측 지연 + 구동 dead time + tau (모두 추정값), b = min(제동 한계, mu g).
"""
import time

import casadi as ca
import numpy as np

# 차량 (nuPlan pacifica): 뒤축 기준 길이
WB, LF, LR, LC, EW = 3.089, 4.049, 1.127, 1.461, 2.297
G_ACC = 9.81

CFG = dict(
    dt1=0.1, n1=20, dt2=0.2, n2=15,          # 0.1 s x 20 + 0.2 s x 15 = 5.0 s
    M=10,                                     # 최적화에 넣는 주변 물체 수
    a_max=2.4, a_min=-4.05, delta_max=0.52, sr_max=0.7, v_cap=13.0, ay_comf=3.0,
    steer_c1=0.0, steer_c2=0.667,             # plant 실측: 이번 스텝 회전은 현재 조향각으로, 조향각은 0.667*dt*sr 만큼 변한다
    # 비용 가중치
    w_v=1.0, w_d=1.0, w_e=20.0, w_a=1.0, w_j=2.0, w_du=4.0, w_sr=30.0, w_ay=1.0, w_h=3.0, w_lane=20000.0, w_lane1=2000.0,
    w_eps1=2000.0, w_eps2=500.0, w_fric=1.0e4, w_neg=500.0,
    w_band=60.0, jerk_comf=3.8, yawacc_comf=1.7, ay_band=4.4,   # nuPlan 승차감 한계 바로 안쪽부터 벌점
    # 차간
    d0=2.0, T_h=1.0, d0r=2.0, T_r=0.8, b_other=3.0, G_lat=40.0, m_lat=0.5, lane_half_free=0.6,
    # 차선변경 선택
    W_SWITCH=300.0, W_OFFROUTE=4000.0,
    max_iter=80, ipopt={},
)


def sp(x, r=0.05):
    """매끄러운 max(x, 0)."""
    return 0.5 * (x + ca.sqrt(x * x + r * r))


def sabs(x, r=0.05):
    return ca.sqrt(x * x + r * r)


class Ocp:
    def __init__(self, cfg=None):
        c = self.c = dict(CFG, **(cfg or {}))
        self.dts = np.r_[np.full(c["n1"], c["dt1"]), np.full(c["n2"], c["dt2"])]
        self.N, self.M = len(self.dts), c["M"]
        self.t_nodes = np.r_[0.0, np.cumsum(self.dts)]
        self._build()
        self.last = {}

    # ---- 모델 한 스텝 (numpy; dead time 만큼 미리 굴릴 때와 초기 추정에 쓴다) ----
    def step_np(self, x, u, kap, dt, tau):
        s, d, e, v, a, dl = x
        c = self.c
        al = dt / (dt + tau)
        a2 = a + al * (u[0] - a)
        de = dl + c["steer_c1"] * dt * u[1]
        sd = v * np.cos(e) / max(1.0 - d * kap, 0.2)
        return np.array([s + dt * sd, d + dt * v * np.sin(e), e + dt * (v * np.tan(de) / WB - kap * sd),
                         v + dt * a2, a2, dl + c["steer_c2"] * dt * u[1]])

    def _build(self):
        c, N, M = self.c, self.N, self.M
        X = ca.SX.sym("X", 6, N + 1)
        U = ca.SX.sym("U", 2, N)
        E = ca.SX.sym("E", 1, N)       # 차간 안전 제약 slack (시점마다)
        F = ca.SX.sym("F", 1, N)       # 마찰 제약 slack
        x0 = ca.SX.sym("x0", 6)
        uprev = ca.SX.sym("uprev")
        kap = ca.SX.sym("kap", N + 1)
        vref = ca.SX.sym("vref", N + 1)
        so = ca.SX.sym("so", M, N + 1)
        do = ca.SX.sym("do", M, N + 1)
        vo = ca.SX.sym("vo", M, N + 1)
        ob = ca.SX.sym("ob", M, 4)     # [반길이, 반폭, 앞 차 여부, 뒤차 여부]
        sc = ca.SX.sym("sc", 6)        # [tau, b, mu*g, t_react, d_lo, d_hi]
        tau, b, mug, t_react, d_lo, d_hi = [sc[i] for i in range(6)]

        g, lbg, ubg = [], [], []
        J = 0
        terms = {k: 0 for k in ("speed", "lateral", "comfort", "headway", "slack", "fric", "lane")}
        g.append(X[:, 0] - x0); lbg += [0] * 6; ubg += [0] * 6
        for k in range(N):
            dt = float(self.dts[k])
            s, d, e, v, a, dl = [X[i, k] for i in range(6)]
            ua, sr = U[0, k], U[1, k]
            al = dt / (dt + tau)
            a2 = a + al * (ua - a)
            de = dl + c["steer_c1"] * dt * sr
            sd = v * ca.cos(e) / (1 - d * kap[k])
            xn = ca.vertcat(s + dt * sd, d + dt * v * ca.sin(e), e + dt * (v * ca.tan(de) / WB - kap[k] * sd),
                            v + dt * a2, a2, dl + c["steer_c2"] * dt * sr)
            g.append(X[:, k + 1] - xn); lbg += [0] * 6; ubg += [0] * 6

            jerk = (a2 - a) / dt
            s, d, e, v, a, dl = [X[i, k + 1] for i in range(6)]
            w = dt / c["dt1"]
            yaw_acc = v * c["steer_c2"] * sr / WB
            ay = v * v * ca.tan(dl) / WB
            du = ua - (uprev if k == 0 else U[0, k - 1])
            t_sp = c["w_v"] * (v - vref[k + 1]) ** 2 + c["w_neg"] * sp(-v) ** 2
            t_lat = c["w_d"] * d ** 2 + c["w_e"] * e ** 2
            t_cf = c["w_a"] * a ** 2 + c["w_j"] * (ua - a) ** 2 + c["w_du"] * du ** 2 + c["w_sr"] * sr ** 2 \
                + c["w_ay"] * ay ** 2 + c["w_band"] * (sp(sabs(jerk) - c["jerk_comf"]) ** 2
                                                       + sp(sabs(yaw_acc) - c["yawacc_comf"]) ** 2
                                                       + sp(sabs(ay) - c["ay_band"]) ** 2)
            dc = d + LC * ca.sin(e)                               # 차체 중심의 옆 위치
            t_ln = 0                                              # 차로(도로) 밖으로 나간 만큼: 차체 중심과 앞 끝
            for dp in (dc, d + LF * ca.sin(e)):
                out = sp(dp - d_hi) + sp(d_lo - dp)
                t_ln += c["w_lane1"] * out + c["w_lane"] * out ** 2
            t_hw = 0
            for j in range(M):
                hl, hw, pa, pb = ob[j, 0], ob[j, 1], ob[j, 2], ob[j, 3]
                cl = sabs(dc - do[j, k + 1]) - (hw + EW / 2 + c["m_lat"])       # 옆 여유
                relief = c["G_lat"] * sp(cl)
                gap_a = so[j, k + 1] - s - (hl + LF)
                safe_a = c["d0"] + t_react * v + sp(v * v - vo[j, k + 1] ** 2, 0.5) / (2 * b)
                gap_b = s - so[j, k + 1] - (hl + LR)
                vb = vo[j, k + 1]
                safe_b = c["d0r"] + c["T_r"] * sp(vb - v) + sp(vb * vb - v * v, 0.5) / (2 * c["b_other"])
                h = pa * (gap_a - safe_a) + pb * (gap_b - safe_b) + relief + (1 - pa - pb) * 100.0
                g.append(h + E[0, k]); lbg.append(0); ubg.append(ca.inf)
                t_hw += pa * c["w_h"] * sp(c["d0"] + c["T_h"] * v - gap_a - relief, 0.2) ** 2
            g.append(mug * mug - a * a - ay * ay + F[0, k]); lbg.append(0); ubg.append(ca.inf)
            t_sl = c["w_eps1"] * E[0, k] + c["w_eps2"] * E[0, k] ** 2
            t_fr = c["w_fric"] * F[0, k]
            for name, t in (("speed", t_sp), ("lateral", t_lat), ("comfort", t_cf), ("headway", t_hw),
                            ("slack", t_sl), ("fric", t_fr), ("lane", t_ln)):
                terms[name] += w * t
                J += w * t
        z = ca.vertcat(ca.vec(X), ca.vec(U), ca.vec(E), ca.vec(F))
        p = ca.vertcat(x0, uprev, kap, vref, ca.vec(so), ca.vec(do), ca.vec(vo), ca.vec(ob), sc)
        self.nx, self.nu = 6 * (N + 1), 2 * N
        ip = {"print_level": 0, "sb": "yes", "max_iter": c["max_iter"], "tol": 1e-3,
              "acceptable_tol": 5e-2, "acceptable_iter": 3, "warm_start_init_point": "yes",
              "mu_init": 1e-2, "mu_strategy": "adaptive", "linear_solver": "mumps"}
        ip.update(c.get("ipopt", {}))
        opts = {"expand": False, "print_time": False, "ipopt": ip}
        self.solver = ca.nlpsol("kmpc", "ipopt", {"x": z, "p": p, "f": J, "g": ca.vertcat(*g)}, opts)
        self.f_terms = ca.Function("terms", [z, p], [ca.vertcat(*[terms[k] for k in terms]), ca.vertcat(*g)])
        self.term_names = list(terms)
        self.lbg, self.ubg = np.array(lbg, float), np.array([1e19 if u == ca.inf else u for u in ubg], float)
        self.n_z = z.shape[0]
        self.eq_rows = np.where(self.ubg < 1e18)[0]

    def solve(self, x0, uprev, kap, vref, so, do, vo, ob, est, d_lo, d_hi, guess=None):
        """est: dict(tau, b, mu, t_react). 반환: dict(X, U, cost, terms, ok, status, iter, ms, eps_max)."""
        c, N = self.c, self.N
        mug = est["mu"] * G_ACC
        b = min(-c["a_min"], mug)
        p = np.r_[x0, uprev, kap, vref, so.T.ravel(), do.T.ravel(), vo.T.ravel(), ob.T.ravel(),
                  est["tau"], b, mug, est["t_react"], d_lo, d_hi]
        if guess is None:
            Xg = np.zeros((6, N + 1)); Xg[:, 0] = x0
            for k in range(N):
                Xg[:, k + 1] = self.step_np(Xg[:, k], (min(0.0, x0[4]), 0.0), kap[k], self.dts[k], est["tau"])
                Xg[3, k + 1] = max(Xg[3, k + 1], 0.0)
            Ug = np.zeros((2, N))
        else:
            Xg, Ug = guess
            Xg = Xg.copy(); Xg[:, 0] = x0
        z0 = np.r_[Xg.T.ravel(), Ug.T.ravel(), np.full(N, 0.1), np.full(N, 0.01)]
        lbx = np.full(self.n_z, -1e19); ubx = np.full(self.n_z, 1e19)
        Xl = np.tile(np.array([-1e19, -1e19, -1.2, -1.0, -1e19, -c["delta_max"]])[:, None], (1, N + 1))
        Xu = np.tile(np.array([1e19, 1e19, 1.2, 40.0, 1e19, c["delta_max"]])[:, None], (1, N + 1))
        Xl[:, 0], Xu[:, 0] = -1e19, 1e19
        lbx[:self.nx], ubx[:self.nx] = Xl.T.ravel(), Xu.T.ravel()
        Ul = np.tile(np.array([-b, -c["sr_max"]])[:, None], (1, N))
        Uu = np.tile(np.array([c["a_max"], c["sr_max"]])[:, None], (1, N))
        lbx[self.nx:self.nx + self.nu], ubx[self.nx:self.nx + self.nu] = Ul.T.ravel(), Uu.T.ravel()
        lbx[self.nx + self.nu:] = 0.0
        t0 = time.perf_counter()
        try:
            r = self.solver(x0=z0, p=p, lbx=lbx, ubx=ubx, lbg=self.lbg, ubg=self.ubg)
            st = self.solver.stats()
            z = np.array(r["x"]).ravel()
            status, it = st["return_status"], int(st["iter_count"])
        except Exception as ex:  # noqa: BLE001
            z, status, it = z0, "exception:" + type(ex).__name__, 0
        ms = (time.perf_counter() - t0) * 1e3
        tv, gv = self.f_terms(z, p)
        tv, gv = np.array(tv).ravel(), np.array(gv).ravel()
        eq = float(np.max(np.abs(gv[self.eq_rows])))
        ok = status in ("Solve_Succeeded", "Solved_To_Acceptable_Level") or (np.isfinite(z).all() and eq < 2e-2)
        X = z[:self.nx].reshape(N + 1, 6).T
        U = z[self.nx:self.nx + self.nu].reshape(N, 2).T
        E = z[self.nx + self.nu:self.nx + self.nu + N]
        return dict(X=X, U=U, cost=float(tv.sum()), terms=dict(zip(self.term_names, map(float, tv))), ok=bool(ok),
                    status=status, iter=it, ms=ms, eps_max=float(E.max()), eq_viol=eq)

"""KMPC 가 보는 세계: 차로 경로(유지/좌/우 후보), 주변 물체 예측, 불확실성 추정."""
import math
from collections import deque

import numpy as np

G_ACC = 9.81
MU_LO0 = None


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _smooth(v, n=5):
    k = np.ones(n) / n
    return np.convolve(np.pad(v, n // 2, mode="edge"), k, mode="valid")


class RefPath:
    """차로 중심선. 1 m 간격으로 다시 찍고 방향과 곡률을 구한다. d > 0 = 진행 방향 왼쪽."""

    def __init__(self, xy, ids, s_head, s_off):
        xy = np.asarray(xy, float)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        keep = np.r_[True, seg > 1e-6]
        xy = xy[keep]
        s_raw = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        self.length = float(s_raw[-1])
        self.s = np.arange(0.0, self.length, 1.0)
        self.x, self.y = np.interp(self.s, s_raw, xy[:, 0]), np.interp(self.s, s_raw, xy[:, 1])
        th = np.unwrap(np.arctan2(np.gradient(self.y), np.gradient(self.x)))
        self.th = _smooth(th, 5)
        self.kap = np.clip(_smooth(np.gradient(self.th), 7), -0.2, 0.2)
        self.ids, self.s_head, self.s_off = list(ids), s_head, s_off   # s_off: 경로(route)를 벗어나는 지점
        self.ws = None          # warm start (X, U)
        self.corr = None        # (d_lo, d_hi, step) 달릴 수 있는 옆 범위
        self.speed_limit = None
        self.half_w = None      # 차로 반폭 [m] (지도에서 잰 값; 없으면 기본값을 쓴다)

    def project(self, x, y, hint=None):
        if hint is None:
            lo, hi = 0, len(self.s)
        else:
            lo, hi = max(0, int(hint) - 40), min(len(self.s), int(hint) + 60)
        i = lo + int(np.argmin((self.x[lo:hi] - x) ** 2 + (self.y[lo:hi] - y) ** 2))
        c, s = math.cos(self.th[i]), math.sin(self.th[i])
        dx, dy = x - self.x[i], y - self.y[i]
        return float(self.s[i] + dx * c + dy * s), float(-dx * s + dy * c)

    def project_many(self, xs, ys, hint):
        lo, hi = max(0, int(hint) - 110), min(len(self.s), int(hint) + 160)
        d2 = (self.x[None, lo:hi] - xs[:, None]) ** 2 + (self.y[None, lo:hi] - ys[:, None]) ** 2
        i = lo + np.argmin(d2, axis=1)
        c, sn = np.cos(self.th[i]), np.sin(self.th[i])
        dx, dy = xs - self.x[i], ys - self.y[i]
        return self.s[i] + dx * c + dy * sn, -dx * sn + dy * c

    def theta(self, s):
        return np.interp(s, self.s, self.th)

    def kappa(self, s):
        return np.interp(s, self.s, self.kap)

    def pose(self, s, d):
        th = self.theta(s)
        return np.interp(s, self.s, self.x) - d * np.sin(th), np.interp(s, self.s, self.y) + d * np.cos(th), th


class LaneGraph:
    def __init__(self, map_api, route_ids):
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer
        self.m, self.route, self.L = map_api, set(route_ids), SemanticMapLayer
        self._xy, self.paths, self.opaths, self.olane = {}, [], {}, {}

    def xyh(self, lane):
        if lane.id not in self._xy:
            dp = lane.baseline_path.discrete_path
            self._xy[lane.id] = np.array([[p.x, p.y, p.heading] for p in dp])
        return self._xy[lane.id]

    def on_route(self, lane):
        return lane.get_roadblock_id() in self.route

    def locate(self, x, y, heading, prefer=(), route_bonus=1.5):
        from nuplan.common.actor_state.state_representation import Point2D
        prox = self.m.get_proximal_map_objects(Point2D(x, y), 4.0, [self.L.LANE, self.L.LANE_CONNECTOR])
        best, bc = None, 1e9
        for objs in prox.values():
            for o in objs:
                a = self.xyh(o)
                i = int(np.argmin((a[:, 0] - x) ** 2 + (a[:, 1] - y) ** 2))
                dist, dh = math.hypot(a[i, 0] - x, a[i, 1] - y), abs(wrap(heading - a[i, 2]))
                if dh > 1.0:
                    continue
                cost = dist + 2.0 * dh - (route_bonus if self.on_route(o) else 0.0) - (0.3 if o.id in prefer else 0.0)
                if cost < bc:
                    best, bc = o, cost
        return best

    def _pick(self, cur, edges, fwd):
        h0 = self.xyh(cur)[-1 if fwd else 0, 2]
        return min(edges, key=lambda e: abs(wrap(self.xyh(e)[0 if fwd else -1, 2] - h0)))

    def obj_path(self, o):
        """주변 차가 지금 있는 차로를 따라가는 경로 (갈림길에서는 방향 변화가 가장 작은 쪽). 차로 밖 물체는 None."""
        c = o.center
        p = self.olane.get(o.track_token)
        if p is not None:
            s, d = p.project(c.x, c.y)
            if abs(d) < 2.5 and 1.0 < s < p.length - 60.0:
                return p
        lane = self.locate(c.x, c.y, c.heading, route_bonus=0.0)
        if lane is None:
            self.olane.pop(o.track_token, None)
            return None
        if lane.id not in self.opaths:
            if len(self.opaths) > 60:
                self.opaths.clear()
            self.opaths[lane.id] = self.build(lane, ahead=200.0, behind=5.0, follow_route=False)
        self.olane[o.track_token] = self.opaths[lane.id]
        return self.opaths[lane.id]

    def half_width(self, lane):
        """차로 중심선에서 차로 가장자리까지의 거리 (중심선 위 여러 점에서 잰 값의 아래쪽 20%).
        nuPlan 차로는 3.0~3.7 m 로 제각각이라, 고정값을 쓰면 좁은 차로에서 도로 밖으로 나간다."""
        try:
            from shapely.geometry import Point
            ext, a = lane.polygon.exterior, self.xyh(lane)
            ds = [ext.distance(Point(x, y)) for x, y in a[len(a) // 8:len(a) - len(a) // 8:max(1, len(a) // 12), :2]]
            return float(np.percentile(ds, 20)) if ds else None
        except Exception:  # noqa: BLE001
            return None

    def build(self, lane, ahead=220.0, behind=50.0, follow_route=True):
        def plen(a):
            return float(np.sum(np.hypot(*np.diff(a[:, :2], axis=0).T)))
        back, ids_b, cur, acc = [], [], lane, 0.0
        while acc < behind and cur.incoming_edges:
            on = [e for e in cur.incoming_edges if self.on_route(e)] if follow_route else []
            cur = self._pick(cur, on or cur.incoming_edges, False)
            back.insert(0, self.xyh(cur)[:, :2]); ids_b.insert(0, cur.id); acc += plen(self.xyh(cur))
        s_head = acc
        fwd, ids_f, cur = [self.xyh(lane)[:, :2]], [lane.id], lane
        acc = plen(self.xyh(lane))
        s_off = math.inf if self.on_route(lane) else s_head
        while acc < ahead and cur.outgoing_edges:
            on = [e for e in cur.outgoing_edges if self.on_route(e)] if follow_route else []
            if not on and s_off == math.inf:
                s_off = s_head + acc
            cur = self._pick(cur, on or cur.outgoing_edges, True)
            fwd.append(self.xyh(cur)[:, :2]); ids_f.append(cur.id); acc += plen(self.xyh(cur))
        p = RefPath(np.concatenate(back + fwd), ids_b + ids_f, s_head, s_off)
        sl = getattr(lane, "speed_limit_mps", None)
        p.speed_limit = float(sl) if sl else None
        if follow_route:
            p.half_w = self.half_width(lane)
        return p

    def path_for(self, lane, x, y):
        """이 차로를 지나는 저장된 경로(앞으로 120 m 이상 남은 것)를 다시 쓴다. 없으면 새로 만든다."""
        for p in self.paths:
            if lane.id in p.ids:
                s, _ = p.project(x, y)
                if p.length - s > 120.0 and s > 5.0:
                    return p
        p = self.build(lane)
        self.paths = [q for q in self.paths if lane.id not in q.ids][-5:] + [p]
        return p

    def candidates(self, x, y, heading, prefer=()):
        """[(이름, RefPath)] : keep, left, right. 옆 차로는 지도에 있는 같은 방향 차로만."""
        lane = self.locate(x, y, heading, prefer)
        if lane is None:
            return []
        out = [("keep", self.path_for(lane, x, y))]
        try:
            left, right = lane.adjacent_edges
        except Exception:  # noqa: BLE001  (교차로 연결 차로에는 옆 차로 정보가 없다)
            left = right = None
        for name, adj in (("left", left), ("right", right)):
            if adj is not None:
                out.append((name, self.path_for(adj, x, y)))
        return out


class Tracks:
    """주변 물체 속도 이력 -> 가감속 추정."""

    def __init__(self):
        self.h = {}

    def update(self, objs):
        seen = set()
        for o in objs:
            vel = getattr(o, "velocity", None)
            v = 0.0 if vel is None else math.hypot(vel.x, vel.y)
            t = o.metadata.timestamp_us * 1e-6
            q = self.h.setdefault(o.track_token, deque(maxlen=8))
            if not q or t > q[-1][0] + 1e-3:
                q.append((t, v))
            seen.add(o.track_token)
        for k in [k for k in self.h if k not in seen]:
            del self.h[k]

    def accel(self, token):
        q = self.h.get(token)
        if not q or len(q) < 4 or q[-1][0] - q[0][0] < 0.25:
            return 0.0
        t, v = np.array(q).T
        return float(np.clip(np.polyfit(t - t[0], v, 1)[0], -7.0, 3.0))


def predict(path, o, opath, acc, t_lead, t_nodes, s_hint):
    """물체 하나의 시점별 위치를 예측해 후보 경로 좌표 (s, d, 진행 방향 속도)로 낸다.
    - 차로 위의 차는 '자기 차로를 따라간다'고 본다 (합류·곡선에서 내 차로로 들어오는 것이 보인다).
      차로 안에서의 옆 이동(끼어들기)은 현재 옆 속도로 최대 3 s, 한 차로 폭까지.
    - 차로 밖 물체나 차로와 방향이 크게 다른 물체는 지금 방향으로 직진한다고 본다.
    - 속도: 감속 중이면 멈출 때까지 그 감속, 가속 중이면 1 s 만 유지."""
    c = o.center
    vel = getattr(o, "velocity", None)
    v0 = 0.0 if vel is None else math.hypot(vel.x, vel.y)
    hd = math.atan2(vel.y, vel.x) if (vel is not None and v0 > 0.5) else c.heading
    t = t_lead + t_nodes
    tf = np.linspace(0.0, t[-1], 61)
    vf = np.maximum(v0 + acc * (tf if acc < 0 else np.minimum(tf, 1.0)), 0.0)
    df = np.r_[0.0, np.cumsum(0.5 * (vf[1:] + vf[:-1]) * np.diff(tf))]
    dist, v = np.interp(t, tf, df), np.interp(t, tf, vf)
    dist_lat = np.interp(np.minimum(t, 3.0), tf, df)
    use_lane = False
    if opath is not None:
        s0o, d0o = opath.project(c.x, c.y)
        dth = wrap(hd - float(opath.theta(s0o)))
        use_lane = abs(dth) < 0.8 and s0o + dist[-1] < opath.length - 2.0
    if use_lane:
        ss = s0o + math.cos(dth) * dist
        x, y, th = opath.pose(ss, d0o + np.clip(math.sin(dth) * dist_lat, -3.7, 3.7))
    else:
        x, y, th = c.x + math.cos(hd) * dist, c.y + math.sin(hd) * dist, np.full(len(t), hd)
    so, do = path.project_many(np.asarray(x, float), np.asarray(y, float), s_hint)
    vo = np.maximum(v * np.cos(th - path.theta(so)), 0.0)
    L, W = o.box.length, o.box.width
    ch = wrap(c.heading - float(path.theta(so[0])))
    hl = abs(math.cos(ch)) * L / 2 + abs(math.sin(ch)) * W / 2
    hw = abs(math.sin(ch)) * L / 2 + abs(math.cos(ch)) * W / 2
    return dict(so=so, do=do, vo=vo, hl=hl, hw=hw, s0=float(so[0]), d0=float(do[0]), v0=v0, acc=acc, token=o.track_token)


class Estimator:
    """정답을 모르는 세 가지를 주행 중 측정값으로 추정한다 (보수적인 고정값을 쓰지 않는다).
    구동: a[i+1] = a[i] + alpha * (u[i-dead] - a[i]) 에 최근 4 s 를 맞춰 dead(0~2 스텝)와 tau 를 구한다.
    마찰: 처음에는 마른 노면 값(mu0)으로 본다. 아래 둘 중 하나가 보이면 그때의 합성 가속도 / g 로 낮춘다.
          - 제동 포화: 최근 명령이 모두 더 센 제동을 요구했는데 감속이 거의 늘지 않았다
          - 조향 포화: 어떤 지연을 가정해도 조향각이 명령만큼 가지 못했다 (차가 덜 돈다)
    관측 지연: 물체 timestamp 와 현재 시각의 차이 (측정)."""

    def __init__(self, dt=0.1, tau0=0.2, mu0=0.8, steer_gain=0.667):
        self.dt, self.tau, self.dead, self.mu, self.age = dt, tau0, 0, mu0, 0.0
        self.a, self.u, self.sat, self.dl, self.sr = [], [], [], [], []
        self.mu_seen, self.kd, self._run, self.v_prev = False, steer_gain * dt, 0, 0.0
        self.mu_lo = MU_LO0 if MU_LO0 else mu0        # [R1] 마찰 하한: 사전값에서 시작해 '실제로 낸 가속'만큼 올린다

    def measure(self, a, v, delta, omega, wb):
        sat = False
        if len(self.a) >= 1 and len(self.u) >= 3:
            a_prev, dl_prev = self.a[-1], self.dl[-1]
            need = max(self.u[-3:]) - a_prev                    # 가장 약한 최근 명령도 이만큼 더 감속을 요구했다
            brake_sat = v > 3.0 and need < -0.8 and (a - a_prev) > 0.1 * need
            preds = [dl_prev + self.kd * q for q in self.sr[-3:]]
            lat_sat = v > 3.0 and abs(delta) > 0.005 and all(abs(q) - abs(delta) > 0.003 and q * delta > 0 for q in preds)
            sat = brake_sat or lat_sat
            self._run = self._run + 1 if sat else 0
            if self._run >= 2:                                  # 두 스텝 연속으로 보일 때만 믿는다
                # 이번 스텝의 가속은 '직전 조향각·속도'로 정해졌다. 지금 조향각으로 계산하면 조향을 푸는 중일 때 너무 작게 나온다
                ay = v * v * math.tan(delta) / wb if lat_sat else self.v_prev ** 2 * math.tan(dl_prev) / wb
                self.mu = min(self.mu, max(math.hypot(a, ay) / G_ACC, 0.15))
                self.mu_seen = True
        if not sat:
            self.mu_lo = max(self.mu_lo, min(math.hypot(a, v * v * math.tan(delta) / wb) / G_ACC, self.mu))
        if self.mu_seen:
            self.mu_lo = self.mu
        self.a.append(a); self.dl.append(delta); self.sat.append(sat)
        self.v_prev = v
        self._fit()

    def command(self, u, sr):
        self.u.append(u); self.sr.append(sr)

    def _fit(self):
        n = len(self.a)                       # a[0..n-1] 측정, u[i] = 스텝 i 에 보낸 명령 (u[0..n-2])
        lo = max(2, n - 41)
        idx = [i for i in range(lo, n - 1) if not (self.sat[i] or self.sat[i + 1])]
        if len(idx) < 10 or len(self.u) < n - 1:
            return
        a, u = np.array(self.a), np.array(self.u)
        ii = np.array(idx)
        da, res = a[ii + 1] - a[ii], {}
        for d in (0, 1, 2):
            e = u[ii - d] - a[ii]
            den = float(e @ e)
            if den < 0.6:
                return
            al = float(np.clip((da @ e) / den, 0.2, 0.5))
            res[d] = (float(np.sum((da - al * e) ** 2)), al)
        best = min(res, key=lambda d: res[d][0])
        if best != self.dead and res[best][0] > 0.6 * res[self.dead][0]:
            best = self.dead
        self.dead = best
        tau = self.dt / res[best][1] - self.dt
        self.tau = float(np.clip(0.7 * self.tau + 0.3 * tau, 0.05, 0.8))

    def t_react(self):
        return self.tau + self.dead * self.dt + 0.5 * self.age + 0.1

    def as_dict(self):
        return dict(tau=self.tau, dead=self.dead, mu=self.mu, mu_lo=self.mu_lo, age=self.age, t_react=self.t_react())

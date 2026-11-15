"""Abnormal stop (runner-side metric; nuPlan has none).

Definition (registration metrics.abnormal_stop, from the Design Doc feasibility rule plus a traffic-control exception):
    an episode has an abnormal stop if, for >= 3.0 s without interruption, every step satisfies
      (1) ego speed < 1.0 m/s,
      (2) no tracked object (any type) has its centre inside the box 0 < x <= 30 m ahead of the ego front bumper,
          |y| <= 2.0 m, in the ego frame ("no vehicle within 30 m ahead in the same lane"),
      (3) the logged (expert) ego speed at the same iteration is >= 1.0 m/s
          (the human driver was moving, so a red light / stop line / queue is not the reason to stand still).
Inputs are the evaluation history (current world state, not the delayed planner input) and the scenario's expert
trajectory. Pure function of those, no planner information.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

V_STOP = 1.0
DUR_S = 3.0
AHEAD_M = 30.0
HALF_W_M = 2.0


def _lead_present(ego_xyh, front_m, objects_xy) -> bool:
    x0, y0, h = ego_xyh
    c, s = math.cos(h), math.sin(h)
    for (ox, oy) in objects_xy:
        dx, dy = ox - x0, oy - y0
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        if front_m < lx <= front_m + AHEAD_M and abs(ly) <= HALF_W_M:
            return True
    return False


def abnormal_stop_from_arrays(t_s: Sequence[float], ego_v: Sequence[float], expert_v: Sequence[float],
                              lead: Sequence[bool]) -> Dict:
    """Core rule on per-step arrays (same length, uniform steps)."""
    n = len(t_s)
    dt = (t_s[1] - t_s[0]) if n > 1 else 0.1
    need = int(round(DUR_S / dt))
    q = [ego_v[i] < V_STOP and (not lead[i]) and expert_v[i] >= V_STOP for i in range(n)]
    runs: List[List[float]] = []
    i = 0
    while i < n:
        if q[i]:
            j = i
            while j + 1 < n and q[j + 1]:
                j += 1
            runs.append([float(t_s[i]), float(t_s[j]), j - i + 1])
            i = j + 1
        else:
            i += 1
    longest = max((r[2] for r in runs), default=0)
    stopped = [ego_v[i] < V_STOP for i in range(n)]
    return {"abnormal_stop": longest >= need, "longest_qualifying_s": round(longest * dt, 2),
            "qualifying_runs": [r for r in runs if r[2] >= 2], "stopped_steps": int(sum(stopped)),
            "rule": {"v_stop_mps": V_STOP, "duration_s": DUR_S, "ahead_m": AHEAD_M, "half_width_m": HALF_W_M,
                     "expert_moving_mps": V_STOP}}


def abnormal_stop(history, scenario, ego_front_m: float) -> Dict:
    """history: nuPlan SimulationHistory; scenario: the original nuPlan scenario (expert trajectory)."""
    data = history.data
    expert = list(scenario.get_expert_ego_trajectory())
    t, v, ev, lead = [], [], [], []
    for i, s in enumerate(data):
        ego = s.ego_state
        t.append(i * scenario.database_interval)
        v.append(float(ego.dynamic_car_state.speed))
        ev.append(float(expert[min(i, len(expert) - 1)].dynamic_car_state.speed))
        objs = [(o.center.x, o.center.y) for o in s.observation.tracked_objects.tracked_objects]
        lead.append(_lead_present((ego.center.x, ego.center.y, ego.center.heading), ego_front_m, objs))
    return abnormal_stop_from_arrays(t, v, ev, lead)

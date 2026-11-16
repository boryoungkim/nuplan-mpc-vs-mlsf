"""S1-S5 scripted events (v3) on top of envctl.events geometry (LanePath, lanes_from_nuplan_map).

Coordinates: s = arc length along the ego lane centre line, d = signed lateral offset (d > 0 left). The adjacent lane is
the signed offset profile d_adj(s) (from envctl.events.lateral_offset_profile). Every scripted vehicle is a box of
length 4.8 m x width 2.0 m that moves along (s, d); it does not react to the ego or to other agents (the event is the
controlled variable). Friction applies to the ego only (decision D5): the formal runner builds events with mu=None, so
scripted vehicles use their set accelerations in every friction cell and the event unfolds the same way in every cell
(the optional mu cap exists for diagnostics only). Set and applied values are recorded.

Events (parameters per severity level come from the registration; nothing here is tuned to planner results):
  S1 lead_brake      lead in the ego lane, gap0 = thw*v_ego0, speed v_ego0; at t_trigger brakes with `decel` to a
                     stop, stands `hold_s`, accelerates with `accel` back to v_ego0
  S2 cut_in          target in the adjacent lane, slower by rel_v; starts its lane change (t_lc, quintic) when the bumper
                     gap <= rel_v*(t_lc + ttc_end) (nominal TTC at the end of the lane change, Euro NCAP style), then
                     brakes brake_decel for brake_s
  S3 revealed_stop   lead A in the ego lane (gap0 = thw*v_ego0, speed v_ego0) and a stopped vehicle B in the ego lane
                     at distance dist_b; when A's TTC to B reaches ttc_reveal (Euro NCAP cut-out definition), A changes to
                     the adjacent lane in t_lc (and keeps its speed), revealing B
  S4 slow_vehicle    vehicle in the ego lane at gap0, constant speed max(v_ego0 - rel_v, v_min)
  S5 blocked_lane    stopped vehicle in the ego lane at distance dist
Pass target for the S3-S5 outcome (collision / stuck / complete): B, the slow vehicle, the stopped vehicle.

Adjacent-lane geometry (adj_policy, v3.0.1). d_adj(s) is the projection of the adjacent lane's centre line onto the ego
lane centre line. Where the adjacent lane branches away (or past the end of its polyline) the projection jumps to
tens or hundreds of metres, and a vehicle that follows d_adj(s) jumps with it (found in the v3 vuln_search, see
out/formal_v3/INCIDENT_v3_event_geometry.md).
  "v3"    (frozen v3 behaviour) d_adj(s) as projected, everywhere.
  "v301"  d_adj(s) is used only inside the adjacent-lane valid interval: the contiguous part of the profile around the
          ego front position at t = 0 where the offset is on the event side and side*d in ADJ_BAND_M. Outside it the
          vehicle keeps the boundary offset (drives parallel to the ego lane). Inside it the value is bit-identical to
          "v3", so a run whose vehicles never leave the interval is unchanged. First use outside is recorded.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from envctl.events import LanePath, _quintic

G = 9.81
LEN, WID = 4.8, 2.0
ADJ_BAND_M = (2.0, 5.5)     # side*d_adj accepted as "the adjacent lane is still next to the ego lane" (v3.0.1)
ADJ_POLICIES = ("v3", "v301")


def adjacent_valid_interval(s_grid, d_grid, s_ref: float, band=ADJ_BAND_M) -> Optional[Tuple[float, float]]:
    """[s_lo, s_hi] of the contiguous grid run around s_ref with side*d in band (side = sign of d at s_ref).
    None if s_ref itself is not valid or outside the grid."""
    sg, dg = np.asarray(s_grid, float), np.asarray(d_grid, float)
    if len(sg) == 0 or not (sg[0] <= s_ref <= sg[-1]):
        return None
    i = int(np.argmin(np.abs(sg - s_ref)))
    side = 1.0 if dg[i] > 0 else -1.0
    ok = (side * dg >= band[0]) & (side * dg <= band[1])
    if not ok[i]:
        return None
    lo = i
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i
    while hi < len(sg) - 1 and ok[hi + 1]:
        hi += 1
    return float(sg[lo]), float(sg[hi])


@dataclass
class Veh:
    token: str
    s: float
    d: float
    v: float
    d_dot: float = 0.0
    s0: float = 0.0
    d0: float = 0.0
    v0: float = 0.0

    def freeze_t0(self):
        self.s0, self.d0, self.v0 = self.s, self.d, self.v


def make_agent(lane: LanePath, veh: Veh, time_us: int, s=None, d=None, v=None, d_dot=None) -> Agent:
    s = veh.s if s is None else s
    d = veh.d if d is None else d
    v = veh.v if v is None else v
    d_dot = veh.d_dot if d_dot is None else d_dot
    x, y, h = lane.xy_at(s, d)
    yaw = h + math.atan2(d_dot, max(v, 0.5))
    box = OrientedBox(StateSE2(x, y, yaw), LEN, WID, 1.5)
    vel = StateVector2D(v * math.cos(h) - d_dot * math.sin(h), v * math.sin(h) + d_dot * math.cos(h))
    md = SceneObjectMetadata(timestamp_us=time_us, token=f"{veh.token}_{time_us}", track_id=None,
                             track_token=veh.token, category_name="vehicle")
    return Agent(tracked_object_type=TrackedObjectType.VEHICLE, oriented_box=box, velocity=vel, metadata=md)


class ScriptedEvent:
    """Base: vehicles in (s, d), a script advanced once per simulation step with the current ego state."""
    kind = "base"

    def __init__(self, params: Dict[str, Any], lane: LanePath, s_grid, d_adj, ego_front_m: float,
                 ego_rear_m: float, mu: Optional[float] = None, adj_policy: str = "v3"):
        if adj_policy not in ADJ_POLICIES:
            raise ValueError(f"adj_policy must be one of {ADJ_POLICIES}")
        self.p = dict(params)
        self.lane = lane
        self._sg, self._dg = np.asarray(s_grid), np.asarray(d_adj)
        self.front, self.rear = ego_front_m, ego_rear_m
        self.mu = mu
        self.adj_policy = adj_policy
        self._adj_iv: Optional[Tuple[float, float]] = None
        self.t = 0.0
        self.vehs: List[Veh] = []
        self.target: Optional[str] = None
        self.rec: Dict[str, Any] = {"kind": self.kind, "params": dict(params), "mu_cap": mu}
        if adj_policy != "v3":
            self.rec["adj_policy"] = adj_policy
        self.trace: List[Dict[str, Any]] = []

    # geometry helpers
    def _init_adj(self, ego0: EgoState) -> None:
        """v301: fix the adjacent-lane valid interval around the ego front position at t = 0 (events that use d_adj)."""
        if self.adj_policy == "v3":
            return
        s_ref = self.ego_front_s(ego0)
        self._adj_iv = adjacent_valid_interval(self._sg, self._dg, s_ref)
        if self._adj_iv is None:
            raise ValueError(f"adjacent lane not valid at the ego front position s = {s_ref:.1f}")
        self.rec.update(adj_valid_interval=list(self._adj_iv), adj_band_m=list(ADJ_BAND_M), adj_clamp_first_t=None)

    def d_adj(self, s: float) -> float:
        if self._adj_iv is not None:
            lo, hi = self._adj_iv
            if s < lo or s > hi:
                if self.rec.get("adj_clamp_first_t") is None:
                    self.rec.update(adj_clamp_first_t=round(self.t, 2), adj_clamp_first_s=float(s),
                                    adj_clamp_phase=getattr(self, "phase", None))
                s = min(max(s, lo), hi)
        return float(np.interp(s, self._sg, self._dg))

    def ego_s(self, ego: EgoState) -> Tuple[float, float]:
        return self.lane.project(ego.center.x, ego.center.y)

    def ego_front_s(self, ego: EgoState) -> float:
        return self.ego_s(ego)[0] + self.front

    def cap(self, a: float) -> float:
        """Scripted-vehicle acceleration magnitude capped at mu*g (common road surface)."""
        return a if self.mu is None else min(a, self.mu * G)

    def veh(self, token: str) -> Veh:
        return next(v for v in self.vehs if v.token == token)

    # interface
    def place(self, ego0: EgoState) -> None:
        raise NotImplementedError

    def _advance(self, ego: EgoState, dt: float) -> None:
        raise NotImplementedError

    def step(self, ego: EgoState, dt: float) -> None:
        fs = self.ego_front_s(ego)
        self.trace.append({"t": round(self.t, 2), **{v.token: (round(v.s - LEN / 2 - fs, 2), round(v.d, 2), round(v.v, 2))
                                                      for v in self.vehs}})
        self._advance(ego, dt)
        self.t += dt

    def agents(self, time_us: int) -> List[Agent]:
        return [make_agent(self.lane, v, time_us) for v in self.vehs]

    def past(self, n: int, dt: float) -> List[List[Tuple[Veh, float, float, float]]]:
        """For k = n..1 steps before t=0: each vehicle at constant speed v0, lateral d0 (no future information)."""
        out = []
        for k in range(n, 0, -1):
            out.append([(v, v.s0 - k * dt * v.v0, v.d0, v.v0) for v in self.vehs])
        return out

    def placeholders(self, t: float, time_us: int) -> List[Agent]:
        """Log view for code that reads the scenario directly (pred2plan converts the whole log once and looks up
        observed track ids in it): constant speed from the t=0 state. Not the scripted motion (no future info)."""
        return [make_agent(self.lane, v, time_us, s=v.s0 + v.v0 * t, d=v.d0, v=v.v0, d_dot=0.0) for v in self.vehs]

    def place_check(self, objects) -> List[str]:
        """Track tokens of existing objects overlapping any scripted vehicle (1 m margin) at t = 0."""
        bad = []
        for a in self.agents(0):
            poly = a.box.geometry.buffer(1.0)
            bad += [o.track_token for o in objects if o.box.geometry.intersects(poly)]
        return sorted(set(bad))

    def record(self) -> Dict[str, Any]:
        return dict(self.rec, vehicles={v.token: {"s0": v.s0, "d0": v.d0, "v0": v.v0} for v in self.vehs},
                    target=self.target)


# ------------------------------------------------------------------------------------------- S1
class LeadBrake(ScriptedEvent):
    kind = "S1"

    def place(self, ego0):
        v0 = float(ego0.dynamic_car_state.speed)
        s = self.ego_front_s(ego0) + self.p["thw_s"] * v0 + LEN / 2
        self.vehs = [Veh("event_s1_lead", s, 0.0, v0)]
        self.vehs[0].freeze_t0()
        self.phase, self._t_ph = "cruise", 0.0
        self.rec.update(gap0_m=self.p["thw_s"] * v0, ego_v0=v0, decel_applied=self.cap(self.p["decel"]))

    def _advance(self, ego, dt):
        L = self.vehs[0]
        a = 0.0
        if self.phase == "cruise" and self.t >= self.p["t_trigger_s"] - 1e-9:
            self.phase, self._t_ph = "brake", self.t
            self.rec["t_brake_start"] = self.t
        if self.phase == "brake":
            a = -self.cap(self.p["decel"])
            if L.v + a * dt <= 0.0:
                a = -L.v / dt
                self.phase, self._t_ph = "hold", self.t + dt
                self.rec["t_stopped"] = self.t + dt
        elif self.phase == "hold" and self.t - self._t_ph >= self.p["hold_s"] - 1e-9:
            self.phase = "restart"
            self.rec["t_restart"] = self.t
        if self.phase == "restart":
            a = min(self.cap(self.p["accel"]), (L.v0 - L.v) / dt)
            if L.v + a * dt >= L.v0 - 1e-9:
                self.phase = "cruise_after"
        v1 = max(L.v + a * dt, 0.0)
        L.s += 0.5 * (L.v + v1) * dt
        L.v = v1


# ------------------------------------------------------------------------------------------- S2
class CutIn(ScriptedEvent):
    kind = "S2"

    def place(self, ego0):
        self._init_adj(ego0)
        v_e = float(ego0.dynamic_car_state.speed)
        # nominal trigger gap: with constant speeds the gap at the end of the lane change gives TTC = ttc_end_s
        self.trigger_gap = self.p["rel_v_mps"] * (self.p["t_lc_s"] + self.p["ttc_end_s"])
        s = self.ego_front_s(ego0) + self.trigger_gap + self.p["gap0_extra_m"] + LEN / 2
        v0 = max(v_e - self.p["rel_v_mps"], 0.0)
        self.vehs = [Veh("event_s2_cutin", s, self.d_adj(s), v0)]
        self.vehs[0].freeze_t0()
        self.phase = "cruise"
        self.rec.update(ego_v0=v_e, v0=v0, trigger_gap_m=self.trigger_gap, brake_applied=self.cap(self.p["brake_decel"]))

    def _advance(self, ego, dt):
        C = self.vehs[0]
        gap = C.s - LEN / 2 - self.ego_front_s(ego)
        if self.phase == "cruise" and gap <= self.trigger_gap:
            self.phase, self._t0 = "lane_change", self.t
            self.rec.update(t_trigger=self.t, gap_at_trigger=gap, ego_v_at_trigger=float(ego.dynamic_car_state.speed))
        a = -self.cap(self.p["brake_decel"]) if self.phase == "brake" else 0.0
        v1 = max(C.v + a * dt, 0.0)
        C.s += 0.5 * (C.v + v1) * dt
        C.v = v1
        if self.phase == "lane_change":
            p = (self.t + dt - self._t0) / self.p["t_lc_s"]
            sig, _ = _quintic(p)
            d_prev = C.d
            C.d = (1.0 - sig) * self.d_adj(C.s)
            C.d_dot = (C.d - d_prev) / dt
            if p >= 1.0 - 1e-9:
                C.d, C.d_dot = 0.0, 0.0
                self.phase, self._tb = "brake", self.t + dt
                g_end = C.s - LEN / 2 - self.ego_front_s(ego)
                rel = float(ego.dynamic_car_state.speed) - C.v          # closing speed (> 0: ego faster)
                self.rec.update(t_lc_end=self.t + dt, gap_at_lc_end=g_end, closing_speed_at_lc_end=rel,
                                ttc_at_lc_end=(g_end / rel) if rel > 1e-6 else None)
        elif self.phase == "brake" and self.t + dt - self._tb >= self.p["brake_s"] - 1e-9:
            self.phase = "hold"
        elif self.phase == "cruise":
            C.d = self.d_adj(C.s)


# ------------------------------------------------------------------------------------------- S3
class RevealedStop(ScriptedEvent):
    kind = "S3"

    def place(self, ego0):
        self._init_adj(ego0)
        v0 = float(ego0.dynamic_car_state.speed)
        fs = self.ego_front_s(ego0)
        a = Veh("event_s3_lead", fs + self.p["thw_s"] * v0 + LEN / 2, 0.0, v0)
        b = Veh("event_s3_stopped", fs + self.p["dist_b_m"] + LEN / 2, 0.0, 0.0)
        for v in (a, b):
            v.freeze_t0()
        self.vehs, self.target, self.phase = [a, b], b.token, "follow"
        self.rec.update(ego_v0=v0)

    def _advance(self, ego, dt):
        A, B = self.vehs
        gap_ab = (B.s - LEN / 2) - (A.s + LEN / 2)
        if self.phase == "follow" and gap_ab <= A.v * self.p["ttc_reveal_s"]:
            self.phase, self._t0, self._dside = "cut_out", self.t, self.d_adj(A.s)
            g = (B.s - LEN / 2) - self.ego_front_s(ego)
            v_e = float(ego.dynamic_car_state.speed)
            self.rec.update(t_reveal=self.t, lead_ttc_to_b_at_reveal=gap_ab / A.v if A.v > 1e-6 else None,
                            ego_gap_to_b_at_reveal=g, ego_ttc_to_b_at_reveal=(g / v_e) if v_e > 1e-6 else None)
        A.s += A.v * dt
        if self.phase == "cut_out":
            p = (self.t + dt - self._t0) / self.p["t_lc_s"]
            sig, _ = _quintic(p)
            d_prev = A.d
            A.d = sig * self.d_adj(A.s)
            A.d_dot = (A.d - d_prev) / dt
            if p >= 1.0 - 1e-9:
                A.d_dot = 0.0
                self.phase = "adjacent"
        elif self.phase == "adjacent":
            A.d = self.d_adj(A.s)


# ------------------------------------------------------------------------------------------- S4 / S5
class SlowVehicle(ScriptedEvent):
    kind = "S4"

    def place(self, ego0):
        v_e = float(ego0.dynamic_car_state.speed)
        v = max(v_e - self.p["rel_v_mps"], self.p["v_min_mps"])
        s = self.ego_front_s(ego0) + self.p["gap0_m"] + LEN / 2
        self.vehs = [Veh("event_s4_slow", s, 0.0, v)]
        self.vehs[0].freeze_t0()
        self.target = self.vehs[0].token
        self.rec.update(ego_v0=v_e, v_slow=v)

    def _advance(self, ego, dt):
        S = self.vehs[0]
        S.s += S.v * dt


class BlockedLane(ScriptedEvent):
    kind = "S5"

    def place(self, ego0):
        s = self.ego_front_s(ego0) + self.p["dist_m"] + LEN / 2
        self.vehs = [Veh("event_s5_stopped", s, 0.0, 0.0)]
        self.vehs[0].freeze_t0()
        self.target = self.vehs[0].token
        self.rec.update(ego_v0=float(ego0.dynamic_car_state.speed))

    def _advance(self, ego, dt):
        pass


EVENTS = {"S1": LeadBrake, "S2": CutIn, "S3": RevealedStop, "S4": SlowVehicle, "S5": BlockedLane}


# ------------------------------------------------------------------------------------------- world wrappers
def _with(obs: DetectionsTracks, extra: List[Agent]) -> DetectionsTracks:
    return DetectionsTracks(TrackedObjects(list(obs.tracked_objects.tracked_objects) + list(extra)))


class MultiEventObservation(AbstractObservation):
    """World observation = inner observation (log replay or IDM) + the scripted vehicles (current state).
    If the inner observation has `set_event`, it is told about the event so IDM agents can react to it."""

    def __init__(self, inner: AbstractObservation, event: ScriptedEvent, t0_us: int):
        self._inner = inner
        self.event = event
        self._t_us = int(t0_us)
        if hasattr(inner, "set_event"):
            inner.set_event(event, lambda: self._t_us)

    def observation_type(self):
        return DetectionsTracks

    def initialize(self):
        self._inner.initialize()

    def reset(self):
        self._inner.reset()

    def get_observation(self):
        return _with(self._inner.get_observation(), self.event.agents(self._t_us))

    def update_observation(self, iteration: SimulationIteration, next_iteration: SimulationIteration,
                           history: SimulationHistoryBuffer):
        self._inner.update_observation(iteration, next_iteration, history)
        self.event.step(history.current_state[0], (next_iteration.time_point - iteration.time_point).time_s)
        self._t_us = next_iteration.time_point.time_us


class MultiEventScenario:
    """Scenario wrapper: scripted vehicles in the history pre-fill (constant-speed past) and as placeholders in the log
    view (see ScriptedEvent.placeholders). Build the world observation on the ORIGINAL scenario."""

    def __init__(self, scenario, event: ScriptedEvent):
        self._s = scenario
        self.event = event

    def __getattr__(self, item):
        if item == "_s" or item.startswith("__"):
            raise AttributeError(item)
        return getattr(self._s, item)

    def get_past_tracked_objects(self, iteration, time_horizon, num_samples=None, future_trajectory_sampling=None):
        past = list(self._s.get_past_tracked_objects(iteration, time_horizon, num_samples, future_trajectory_sampling))
        dt = time_horizon / len(past) if past else self._s.database_interval
        t0 = self._s.get_time_point(iteration).time_us
        for k, (obs, states) in enumerate(zip(past, self.event.past(len(past), dt))):
            t_us = int(t0 - (len(past) - k) * dt * 1e6)
            yield _with(obs, [make_agent(self.event.lane, v, t_us, s=s, d=d, v=vv, d_dot=0.0) for v, s, d, vv in states])

    def get_tracked_objects_at_iteration(self, iteration, future_trajectory_sampling=None):
        base = self._s.get_tracked_objects_at_iteration(iteration, future_trajectory_sampling)
        t = iteration * self._s.database_interval
        return _with(base, self.event.placeholders(t, self._s.get_time_point(iteration).time_us))


# ------------------------------------------------------------------------------------------- S3-S5 outcome
def pass_outcome(event: ScriptedEvent, history, at_fault_first_step: Optional[int], margin_m: float = 5.0) -> Dict:
    """collision (any at-fault collision) / complete (ego rear passes the target front by margin_m without an
    at-fault collision before) / stuck (otherwise). Uses the evaluation history (current world state)."""
    if event.target is None:
        return {"outcome": None}
    passed_step = None
    for i, s in enumerate(history.data):
        ego = s.ego_state
        tgt = [o for o in s.observation.tracked_objects.tracked_objects if o.track_token == event.target]
        if not tgt:
            continue
        se, _ = event.lane.project(ego.center.x, ego.center.y)
        st, _ = event.lane.project(tgt[0].center.x, tgt[0].center.y)
        if (se - event.rear) - (st + LEN / 2) >= margin_m:
            passed_step = i
            break
    if at_fault_first_step is not None:
        out = "collision"
    elif passed_step is not None:
        out = "complete"
    else:
        out = "stuck"
    return {"outcome": out, "passed_step": passed_step, "at_fault_first_step": at_fault_first_step, "margin_m": margin_m}

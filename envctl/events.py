"""S2 cut-in as an externally controlled agent with direct physical parameters (no risk grades).

World placement:
    EventObservation wraps the scenario's observation object (TracksObservation = log replay,
    IDMAgents = reactive). Its get_observation() adds the event agent, so the event agent is part
    of the *world*: SimulationHistory (evaluation, collision metrics) contains it at its current
    state, and the planner gets it through the normal history buffer (optionally delayed by
    DelayedObservationPlanner). The planner never receives the event parameters.

    EventScenario wraps the scenario so the 2 s past used to pre-fill nuPlan's history buffer also
    contains the event agent, cruising at its initial speed along the adjacent lane. That past is a
    function of the t=0 state only (no future information, no teleport at t=0).

Geometry: one longitudinal coordinate s = arc length along the ego lane centre line (LanePath).
    The adjacent lane is represented by its signed lateral offset d_adj(s) from the ego lane centre
    line (from projecting the adjacent centre line, so lane width may vary). Target pose =
    ego_lane.xy(s, d). Gaps are bumper to bumper along s.

Parameters (units, reference point, reference time) - see CutInParams.
Limitations (PoC): the event agent does not react to the ego or to other agents; IDM background
agents do not see the event agent; constant speed during the lane change; ego-only friction.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple, Type

import numpy as np

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration


# ---------------------------------------------------------------------------------------------
class LanePath:
    """Polyline centre line with arc length; Frenet <-> xy (d > 0 = left of travel direction)."""

    def __init__(self, xy: np.ndarray):
        xy = np.asarray(xy, dtype=float)
        seg = np.diff(xy, axis=0)
        keep = np.r_[True, np.linalg.norm(seg, axis=1) > 1e-6]
        self.xy = xy[keep]
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.r_[0.0, np.cumsum(self.seg_len)]
        self.heading_seg = np.arctan2(seg[:, 1], seg[:, 0])

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def _seg(self, s: float) -> int:
        return int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg_len) - 1))

    def heading(self, s: float) -> float:
        return float(self.heading_seg[self._seg(s)])

    def xy_at(self, s: float, d: float = 0.0) -> Tuple[float, float, float]:
        i = self._seg(s)
        h = self.heading_seg[i]
        base = self.xy[i] + (s - self.s[i]) * np.array([math.cos(h), math.sin(h)])
        p = base + d * np.array([-math.sin(h), math.cos(h)])
        return float(p[0]), float(p[1]), float(h)

    def project(self, x: float, y: float) -> Tuple[float, float]:
        p = np.array([x, y])
        a = self.xy[:-1]
        seg = np.diff(self.xy, axis=0)
        t = np.clip(np.einsum("ij,ij->i", p - a, seg) / np.maximum(self.seg_len ** 2, 1e-12), 0.0, 1.0)
        foot = a + seg * t[:, None]
        dist = np.linalg.norm(foot - p, axis=1)
        i = int(np.argmin(dist))
        s = self.s[i] + t[i] * self.seg_len[i]
        h = self.heading_seg[i]
        d = float(np.dot(p - foot[i], [-math.sin(h), math.cos(h)]))
        return float(s), d


def lateral_offset_profile(ego_lane: LanePath, adj_xy: np.ndarray, ds: float = 1.0):
    """d_adj(s): signed offset of the adjacent centre line from the ego centre line, sampled on s."""
    pts = [ego_lane.project(float(x), float(y)) for x, y in np.asarray(adj_xy)]
    sd = np.array(sorted(pts))
    s_grid = np.arange(max(sd[0, 0], 0.0), min(sd[-1, 0], ego_lane.length), ds)
    return s_grid, np.interp(s_grid, sd[:, 0], sd[:, 1])


# ---------------------------------------------------------------------------------------------
@dataclass
class CutInParams:
    """All values are set at scenario start (t = 0) unless stated otherwise.

    gap0_m           initial longitudinal gap, ego front bumper -> target rear bumper, along the ego
                     lane centre line, at t = 0 [m]. Positive = target ahead.
    v0_mps           target speed at t = 0 and until the brake phase [m/s] (absolute). The initial
                     relative speed v0 - v_ego(0) follows from the scenario's ego speed; it is
                     recorded, not set independently.
    trigger          "gap": start the lane change when the current bumper gap <= trigger_value [m];
                     "time": start at t >= trigger_value [s].
    t_lc_s           lane-change duration: lateral move from the adjacent-lane centre to the
                     ego-lane centre (quintic smooth profile) [s].
    brake_decel_mps2 deceleration magnitude after the lane change ends [m/s^2] (0 = no brake).
    brake_duration_s brake duration [s]; afterwards the target holds its speed (v >= 0).
    side             "left" / "right": adjacent lane the target starts in (relative to the ego lane).
    """
    gap0_m: float
    v0_mps: float
    trigger: str = "gap"
    trigger_value: float = 10.0
    t_lc_s: float = 3.0
    brake_decel_mps2: float = 0.0
    brake_duration_s: float = 0.0
    side: str = "left"
    length_m: float = 4.8
    width_m: float = 2.0
    track_token: str = "event_cutin_0"


@dataclass
class EventRecord:
    params: Dict[str, Any]
    ego_v0_mps: Optional[float] = None
    rel_v0_mps: Optional[float] = None
    gap0_actual_m: Optional[float] = None
    conflict_at_t0: List[str] = field(default_factory=list)
    triggered: bool = False
    t_trigger_s: Optional[float] = None
    gap_at_trigger_m: Optional[float] = None
    ego_v_at_trigger_mps: Optional[float] = None
    t_lc_end_s: Optional[float] = None
    gap_at_lc_end_m: Optional[float] = None
    t_brake_end_s: Optional[float] = None
    min_gap_after_trigger_m: Optional[float] = None
    trace: List[Dict[str, float]] = field(default_factory=list)


def _quintic(p: float) -> Tuple[float, float]:
    p = min(max(p, 0.0), 1.0)
    return 10 * p ** 3 - 15 * p ** 4 + 6 * p ** 5, (30 * p ** 2 - 60 * p ** 3 + 30 * p ** 4)


class CutInAgent:
    """Scripted target. step() is called once per simulation step with the *current* ego state."""

    def __init__(self, params: CutInParams, ego_lane: LanePath, s_grid: np.ndarray, d_adj: np.ndarray,
                 ego_length_front_m: float, ego_length_rear_m: float):
        self.p = params
        self.lane = ego_lane
        self._sg, self._dg = s_grid, d_adj
        self._front = ego_length_front_m   # ego centre -> front bumper along heading
        self._rear = ego_length_rear_m
        self.rec = EventRecord(params=asdict(params))
        self.phase = "cruise"
        self.t = 0.0
        self.s = None
        self.v = params.v0_mps
        self.d = None
        self.d_dot = 0.0
        self._t_lc0 = None

    def d_adj(self, s: float) -> float:
        return float(np.interp(s, self._sg, self._dg))

    def ego_front_s(self, ego: EgoState) -> float:
        s, _ = self.lane.project(ego.center.x, ego.center.y)
        return s + self._front

    def gap(self, ego: EgoState) -> float:
        return (self.s - self.p.length_m / 2.0) - self.ego_front_s(ego)

    def place(self, ego0: EgoState) -> None:
        """t = 0 placement from gap0_m (bumper to bumper along the ego lane)."""
        self.s = self.ego_front_s(ego0) + self.p.gap0_m + self.p.length_m / 2.0
        self.d = self.d_adj(self.s)
        self.rec.ego_v0_mps = float(ego0.dynamic_car_state.speed)
        self.rec.rel_v0_mps = self.p.v0_mps - self.rec.ego_v0_mps
        self.rec.gap0_actual_m = self.gap(ego0)
        self.s0 = self.s

    def past_states(self, n: int, dt: float) -> List[Tuple[float, float, float]]:
        """(s, d, v) for t = -n*dt ... -dt: constant speed v0 in the adjacent lane."""
        return [(self.s - k * dt * self.p.v0_mps, self.d_adj(self.s - k * dt * self.p.v0_mps), self.p.v0_mps)
                for k in range(n, 0, -1)]

    def step(self, ego: EgoState, dt: float) -> None:
        g = self.gap(ego)
        if self.phase == "cruise":
            fire = (g <= self.p.trigger_value) if self.p.trigger == "gap" else (self.t >= self.p.trigger_value)
            if fire:
                self.phase = "lane_change"
                self._t_lc0 = self.t
                self.rec.triggered = True
                self.rec.t_trigger_s = self.t
                self.rec.gap_at_trigger_m = g
                self.rec.ego_v_at_trigger_mps = float(ego.dynamic_car_state.speed)
        if self.rec.triggered:
            self.rec.min_gap_after_trigger_m = g if self.rec.min_gap_after_trigger_m is None else min(
                self.rec.min_gap_after_trigger_m, g)
        self.rec.trace.append({"t": self.t, "phase": self.phase, "s": self.s, "d": self.d, "v": self.v, "gap": g})

        # advance one step
        a = 0.0
        if self.phase == "brake":
            a = -self.p.brake_decel_mps2
        v_next = max(self.v + a * dt, 0.0)
        self.s += 0.5 * (self.v + v_next) * dt
        self.v = v_next
        self.t += dt
        if self.phase == "lane_change":
            p = (self.t - self._t_lc0) / self.p.t_lc_s
            sig, dsig = _quintic(p)
            d_prev = self.d
            self.d = (1.0 - sig) * self.d_adj(self.s)
            self.d_dot = (self.d - d_prev) / dt
            if p >= 1.0 - 1e-9:
                self.d, self.d_dot = 0.0, 0.0
                self.rec.t_lc_end_s = self.t
                self.rec.gap_at_lc_end_m = self.gap(ego)
                self.phase = "brake" if self.p.brake_decel_mps2 > 0 and self.p.brake_duration_s > 0 else "hold"
                self._t_b0 = self.t
        elif self.phase == "brake":
            if self.t - self._t_b0 >= self.p.brake_duration_s - 1e-9:
                self.phase = "hold"
                self.rec.t_brake_end_s = self.t
        elif self.phase == "cruise":
            self.d = self.d_adj(self.s)

    def agent(self, time_us: int, s: Optional[float] = None, d: Optional[float] = None,
              v: Optional[float] = None, d_dot: float = 0.0) -> Agent:
        s = self.s if s is None else s
        d = self.d if d is None else d
        v = self.v if v is None else v
        x, y, h = self.lane.xy_at(s, d)
        yaw = h + math.atan2(d_dot, max(v, 0.5))
        box = OrientedBox(StateSE2(x, y, yaw), self.p.length_m, self.p.width_m, 1.5)
        vel = StateVector2D(v * math.cos(h) - d_dot * math.sin(h), v * math.sin(h) + d_dot * math.cos(h))
        md = SceneObjectMetadata(timestamp_us=time_us, token=f"{self.p.track_token}_{time_us}",
                                 track_id=None, track_token=self.p.track_token, category_name="vehicle")
        return Agent(tracked_object_type=TrackedObjectType.VEHICLE, oriented_box=box, velocity=vel, metadata=md)


def _with_agent(obs: DetectionsTracks, agent: Agent) -> DetectionsTracks:
    return DetectionsTracks(TrackedObjects(list(obs.tracked_objects.tracked_objects) + [agent]))


# ---------------------------------------------------------------------------------------------
class EventObservation(AbstractObservation):
    """World-level observation = inner observation + the scripted event agent (current state)."""

    def __init__(self, inner: AbstractObservation, agent: CutInAgent, t0_us: int):
        self._inner = inner
        self.agent = agent
        self._t_us = int(t0_us)

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self) -> None:
        self._inner.initialize()

    def reset(self) -> None:
        self._inner.reset()

    def get_observation(self) -> DetectionsTracks:
        base = self._inner.get_observation()
        return _with_agent(base, self.agent.agent(self._t_us, d_dot=self.agent.d_dot))

    def update_observation(self, iteration: SimulationIteration, next_iteration: SimulationIteration,
                           history: SimulationHistoryBuffer) -> None:
        self._inner.update_observation(iteration, next_iteration, history)
        ego_now = history.current_state[0]
        self.agent.step(ego_now, (next_iteration.time_point - iteration.time_point).time_s)
        self._t_us = next_iteration.time_point.time_us


class EventScenario:
    """Delegating scenario wrapper: adds the event agent's constant-speed past to the history pre-fill, and a
    constant-speed placeholder to the log view (see get_tracked_objects_at_iteration). Everything else is the
    original scenario."""

    def __init__(self, scenario, agent: CutInAgent):
        self._s = scenario
        self.agent = agent

    def __getattr__(self, item):
        if item == "_s" or item.startswith("__"):
            raise AttributeError(item)
        return getattr(self._s, item)

    def get_past_tracked_objects(self, iteration: int, time_horizon: float, num_samples: Optional[int] = None,
                                 future_trajectory_sampling=None) -> Generator[DetectionsTracks, None, None]:
        past = list(self._s.get_past_tracked_objects(iteration, time_horizon, num_samples, future_trajectory_sampling))
        dt = time_horizon / len(past) if past else self._s.database_interval
        t0 = self._s.get_time_point(iteration).time_us
        states = self.agent.past_states(len(past), dt)
        for k, (obs, (s, d, v)) in enumerate(zip(past, states)):
            t_us = int(t0 - (len(past) - k) * dt * 1e6)
            yield _with_agent(obs, self.agent.agent(t_us, s=s, d=d, v=v))

    def get_tracked_objects_at_iteration(self, iteration: int, future_trajectory_sampling=None) -> DetectionsTracks:
        """Log view for code that reads the scenario directly (pred2plan converts the whole log at start and looks
        up every observed track id in it). The event agent appears here as a PLACEHOLDER: constant speed v0 in the
        adjacent lane from its t = 0 state. It is not the event's closed-loop motion (no cut-in, no brake), so it
        carries no future information. The world observation must be built on the ORIGINAL scenario
        (EventObservation(TracksObservation(original))) so the agent is not added twice."""
        base = self._s.get_tracked_objects_at_iteration(iteration, future_trajectory_sampling)
        t = iteration * self._s.database_interval
        s = self.agent.s0 + self.agent.p.v0_mps * t
        a = self.agent.agent(self._s.get_time_point(iteration).time_us, s=s, d=self.agent.d_adj(s), v=self.agent.p.v0_mps)
        return _with_agent(base, a)


def check_conflicts(agent: CutInAgent, obs: DetectionsTracks, margin_m: float = 1.0) -> List[str]:
    """Track tokens of existing objects whose box overlaps the event agent's (inflated) box at t = 0."""
    box = agent.agent(0).box
    poly = box.geometry.buffer(margin_m)
    return [o.track_token for o in obs.tracked_objects.tracked_objects if o.box.geometry.intersects(poly)]


# ---------------------------------------------------------------------------------------------
def lanes_from_nuplan_map(map_api, ego: EgoState, side: str, ahead_m: float = 400.0, behind_m: float = 120.0):
    """Ego-lane and adjacent-lane centre lines from a nuPlan map. Follows outgoing/incoming edges with the
    smallest heading change. Geometry checked on real maps by scripts/select_scenarios.py (path continuity,
    adjacent-lane offset), see out/selection_v0_*.json."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    pt = Point2D(ego.center.x, ego.center.y)
    lane = map_api.get_one_map_object(pt, SemanticMapLayer.LANE)
    if lane is None:
        raise RuntimeError("ego is not on a LANE (lane connector / off-road): S2 cut-in not placeable here")
    left, right = lane.adjacent_edges
    adj = left if side == "left" else right
    if adj is None:
        raise RuntimeError(f"no {side} adjacent lane for lane {lane.id}")

    def _xy(lane_obj):
        return np.array([[p.x, p.y] for p in lane_obj.baseline_path.discrete_path])

    def _next(cur, forward: bool):
        nxt = cur.outgoing_edges if forward else cur.incoming_edges
        if not nxt:
            return None
        h0 = cur.baseline_path.discrete_path[-1 if forward else 0].heading
        return min(nxt, key=lambda e: abs(math.remainder(
            e.baseline_path.discrete_path[0 if forward else -1].heading - h0, 2 * math.pi)))

    def full(l):
        # forward: the start lane itself, then successors (travel order)
        fwd, cur, acc = [_xy(l)], _next(l, True), 0.0
        acc = float(np.sum(np.linalg.norm(np.diff(fwd[0], axis=0), axis=1)))
        while cur is not None and acc < ahead_m:
            dp = _xy(cur)
            fwd.append(dp)
            acc += float(np.sum(np.linalg.norm(np.diff(dp, axis=0), axis=1)))
            cur = _next(cur, True)
        # backward: predecessors only (the start lane is already in `fwd`), prepended in travel order
        back, cur, acc = [], _next(l, False), 0.0
        while cur is not None and acc < behind_m:
            dp = _xy(cur)
            back.insert(0, dp)
            acc += float(np.sum(np.linalg.norm(np.diff(dp, axis=0), axis=1)))
            cur = _next(cur, False)
        return np.concatenate(back + fwd)

    return full(lane), full(adj), lane.id, adj.id

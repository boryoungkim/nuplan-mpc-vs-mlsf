"""Planner-side observation delay for nuPlan.

Why a planner wrapper and not an observation class:
    nuPlan's Simulation.propagate() stores the observation returned by the observation object in
    SimulationHistory, and every metric (collisions, TTC, drivable area) reads that history.
    Delaying the observation object would therefore also delay what the evaluator sees.
    This wrapper leaves the world, the history and the metrics on the current state and only
    changes the SimulationHistoryBuffer handed to the wrapped planner.

What is delayed: tracked objects (other agents, static objects) in the planner's history buffer.
What is not delayed: the ego states in the buffer, the traffic-light list, map and route.

Alignment: at buffer slot i (ego time t_i) the planner receives the observation acquired at
t_i - delay. Observations keep their original object metadata (timestamp = acquisition time).
Agent IDs/track tokens, ordering and masks are untouched because whole DetectionsTracks objects
are moved, never edited. When the wrapper has no observation old enough (start of the episode,
buffer not extended) it repeats the oldest one it has and counts it in `padded_slots`; it never
uses a future observation. Set nuPlan's `simulation_history_buffer_duration` to
native + delay to avoid padding (the buffer handed to the planner keeps the native size).

delay_steps = 0 returns the original PlannerInput object unchanged (bit-identical no-op).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List, Optional, Tuple, Type

from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
    PlannerReport,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory


@dataclass
class DelayStepLog:
    iteration: int
    t_us: int                 # ego / world time of this planning call
    obs_t_us: int             # world time at which the "current" observation given to the planner was acquired
    age_s: float              # t_us - obs_t_us
    padded_slots: int         # buffer slots filled by repeating the oldest available observation


class DelayedObservationPlanner(AbstractPlanner):
    """Wraps any nuPlan planner; delays the tracked-object observations it receives by k steps."""

    # instantiate() passes `scenario` only when this is True; it is forwarded to the inner planner
    requires_scenario: bool = False

    def __init__(self, planner: AbstractPlanner, delay_steps: int = 0, native_buffer_size: Optional[int] = None):
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self._inner = planner
        self.delay_steps = int(delay_steps)
        self._native_size = native_buffer_size
        self._obs: Deque[Tuple[int, Observation]] = deque()
        self._last_t: Optional[int] = None
        self.log: List[DelayStepLog] = []

    # ---- delegation ---------------------------------------------------------------------------
    @property
    def inner(self) -> AbstractPlanner:
        return self._inner

    def name(self) -> str:
        return self._inner.name()

    def observation_type(self) -> Type[Observation]:
        return self._inner.observation_type()

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._obs.clear()
        self._last_t = None
        self.log = []
        self._inner.initialize(initialization)

    def generate_planner_report(self, clear_stats: bool = True) -> PlannerReport:
        return self._inner.generate_planner_report(clear_stats)

    def __getattr__(self, item: str) -> Any:  # e.g. planner-specific attributes used by callbacks
        if item == "_inner" or item.startswith("__"):
            raise AttributeError(item)
        return getattr(self._inner, item)

    # ---- core ---------------------------------------------------------------------------------
    def _ingest(self, history: SimulationHistoryBuffer) -> None:
        pairs = [(e.time_point.time_us, o) for e, o in zip(history.ego_states, history.observations)]
        if self._last_t is None:
            self._obs.extend(pairs)
        else:
            self._obs.extend(p for p in pairs if p[0] > self._last_t)
        self._last_t = pairs[-1][0]
        keep = len(history) + self.delay_steps + 1
        while len(self._obs) > keep:
            self._obs.popleft()

    def delayed_input(self, current_input: PlannerInput) -> PlannerInput:
        if self.delay_steps == 0:
            return current_input
        hist = current_input.history
        self._ingest(hist)
        n = self._native_size or len(hist)
        ego_states = list(hist.ego_states)[-n:]
        times = [t for t, _ in self._obs]
        obs_list = [o for _, o in self._obs]
        out_obs: List[Observation] = []
        padded = 0
        for e in ego_states:
            # index of the observation acquired `delay_steps` samples before this ego sample
            t_e = e.time_point.time_us
            j = _index_le(times, t_e)
            j -= self.delay_steps
            if j < 0:
                padded += 1
                j = 0
            out_obs.append(obs_list[j])
        cur_idx = max(_index_le(times, ego_states[-1].time_point.time_us) - self.delay_steps, 0)
        self.log.append(DelayStepLog(
            iteration=current_input.iteration.index, t_us=ego_states[-1].time_point.time_us,
            obs_t_us=times[cur_idx], age_s=(ego_states[-1].time_point.time_us - times[cur_idx]) * 1e-6,
            padded_slots=padded))
        buf = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=n, ego_states=ego_states, observations=out_obs, sample_interval=hist.sample_interval)
        return PlannerInput(iteration=current_input.iteration, history=buf,
                            traffic_light_data=current_input.traffic_light_data)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        # inner.compute_trajectory (not compute_planner_trajectory) so the inner planner's own runtime
        # statistics and report stay valid; this wrapper's runtimes also include the buffer rebuild.
        return self._inner.compute_trajectory(self.delayed_input(current_input))


def _index_le(times: List[int], t: int) -> int:
    """Largest index i with times[i] <= t (times ascending)."""
    lo, hi = 0, len(times) - 1
    if t < times[0]:
        return -1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo

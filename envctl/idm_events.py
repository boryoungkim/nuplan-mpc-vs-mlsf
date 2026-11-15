"""nuPlan IDM reactive traffic that also reacts to the scripted event vehicles (v3, traffic mode "reactive").

nuplan-devkit e924167 IDMAgents (observation/idm_agents.py) builds IDM agents on map rails from the log's vehicles and
lets them react to the ego and to "open-loop detections" (inserted into the occupancy map). An open-loop detection that
is not an IDM agent is treated as standing still (IDMAgentManager.propagate_agents: velocity 0). The scripted event
vehicles move, so this module, without modifying the devkit:
  - adds the event vehicles (within the IDM radius) to the open-loop detections of every propagation step, and
  - registers a lightweight stub for each of them in IDMAgentManager.agents for the duration of that call, so the
    manager's "nearest agent" branch uses the event vehicle's speed and heading. Stubs are never active (is_active ->
    False): they are not propagated and never appear in get_active_agents.
The IDM agents are built from the ORIGINAL scenario (no event vehicles in the log view). Parameters are nuPlan's
default reactive configuration (config/simulation/observation/idm_agents_observation.yaml).
"""
from __future__ import annotations

import math
from typing import Callable, Optional

from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
from nuplan.planning.simulation.observation.idm.idm_agents_builder import build_idm_agents_on_map_rails
from nuplan.planning.simulation.observation.idm_agents import IDMAgents

IDM_DEFAULTS = dict(target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0, decel_max=2.0,
                    open_loop_detections_types=["PEDESTRIAN", "BARRIER", "CZONE_SIGN", "TRAFFIC_CONE", "GENERIC_OBJECT"],
                    minimum_path_length=20, radius=100)


class _Stub:
    """Speed / pose holder that the IDM manager reads for a scripted vehicle; never active."""

    def __init__(self, agent):
        self._pose = agent.center
        self.velocity = math.hypot(agent.velocity.x, agent.velocity.y)

    def to_se2(self) -> StateSE2:
        return self._pose

    def is_active(self, iteration: int) -> bool:
        return False

    def has_valid_path(self) -> bool:
        return False


class EventAwareIDMAgentManager(IDMAgentManager):
    def __init__(self, agents, agent_occupancy, map_api):
        super().__init__(agents, agent_occupancy, map_api)
        self.event_agents = []

    def propagate_agents(self, ego_state, tspan, iteration, traffic_light_status, open_loop_detections, radius):
        stubs = {a.track_token: _Stub(a) for a in self.event_agents}
        clash = set(stubs) & set(self.agents)
        if clash:
            raise RuntimeError(f"event token collides with an IDM agent: {sorted(clash)}")
        self.agents.update(stubs)
        try:
            super().propagate_agents(ego_state, tspan, iteration, traffic_light_status,
                                     list(open_loop_detections) + list(self.event_agents), radius)
        finally:
            for tok in stubs:
                self.agents.pop(tok, None)


class EventAwareIDMAgents(IDMAgents):
    """IDMAgents whose agents also see the scripted event vehicles (see module doc)."""

    def __init__(self, scenario, **kw):
        super().__init__(scenario=scenario, **{**IDM_DEFAULTS, **kw})
        self._event = None
        self._event_time: Optional[Callable[[], int]] = None

    def set_event(self, event, time_us_fn: Callable[[], int]) -> None:
        self._event = event
        self._event_time = time_us_fn

    def _get_idm_agent_manager(self) -> IDMAgentManager:
        if not self._idm_agent_manager:
            agents, occ = build_idm_agents_on_map_rails(
                self._target_velocity, self._min_gap_to_lead_agent, self._headway_time, self._accel_max,
                self._decel_max, self._minimum_path_length, self._scenario, self._open_loop_detections_types)
            self._idm_agent_manager = EventAwareIDMAgentManager(agents, occ, self._scenario.map_api)
        return self._idm_agent_manager

    def update_observation(self, iteration, next_iteration, history) -> None:
        mgr = self._get_idm_agent_manager()
        if self._event is not None:
            ego = history.current_state[0]
            ex, ey = ego.center.x, ego.center.y
            # keep inside the IDM radius: the manager drops (and un-occupies) agents beyond it
            mgr.event_agents = [a for a in self._event.agents(self._event_time())
                                if math.hypot(a.center.x - ex, a.center.y - ey) < 0.95 * self._radius]
        super().update_observation(iteration, next_iteration, history)

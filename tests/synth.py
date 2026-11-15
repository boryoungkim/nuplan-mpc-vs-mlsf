"""Synthetic nuPlan scenario + run loop for functional tests (no nuPlan DB / maps).

MovingAgentScenario: nuPlan's MockAbstractScenario (ego on a straight line) with one other vehicle
moving at constant speed on the line y = agent_y. 0.1 s steps. Used only to exercise nuPlan's real
Simulation / SimulationHistoryBuffer / TwoStageController code paths; it is not a driving scenario.
"""
from __future__ import annotations

import numpy as np

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.scenario_builder.test.mock_abstract_scenario import MockAbstractScenario
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)

DT = 0.1
AGENT_TOKEN = "agent_A"


class MovingAgentScenario(MockAbstractScenario):
    def __init__(self, n_past=40, n_future=60, ego_v=10.0, agent_x0=30.0, agent_v=8.0, agent_y=0.0,
                 with_agent=True):
        super().__init__(time_step=DT, number_of_past_iterations=n_past, number_of_future_iterations=n_future,
                         initial_velocity=StateVector2D(ego_v, 0.0), number_of_detections=0,
                         mission_goal=StateSE2(500, 0, 0))
        # MockAbstractScenario builds the ego log with SimplePlanner(max_velocity=5); rebuild it at ego_v.
        from nuplan.common.actor_state.ego_state import EgoState
        self._ego_states = [
            EgoState.build_from_rear_axle(
                StateSE2(ego_v * (k - n_past) * DT, 0.0, 0.0), rear_axle_velocity_2d=StateVector2D(ego_v, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0), tire_steering_angle=0.0,
                time_point=st.time_point, vehicle_parameters=get_pacifica_parameters())
            for k, st in enumerate(self._ego_states)]
        self.agent_x = lambda k: agent_x0 + agent_v * (k - n_past) * DT   # k = absolute index, 0 at start
        self._tracked_objects = []
        for k in range(self._total_iterations):
            objs = []
            if with_agent:
                t_us = self._ego_states[k].time_point.time_us
                box = OrientedBox(StateSE2(self.agent_x(k), agent_y, 0.0), 4.8, 2.0, 1.5)
                objs.append(Agent(TrackedObjectType.VEHICLE, box, StateVector2D(agent_v, 0.0),
                                  SceneObjectMetadata(t_us, f"{AGENT_TOKEN}_{k}", None, AGENT_TOKEN, "vehicle")))
            self._tracked_objects.append(DetectionsTracks(TrackedObjects(objs)))

    def true_agent_x_at_time(self, t_us: int) -> float:
        k = min(range(self._total_iterations), key=lambda i: abs(self._ego_states[i].time_point.time_us - t_us))
        return self.agent_x(k)


def lqr_tracker():
    return LQRTracker(q_longitudinal=[10.0], r_longitudinal=[1.0], q_lateral=[1.0, 10.0, 0.0], r_lateral=[1.0],
                      discretization_time=0.1, tracking_horizon=10, jerk_penalty=1e-4, curvature_rate_penalty=1e-2,
                      stopping_proportional_gain=0.5, stopping_velocity=0.2)


class RecordingPlanner(SimplePlanner):
    """nuPlan SimplePlanner that also records what it was given (agent x in each buffer slot)."""

    def __init__(self, **kw):
        super().__init__(horizon_seconds=8.0, sampling_time=0.1, acceleration=np.array([0.0, 0.0]),
                         max_velocity=15.0, **kw)
        self.seen = []   # per call: (ego t_us, [agent x per slot or None])
        self.inputs = []
        self.obs_snap = []

    def compute_planner_trajectory(self, current_input):
        self.inputs.append(current_input)
        # snapshot: with no delay the buffer object is the simulation's own and keeps being appended to
        self.obs_snap.append(list(current_input.history.observations))
        xs = []
        for o in current_input.history.observations:
            a = [t for t in o.tracked_objects.tracked_objects if t.track_token == AGENT_TOKEN]
            xs.append(a[0].center.x if a else None)
        self.seen.append((current_input.history.ego_states[-1].time_point.time_us, xs))
        return super().compute_planner_trajectory(current_input)


def run(scenario, planner, motion_model, observation=None, buffer_duration=2.0):
    setup = SimulationSetup(time_controller=StepSimulationTimeController(scenario),
                            observations=observation or TracksObservation(scenario),
                            ego_controller=TwoStageController(scenario, lqr_tracker(), motion_model),
                            scenario=scenario)
    sim = Simulation(setup, simulation_history_buffer_duration=buffer_duration)
    planner.initialize(sim.initialize())
    while sim.is_simulation_running():
        pi = sim.get_planner_input()
        sim.propagate(planner.compute_trajectory(pi))
    return sim


def ego_track(sim):
    return np.array([[s.ego_state.rear_axle.x, s.ego_state.rear_axle.y, s.ego_state.rear_axle.heading,
                      s.ego_state.dynamic_car_state.rear_axle_velocity_2d.x] for s in sim.history.data])


VEH = get_pacifica_parameters()

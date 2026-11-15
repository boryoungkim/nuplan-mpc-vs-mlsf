"""S2 cut-in event agent: parameter semantics and integration with nuPlan's Simulation (synthetic lanes).

The nuPlan-map binding (events.lanes_from_nuplan_map) is NOT exercised here (no maps on this server).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nuplan.planning.simulation.observation.tracks_observation import TracksObservation  # noqa: E402

from envctl.events import (  # noqa: E402
    CutInAgent, CutInParams, EventObservation, EventScenario, LanePath, check_conflicts, lateral_offset_profile)
from envctl.obs_delay import DelayedObservationPlanner  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from synth import VEH, MovingAgentScenario, RecordingPlanner, run  # noqa: E402

TOK = "event_cutin_0"


def straight_lanes(lane_w=3.5):
    xs = np.linspace(-200, 800, 1001)
    ego = LanePath(np.stack([xs, np.zeros_like(xs)], 1))
    sg, dg = lateral_offset_profile(ego, np.stack([xs, np.full_like(xs, lane_w)], 1))
    return ego, sg, dg


def make_agent(p):
    ego, sg, dg = straight_lanes()
    # ego centre -> front bumper / rear bumper (Pacifica)
    return CutInAgent(p, ego, sg, dg, ego_length_front_m=VEH.front_length - VEH.rear_axle_to_center,
                      ego_length_rear_m=VEH.rear_length + VEH.rear_axle_to_center)


def event_run(p, ego_v=10.0, delay=0):
    sc = MovingAgentScenario(ego_v=ego_v, with_agent=False, n_future=100)
    agent = make_agent(p)
    agent.place(sc.initial_ego_state)
    esc = EventScenario(sc, agent)
    obs = EventObservation(TracksObservation(sc), agent, t0_us=sc.get_time_point(0).time_us)
    inner = RecordingPlanner()
    planner = DelayedObservationPlanner(inner, delay_steps=delay, native_buffer_size=22)
    sim = run(esc, planner, ControlledKinematicBicycleModel(VEH), observation=obs,
              buffer_duration=2.0 + 0.1 * delay + 0.05)
    return sim, agent, inner


def target(obs):
    a = [t for t in obs.tracked_objects.tracked_objects if t.track_token == TOK]
    return a[0] if a else None


def test_initial_gap_is_bumper_to_bumper():
    sc = MovingAgentScenario(with_agent=False)
    a = make_agent(CutInParams(gap0_m=12.0, v0_mps=7.0))
    a.place(sc.initial_ego_state)
    assert abs(a.rec.gap0_actual_m - 12.0) < 1e-9
    assert abs(a.rec.rel_v0_mps - (7.0 - 10.0)) < 1e-9       # derived, not an independent setting
    assert abs(a.d - 3.5) < 1e-9                              # starts in the adjacent lane centre


def test_gap_trigger_lane_change_and_brake_in_simulation():
    p = CutInParams(gap0_m=25.0, v0_mps=7.0, trigger="gap", trigger_value=10.0, t_lc_s=2.0,
                    brake_decel_mps2=3.0, brake_duration_s=1.0)
    sim, agent, inner = event_run(p)
    r = agent.rec
    assert r.triggered
    assert r.gap_at_trigger_m <= 10.0 and r.gap_at_trigger_m > 10.0 - 0.1 * 4.0   # fired on the first step below
    assert abs((r.t_lc_end_s - r.t_trigger_s) - 2.0) < 1e-6
    assert abs((r.t_brake_end_s - r.t_lc_end_s) - 1.0) < 1e-6
    tr = {round(x["t"], 3): x for x in r.trace}
    v_lc_end = tr[round(r.t_lc_end_s, 3)]["v"]
    v_b_end = tr[round(r.t_brake_end_s, 3)]["v"]
    assert abs((v_lc_end - v_b_end) - 3.0 * 1.0) < 1e-6        # decel x duration
    # the world (evaluation history) contains the target at its current state every step
    ys = [target(s.observation).center.y for s in sim.history.data]
    assert abs(ys[0] - 3.5) < 1e-9 and abs(ys[-1]) < 1e-9
    # the planner saw it in its buffer from the first call, including the 2 s pre-filled past
    xs0 = inner.obs_snap[0]
    assert all(target(o) is not None for o in xs0)
    past_x = [target(o).center.x for o in xs0]
    assert np.allclose(np.diff(past_x), 7.0 * 0.1)             # constant-speed past, no jump at t=0


def test_time_trigger_and_non_occurrence_recorded():
    p = CutInParams(gap0_m=40.0, v0_mps=12.0, trigger="gap", trigger_value=5.0)   # target faster: gap grows
    sim, agent, _ = event_run(p)
    assert not agent.rec.triggered and agent.rec.t_trigger_s is None           # kept as "not occurred"
    p2 = CutInParams(gap0_m=40.0, v0_mps=12.0, trigger="time", trigger_value=1.5, t_lc_s=1.0)
    _, agent2, _ = event_run(p2)
    assert agent2.rec.triggered and abs(agent2.rec.t_trigger_s - 1.5) < 1e-6


def test_delay_applies_to_event_agent_too():
    p = CutInParams(gap0_m=25.0, v0_mps=7.0, trigger="gap", trigger_value=10.0, t_lc_s=2.0)
    sim, agent, inner = event_run(p, delay=3)
    for snap, sample in zip(inner.obs_snap[5:40], sim.history.data[5:40]):
        seen = target(snap[-1])
        world_now = target(sample.observation)
        assert seen.metadata.timestamp_us == world_now.metadata.timestamp_us - 300_000


def test_conflict_check_reports_overlap():
    sc = MovingAgentScenario(agent_x0=30.0, agent_y=3.5)      # a log agent sits in the adjacent lane
    e0 = sc.initial_ego_state
    gap0 = 30.0 + 1.0 - 2.4 - (e0.rear_axle.x + VEH.front_length)   # event agent centre 1 m ahead of the log agent
    assert abs(e0.rear_axle.x) < 1e-9
    a = make_agent(CutInParams(gap0_m=gap0, v0_mps=7.0))
    a.place(sc.initial_ego_state)
    assert check_conflicts(a, sc.get_tracked_objects_at_iteration(0)) == ["agent_A"]


def test_event_agent_once_in_world_and_placeholder_in_log_view():
    p = CutInParams(gap0_m=25.0, v0_mps=7.0, trigger="gap", trigger_value=10.0, t_lc_s=2.0)
    sim, agent, _ = event_run(p)
    for s in sim.history.data:
        toks = [o.track_token for o in s.observation.tracked_objects.tracked_objects]
        assert toks.count(TOK) == 1                                   # world: exactly one event agent
    esc = sim.scenario
    xs = [target(esc.get_tracked_objects_at_iteration(i)).center.x for i in (0, 10, 20)]
    assert np.allclose(np.diff(xs), 7.0 * 1.0)                        # log view: constant-speed placeholder
    ys = [target(esc.get_tracked_objects_at_iteration(i)).center.y for i in (0, 50)]
    assert np.allclose(ys, 3.5)                                       # placeholder never cuts in

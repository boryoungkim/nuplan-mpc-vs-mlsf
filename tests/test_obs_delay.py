"""Observation delay inside nuPlan's real Simulation loop (synthetic scenario, no data).

Checks: no-op identity; planner gets agent states from t - delay; evaluator history keeps the
current state; observation age; no future observation; padding only without an extended buffer.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel  # noqa: E402

from envctl.obs_delay import DelayedObservationPlanner  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from synth import AGENT_TOKEN, VEH, MovingAgentScenario, RecordingPlanner, ego_track, run  # noqa: E402


def agent_x(obs):
    a = [t for t in obs.tracked_objects.tracked_objects if t.track_token == AGENT_TOKEN]
    return a[0].center.x


def test_noop_identical_to_unwrapped():
    sc = MovingAgentScenario()
    p_ref = RecordingPlanner()
    sim_ref = run(sc, p_ref, KinematicBicycleModel(VEH))
    p_in = RecordingPlanner()
    w = DelayedObservationPlanner(p_in, delay_steps=0)
    sim_w = run(sc, w, ControlledKinematicBicycleModel(VEH))
    assert np.array_equal(ego_track(sim_ref), ego_track(sim_w))
    assert p_ref.seen == p_in.seen
    assert w.log == []                               # nothing rebuilt


@pytest.mark.parametrize("k", [1, 3])
def test_planner_sees_past_world_sees_present(k):
    sc = MovingAgentScenario()
    inner = RecordingPlanner()
    w = DelayedObservationPlanner(inner, delay_steps=k, native_buffer_size=22)
    # +0.05: nuPlan sizes the buffer with int((duration + dt) / dt) + 1, and 2.3 / 0.1 truncates to 23
    sim = run(sc, w, ControlledKinematicBicycleModel(VEH), buffer_duration=2.0 + 0.1 * k + 0.05)
    assert len(inner.seen) == len(sim.history.data)
    for (t_us, xs), sample, lg in zip(inner.seen, sim.history.data, w.log):
        assert len(xs) == 22                         # native buffer size kept
        assert abs(xs[-1] - sc.true_agent_x_at_time(t_us - int(k * 1e5))) < 1e-9   # planner: t - k*dt
        assert abs(agent_x(sample.observation) - sc.true_agent_x_at_time(t_us)) < 1e-9  # evaluator: t
        assert lg.obs_t_us <= lg.t_us                # never a future observation
        assert abs(lg.age_s - 0.1 * k) < 1e-9
        assert lg.padded_slots == 0                  # buffer was extended by k steps
    # all slots shifted, not only the last one
    t_us, xs = inner.seen[10]
    assert abs(xs[0] - sc.true_agent_x_at_time(t_us - int((21 + k) * 1e5))) < 1e-9


def test_padding_counted_without_extended_buffer():
    sc = MovingAgentScenario()
    w = DelayedObservationPlanner(RecordingPlanner(), delay_steps=2)
    run(sc, w, ControlledKinematicBicycleModel(VEH), buffer_duration=2.0)
    assert w.log[0].padded_slots == 2                # oldest two slots repeat the oldest observation
    assert all(lg.padded_slots == 0 for lg in w.log[3:])

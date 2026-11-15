"""v3 scripted events S1-S5 on synthetic straight lanes: script semantics, mu cap, world wrappers, pass outcome."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nuplan.planning.simulation.observation.tracks_observation import TracksObservation  # noqa: E402

from envctl.events import LanePath, lateral_offset_profile  # noqa: E402
from envctl.events_v3 import EVENTS, LEN, MultiEventObservation, MultiEventScenario, pass_outcome  # noqa: E402
from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402
from synth import VEH, MovingAgentScenario, RecordingPlanner, run  # noqa: E402

FRONT = VEH.front_length - VEH.rear_axle_to_center
REAR = VEH.rear_length + VEH.rear_axle_to_center


def lanes():
    xs = np.linspace(-200, 900, 1101)
    ego = LanePath(np.stack([xs, np.zeros_like(xs)], 1))
    sg, dg = lateral_offset_profile(ego, np.stack([xs, np.full_like(xs, 3.5)], 1))
    return ego, sg, dg


def make(kind, params, mu=None):
    ego, sg, dg = lanes()
    return EVENTS[kind](params, ego, sg, dg, FRONT, REAR, mu=mu)


def drive(ev, ego_v=10.0, n_future=120):
    sc = MovingAgentScenario(ego_v=ego_v, with_agent=False, n_future=n_future)
    ev.place(sc.initial_ego_state)
    esc = MultiEventScenario(sc, ev)
    obs = MultiEventObservation(TracksObservation(sc), ev, t0_us=sc.get_time_point(0).time_us)
    sim = run(esc, RecordingPlanner(), ControlledKinematicBicycleModel(VEH), observation=obs, buffer_duration=2.05)
    return sim, sc


def test_s1_gap_brake_stop_restart_and_mu_cap():
    p = {"thw_s": 2.0, "decel": 6.0, "hold_s": 2.0, "accel": 1.5, "t_trigger_s": 2.0}
    ev = make("S1", p, mu=0.275)
    sc = MovingAgentScenario(ego_v=10.0, with_agent=False)
    ev.place(sc.initial_ego_state)
    assert ev.rec["gap0_m"] == pytest.approx(20.0)
    assert ev.rec["decel_applied"] == pytest.approx(0.275 * 9.81)       # capped by the common road surface
    ego = sc.initial_ego_state
    for _ in range(200):
        ev.step(ego, 0.1)
    assert ev.rec["t_brake_start"] == pytest.approx(2.0, abs=1e-6)
    t_stop = 10.0 / (0.275 * 9.81)
    assert ev.rec["t_stopped"] == pytest.approx(2.0 + t_stop, abs=0.11)
    assert ev.rec["t_restart"] == pytest.approx(ev.rec["t_stopped"] + 2.0, abs=0.11)
    assert ev.vehs[0].v == pytest.approx(10.0)                           # back to the initial speed


def test_s2_cut_in_starts_in_adjacent_lane_slower():
    p = {"rel_v_mps": 3.0, "t_lc_s": 2.0, "ttc_end_s": 0.5, "gap0_extra_m": 10.0, "brake_decel": 4.0, "brake_s": 1.5}
    ev = make("S2", p)
    sim, sc = drive(ev, n_future=100)
    C = ev.vehs[0]
    assert C.d0 == pytest.approx(3.5) and C.v0 == pytest.approx(7.0)
    assert ev.rec["trigger_gap_m"] == pytest.approx(3.0 * 2.5)
    assert "t_trigger" in ev.rec and ev.rec["gap_at_trigger"] <= 7.5 + 1e-6
    assert C.d == pytest.approx(0.0)                                     # ended in the ego lane


def test_s3_lead_cuts_out_and_reveals_stopped_vehicle():
    p = {"thw_s": 1.0, "dist_b_m": 60.0, "ttc_reveal_s": 2.0, "t_lc_s": 2.0}
    ev = make("S3", p)
    sim, sc = drive(ev)
    A, B = ev.vehs
    assert B.v == 0.0 and B.s == pytest.approx(B.s0)
    assert "t_reveal" in ev.rec
    assert A.d == pytest.approx(3.5, abs=1e-6)                          # ended in the adjacent lane
    assert ev.target == "event_s3_stopped"


def test_s4_slow_and_s5_stopped_are_in_ego_lane():
    s4 = make("S4", {"gap0_m": 45.0, "rel_v_mps": 6.0, "v_min_mps": 1.0})
    s5 = make("S5", {"dist_m": 50.0})
    sc = MovingAgentScenario(ego_v=10.0, with_agent=False)
    s4.place(sc.initial_ego_state)
    s5.place(sc.initial_ego_state)
    assert s4.vehs[0].d == 0.0 and s4.vehs[0].v == pytest.approx(4.0)
    assert s5.vehs[0].v == 0.0
    fs = s5.ego_front_s(sc.initial_ego_state)
    assert (s5.vehs[0].s - LEN / 2) - fs == pytest.approx(50.0)


def test_world_contains_event_and_history_prefill_has_constant_speed_past():
    ev = make("S4", {"gap0_m": 45.0, "rel_v_mps": 3.0, "v_min_mps": 1.0})
    sim, sc = drive(ev, n_future=30)
    tok = "event_s4_slow"
    first = sim.history.data[0].observation.tracked_objects.tracked_objects
    assert any(o.track_token == tok for o in first)
    esc = MultiEventScenario(sc, ev)
    past = list(esc.get_past_tracked_objects(0, 2.0, 20))
    xs = [next(o for o in p.tracked_objects.tracked_objects if o.track_token == tok).center.x for p in past]
    assert np.allclose(np.diff(xs), 7.0 * 0.1, atol=1e-6)               # v0 = 10 - 3 m/s, no future info


def test_pass_outcome_stuck_vs_complete():
    # RecordingPlanner keeps driving straight (synthetic world has no collision response)
    ev = make("S5", {"dist_m": 50.0})
    sim, sc = drive(ev, n_future=100)
    assert pass_outcome(ev, sim.history, None)["outcome"] == "complete"
    assert pass_outcome(ev, sim.history, 30)["outcome"] == "collision"
    ev2 = make("S5", {"dist_m": 500.0})
    sim2, _ = drive(ev2, n_future=50)
    assert pass_outcome(ev2, sim2.history, None)["outcome"] == "stuck"

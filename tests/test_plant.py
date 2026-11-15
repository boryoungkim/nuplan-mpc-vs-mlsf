"""Plant layer tests against nuPlan's own KinematicBicycleModel (no data needed).

No-op: every feature OFF must give the native result bit for bit.
Function: the same command sequence must give a different response when mu / dead time change.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nuplan.common.actor_state.dynamic_car_state import DynamicCarState  # noqa: E402
from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint  # noqa: E402
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel  # noqa: E402

from envctl.plant import ControlledKinematicBicycleModel  # noqa: E402

VEH = get_pacifica_parameters()
DT = TimePoint(100_000)
G = 9.81


def ego(v=15.0, delta=0.0, a=0.0):
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0), rear_axle_velocity_2d=StateVector2D(v, 0.0),
        rear_axle_acceleration_2d=StateVector2D(a, 0.0), tire_steering_angle=delta,
        time_point=TimePoint(0), vehicle_parameters=VEH)


def cmd(state, a, sr):
    return DynamicCarState.build_from_rear_axle(
        rear_axle_to_center_dist=state.car_footprint.rear_axle_to_center_dist,
        rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_velocity_2d,
        rear_axle_acceleration_2d=StateVector2D(a, 0.0), tire_steering_rate=sr)


def vec(s):
    d = s.dynamic_car_state
    return np.array([s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, d.rear_axle_velocity_2d.x,
                     d.rear_axle_acceleration_2d.x, s.tire_steering_angle, d.tire_steering_rate,
                     d.angular_velocity, d.angular_acceleration])


def rollout(model, seq, s0):
    s, out = s0, []
    for a, sr in seq:
        s = model.propagate_state(s, cmd(s, a, sr), DT)
        out.append(vec(s))
    return np.array(out)


def random_seq(n=200, seed=0):
    r = np.random.default_rng(seed)
    return list(zip(r.uniform(-6, 3, n), r.uniform(-0.4, 0.4, n)))


@pytest.mark.parametrize("record", [False, True])
def test_noop_bit_identical(record):
    seq = random_seq()
    ref = rollout(KinematicBicycleModel(VEH), seq, ego())
    got = rollout(ControlledKinematicBicycleModel(VEH, record=record), seq, ego())
    assert np.array_equal(ref, got)


def test_limit_path_matches_native_when_limit_never_binds():
    """The re-implemented integration (used when mu is set) equals the native one when mu is huge."""
    seq = random_seq(seed=1)
    ref = rollout(KinematicBicycleModel(VEH), seq, ego())
    got = rollout(ControlledKinematicBicycleModel(VEH, mu=1e9), seq, ego())
    assert np.max(np.abs(ref - got)) < 1e-9


@pytest.mark.parametrize("mu", [0.3, 0.8])
def test_straight_braking_limited_by_mu(mu):
    seq = [(-9.0, 0.0)] * 15
    nat = rollout(KinematicBicycleModel(VEH), seq, ego(v=20.0))
    fr = rollout(ControlledKinematicBicycleModel(VEH, mu=mu), seq, ego(v=20.0))
    assert nat[-1, 4] < -8.0                          # native: approaches the commanded -9 (lag only)
    assert fr[:, 4].min() >= -mu * G - 1e-9           # friction: never beyond mu g
    assert abs(fr[-1, 4] + mu * G) < 1e-6             # and saturates at mu g
    assert fr[-1, 3] > nat[-1, 3]                     # so it is still faster after 1.5 s


def test_cornering_limited_by_mu():
    mu, v = 0.3, 15.0
    seq = [(0.0, 0.3)] * 20                           # keep steering left
    nat = rollout(KinematicBicycleModel(VEH), seq, ego(v=v))
    fr = rollout(ControlledKinematicBicycleModel(VEH, mu=mu), seq, ego(v=v))
    ay_nat = nat[:, 3] * nat[:, 7]                    # v * yaw rate
    ay_fr = fr[:, 3] * fr[:, 7]
    assert ay_nat.max() > 3 * mu * G
    assert ay_fr.max() <= mu * G + 1e-6
    assert fr[-1, 2] < nat[-1, 2]                     # less heading change (under-steer)


def test_combined_brake_and_turn_inside_circle():
    mu, v = 0.5, 15.0
    seq = [(-6.0, 0.2)] * 25
    fr = rollout(ControlledKinematicBicycleModel(VEH, mu=mu), seq, ego(v=v))
    m = ControlledKinematicBicycleModel(VEH, mu=mu)
    rollout(m, seq, ego(v=v))
    for r in m.log:
        assert math.hypot(r.a_after_friction, r.a_lat) <= mu * G + 1e-6
    assert any(r.friction_active for r in m.log)


@pytest.mark.parametrize("n", [1, 3])
def test_dead_time_shifts_response(n):
    """Step in accel command at k=0: with n steps of dead time the response is the native one shifted by
    n steps (the queue starts by holding the current accel = 0, steering rate = 0)."""
    seq = [(-3.0, 0.05)] * 30
    nat = rollout(KinematicBicycleModel(VEH), seq, ego())
    m = ControlledKinematicBicycleModel(VEH, dead_time_steps=n)
    dl = rollout(m, seq, ego())
    assert np.allclose(dl[:n, 4], 0.0)                # nothing applied during the dead time
    assert np.allclose(dl[n:, 4], nat[:-n, 4], atol=1e-12)  # same lag response, n steps later
    assert [r.a_applied_cmd for r in m.log[:n]] == [0.0] * n
    assert m.log[n].a_applied_cmd == -3.0


def test_accel_tau_override_replaces_native():
    seq = [(-3.0, 0.0)] * 5
    m = ControlledKinematicBicycleModel(VEH, accel_tau_s=0.5)
    out = rollout(m, seq, ego())
    # first-order lag with tau 0.5, dt 0.1: a1 = -3 * 0.1 / 0.6
    assert abs(out[0, 4] - (-3.0 * 0.1 / 0.6)) < 1e-12

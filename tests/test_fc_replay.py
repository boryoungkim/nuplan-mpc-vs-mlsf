"""First-control replay tracker: unit conversion, time axis, and what nuPlan's plant then does with the command."""
import math

import pytest

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from envctl.fc_replay import FirstControlReplayTracker
from envctl.plant import ControlledKinematicBicycleModel

VEH = get_pacifica_parameters()
DT = 0.1


def ego(t_us, x=0.0, v=10.0, a=0.0, d=0.0):
    return EgoState.build_from_rear_axle(StateSE2(x, 0.0, 0.0), rear_axle_velocity_2d=StateVector2D(v, 0.0),
                                         rear_axle_acceleration_2d=StateVector2D(a, 0.0), tire_steering_angle=d,
                                         time_point=TimePoint(t_us), vehicle_parameters=VEH)


def mpc_like_plan(cur, jerks, srates):
    """Nodes from the pred2plan model (explicit Euler, states x, v, a, delta) starting at the measured state."""
    x, v, a, d = cur.rear_axle.x, cur.dynamic_car_state.rear_axle_velocity_2d.x, \
        cur.dynamic_car_state.rear_axle_acceleration_2d.x, cur.tire_steering_angle
    t = cur.time_point.time_us
    nodes = [ego(t, x, v, a, d)]
    for j, sr in zip(jerks, srates):
        x, v, a, d = x + v * DT, v + a * DT, a + j * DT, d + sr * DT
        t += int(DT * 1e6)
        nodes.append(ego(t, x, v, a, d))
    return InterpolatedTrajectory(nodes)


def iters(t_us):
    return SimulationIteration(TimePoint(t_us), 0), SimulationIteration(TimePoint(t_us + int(DT * 1e6)), 1)


def test_command_is_first_control():
    cur = ego(1_000_000, v=10.0, a=0.5, d=0.01)
    traj = mpc_like_plan(cur, jerks=[2.0, -1.0, 0.0], srates=[0.2, 0.0, 0.0])
    tr = FirstControlReplayTracker()
    cmd = tr.track_trajectory(*iters(1_000_000), cur, traj)
    assert cmd.rear_axle_acceleration_2d.x == pytest.approx(0.5 + 2.0 * DT)   # a_cmd = a0 + j0 dt [m/s^2]
    assert cmd.tire_steering_rate == pytest.approx(0.2)                      # [rad/s]
    lg = tr.log[-1]
    assert lg.node0_dt_us == 0 and lg.node1_dt_us == 0
    assert lg.jerk == pytest.approx(2.0)
    assert lg.pos0_err_m == pytest.approx(0.0) and lg.v0_err == pytest.approx(0.0)


def test_plant_response_to_replayed_command():
    """nuPlan lag (accel tau 0.2 s, steering 0.05 s) and its Euler step act on the replayed command."""
    cur = ego(0, v=10.0, a=0.5, d=0.01)
    traj = mpc_like_plan(cur, jerks=[2.0], srates=[0.2])
    cmd = FirstControlReplayTracker().track_trajectory(*iters(0), cur, traj)
    nxt = ControlledKinematicBicycleModel(VEH).propagate_state(cur, cmd, TimePoint(int(DT * 1e6)))
    a_new = 0.5 + DT / (DT + 0.2) * (0.7 - 0.5)
    assert nxt.dynamic_car_state.rear_axle_acceleration_2d.x == pytest.approx(a_new)
    assert nxt.dynamic_car_state.rear_axle_velocity_2d.x == pytest.approx(10.0 + a_new * DT)   # MPC model: 10 + 0.5 dt
    d_new = 0.01 + DT / (DT + 0.05) * (0.2 * DT)
    assert nxt.tire_steering_angle == pytest.approx(d_new)


def test_shifted_plan_logged_as_mismatch():
    """On a solver failure pred2plan returns the old plan shifted: node 0 is not the measured state."""
    cur = ego(1_000_000, x=0.0, v=10.0)
    old = ego(1_000_000, x=0.3, v=10.2, a=0.1)
    traj = mpc_like_plan(old, jerks=[0.0], srates=[0.0])
    tr = FirstControlReplayTracker()
    tr.track_trajectory(*iters(1_000_000), cur, traj)
    assert tr.log[-1].pos0_err_m == pytest.approx(0.3)
    assert tr.log[-1].v0_err == pytest.approx(0.2)


def test_plant_logs_demand_before_friction_clip():
    v, mu = 15.0, 0.3
    d = 0.1                                       # a_y demand = v^2 tan(d) / L >> mu g
    cur = ego(0, v=v, a=0.0, d=d)
    traj = mpc_like_plan(cur, jerks=[0.0], srates=[0.0])
    cmd = FirstControlReplayTracker().track_trajectory(*iters(0), cur, traj)
    pl = ControlledKinematicBicycleModel(VEH, mu=mu)
    pl.propagate_state(cur, cmd, TimePoint(int(DT * 1e6)))
    lg = pl.log[-1]
    assert lg.friction_active
    assert lg.a_lat_demand == pytest.approx(v * v * math.tan(d) / VEH.wheel_base)
    assert abs(lg.a_lat) == pytest.approx(mu * 9.81)
    assert math.hypot(lg.a_after_friction, lg.a_lat) <= mu * 9.81 + 1e-9

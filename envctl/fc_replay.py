"""MPC first-control replay tracker (diagnostic candidate for approval item A1).

pred2plan SCMPCC model (planner/planning_utils/dynamic_model.py, BaseMPCC.py:397):
    states  [x, y, psi, vx, ax, delta, s], controls [jx, ddelta, vp], explicit Euler x_{k+1} = x_k + f(x_k, u_k) dt
    node 0 is the measured ego state (modular_planner.py:388-393; ax = 0 at iteration 0 if v < 0.2)
    the returned trajectory holds nodes 0..N-1 at t, t+dt, ... (BaseMPCC.transform_state_to_trajectory)
So the first control can be read back from the planner's official output, without touching its internals:
    jx0     = (ax[1] - ax[0]) / dt        -> accel command a_cmd = ax[1] = ax[0] + jx0 dt   [m/s^2]
    ddelta0 = (delta[1] - delta[0]) / dt  -> tire steering-rate command                     [rad/s]
On a solver failure pred2plan returns the previous solution shifted by one node (BaseMPCC.py:826-838); then node 0
is not the measured state and the same formulas give the shifted plan's control. Both cases are logged.

The command goes to the motion model through TwoStageController like PC-Diffuser's ActionReplayTracker. nuPlan's
bicycle model then applies its own first-order lag (accel 0.2 s, steering 0.05 s) and explicit Euler step, where the
new accel already acts within the step (v1 = v0 + a_new dt) while the MPC model uses v1 = v0 + ax[0] dt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import StateVector2D
from nuplan.planning.simulation.controller.tracker.abstract_tracker import AbstractTracker


@dataclass
class FCReplayLog:
    t_us: int
    node0_dt_us: int        # node 0 time - current time (expected 0)
    node1_dt_us: int        # node 1 time - next simulation time (expected 0)
    a_meas: float
    a_plan0: float
    a_plan1: float
    a_cmd: float
    jerk: float
    delta_meas: float
    delta_plan0: float
    delta_plan1: float
    sr_cmd: float
    pos0_err_m: float       # |node 0 position - measured rear axle| (0 when the solve succeeded)
    v0_err: float


class FirstControlReplayTracker(AbstractTracker):
    """Replays the MPC first control (jerk -> accel command, steering rate) read from the returned trajectory."""

    def __init__(self) -> None:
        self.log: List[FCReplayLog] = []

    def track_trajectory(self, current_iteration, next_iteration, initial_state, trajectory) -> DynamicCarState:
        states = trajectory.get_sampled_trajectory()
        s0, s1 = states[0], states[1]
        dt = (s1.time_point.time_us - s0.time_point.time_us) * 1e-6
        a0 = s0.dynamic_car_state.rear_axle_acceleration_2d.x
        a1 = s1.dynamic_car_state.rear_axle_acceleration_2d.x
        d0, d1 = s0.tire_steering_angle, s1.tire_steering_angle
        sr = (d1 - d0) / dt
        self.log.append(FCReplayLog(
            t_us=current_iteration.time_point.time_us,
            node0_dt_us=s0.time_point.time_us - current_iteration.time_point.time_us,
            node1_dt_us=s1.time_point.time_us - next_iteration.time_point.time_us,
            a_meas=initial_state.dynamic_car_state.rear_axle_acceleration_2d.x, a_plan0=a0, a_plan1=a1, a_cmd=a1,
            jerk=(a1 - a0) / dt, delta_meas=initial_state.tire_steering_angle, delta_plan0=d0, delta_plan1=d1,
            sr_cmd=sr,
            pos0_err_m=float(((s0.rear_axle.x - initial_state.rear_axle.x) ** 2
                              + (s0.rear_axle.y - initial_state.rear_axle.y) ** 2) ** 0.5),
            v0_err=s0.dynamic_car_state.rear_axle_velocity_2d.x - initial_state.dynamic_car_state.rear_axle_velocity_2d.x,
        ))
        return DynamicCarState.build_from_rear_axle(
            rear_axle_to_center_dist=initial_state.car_footprint.rear_axle_to_center_dist,
            rear_axle_velocity_2d=initial_state.dynamic_car_state.rear_axle_velocity_2d,
            rear_axle_acceleration_2d=StateVector2D(a1, 0.0),
            tire_steering_rate=sr,
        )

"""Common plant layer: friction limit and actuation dead time on top of nuPlan's KinematicBicycleModel.

Where it sits (nuplan-devkit e924167):
    TwoStageController.update_state
        tracker.track_trajectory(...)  -> ideal DynamicCarState (rear-axle accel, tire steering rate)
        motion_model.propagate_state(state, ideal, dt)   <- this class replaces the motion model
Both stacks reach this point: the LQR tracker (DP vanilla, pred2plan with two_stage_controller)
and PC-Diffuser's ActionReplayTracker (CBF action). PerfectTrackingController never calls a
motion model, so nothing here can act on it.

Native behaviour that is kept (not double counted):
    accel first-order lag tau_a = 0.2 s, steering-angle lag tau_d = 0.05 s, |delta| <= pi/3,
    forward-Euler integration, no friction term, no speed clip.
Added, each OFF by default:
    dead_time_steps  pure delay of the ideal command, in simulation steps (FIFO queue)
    accel_tau_s      replaces (does not add to) the native accel time constant
    mu               friction-circle limit on the *applied* accel and lateral accel
With everything OFF, propagate_state() calls the parent method directly, so the result is the
native result bit for bit (tests/test_plant.py checks this).

The friction model is a limit model, not a tyre-slip model:
    lateral:      |v^2 tan(delta) / L| <= mu g  (the steering angle used for yaw is clipped,
                   i.e. the car under-steers; there is no side slip state)
    longitudinal: |a_x| <= sqrt((mu g)^2 - a_y^2)
It applies to the ego only (other agents are log replay or IDM).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

import numpy as np

from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.geometry.compute import principal_value
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.utils import forward_integrate

G = 9.81


@dataclass
class PlantStepLog:
    t_us: int
    a_ideal: float          # tracker / CBF command, before dead time
    sr_ideal: float         # tire steering rate command, before dead time
    a_applied_cmd: float    # command released by the dead-time queue
    sr_applied_cmd: float
    a_after_lag: float
    a_after_friction: float
    delta: float            # steering angle used for yaw this step (after friction clip)
    a_lat: float
    friction_active: bool
    v: float
    delta_demand: float = float("nan")   # steering angle before the friction clip
    a_lat_demand: float = float("nan")   # v^2 tan(delta_demand) / L, before the friction clip


@dataclass
class PlantConfig:
    dead_time_steps: int = 0
    accel_tau_s: Optional[float] = None   # None = native 0.2 s
    mu: Optional[float] = None            # None = no friction limit
    g: float = G

    def is_native(self) -> bool:
        return self.dead_time_steps == 0 and self.accel_tau_s is None and self.mu is None


class ControlledKinematicBicycleModel(KinematicBicycleModel):
    """nuPlan kinematic bicycle + optional dead time / accel time constant / friction limit."""

    def __init__(
        self,
        vehicle: VehicleParameters,
        max_steering_angle: float = np.pi / 3,
        accel_time_constant: float = 0.2,
        steering_angle_time_constant: float = 0.05,
        dead_time_steps: int = 0,
        accel_tau_s: Optional[float] = None,
        mu: Optional[float] = None,
        record: bool = True,
    ):
        self.cfg = PlantConfig(dead_time_steps=int(dead_time_steps), accel_tau_s=accel_tau_s, mu=mu)
        if self.cfg.dead_time_steps < 0:
            raise ValueError("dead_time_steps must be >= 0")
        if mu is not None and mu <= 0:
            raise ValueError("mu must be > 0 or None")
        tau_a = accel_time_constant if accel_tau_s is None else float(accel_tau_s)
        super().__init__(vehicle, max_steering_angle, tau_a, steering_angle_time_constant)
        self._record = record
        self._queue: Optional[Deque[DynamicCarState]] = None
        self.log: List[PlantStepLog] = []

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        self._queue = None
        self.log = []

    def _delayed(self, state: EgoState, ideal: DynamicCarState) -> DynamicCarState:
        """FIFO dead time. Initial queue = hold the current accel, zero steering rate."""
        n = self.cfg.dead_time_steps
        if n == 0:
            return ideal
        if self._queue is None:
            hold = DynamicCarState.build_from_rear_axle(
                rear_axle_to_center_dist=state.car_footprint.rear_axle_to_center_dist,
                rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_velocity_2d,
                rear_axle_acceleration_2d=StateVector2D(state.dynamic_car_state.rear_axle_acceleration_2d.x, 0.0),
                tire_steering_rate=0.0,
            )
            self._queue = deque([hold] * n, maxlen=n + 1)
        self._queue.append(ideal)
        return self._queue.popleft()

    def _friction(self, v: float, delta: float, a_x: float):
        mu = self.cfg.mu
        if mu is None:
            return delta, a_x, v * v * math.tan(delta) / self._vehicle.wheel_base, False
        amax = mu * self.cfg.g
        L = self._vehicle.wheel_base
        active = False
        a_y = v * v * math.tan(delta) / L
        if abs(a_y) > amax:
            delta = math.copysign(math.atan(amax * L / max(v * v, 1e-9)), delta)
            a_y = math.copysign(amax, a_y)
            active = True
        a_lon_max = math.sqrt(max(amax * amax - a_y * a_y, 0.0))
        if abs(a_x) > a_lon_max:
            a_x = math.copysign(a_lon_max, a_x)
            active = True
        return delta, a_x, a_y, active

    # ------------------------------------------------------------------ main
    def propagate_state(
        self, state: EgoState, ideal_dynamic_state: DynamicCarState, sampling_time: TimePoint
    ) -> EgoState:
        if self.cfg.is_native() and not self._record:
            return super().propagate_state(state, ideal_dynamic_state, sampling_time)

        cmd = self._delayed(state, ideal_dynamic_state)
        if self.cfg.dead_time_steps == 0 and self.cfg.mu is None:
            # tau override only (or native with recording): parent integration is exact
            nxt = super().propagate_state(state, cmd, sampling_time)
            if self._record:
                self._log(state, ideal_dynamic_state, cmd, nxt.dynamic_car_state.rear_axle_acceleration_2d.x,
                          nxt.dynamic_car_state.rear_axle_acceleration_2d.x, state.tire_steering_angle, False)
            return nxt
        return self._propagate_with_limits(state, ideal_dynamic_state, cmd, sampling_time)

    def _propagate_with_limits(self, state, ideal, cmd, sampling_time) -> EgoState:
        """Same arithmetic as KinematicBicycleModel.propagate_state, with the friction clip inserted
        between the first-order lag and the integration (and dead time applied to `cmd`)."""
        prop = self._update_commands(state, cmd, sampling_time)
        v = prop.dynamic_car_state.rear_axle_velocity_2d.x
        a_lag = prop.dynamic_car_state.rear_axle_acceleration_2d.x
        delta_dem = prop.tire_steering_angle
        delta_now, a_x, a_y, active = self._friction(v, delta_dem, a_lag)

        L = self._vehicle.wheel_base
        dt = sampling_time
        heading_dot = v * np.tan(delta_now) / L
        next_x = forward_integrate(prop.rear_axle.x, v * np.cos(prop.rear_axle.heading), dt)
        next_y = forward_integrate(prop.rear_axle.y, v * np.sin(prop.rear_axle.heading), dt)
        next_heading = principal_value(forward_integrate(prop.rear_axle.heading, heading_dot, dt))
        next_v = forward_integrate(v, a_x, dt)
        steer_rate = prop.dynamic_car_state.tire_steering_rate
        next_delta = float(np.clip(forward_integrate(delta_now, steer_rate, dt),
                                   -self._max_steering_angle, self._max_steering_angle))
        if self.cfg.mu is not None and next_v > 0:
            # keep the stored steering angle inside the friction limit for the next step as well
            dmax = math.atan(self.cfg.mu * self.cfg.g * L / max(next_v * next_v, 1e-9))
            next_delta = float(np.clip(next_delta, -dmax, dmax))
        next_omega = next_v * np.tan(next_delta) / L
        angular_accel = (next_omega - state.dynamic_car_state.angular_velocity) / dt.time_s
        nxt = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(next_x, next_y, next_heading),
            rear_axle_velocity_2d=StateVector2D(next_v, 0.0),
            rear_axle_acceleration_2d=StateVector2D(a_x, 0.0),
            tire_steering_angle=next_delta,
            time_point=prop.time_point + sampling_time,
            vehicle_parameters=self._vehicle,
            is_in_auto_mode=True,
            angular_vel=next_omega,
            angular_accel=angular_accel,
            tire_steering_rate=steer_rate,
        )
        if self._record:
            self._log(state, ideal, cmd, a_lag, a_x, delta_now, active, a_y, delta_dem)
        return nxt

    def _log(self, state, ideal, cmd, a_lag, a_fric, delta, active, a_y=None, delta_dem=None):
        v = state.dynamic_car_state.rear_axle_velocity_2d.x
        if a_y is None:
            a_y = v * v * math.tan(delta) / self._vehicle.wheel_base
        if delta_dem is None:
            delta_dem = delta
        self.log.append(PlantStepLog(
            t_us=state.time_point.time_us,
            a_ideal=ideal.rear_axle_acceleration_2d.x, sr_ideal=ideal.tire_steering_rate,
            a_applied_cmd=cmd.rear_axle_acceleration_2d.x, sr_applied_cmd=cmd.tire_steering_rate,
            a_after_lag=a_lag, a_after_friction=a_fric, delta=delta, a_lat=a_y,
            friction_active=active, v=v, delta_demand=delta_dem,
            a_lat_demand=v * v * math.tan(delta_dem) / self._vehicle.wheel_base))

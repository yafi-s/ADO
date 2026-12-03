"""Batched path following and forward-only vehicle response for closed-loop replay."""

from dataclasses import dataclass, fields
import json
from os import PathLike
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import scene
from ..sim import Follower
from .fitted_response import FITTED_RESPONSE_NAME, FittedResponse, seed_actuator_steer


def _positive_dt(dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    return float(dt)


class BatchedFollower:
    """One speed-dependent, near-in-bends, stop-where-planned sim.Follower per slot."""

    def __init__(self, size, dt=0.1):
        self.dt = _positive_dt(dt)
        self.wheelbase = Follower().wheelbase
        self.steer = np.zeros(size, dtype=np.float64)
        self.carry = np.zeros(size, dtype=np.float64)

    def reset(self, indices):
        self.steer[indices] = 0.0
        self.carry[indices] = 0.0

    def control(self, paths, speed):
        """Return (steer right, throttle, brake) for each body-centre path in the +y-left frame."""
        paths = np.asarray(paths, dtype=np.float64)
        speed = np.asarray(speed, dtype=np.float64)
        size = len(self.steer)
        if paths.shape != (size, scene.FUTURE_STEPS, 2) or speed.shape != (size,):
            raise ValueError("expected paths (B,8,2) and speed (B,) matching follower size")
        if not np.isfinite(paths).all() or not np.isfinite(speed).all() or (speed < 0).any():
            raise ValueError("paths and speeds must be finite and speeds nonnegative")

        points = np.concatenate((np.zeros((size, 1, 2)), paths), axis=1)
        steps = np.diff(points, axis=1)
        lengths = np.hypot(steps[..., 0], steps[..., 1])
        along = np.concatenate((np.zeros((size, 1)), np.cumsum(lengths, axis=1)), axis=1)
        total = along[:, -1]
        target = (along[:, 2] - along[:, 1]) / scene.FUTURE_DT
        error = target - speed
        np.clip(self.carry + 0.15 * error * self.dt, -0.5, 0.5, out=self.carry)
        wanted = error / Follower.SETTLE + self.carry
        stops = (total - along[:, -2] < 0.05) & (speed > 0.2)
        stop_accel = -speed**2 / (2.0 * np.maximum(total, 0.15))
        wanted = np.where(stops, np.minimum(wanted, stop_accel), wanted)
        throttle = np.interp(wanted, Follower.PULL, Follower.THROTTLE)
        drag = np.interp(speed, Follower.DRAG_SPEEDS, Follower.DRAG)
        brake = np.clip(-(wanted + drag) / Follower.BRAKING_PER_UNIT, 0.0, 1.0)
        hold = (total < 0.5) & (speed < 0.5)
        throttle[hold], brake[hold], self.carry[hold] = 0.0, 1.0, 0.0

        reach = np.minimum(np.clip(speed, 4.0, 10.0), total)
        away = (np.abs(np.arctan2(steps[..., 1], steps[..., 0])) > Follower.TURNED) & (lengths > 0.05)
        rows = np.arange(size)
        bend = along[rows, away.argmax(axis=1)]
        reach = np.where((reach > Follower.NEAR) & away.any(axis=1),
                         np.maximum(np.minimum(reach, bend), Follower.NEAR), reach)

        # np.interp selects the last equal knot. Endpoints, repeated knots and all-zero plans are valid.
        left = (along <= reach[:, None]).sum(axis=1) - 1
        right = np.minimum(left + 1, along.shape[1] - 1)
        span = along[rows, right] - along[rows, left]
        weight = np.divide(reach - along[rows, left], span, out=np.zeros(size), where=span > 0)
        aim = points[rows, left] + weight[:, None] * (points[rows, right] - points[rows, left])
        aim[:, 0] += 0.5 * self.wheelbase
        radius_term = np.sum(aim**2, axis=1)
        turn = np.interp(speed, Follower.TURN_SPEEDS, Follower.TURN_PER_STEER)
        # Match the scalar undefined steer when a reverse plan aims exactly at the rear axle.
        moving = reach > 1.0
        with np.errstate(invalid='ignore'):
            self.steer[moving] = np.clip(-2 * aim[moving, 1] / radius_term[moving] / turn[moving], -1.0, 1.0)
        return np.column_stack((self.steer, throttle, brake))


class ResponseModel(Protocol):
    """Shared response law. The caller owns all recurrent state and can select or reset individual rows."""

    def initial_state(self, size: int) -> np.ndarray:
        """Return fresh state with leading axis of length size."""
        ...

    def step(self, ego: np.ndarray, controls: np.ndarray, state: np.ndarray,
             dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Advance CARLA origin x, y, yaw_deg, vx, vy using steer right, throttle, brake. Return fresh arrays."""
        ...


@dataclass(frozen=True)
class TableResponse:
    """Flat-road, no-slip origin kinematics using sim.Follower's measured steady-state tables by default.

    A fitted JSON object must contain integer version 1 and at least one parameter listed below.
    Supplied fields override defaults. Each table must have matching axis and value lengths after
    applying the overrides. Input is UTF-8, with an optional byte-order mark.
    throttle is a fraction and pull_mps2 is measured net forward acceleration at each knot.
    At zero throttle the speed-dependent drag_mps2 (positive deceleration) replaces the coasting knot.
    The correction fades linearly up to the first positive throttle knot, preserving every powered knot.
    braking_per_unit_mps2 is added deceleration per brake fraction. curvature_per_steer_inv_m is
    yaw curvature per unit of steer at turn_speeds_mps. Speed axes are m/s. Tables clamp at the ends.
    Optional actuator_lag_s gives first-order time constants for steer, throttle and brake in that order.
    Defaults are instantaneous. Each step uses the interval-mean actuator positions and integrates a
    constant-acceleration, constant-curvature arc up to the stopping time. World yaw is unwrapped.
    """

    throttle: tuple = Follower.THROTTLE
    pull_mps2: tuple = Follower.PULL
    drag_speeds_mps: tuple = Follower.DRAG_SPEEDS
    drag_mps2: tuple = Follower.DRAG
    braking_per_unit_mps2: float = Follower.BRAKING_PER_UNIT
    turn_speeds_mps: tuple = Follower.TURN_SPEEDS
    curvature_per_steer_inv_m: tuple = Follower.TURN_PER_STEER
    actuator_lag_s: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for field in fields(self):
            value = np.asarray(getattr(self, field.name))
            if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"{field.name} must be finite numeric data")
            if field.name == "braking_per_unit_mps2":
                if value.ndim != 0 or value <= 0:
                    raise ValueError("braking_per_unit_mps2 must be a positive scalar")
                object.__setattr__(self, field.name, float(value))
            else:
                if value.ndim != 1:
                    raise ValueError(f"{field.name} must be a vector")
                object.__setattr__(self, field.name, tuple(map(float, value)))
        for axis, values in ((self.throttle, self.pull_mps2), (self.drag_speeds_mps, self.drag_mps2),
                             (self.turn_speeds_mps, self.curvature_per_steer_inv_m)):
            if len(axis) < 2 or len(axis) != len(values) or not np.all(np.diff(axis) > 0) or axis[0] < 0:
                raise ValueError("response tables need matching lengths and increasing nonnegative axes")
        if self.throttle[0] != 0 or self.throttle[-1] > 1:
            raise ValueError("throttle knots must begin at zero and lie in [0,1]")
        if min(self.drag_mps2) < 0 or min(self.curvature_per_steer_inv_m) < 0:
            raise ValueError("drag and curvature gains must be nonnegative")
        if len(self.actuator_lag_s) != 3 or min(self.actuator_lag_s) < 0:
            raise ValueError("actuator_lag_s must have three nonnegative time constants")

    @classmethod
    def from_json(cls, path):
        return cls._from_config(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    @classmethod
    def _from_config(cls, config):
        if not isinstance(config, dict) or type(config.get("version")) is not int or config["version"] != 1:
            raise ValueError("expected a response parameter object with integer version 1")
        config = {name: value for name, value in config.items() if name != "version"}
        allowed = {field.name for field in fields(cls)}
        if not config:
            raise ValueError("expected at least one fitted response parameter")
        unknown = config.keys() - allowed
        if unknown:
            raise ValueError(f"unknown response parameters: {sorted(unknown)}")
        return cls(**config)

    seed_steer = staticmethod(seed_actuator_steer)

    def initial_state(self, size):
        """Effective steer, throttle and brake at the start of the next interval."""
        return np.zeros((size, 3), dtype=np.float64)

    def step(self, ego, controls, state, dt=0.1):
        dt = _positive_dt(dt)
        ego, controls, state = (np.asarray(a, dtype=np.float64) for a in (ego, controls, state))
        if ego.ndim != 2 or ego.shape[1] != 5 or controls.shape != (len(ego), 3) or state.shape != controls.shape:
            raise ValueError("expected ego (B,5), controls (B,3) and response state (B,3)")
        if not (np.isfinite(ego).all() and np.isfinite(controls).all() and np.isfinite(state).all()):
            raise ValueError("response inputs must be finite")
        if np.any((controls < [-1.0, 0.0, 0.0]) | (controls > 1.0)):
            raise ValueError("steer must be in [-1,1] and pedals in [0,1]")

        effective = controls
        next_state = controls.copy()
        if any(self.actuator_lag_s):
            tau = np.asarray(self.actuator_lag_s)
            lagged = tau > 0
            # Exact endpoint and time-average of a first-order response to a held command.
            gain = -np.expm1(-dt / tau[lagged])
            difference = state[:, lagged] - controls[:, lagged]
            next_state[:, lagged] = state[:, lagged] - gain * difference
            effective = controls.copy()
            effective[:, lagged] += difference * gain * (tau[lagged] / dt)

        steer, throttle, brake = effective.T
        speed = np.hypot(ego[:, 3], ego[:, 4])
        drag = np.interp(speed, self.drag_speeds_mps, self.drag_mps2)
        accel = np.interp(throttle, self.throttle, self.pull_mps2)
        coast_weight = np.maximum(1.0 - throttle / self.throttle[1], 0.0)
        accel += coast_weight * (-drag - self.pull_mps2[0]) - brake * self.braking_per_unit_mps2
        end_speed = np.maximum(speed + accel * dt, 0.0)
        moving_time = np.full(len(ego), dt)
        stops = (end_speed == 0.0) & (accel < 0.0)
        moving_time[stops] = speed[stops] / -accel[stops]
        distance = (speed + end_speed) * 0.5 * moving_time
        curvature = steer * np.interp((speed + end_speed) * 0.5, self.turn_speeds_mps, self.curvature_per_steer_inv_m)
        turn = distance * curvature
        heading = np.deg2rad(ego[:, 2])
        chord = distance * np.sinc(turn / (2.0 * np.pi))
        mid_heading = heading + 0.5 * turn
        end_heading = heading + turn
        return np.column_stack((ego[:, 0] + chord * np.cos(mid_heading), ego[:, 1] + chord * np.sin(mid_heading),
                                ego[:, 2] + np.rad2deg(turn), end_speed * np.cos(end_heading),
                                end_speed * np.sin(end_heading))), next_state


def load_response(spec=None) -> ResponseModel:
    """Resolve the packaged fit, the follower baseline, a JSON path or a response object."""
    if spec is None or (isinstance(spec, str) and spec == FITTED_RESPONSE_NAME):
        return FittedResponse()
    if isinstance(spec, str) and spec == "follower-table":
        return TableResponse()
    if isinstance(spec, (str, PathLike)):
        config = json.loads(Path(spec).read_text(encoding="utf-8-sig"))
        if isinstance(config, dict) and "model" in config:
            return FittedResponse(config)
        return TableResponse._from_config(config)
    if callable(getattr(spec, "initial_state", None)) and callable(getattr(spec, "step", None)):
        return spec
    raise TypeError("response must be a model name, JSON path, or response object")

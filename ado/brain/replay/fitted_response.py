"""The fitted 10 Hz CARLA Lincoln MKZ response in the replay origin frame."""

from importlib.resources import files
import json

import numpy as np


FITTED_RESPONSE_NAME = "ado-ego-response-1"
_DT = 0.1


def _numeric_array(value, name, ndim):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite numeric array") from error
    if array.ndim != ndim or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric array with {ndim} dimensions")
    return array.astype(np.float64)


def _interval(knots, values):
    values = np.clip(values, knots[0], knots[-1])
    left = np.clip(np.searchsorted(knots, values, side="right") - 1, 0, len(knots) - 2)
    weight = (values - knots[left]) / (knots[left + 1] - knots[left])
    return left, weight


def seed_actuator_steer(state, steer):
    """Return a fresh state with each row's previous steer set to the supplied value."""
    result = np.array(state, dtype=np.float64, copy=True)
    steer = np.asarray(steer, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("expected response state (B,3)")
    if steer.shape not in ((), (len(result),)) or not np.isfinite(steer).all():
        raise ValueError("expected finite steer scalar or vector (B,)")
    result[:, 0] = np.clip(steer, -1.0, 1.0)
    return result


class FittedResponse:
    """Advance the fitted rear turning point, then recover the CARLA vehicle origin.

    The lag columns are effective steer, throttle and brake. The model takes the
    magnitude of the input world velocity. The output velocity is tangent to
    the origin's arc at its endpoint. Yaw wraps to [-180, 180) degrees.
    """

    model = FITTED_RESPONSE_NAME

    def __init__(self, config=None):
        if config is None:
            resource = files(__package__).joinpath("ego_response.json")
            config = json.loads(resource.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("model") != self.model:
            raise ValueError(f"expected a response parameter object with model {self.model!r}")
        if type(config.get("dt")) not in (int, float) or config["dt"] != _DT:
            raise ValueError("fitted response dt must be 0.1 seconds")
        car = config.get("car")
        if not isinstance(car, str) or not car.strip():
            raise ValueError("fitted response needs a car identifier")
        self.car = car

        raw = config.get("params")
        if not isinstance(raw, dict) or raw.get("kind") != "fitted":
            raise ValueError("expected a params object with kind 'fitted'")
        vectors = ("throttle_knots", "speed_knots", "brake_knots", "brake_decel", "turn_speeds",
                   "turn_per_steer", "lever_speeds", "lever_m")
        fractions = ("throttle_alpha", "brake_alpha", "steer_beta", "steer_alpha", "rest_throttle")
        required = {*vectors, *fractions, "accel_table", "rest_speed", "kind"}
        missing = required - raw.keys()
        unknown = raw.keys() - required - {"scrub"}
        if missing or unknown:
            raise ValueError(f"invalid fitted response parameters: missing {sorted(missing)}, unknown {sorted(unknown)}")

        params = {name: _numeric_array(raw[name], name, 1) for name in vectors}
        max_float = float(np.finfo(np.float64).max)
        for name in (*fractions, "rest_speed", "scrub"):
            value = raw.get(name, 0.0)
            upper = 1.0 if name in fractions else max_float
            if type(value) not in (int, float) or not 0.0 <= value <= upper:
                raise ValueError(f"invalid fitted response parameter {name}")
            params[name] = float(value)

        for axis, minimum in (("throttle_knots", 2), ("speed_knots", 2), ("brake_knots", 1),
                              ("turn_speeds", 1), ("lever_speeds", 1)):
            knots = params[axis]
            if len(knots) < minimum or knots[0] < 0 or np.any(np.diff(knots) <= 0):
                raise ValueError(f"{axis} needs increasing nonnegative knots")
        for axis in ("throttle_knots", "brake_knots"):
            if params[axis][-1] > 1:
                raise ValueError(f"{axis} must lie in [0,1]")

        table = _numeric_array(raw["accel_table"], "accel_table", 2)
        if table.shape != (len(params["throttle_knots"]), len(params["speed_knots"])):
            raise ValueError("accel_table shape must match throttle_knots and speed_knots")
        params["accel_table"] = table
        for axis, name in (("brake_knots", "brake_decel"), ("turn_speeds", "turn_per_steer"),
                           ("lever_speeds", "lever_m")):
            if len(params[name]) != len(params[axis]) or np.any(params[name] < 0):
                raise ValueError(f"{name} must be nonnegative and match {axis}")
        self._params = params

    def initial_state(self, size):
        """Return zeroed actuator state for the requested rows."""
        return np.zeros((size, 3), dtype=np.float64)

    seed_steer = staticmethod(seed_actuator_steer)

    def step(self, ego, controls, state, dt=_DT):
        if dt != _DT:
            raise ValueError("fitted response steps must be 0.1 seconds")
        ego, controls, state = (np.asarray(values, dtype=np.float64) for values in (ego, controls, state))
        if ego.ndim != 2 or ego.shape[1] != 5 or controls.shape != (len(ego), 3) or state.shape != controls.shape:
            raise ValueError("expected ego (B,5), controls (B,3) and response state (B,3)")
        if not (np.isfinite(ego).all() and np.isfinite(controls).all() and np.isfinite(state).all()):
            raise ValueError("response inputs must be finite")

        p = self._params
        steer, throttle, brake = np.clip(controls, [-1.0, 0.0, 0.0], 1.0).T
        prev_steer, prev_throttle, prev_brake = state.T
        throttle = prev_throttle + p["throttle_alpha"] * (throttle - prev_throttle)
        brake = prev_brake + p["brake_alpha"] * (brake - prev_brake)
        speed = np.hypot(ego[:, 3], ego[:, 4])

        i, wt = _interval(p["throttle_knots"], throttle)
        j, wv = _interval(p["speed_knots"], speed)
        table = p["accel_table"]
        accel = ((1 - wt) * (1 - wv) * table[i, j] + wt * (1 - wv) * table[i + 1, j]
                 + (1 - wt) * wv * table[i, j + 1] + wt * wv * table[i + 1, j + 1])
        accel -= np.interp(brake, p["brake_knots"], p["brake_decel"])
        accel -= p["scrub"] * speed * np.square(steer)
        end_speed = np.maximum(0.0, speed + accel * _DT)
        holds = (speed < p["rest_speed"]) & ((accel <= 0.0) | (throttle < p["rest_throttle"]))
        end_speed[holds] = 0.0
        mid_speed = 0.5 * (speed + end_speed)

        used_steer = p["steer_beta"] * steer + (1.0 - p["steer_beta"]) * prev_steer
        curvature = used_steer * np.interp(mid_speed, p["turn_speeds"], p["turn_per_steer"])
        lever = np.interp(mid_speed, p["lever_speeds"], p["lever_m"])
        # The lever moves the origin along a longer arc than the turning point.
        distance = mid_speed * _DT / np.sqrt(1.0 + (lever * curvature) ** 2)
        turn = curvature * distance
        yaw = ego[:, 2]
        heading = np.radians(yaw)
        x = ego[:, 0] - lever * np.cos(heading)
        y = ego[:, 1] - lever * np.sin(heading)
        half = 0.5 * turn
        chord = distance * np.sinc(half / np.pi)
        x += chord * np.cos(heading + half)
        y += chord * np.sin(heading + half)
        end_heading = heading + turn
        cos_heading, sin_heading = np.cos(end_heading), np.sin(end_heading)
        # Rotation adds a transverse component at the origin, ahead of the turning point.
        tangent_heading = end_heading + np.arctan(lever * curvature)
        end_ego = np.column_stack((x + lever * cos_heading, y + lever * sin_heading,
                                   (yaw + np.degrees(turn) + 180.0) % 360.0 - 180.0,
                                   end_speed * np.cos(tangent_heading),
                                   end_speed * np.sin(tangent_heading)))
        end_steer = prev_steer + p["steer_alpha"] * (steer - prev_steer)
        return end_ego, np.column_stack((end_steer, throttle, brake))

"""Parity and input checks for the packaged 10 Hz fitted car response."""

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ado.brain.replay import FittedResponse, TableResponse, load_response
from ado.brain.replay import fitted_response


_ROOT = Path(__file__).resolve().parents[1]
_PACKAGED = Path(fitted_response.__file__).with_name("ego_response.json")
_SUPPLIED = _ROOT / ".local" / "replay-fit" / "ego_response.py"
_STATE_KEYS = ("steer_eff", "throttle_eff", "brake_eff")


def _rollout_inputs():
    speed = [0, 0, 0, .049999, .05, .050001, .42, 1.5, 3.1, 4.8, 6.5, 8.7, 12.1, 14., 9.]
    yaw = [0, 15, -45, 90, -113, 30, 6, 15, -81, 123, 520, 179.9, -179.9, 720, -543]
    size = len(speed)
    ego = np.column_stack((np.linspace(-91, 37, size), np.linspace(39, -71, size), yaw,
                           speed, np.zeros(size)))
    # Make the initial velocity nonzero on both axes, on a heading distinct from yaw.
    ego[-1, 3:] = [5.4, -7.2]
    steer = np.array([0., 0., .8, -.8, .4, -.5, .6, -.1, .7, 0., 0., 1., -1., 1., -.4])
    rng = np.random.default_rng(579)
    # In addition to the boundary cases, sample origins, headings, velocity
    # directions and steering histories independently across the measured range.
    random_ego = rng.uniform([-180., -180., -180., -12., -12.],
                             [180., 180., 180., 12., 12.], (32, 5))
    ego = np.concatenate((ego, random_ego))
    steer = np.concatenate((steer, rng.uniform(-1., 1., len(random_ego))))
    controls = rng.uniform([-1.3, -.2, -.1], [1.3, 1.2, .6], (50, len(ego), 3))
    controls[:, 0] = [0, 0, 0]
    controls[:, 1] = [0, np.nextafter(.28, 0.0), 0]
    controls[:, 2] = [.9, .28, 0]
    controls[0, 3:7] = [[-1, .27999, 0], [1, 0, 0], [-1, 0, 0], [1, -.1, 1.1]]
    controls[:, 11] = [1.25, .8, -.1]
    controls[:, 12] = [-1.25, 1.25, 0.]
    controls[::2, 14] = [.99, .52, 0.]
    controls[1::2, 14] = [-.99, .65, 0.]
    return ego, steer, controls


def _scalar_step(ego, command, state, p):
    """Scalar oracle with successive 1D interpolation and integrated arc components."""
    x, y, yaw, vx, vy = ego
    prev_steer, prev_throttle, prev_brake = state
    steer = min(1., max(-1., command[0]))
    throttle = (1 - p["throttle_alpha"]) * prev_throttle + p["throttle_alpha"] * min(1., max(0., command[1]))
    brake = (1 - p["brake_alpha"]) * prev_brake + p["brake_alpha"] * min(1., max(0., command[2]))
    speed = math.hypot(vx, vy)
    power_at_speed = [np.interp(speed, p["speed_knots"], row) for row in p["accel_table"]]
    accel = np.interp(throttle, p["throttle_knots"], power_at_speed)
    accel -= np.interp(brake, p["brake_knots"], p["brake_decel"])
    accel -= p.get("scrub", 0.) * speed * steer**2
    end_speed = max(speed + .1 * accel, 0.)
    if speed < p["rest_speed"] and (accel <= 0. or throttle < p["rest_throttle"]):
        end_speed = 0.
    mid_speed = (speed + end_speed) / 2
    steer_blend = (1 - p["steer_beta"]) * prev_steer + p["steer_beta"] * steer
    curvature = steer_blend * np.interp(mid_speed, p["turn_speeds"], p["turn_per_steer"])
    lever = np.interp(mid_speed, p["lever_speeds"], p["lever_m"])
    distance = .1 * mid_speed / math.hypot(1., lever * curvature)
    angle = curvature * distance
    start_angle = math.radians(yaw)
    end_angle = start_angle + angle
    dsin, dcos = math.sin(end_angle) - math.sin(start_angle), math.cos(end_angle) - math.cos(start_angle)
    if curvature:
        x += dsin / curvature + lever * dcos
        y += -dcos / curvature + lever * dsin
    else:
        x += distance * math.cos(start_angle)
        y += distance * math.sin(start_angle)
    tangent = end_angle + math.atan2(lever * curvature, 1.)
    end_steer = (1 - p["steer_alpha"]) * prev_steer + p["steer_alpha"] * steer
    return (
        [x, y, (yaw + math.degrees(angle) + 180.) % 360. - 180.,
         end_speed * math.cos(tangent), end_speed * math.sin(tangent)],
        [end_steer, throttle, brake],
    )


class FittedResponseTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(_PACKAGED.read_text(encoding="utf-8"))

    def test_response_selection_and_legacy_config(self):
        default = load_response()
        self.assertIsInstance(default, FittedResponse)
        self.assertEqual(default.car, "vehicle.lincoln.mkz")
        self.assertIsInstance(load_response("ado-ego-response-1"), FittedResponse)
        self.assertEqual(load_response("follower-table"), TableResponse())
        self.assertIs(load_response(default), default)

        class CustomResponse:
            def initial_state(self, size):
                return np.empty((size, 0))

            def step(self, ego, controls, state, dt=.1):
                return ego, state

        custom = CustomResponse()
        self.assertIs(load_response(custom), custom)
        with self.assertRaises(TypeError):
            load_response(object())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "response.json"
            path.write_text(json.dumps(self.config), encoding="utf-8-sig")
            self.assertIsInstance(load_response(path), FittedResponse)
            path.write_text('{"version":1,"braking_per_unit_mps2":4.5}', encoding="utf-8-sig")
            self.assertEqual(load_response(str(path)), TableResponse(braking_per_unit_mps2=4.5))
            path.write_text('{"version":true,"braking_per_unit_mps2":4.5}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer version 1"):
                load_response(path)
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_response(path)

    def test_recurrent_fit_matches_independent_scalar_oracle(self):
        for overrides in ({}, {"throttle_alpha": .52, "brake_alpha": .31, "steer_alpha": .8, "scrub": .13}):
            with self.subTest(overrides=overrides):
                config = deepcopy(self.config)
                config["params"].update(overrides)
                model = FittedResponse(config)
                ego, steer, controls = _rollout_inputs()
                if overrides:
                    controls[:, 2, 1] = .43
                state = model.seed_steer(model.initial_state(len(ego)), steer)
                expected_ego, expected_state = ego.copy(), state.copy()
                for tick, command in enumerate(controls, 1):
                    ego, state = model.step(ego, command, state)
                    rows = [_scalar_step(e, c, s, config["params"])
                            for e, c, s in zip(expected_ego, command, expected_state)]
                    expected_ego, expected_state = (np.array(values) for values in zip(*rows))
                    np.testing.assert_allclose(ego, expected_ego, rtol=0, atol=1e-9, err_msg=f"tick {tick}")
                    np.testing.assert_allclose(state, expected_state, rtol=0, atol=1e-9, err_msg=f"tick {tick}")

    @unittest.skipUnless(_SUPPLIED.is_file(), "optional supplied fit reference is absent")
    def test_recurrent_fit_matches_supplied_reference(self):
        spec = importlib.util.spec_from_file_location("supplied_ego_response", _SUPPLIED)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        reference = source.EgoResponse()
        config = json.loads(_SUPPLIED.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(self.config, {key: config[key] for key in ("model", "dt", "car", "params")})
        model = load_response()
        ego, steer, controls = _rollout_inputs()
        state = model.seed_steer(model.initial_state(len(ego)), steer)
        expected = reference.initial_state(*ego[:, :3].T, np.hypot(ego[:, 3], ego[:, 4]), steer=steer)
        for tick, command in enumerate(controls, 1):
            ego, state = model.step(ego, command, state)
            expected = reference.step(expected, *command.T)
            actual = np.column_stack((ego[:, :3], np.hypot(ego[:, 3], ego[:, 4])))
            target = np.column_stack([expected[key] for key in ("x", "y", "yaw_deg", "v")])
            np.testing.assert_allclose(actual, target, rtol=0, atol=1e-9, err_msg=f"tick {tick}")
            np.testing.assert_allclose(state, np.column_stack([expected[key] for key in _STATE_KEYS]),
                                       rtol=0, atol=1e-9, err_msg=f"tick {tick}")

    def test_steer_seed_is_per_row_and_only_seeds_steer(self):
        model = load_response()
        state = np.array([[0., .2, .3], [0., .4, .5], [0., .6, .7]])
        seeded = model.seed_steer(state, [.9, -.8, 0])
        np.testing.assert_array_equal(state[:, 0], 0.)
        np.testing.assert_array_equal(seeded[:, 0], [.9, -.8, 0])
        np.testing.assert_array_equal(seeded[:, 1:], state[:, 1:])
        ego = np.tile([1., 2., 0., 4., 0.], (len(state), 1))
        updated, next_state = model.step(ego, np.zeros_like(state), seeded)
        self.assertGreater(updated[0, 2], 0.)
        self.assertLess(updated[1, 2], 0.)
        self.assertEqual(updated[2, 2], 0.)
        self.assertNotEqual(updated[0, 4], 0.)
        np.testing.assert_array_equal(next_state, 0.)
        np.testing.assert_array_equal(seeded[:, 0], [.9, -.8, 0])

    def test_rest_thresholds_braking_and_wraparound(self):
        model = load_response()
        ego, steer, controls = _rollout_inputs()
        result, _ = model.step(ego, controls[0], model.seed_steer(model.initial_state(len(ego)), steer))
        speed = np.hypot(result[:, 3], result[:, 4])
        # Coasting and sub-threshold throttle stay at zero even with positive table acceleration.
        np.testing.assert_array_equal(speed[[0, 1, 3, 6]], 0.)
        np.testing.assert_array_equal(result[[0, 1], :3], ego[[0, 1], :3])
        # The exact threshold throttle can pull away. Exactly 0.05 m/s is no longer at rest.
        self.assertGreater(speed[2], 0.)
        self.assertGreater(speed[4], 0.)
        self.assertGreater(speed[5], 0.)
        self.assertLess(result[11, 2], -150.)
        self.assertGreater(result[12, 2], 150.)

    def test_malformed_fit_config_and_invalid_step(self):
        for override in ({"model": "unknown"}, {"dt": .05}, {"dt": True}, {"car": ""}, {"params": []}):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    FittedResponse(dict(self.config, **override))
        for override in ({"kind": "baseline"}, {"accel_table": [[0.]]}, {"speed_knots": [0., 0.]},
                         {"lever_m": []}, {"steer_beta": 2}, {"brake_alpha": True},
                         {"rest_throttle": float("nan")}, {"throttle_knots": [0., 1.2]},
                         {"rest_speed": 10**400},
                         {"turn_speeds": ["0", "1"]}, {"typo": 0.}):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    FittedResponse(dict(self.config, params=dict(self.config["params"], **override)))
        incomplete = deepcopy(self.config)
        del incomplete["params"]["lever_speeds"]
        with self.assertRaisesRegex(ValueError, "missing.*lever_speeds"):
            FittedResponse(incomplete)
        response = load_response()
        state = response.initial_state(1)
        with self.assertRaisesRegex(ValueError, "0.1 seconds"):
            response.step(np.zeros((1, 5)), state, state, dt=.2)
        with self.assertRaisesRegex(ValueError, "finite"):
            response.step(np.zeros((1, 5)), [[np.nan, 0, 0]], state)
        with self.assertRaisesRegex(ValueError, "expected ego"):
            response.step(np.zeros((1, 4)), state, state)


if __name__ == "__main__":
    unittest.main()

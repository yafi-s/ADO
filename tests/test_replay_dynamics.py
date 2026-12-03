"""Synthetic checks for batched controller parity and replay response physics."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ado.brain.replay.dynamics import BatchedFollower, TableResponse
from ado.brain.sim import Follower


def scalar_follower():
    return Follower(drag_by_speed=True, near_in_bends=True, stop_where_planned=True)


class BatchedFollowerTests(unittest.TestCase):
    def test_recurrent_controls_match_independent_scalar_followers(self):
        rng = np.random.default_rng(9012)
        size = 31
        batch = BatchedFollower(size)
        refs = [scalar_follower() for _ in range(size)]
        for tick in range(64):
            speed = rng.uniform(0, 18, size)
            steps = rng.normal((1.5, 0.0), (1.2, 1.1), (size, 8, 2))
            steps[rng.random((size, 8)) < 0.25] = 0.0
            paths = steps.cumsum(axis=1)
            # Exercise retained steer, standstill holds, known stopping distances and per-slot reset.
            paths[::7] = 0.0
            speed[::14] = 0.1
            if tick % 9 == 0:
                reset = rng.choice(size, 6, replace=False)
                batch.reset(reset)
                for slot in reset:
                    refs[slot] = scalar_follower()
            expected = [ref.control(path, float(v)) for ref, path, v in zip(refs, paths, speed)]
            np.testing.assert_allclose(batch.control(paths, speed), expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(batch.carry, [ref.carry for ref in refs], rtol=0, atol=1e-12)

    def test_rear_axle_aim_matches_scalar_and_response_rejects_undefined_steer(self):
        path = np.tile([-1.425, 0.], (8, 1))
        with np.errstate(invalid="ignore"):
            expected = scalar_follower().control(path, 0.)
        self.assertTrue(np.isnan(expected[0]))
        controls = BatchedFollower(1).control(path[None], [0.])
        np.testing.assert_allclose(controls, [expected], rtol=0, atol=1e-12)
        response = TableResponse()
        state = response.initial_state(1)
        ego = np.zeros((1, 5))
        with self.assertRaisesRegex(ValueError, "finite"):
            response.step(ego, controls, state)
        np.testing.assert_array_equal(state, 0.)
        np.testing.assert_array_equal(ego, 0.)

    def test_thresholds_repeated_knots_and_steering_memory(self):
        # Several cases share the exact same interpolation abscissa on adjacent plan segments.
        straight = np.zeros((8, 2))
        straight[:, 0] = [0, 2, 4, 4, 4, 6, 6, 6]
        paths = np.stack([straight.copy() for _ in range(15)])
        paths[:9] = 0
        paths[:9, -1, 0] = [.49999, .5, .50001, .99999, 1, 1.00001, 2.49999, 2.5, 2.50001]
        paths[9:12, -1, 0] += [.04999, .05, .05001]
        angle = np.array([.29999, .3, .30001])
        paths[12:, 2:] = paths[12:, 1:2] + np.arange(1, 7)[None, :, None] * np.stack((np.cos(angle), np.sin(angle)), axis=1)[:, None, :]
        speed = np.array([.49999, .5, .50001, .19999, .2, .20001, 0, 4, 10, 4, 6, 10, 4, 7, 9])
        batch = BatchedFollower(len(paths))
        refs = [scalar_follower() for _ in paths]
        batch.steer[:] = .75
        batch.carry[:] = -.1
        for ref in refs:
            ref.steer, ref.carry = .75, -.1
        expected = [ref.control(path, float(v)) for ref, path, v in zip(refs, paths, speed)]
        np.testing.assert_allclose(batch.control(paths, speed), expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(batch.carry, [ref.carry for ref in refs], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(batch.steer[:5], np.full(5, .75))


class TableResponseTests(unittest.TestCase):
    def test_throttle_coast_brake_and_interpolated_coast_knot(self):
        response = TableResponse()
        speed = np.array([1., 10., 5., 5., 5., 5.])
        ego = np.zeros((len(speed), 5))
        ego[:, 3] = speed
        pedals = np.array([[0, 0, 0], [0, 0, 0], [0, .4, 0], [0, .4, .5], [0, .12, 0], [0, .06, 0]])
        updated, _ = response.step(ego, pedals, response.initial_state(len(ego)))
        drag = np.interp(5., Follower.DRAG_SPEEDS, Follower.DRAG)
        accel = np.array([-.15, -.8, 1.2, 1.2 - 3.3, 0., -.5 * drag])
        np.testing.assert_allclose(updated[:, 3], speed + .1 * accel)
        np.testing.assert_allclose(updated[:, 0], .1 * speed + .005 * accel)
        np.testing.assert_array_equal(updated[:, [1, 2, 4]], 0.)

    def test_constant_curvature_world_arc_and_yaw_sign(self):
        response = TableResponse()
        ego = np.array([[1., 2., 90., 0., 5.], [1., 2., 90., 0., 5.]])
        controls = np.array([[.5, .12, 0], [-.5, .12, 0]])
        result, _ = response.step(ego, controls, response.initial_state(2))
        k = .5 * .334
        angle = .5 * k
        np.testing.assert_allclose(result[:, 0], 1 + np.array([-1, 1]) * (1 - np.cos(angle)) / k)
        np.testing.assert_allclose(result[:, 1], 2 + np.sin(angle) / k)
        np.testing.assert_allclose(result[:, 2], 90 + np.array([1, -1]) * np.rad2deg(angle))
        np.testing.assert_allclose(result[:, 3], 5 * np.sin(angle) * np.array([-1, 1]))
        np.testing.assert_allclose(result[:, 4], 5 * np.cos(angle))

    def test_stops_within_tick_and_holds(self):
        response = TableResponse()
        state = response.initial_state(1)
        ego = np.array([[2., 3., 0., .1, 0.]])
        brake = np.array([[0., 0., 1.]])
        end, state = response.step(ego, brake, state)
        np.testing.assert_allclose(end[0], [2. + .1**2 / (2 * (6.6 + .15)), 3., 0., 0., 0.])
        again, _ = response.step(end, brake, state)
        np.testing.assert_array_equal(again, end)

    def test_lag_exact_endpoint_and_selected_slot_reset(self):
        response = TableResponse(actuator_lag_s=(.5, .2, 0))
        ego = np.tile([0., 0., 0., 5., 0.], (3, 1))
        command = np.tile([.6, .75, 0.], (3, 1))
        state = response.initial_state(3)
        first_ego, first_state = response.step(ego, command, state)
        np.testing.assert_array_equal(state, 0.)
        expected = [.6 * (1 - np.exp(-.1 / .5)), .75 * (1 - np.exp(-.1 / .2)), 0.]
        np.testing.assert_allclose(first_state, np.tile(expected, (3, 1)))
        direct, _ = TableResponse().step(ego, command, state)
        self.assertGreater(direct[0, 2], first_ego[0, 2])
        self.assertGreater(np.linalg.norm(direct[0, 3:]), np.linalg.norm(first_ego[0, 3:]))
        first_state[1] = response.initial_state(1)[0]
        first_ego[1] = ego[1]
        second_ego, second_state = response.step(first_ego, command, first_state)
        np.testing.assert_allclose(second_ego[1], response.step(ego, command, state)[0][1])
        np.testing.assert_allclose(second_state[1], expected)
        np.testing.assert_array_equal(second_ego[0], second_ego[2])
        np.testing.assert_array_equal(second_state[0], second_state[2])
        self.assertGreater(second_state[0, 0], second_state[1, 0])

    def test_partial_fit_overrides_defaults_and_accepts_windows_utf8(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "response.json"
            for overrides in (dict(actuator_lag_s=[.25, .4, .1]), dict(braking_per_unit_mps2=4.5),
                              dict(drag_mps2=[.1, .2], drag_speeds_mps=[1., 5.])):
                with self.subTest(overrides=overrides):
                    path.write_text(json.dumps(dict(version=1, **overrides)), encoding="utf-8-sig")
                    self.assertEqual(TableResponse.from_json(path), TableResponse(**overrides))
            path.write_text('{"version":1,', encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                TableResponse.from_json(path)
            path.write_text(json.dumps(dict(version=1, drag_mps2=[.1, .2])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "matching lengths"):
                TableResponse.from_json(path)
            path.write_text(json.dumps(dict(version=1, braking_gain=2)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown.*braking_gain"):
                TableResponse.from_json(path)

    def test_versioned_fit_loads_supplied_gains_and_rejects_unknown_schemas(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "response.json"
            config = dict(version=1, **asdict(TableResponse()))
            config.update(curvature_per_steer_inv_m=[0.] * 4, braking_per_unit_mps2=2.5)
            del config["actuator_lag_s"]
            path.write_text(json.dumps(config), encoding="utf-8")
            fitted = TableResponse.from_json(path)
            end, _ = fitted.step([[3., 1., 0., 5., 0.]], [[1., .12, .5]], fitted.initial_state(1))
            np.testing.assert_allclose(end[0], [3 + .5 - .5 * .1**2 * 1.25, 1., 0., 5 - .125, 0.])
            for bad in (dict(config, version=True), dict(config, version=2), dict(config, typo=0),
                        dict(config, turn_speeds_mps=[7, 3, 2, 1]), dict(config, actuator_lag_s=[0, -1, 0]),
                        dict(config, pull_mps2=["unknown"]), dict(version=1), []):
                with self.subTest(bad=bad):
                    path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        TableResponse.from_json(path)


if __name__ == "__main__":
    unittest.main()

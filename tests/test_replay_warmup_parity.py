"""Compare replay release state with the scalar follower on a curved scripted drive."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from ado.brain.sim import Follower
from ado.brain.replay.data import DT, MapPack, Scenario, ScenarioBank
from ado.brain.replay.dynamics import FittedResponse
from ado.brain.replay.env import ReplayEnv
from ado.brain.replay.synthetic import IDLE_TICKS, recorded_paths, write_synthetic


def _follower():
    return Follower(dt=DT, drag_by_speed=True, near_in_bends=True, stop_where_planned=True)


class WarmupParityTest(unittest.TestCase):
    def test_release_keeps_policy_follower_state_and_seeds_recorded_steering(self):
        warmup, horizon, ticks = 20, 80, 144
        release = IDLE_TICKS + warmup
        with tempfile.TemporaryDirectory() as tmp:
            paths, map_path = write_synthetic(Path(tmp), seeds=(14,), ticks=ticks)
            recorded = Scenario.load(paths[0])
            map_pack = MapPack.load(map_path)
        self.assertEqual(recorded.valid_starts(horizon, warmup)[0], release)
        paths = recorded_paths(recorded.seed, ticks)

        scalar = _follower()
        different = _follower()
        speed = np.hypot(*recorded.ego[:, 3:].astype(np.float64).T)
        # A fresh controller on the warmup's first tick matches the full
        # scripted drive here because its earlier stationary paths are zero.
        # A fixed window cannot recover arbitrary earlier integral carry.
        for tick in range(IDLE_TICKS):
            actual = scalar.control(paths[tick], speed[tick])
            np.testing.assert_array_equal(actual, recorded.controls[tick])
        np.testing.assert_array_equal([scalar.steer, scalar.carry], 0.)

        env = ReplayEnv(ScenarioBank([recorded]), map_pack, 2, episode_ticks=horizon, warmup_ticks=warmup)
        env.reset([(0, release)] * 2)
        for tick in range(IDLE_TICKS, release):
            np.testing.assert_array_equal(env.ticks, tick)
            np.testing.assert_array_equal(env.warmup_remaining, release - tick)
            np.testing.assert_array_equal(env.ego, np.broadcast_to(recorded.ego[tick], (2, 5)))
            np.testing.assert_array_equal(env.station, recorded.station[tick])
            np.testing.assert_allclose(env.observe()["ego"][:, 0], speed[tick], atol=5e-7)
            original = paths[tick]
            altered = original * [0.35, -1.0]
            original_controls = scalar.control(original, speed[tick])
            altered_controls = different.control(altered, speed[tick])
            np.testing.assert_allclose(original_controls, recorded.controls[tick], atol=5e-7)
            step = env.step(np.stack((original, altered)))
            np.testing.assert_array_equal(step.warmup, True)
            np.testing.assert_array_equal(step.done, False)
            np.testing.assert_array_equal(step.ticks, tick + 1)
            np.testing.assert_array_equal(step.ego, np.broadcast_to(recorded.ego[tick + 1], (2, 5)))
            np.testing.assert_allclose(step.controls, [original_controls, altered_controls], atol=1e-6)
            np.testing.assert_array_equal(env.elapsed_ticks, 0)
            for term in step.terms.values():
                np.testing.assert_array_equal(term, 0.)

        self.assertGreater(abs(scalar.steer), 0.01)
        self.assertGreater(abs(scalar.carry), 0.1)
        self.assertGreater(abs(different.steer - scalar.steer), 0.01)
        self.assertGreater(abs(different.carry - scalar.carry), 0.1)
        np.testing.assert_allclose(env.follower.steer, [scalar.steer, different.steer], atol=1e-7)
        np.testing.assert_allclose(env.follower.carry, [scalar.carry, different.carry], atol=1e-7)
        previous_steer = recorded.controls[release - 1, 0]
        np.testing.assert_array_equal(env.response_state[:, 0], previous_steer)
        np.testing.assert_array_equal(env.ticks, release)
        np.testing.assert_array_equal(env.warmup_remaining, 0)

        first_path = paths[release]
        controls = np.array([driver.control(first_path, speed[release]) for driver in (scalar, different)])
        self.assertGreater(abs(controls[0, 2] - controls[1, 2]), 0.01)
        response = FittedResponse()
        state = response.seed_steer(response.initial_state(2), previous_steer)
        poses = np.broadcast_to(recorded.ego[release], (2, 5))
        expected, _ = response.step(poses, controls, state, dt=DT)
        first = env.step(np.stack((first_path, first_path)))
        np.testing.assert_array_equal(first.warmup, False)
        np.testing.assert_array_equal(first.ticks, release + 1)
        np.testing.assert_array_equal(env.elapsed_ticks, 1)
        np.testing.assert_allclose(first.controls, controls, atol=1e-6)
        np.testing.assert_allclose(first.ego, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(first.ego[0], recorded.ego[release + 1], atol=6e-6, rtol=0)

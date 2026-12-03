"""Integration of 0.1 s actions, valid starts, boundary snapshots and automatic replay resets."""
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.brain.replay.data import MapPack, Scenario, ScenarioBank
from ado.brain.replay.dynamics import TableResponse
from ado.brain.replay.env import ReplayEnv
from ado.brain.replay.scoring import combine_reward
from ado.brain.replay.synthetic import IDLE_TICKS, recorded_paths, write_synthetic


class ReplayEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        paths, map_path = write_synthetic(Path(cls.folder.name), seeds=(1, 13, 14))
        cls.bank = ScenarioBank(Scenario.load(p) for p in paths)
        cls.map = MapPack.load(map_path)

    def test_chosen_paths_reproduce_recorded_track_and_terminal_observation(self):
        length = len(self.bank.scenarios[1]) - 1 - IDLE_TICKS
        env = ReplayEnv(self.bank, self.map, 2, warmup_ticks=0, episode_ticks=length, pass_v2=True, seed=82)
        env.reset([(1, IDLE_TICKS), (2, IDLE_TICKS)])
        captures = self.bank.scenarios[1:]
        paths = np.stack([recorded_paths(s.seed, len(s)) for s in captures])
        for at in range(IDLE_TICKS, IDLE_TICKS + length):
            obs = env.observe()
            np.testing.assert_allclose(obs["ego"][:, 0], np.hypot(env.ego[:, 3], env.ego[:, 4]), atol=1e-6)
            result = env.step(paths[:, at])
            np.testing.assert_equal(result.scenario_ids, [1, 2])
            np.testing.assert_equal(result.ticks, at + 1)
            np.testing.assert_allclose(result.controls, [s.controls[at] for s in captures], atol=1e-6)
            np.testing.assert_allclose(result.ego, [s.ego[at+1] for s in captures], rtol=0, atol=8e-6)
            np.testing.assert_allclose(result.station, [s.station[at+1] for s in captures], rtol=0, atol=1e-5)
            terminal = at + 1 == IDLE_TICKS + length
            np.testing.assert_equal(result.done, terminal)
            np.testing.assert_array_equal(result.reason, ["horizon" if terminal else ""] * 2)
        end = env.terminal_observation(result)
        expected = env.builder.pack([1, 2], result.ticks, result.ego, result.station)
        for key in end:
            np.testing.assert_array_equal(end[key], expected[key])
        np.testing.assert_equal(env.elapsed_ticks, 0)
        np.testing.assert_equal(env.ticks, IDLE_TICKS)
        np.testing.assert_equal(env.follower.steer, 0.)
        np.testing.assert_equal(env.follower.carry, 0.)

    def test_fixed_starts_repeat_without_installing_a_sampling_policy(self):
        env = ReplayEnv(self.bank, self.map, 2, warmup_ticks=0, episode_ticks=1)
        with self.assertRaisesRegex(ValueError, "supply start"):
            env.reset()
        first = env.reset((2, 61), slots=[1])
        self.assertEqual(first["route"].shape, (1, 20, 2))
        with self.assertRaisesRegex(RuntimeError, "reset all"):
            env.step(np.zeros((2, 8, 2)))
        env.reset((1, 32), slots=[0])
        obs = env.observe()
        np.testing.assert_array_equal(first["route"][0], obs["route"][1])
        np.testing.assert_array_equal(env.reset(slots=[])["ego"], np.empty((0, 3), np.float32))
        for _ in range(2):
            result = env.step(np.zeros((2, 8, 2)))
            np.testing.assert_array_equal(result.ticks, [33, 62])
            np.testing.assert_array_equal(env.ticks, [32, 61])
            np.testing.assert_array_equal(env.scenario_ids, [1, 2])
        env.reset([(1, 44), (2, 27)], slots=[1, 0])
        np.testing.assert_array_equal(env.ticks, [27, 44])

    def test_seed_split_and_whole_interval_with_custom_reset(self):
        masked = self.bank.scenarios[1].tick_ok.copy()
        masked[28] = False
        bank = ScenarioBank([self.bank.scenarios[0], replace(self.bank.scenarios[1], tick_ok=masked)])
        def latest(pool, count, rng):
            return [(1, int(pool.starts[1][-1]))] * count

        env = ReplayEnv(bank, self.map, 2, warmup_ticks=0, episode_ticks=8, sampler=latest)
        np.testing.assert_equal(env.ticks, len(masked)-9)
        with self.assertRaisesRegex(ValueError, "split"):
            env.reset([(0, 35), (1, 35)])
        with self.assertRaisesRegex(ValueError, "invalid start"):
            env.reset([(1, 20), (1, 27)])  # Either interval intersects t=28.
        with self.assertRaisesRegex(ValueError, "invalid start"):
            env.reset([(1, 19), (1, 40)])
        env.reset(lambda pool, count, rng: [(1, 31)] * count)
        for _ in range(8):
            result = env.step(np.zeros((2, 8, 2)))
        np.testing.assert_equal(result.ticks, 39)
        np.testing.assert_equal(env.ticks, 31)  # The caller selected the sampler for subsequent starts.
        held = ReplayEnv(bank, self.map, 1, warmup_ticks=0, episode_ticks=5, split="eval")
        with self.assertRaisesRegex(ValueError, "split"):
            held.reset((1, 35))
        held.reset((0, 35))
        with self.assertRaisesRegex(ValueError, "no legal"):
            ReplayEnv(bank, self.map, 1, warmup_ticks=0, episode_ticks=len(masked))

    def test_partial_reset_preserves_other_slot_and_actuator_history(self):
        env = ReplayEnv(self.bank, self.map, 2, warmup_ticks=0, episode_ticks=9, response=TableResponse(actuator_lag_s=(.2, .3, .1)))
        env.reset([(1, 34), (2, 32)])
        path = np.broadcast_to(np.column_stack((np.arange(1, 9)*2., np.arange(1, 9)*.8)), (2, 8, 2))
        step = env.step(path)
        old_obs = env.observe()
        old_carry, old_steer, old_state = env.follower.carry[0], env.follower.steer[0], env.response_state[0].copy()
        self.assertNotEqual(old_steer, 0.)
        self.assertTrue(old_state.any())
        single = env.reset((1, 54), slots=[1])
        mixed = env.observe()
        for key in mixed:
            np.testing.assert_array_equal(mixed[key][0], old_obs[key][0])
            np.testing.assert_array_equal(mixed[key][1], single[key][0])
        np.testing.assert_equal(env.elapsed_ticks, [1, 0])
        np.testing.assert_array_equal(env.ego[0], step.ego[0])
        np.testing.assert_array_equal(env.response_state[0], old_state)
        np.testing.assert_array_equal(env.response_state[1], [self.bank.scenarios[1].controls[53, 0], 0., 0.])
        np.testing.assert_equal(env.follower.carry, [old_carry, 0.])
        np.testing.assert_equal(env.follower.steer, [old_steer, 0.])
        with self.assertRaisesRegex(ValueError, "distinct"):
            env.reset([(1, 30), (1, 31)], slots=[1, 1])

    def test_divergence_cuts_only_affected_slot_with_zero_reward(self):
        recorded = self.bank.scenarios[1]
        class Endpoints:
            def initial_state(self, size):
                return np.zeros((size, 0))
            def step(self, ego, controls, state, dt):
                after = np.repeat(recorded.ego[21:22].astype(float), len(ego), axis=0)
                after[:, 1] += [45., 45.125]
                return after, state

        env = ReplayEnv(self.bank, self.map, 2, warmup_ticks=0, episode_ticks=5, response=Endpoints(),
                        sampler=lambda pool, count, rng: [(1, 20)] * count)
        result = env.step(np.zeros((2, 8, 2)))
        np.testing.assert_equal(result.terms["out_of_recording"], [False, True])
        np.testing.assert_equal(result.done, [False, True])
        np.testing.assert_array_equal(result.reason, ["", "out_of_recording"])
        for key in ("progress_m", "contacts", "vehicle_contacts", "pedestrian_contacts", "cyclist_contacts",
                    "object_contacts", "offroad", "oncoming", "red_lights"):
            self.assertEqual(result.terms[key][1], 0., key)
        reward = combine_reward(result.terms, {"progress_m": 1., "contacts": -3., "offroad": -1.})
        self.assertEqual(reward[1], 0.)
        np.testing.assert_equal(env.ticks, [21, 20])
        self.assertGreater(np.linalg.norm(result.ego[1, :2] - env.ego[1, :2]), 45.)
        self.assertEqual(len(env.terminal_observation(result)["ego"]), 1)

    def test_staggered_warmup_releases_and_autoresets_are_independent(self):
        class Jump:
            def initial_state(self, size):
                return np.zeros((size, 1))

            def step(self, ego, controls, state, dt):
                ego[:, 0] += 100.
                return ego, state + 1

        env = ReplayEnv(self.bank, self.map, 2, episode_ticks=4, warmup_ticks=2,
                        response=Jump(), details=True)
        env.reset([(1, 45), (2, 60)])
        path = np.zeros((2, 8, 2))

        def assert_recorded_warm(result, slots):
            for slot in slots:
                capture = self.bank.scenarios[result.scenario_ids[slot]]
                tick = result.ticks[slot]
                np.testing.assert_array_equal(result.ego[slot], capture.ego[tick])
                self.assertEqual(result.station[slot], capture.station[tick])
                self.assertTrue(result.warmup[slot])
                self.assertFalse(result.done[slot])
                self.assertTrue(all(values[slot] == 0 for values in result.terms.values()))
                self.assertNotIn(slot, result.events)

        assert_recorded_warm(env.step(path), [0, 1])
        env.reset((2, 60), slots=[1])
        assert_recorded_warm(env.step(path), [0, 1])
        np.testing.assert_array_equal(env.ticks, [45, 59])
        np.testing.assert_array_equal(env.elapsed_ticks, [0, 0])
        np.testing.assert_array_equal(env.response_state[:, 0], [2, 1])
        result = env.step(path)
        assert_recorded_warm(result, [1])
        np.testing.assert_array_equal(result.warmup, [False, True])
        np.testing.assert_array_equal(result.reason, ['out_of_recording', ''])
        np.testing.assert_array_equal(result.ticks, [46, 60])
        np.testing.assert_array_equal(env.ticks, [43, 60])
        np.testing.assert_array_equal(env.warmup_remaining, [2, 0])
        np.testing.assert_array_equal(env.response_state[:, 0], [0, 2])
        result = env.step(path)
        assert_recorded_warm(result, [0])
        np.testing.assert_array_equal(result.warmup, [True, False])
        np.testing.assert_array_equal(result.reason, ['', 'out_of_recording'])

    def test_determinism_on_repeated_automatic_resets(self):
        a, b = [ReplayEnv(self.bank, self.map, 5, warmup_ticks=0, episode_ticks=3, seed=512, pass_v2=True, sampler="uniform") for _ in range(2)]
        paths = np.random.default_rng(7).normal(size=(9, 5, 8, 2))
        for path in paths:
            left, right = a.observe(), b.observe()
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
            first, second = a.step(path), b.step(path)
            for key in first.terms:
                np.testing.assert_array_equal(first.terms[key], second.terms[key])
            for key in ("controls", "ego", "station", "ticks", "reason", "done", "scenario_ids"):
                np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
            np.testing.assert_array_equal(a.ticks, b.ticks)
        np.testing.assert_equal(a.elapsed_ticks, 0)

    def test_failed_action_or_auto_sampler_can_be_retried(self):
        calls = 0
        def sampler(pool, count, rng):
            nonlocal calls
            calls += 1
            return [(1, 0 if calls == 2 else 35)] * count
        env = ReplayEnv(self.bank, self.map, 1, warmup_ticks=0, episode_ticks=1, sampler=sampler)
        start = env.ego.copy()
        with self.assertRaisesRegex(ValueError, "finite"):
            env.step(np.full((1, 8, 2), np.nan))
        path = np.array([np.column_stack((2*np.arange(1, 9), np.arange(1, 9)))])
        with self.assertRaisesRegex(ValueError, "invalid start"):
            env.step(path)
        np.testing.assert_array_equal(start, env.ego)
        np.testing.assert_equal(env.follower.carry, 0.)
        np.testing.assert_equal(env.follower.steer, 0.)
        np.testing.assert_equal(env.ticks, 35)
        np.testing.assert_equal(env.elapsed_ticks, 0)
        valid = env.step(path)
        np.testing.assert_equal(valid.done, True)
        np.testing.assert_equal(valid.ticks, 36)

"""Spawned replay, shared observation ownership and checkpoint boundaries."""
import pickle
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ado.brain.replay.synthetic import write_synthetic
from ado.brain.roam import RED_PAST
from ado.brain.rl.focus import FocusedStartSampler
from ado.brain.rl.workers import WorkerReplayEnv


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.paths, cls.map_path = write_synthetic(folder.name, ticks=70)
        cls.bank = ScenarioBank(Scenario.load(p) for p in cls.paths)
        cls.town = MapPack.load(cls.map_path)
        cls.options = dict(episode_ticks=3, warmup_ticks=2, pass_v2=True)
        cls.pairs = np.array([(i % 2, cls.bank.scenarios[i % 2].valid_starts(3, 2)[i])
                              for i in range(5)])
        cls.actions = np.zeros((5, 8, 2), dtype=np.float64)
        cls.actions[:, :, 0] = np.linspace(.7, 5.6, 8)

    def assert_obs(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            np.testing.assert_array_equal(left[key], right[key], err_msg=key)

    def assert_result(self, left, right):
        self.assert_obs(left.terms, right.terms)
        for name in ("done", "reason", "scenario_ids", "ticks", "ego", "station", "controls", "warmup",
                     "nearest_gap_m"):
            np.testing.assert_array_equal(getattr(left, name), getattr(right, name), err_msg=name)
        self.assertEqual(left.events, right.events)

    def make(self, **kwargs):
        return WorkerReplayEnv(self.paths, self.map_path, 5, workers=2, **self.options, **kwargs)

    def test_mixed_resets_and_retained_endpoints(self):
        local = ReplayEnv(self.bank, self.town, 5, **self.options)
        with self.make() as env:
            # Uninitialized views can be filled in any order.
            selection = [4, 1, 3]
            self.assert_obs(env.reset(self.pairs[selection], slots=selection),
                            local.reset(self.pairs[selection], slots=selection))
            with self.assertRaisesRegex(RuntimeError, "reset"):
                env.observe()
            self.assert_obs(env.reset(self.pairs[[0, 2]], slots=[0, 2]),
                            local.reset(self.pairs[[0, 2]], slots=[0, 2]))
            initial = env.observe()
            reference = local.observe()
            saved = []
            for i in range(8):
                if i == 2:
                    rows = np.array([3, 0])
                    self.assertIsNone(env.reset(slots=rows, observe=False))
                    local.reset(slots=rows, observe=False)
                    self.assert_obs(env.observe(slots=selection), local.observe(slots=selection))
                result = env.step(self.actions, details=True)
                expected = local.step(self.actions, details=True)
                self.assert_result(result, expected)
                self.assert_obs(env.observe(), local.observe())
                self.assert_obs(env.terminal_observation(result), local.terminal_observation(expected))
                if result.done.any():
                    saved.append((result, expected))
            self.assertTrue(saved)
            self.assert_obs(initial, reference)
            for result, expected in saved:
                self.assert_result(result, expected)
                self.assert_obs(env.terminal_observation(result), local.terminal_observation(expected))
            env.reset("uniform", slots=[0], observe=False)
            self.assertTrue(all(s["setup"]["sampler"] == "uniform" for s in env.snapshot()["shards"]))

    def test_independent_streams_focus_and_resume(self):
        sampler = FocusedStartSampler(self.pairs, .5, content_sha256="test")
        with self.make(seed=19, sampler=sampler) as env:
            seeds = np.random.SeedSequence(19).spawn(2)
            for i, shard in enumerate(env.snapshot()["shards"]):
                local = ReplayEnv(self.bank, self.town, (3, 2)[i], seed=seeds[i],
                                  sampler=FocusedStartSampler(self.pairs, .5, content_sha256="test"),
                                  **self.options)
                np.testing.assert_array_equal(shard["slots"]["start_ticks"], local.start_ticks)
                self.assertEqual(shard["rng"], local.snapshot()["rng"])
            env.step(self.actions)
            env.reset(slots=[3], observe=False)
            state = env.snapshot()
            before = env.focus_starts
            results = [env.step(self.actions) for _ in range(7)]
            final_obs, after = env.observe(), env.focus_starts
            with self.assertRaisesRegex(ValueError, "layout"):
                env.restore(dict(state, workers=1))
        with self.make(seed=99, sampler=sampler) as env:
            env.restore(state)
            self.assertEqual(env.focus_starts, before)
            for result in results:
                self.assert_result(env.step(self.actions), result)
            self.assertEqual(env.focus_starts, after)
            self.assert_obs(env.observe(), final_obs)

    def test_eval_view_reuses_children_and_preserves_training_state(self):
        with self.make(sampler="uniform") as train:
            before = pickle.dumps(train.snapshot())
            children = tuple(train._group.processes)
            with train.add_env(self.paths, self.map_path, 1, eager_observe=False, **self.options) as evaluation:
                self.assertEqual(evaluation.workers, 1)
                self.assertEqual(tuple(evaluation._group.processes), children)
                evaluation.reset(self.pairs[0], observe=False)
                evaluation.step(self.actions[:1])
                self.assertEqual(evaluation.observe(slots=[0])["ego"].shape, (1, 3))
                self.assertEqual(evaluation.observe(slots=[])["ego"].shape, (0, 3))
            self.assertEqual(pickle.dumps(train.snapshot()), before)
            self.assertTrue(all(proc.poll() is None for proc in children))
        self.assertTrue(all(proc.poll() is not None for proc in children))

    def test_collection_fatal_reset_matches_separate_commands(self):
        # One controlled stop line produces a live red on the first, second or
        # final scored tick depending on release. A hidden crossing stays live.
        with np.load(self.paths[0], allow_pickle=False) as archive:
            capture = dict(archive)
        capture["route_signals"][0, 0] = capture["station"][48] + capture["ego_half"][0] - RED_PAST + .01
        primary = capture["light_id"] == 301
        capture["light_state"][primary] = 1
        seen = capture.pop("light_seen")
        path = self.paths[0].with_name("legacy-red-test.npz")  # Listed colour comes from light_state.
        np.savez(path, **capture)
        seen[primary] = 0
        capture["light_seen"] = seen
        hidden = self.paths[0].with_name("hidden-red-test.npz")
        np.savez(hidden, **capture)
        pairs = [(0, 48), (0, 43), (0, 59), (0, 46), (1, 48)]
        sampler = FocusedStartSampler([(0, 40)], 1., content_sha256="red")
        warmup = 20  # Include the approach before the recorded nose reaches the stop.
        options = dict(self.options, warmup_ticks=warmup)
        with WorkerReplayEnv([path, hidden], self.map_path, 5, workers=2, sampler=sampler,
                             details=True, **options) as env:
            env.reset(pairs)
            initial = env.snapshot()
            actions = self.actions.copy()
            actions[:, :, 0] = np.arange(1, 9) * 5.
            expected = []
            for _ in range(warmup + 6):
                result = env.step(actions)
                fatal = (result.terms["red_lights"] + result.terms["contacts"]) > 0
                rows = np.flatnonzero(fatal & ~result.done & ~result.warmup)
                if len(rows):
                    env.reset(slots=rows)
                expected.append((result, env.observe(), env.terminal_observation(result), env.focus_starts))
            first, second, third = (entry[0] for entry in expected[warmup:warmup + 3])
            self.assertEqual(first.terms["red_lights"].tolist(), [1, 0, 0, 0, 0])
            self.assertEqual(second.terms["red_lights"].tolist(), [0, 0, 0, 1, 0])
            self.assertEqual(third.terms["red_lights"].tolist(), [0, 1, 0, 0, 0])
            self.assertTrue(third.done[1])
            self.assertEqual(first.terms["unseen_red"].tolist(), [0, 0, 0, 0, 1])
            self.assertFalse(first.done[4])
            self.assertFalse(second.warmup[4])
            self.assertEqual(second.ticks[4], 50)
            self.assertTrue(third.done[4])
            final = env.snapshot()
            env.restore(initial)
            for reference, obs, terminal, count in expected:
                fused = env.step_collection(actions)
                self.assert_result(fused, reference)
                self.assert_obs(env.observe(), obs)
                self.assert_obs(env.terminal_observation(fused), terminal)
                self.assertEqual(env.focus_starts, count)
            np.testing.assert_equal(env.snapshot(), final)

    def test_exceptions_interrupt_and_disconnect_reap_group(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.make(sampler="uniform") as env:
                processes = tuple(env._group.processes)
                raise KeyboardInterrupt
        self.assertTrue(all(proc.poll() is not None for proc in processes))
        with self.make(sampler="uniform") as env:
            processes = tuple(env._group.processes)
            with self.assertRaisesRegex(ValueError, "invalid start"):
                env.reset((0, -1), slots=[1])
            self.assertTrue(all(proc.poll() is not None for proc in processes))
        with self.make(sampler="uniform") as env:
            processes = tuple(env._group.processes)
            processes[-1].kill()
            processes[-1].wait(timeout=5)
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                env.step(self.actions)
            self.assertTrue(all(proc.poll() is not None for proc in processes))

    def test_startup_failure_reaps_children(self):
        popen, processes = subprocess.Popen, []

        def launch(*args, **kwargs):
            proc = popen(*args, **kwargs)
            processes.append(proc)
            return proc

        with patch("ado.brain.rl.workers.subprocess.Popen", side_effect=launch):
            with self.assertRaisesRegex(RuntimeError, "FileNotFoundError"):
                WorkerReplayEnv(self.paths, self.map_path.with_suffix(".missing"), 2, workers=2, **self.options)
        self.assertEqual(len(processes), 2)
        self.assertTrue(all(proc.poll() is not None for proc in processes))


if __name__ == "__main__":
    unittest.main()

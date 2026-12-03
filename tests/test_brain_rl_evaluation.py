"""Check fixed-start evaluation and the paired precision comparison on synthetic replay."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ado.brain.replay.data import DT
from ado.brain.replay.synthetic import write_synthetic

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.model import Brain
    from ado.brain.rl.agreement import _PairedPolicy
    from ado.brain.rl.learner import Learner, PPOConfig
    from ado.brain.rl.proof import _pair
    from ado.brain.rl.reward import RewardConfig
    from ado.brain.rl.rollout import evaluate
    from ado.brain.rl.train import selection_key


class StraightPolicy:
    def __init__(self):
        self.rows = 0

    def greedy(self, obs):
        self.rows += len(obs["ego"])
        strides = np.where(obs["ego"][:, 1] < 6, 0., 4.)
        paths = np.zeros((len(strides), 8, 2), np.float32)
        paths[:, :, 0] = strides[:, None] * np.arange(1, 9)
        return paths


class MeasuredReplay(ReplayEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reasons = set()

    def step(self, paths):
        result = super().step(paths)
        self.reasons.update(result.reason[result.done])
        return result


@unittest.skipIf(torch is None, "requires torch")
class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = Path(__file__).resolve().parents[1] / ".local" / "rl-throughput"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            paths, map_path = write_synthetic(tmp, seeds=(13,), ticks=168, response="follower-table")
            capture = Scenario.load(paths[0])
            cls.town = MapPack.load(map_path)
        open_road, parked = _pair(capture)
        stop = replace(open_road, limit_kmh=np.full_like(open_road.limit_kmh, 18))
        seen = capture.light_seen.copy()
        primary = capture.light_id == 301
        seen[primary] = 0
        seen[28, primary[28]] = 2  # Yellow in the warmup, before the crossing at tick 47.
        red = replace(capture, actors=open_road.actors, actor_kind=open_road.actor_kind,
                      actor_id=open_road.actor_id, light_seen=seen)
        seen_late = seen.copy()
        seen_late[28, primary[28]] = 0
        seen_late[44, primary[44]] = 1
        unseen = replace(red, light_seen=seen_late)
        cls.bank = ScenarioBank((open_road, parked, stop, red, unseen))
        cls.starts = np.array([(0, 25), (1, 25), (2, 62), (3, 30), (1, 26), (0, 25)])
        cls.options = dict(episode_ticks=95, warmup_ticks=3, response="follower-table")
        cls.reward = replace(RewardConfig.load(), episode_ticks=cls.options["episode_ticks"])

    def test_compact_fixed_starts_preserve_scoring_with_mixed_ends_and_padding(self):
        reports, policies, envs = [], [], []
        for compact in (False, True):
            env = MeasuredReplay(self.bank, self.town, 4, **self.options)
            policy = StraightPolicy()
            reports.append(evaluate(env, policy, self.starts, self.reward, compact=compact))
            policies.append(policy)
            envs.append(env)
        self.assertEqual(reports[0], reports[1])
        report = reports[0]
        self.assertEqual(report["fixed_start_count"], 6)
        self.assertEqual(report["episodes"], 6)
        self.assertEqual(report["warmup_ticks"], 18)
        self.assertEqual(report["vehicle_contacts"], 2)
        self.assertEqual(report["red_lights"], 1)
        for env in envs:
            self.assertEqual(env.reasons, {"horizon", "out_of_recording"})
        self.assertEqual(report["executed_slot_ticks"], 4 * report["vector_steps"])
        self.assertEqual(policies[0].rows, report["executed_slot_ticks"])
        self.assertEqual(policies[1].rows, report["physical_ticks"])
        self.assertLess(policies[1].rows, policies[0].rows)
        for rule in ("safety", "return", "progress"):
            self.assertEqual(selection_key(reports[0], report, rule, .9), selection_key(reports[1], report, rule, .9))

    def test_only_early_warning_makes_red_crossing_terminal(self):
        options = dict(self.options, episode_ticks=22)
        reward = replace(self.reward, episode_ticks=options["episode_ticks"])
        env = ReplayEnv(self.bank, self.town, 2, **options)
        report = evaluate(env, StraightPolicy(), [(3, 30), (4, 30)], reward, compact=True)
        self.assertEqual(report["episodes"], 2)
        self.assertEqual(report["valid_ticks"], 17 + 22)  # Seen ends at 47. Unseen reaches the horizon at 52.
        self.assertEqual(report["warmup_ticks"], 6)
        self.assertEqual(report["contacts"], 0)
        self.assertEqual(report["red_lights"], 1)
        self.assertEqual(report["unseen_red"], 1)
        expected_rate = 3600. / (39 * DT)
        self.assertAlmostEqual(report["red_lights_per_hour"], expected_rate)
        self.assertAlmostEqual(report["unseen_red_per_hour"], expected_rate)
        self.assertEqual(report["reward_parts"]["red_lights"], reward.red_light)
        self.assertNotIn("unseen_red", report["reward_parts"])

    def test_subset_observation_preserves_caller_order_and_matches_full_pack(self):
        env = ReplayEnv(self.bank, self.town, 4, **self.options)
        self.assertIsNone(env.reset(self.starts[:4], observe=False))
        full = env.observe()
        for slots, wanted in (([3, 0], [3, 0]), ([True, False, True, False], [0, 2]), ([], [])):
            selected = env.observe(slots=slots)
            for name, array in full.items():
                np.testing.assert_array_equal(selected[name], array[wanted])
        with self.assertRaisesRegex(ValueError, "distinct"):
            env.observe(slots=[0, 0])

    def test_paired_policy_inputs_and_call_counts_and_fp32_trajectory(self):
        class FakeLearner:
            def __init__(self):
                self.calls = []

            def greedy(self, obs, *, return_modes):
                self.calls.append((self.amp, obs))
                return np.full((2, 8, 2), int(self.amp)), np.array([0, int(self.amp)])

        learner = FakeLearner()
        policy = _PairedPolicy(learner, warmup=1)
        for observation in ({"ego": 12}, {"ego": 33}):
            np.testing.assert_array_equal(policy.greedy(observation), np.zeros((2, 8, 2)))
        self.assertEqual([amp for amp, _ in learner.calls], [False, True, False, True, True, False])
        for (_, a), (_, b) in zip(learner.calls[::2], learner.calls[1::2]):
            self.assertIs(a, b)
        report = policy.summary()
        self.assertEqual(report["matched_observations"], 4)
        self.assertEqual(report["choice_agreement"], .5)
        self.assertEqual(report["disagreeing_choices"], 2)
        self.assertGreater(report["amp_speedup"], 0)

    def test_invalid_scores_are_reported_only_by_greedy_diagnostic(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        env = ReplayEnv(self.bank, self.town, 1, **self.options)
        obs = env.reset(self.starts[:1])
        learner = Learner(Brain(dim=24, heads=2, layers=0, decoder_layers=1), PPOConfig())
        paths = learner.greedy(obs)
        measured_paths, modes = learner.greedy(obs, return_modes=True)
        np.testing.assert_array_equal(paths, measured_paths)
        self.assertGreaterEqual(modes.item(), 0)
        with torch.no_grad():
            learner.brain.score[-1].bias.fill_(float("nan"))
        invalid_paths, invalid_modes = learner.greedy(obs, return_modes=True)
        np.testing.assert_array_equal(learner.greedy(obs), invalid_paths)
        self.assertEqual(invalid_modes.item(), -1)


if __name__ == "__main__":
    unittest.main()

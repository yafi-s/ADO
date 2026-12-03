"""Batched replay boundaries, reward accounting and fixed-start evaluation."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from ado.brain.rl.reward import CONTACT_KINDS, RewardConfig

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.rl.rollout import TrackReturns, collect, evaluate


class ScriptedReplay:
    """Mixed per-slot warmup, simultaneous red/horizon, contact, and coverage cut."""

    batch_size = 4

    def __init__(self):
        self.starts = np.array([10, 20, 30, 40])
        self.age = np.zeros(4, np.int64)
        self.resets = []

    def observe(self):
        return {"ego": (self.starts + self.age).astype(np.float32)[:, None]}

    def reset(self, starts=None, *, slots=None):
        if slots is None:
            self.starts = np.asarray(starts)[:, 1].copy()
            self.age[:] = 0
        else:
            self.resets.append(slots.tolist())
            self.age[slots] = 0
        return self.observe()

    def step(self, paths):
        self.age += 1
        speed = np.array([0.1, 0.5, 5., 2.])
        ego = np.zeros((4, 5))
        ego[:, 4] = speed
        terms = {f"{kind}_contacts": np.zeros(4, np.int32) for kind in CONTACT_KINDS}
        warmup = np.array([self.age[0] == 1, False, False, False])
        outside = np.array([False, False, False, self.age[3] == 2])
        terms["vehicle_contacts"][:] = [int(warmup[0]), 0, 1, 0]
        terms.update(contacts=terms["vehicle_contacts"], red_lights=np.array([0, 1, 0, 0]),
                     offroad=np.array([int(self.age[0] <= 2), 0, 0, 0]),
                     oncoming=np.array([int(self.age[0] == 3), 0, 0, 0]),
                     progress_m=np.array([99. if warmup[0] else 2., -2., 0., 0. if outside[3] else .25]),
                     out_of_recording=outside)
        done = np.array([self.age[0] == 3, True, False, outside[3]])
        result = SimpleNamespace(done=done, ego=ego, terms=terms, warmup=warmup,
                                 endpoint=self.observe()["ego"].copy())
        self.age[done] = 0
        return result

    def terminal_observation(self, result):
        return {"ego": result.endpoint[result.done]}


class Policy:
    config = SimpleNamespace(gae_lambda=1.)

    def __init__(self):
        self.action_batches = []
        self.value_batches = []

    def act(self, obs):
        paths = self.greedy(obs)
        count = len(paths)
        return paths, torch.arange(count), torch.zeros(count), torch.from_numpy(obs["ego"][:, 0])

    def greedy(self, obs):
        self.action_batches.append(len(obs["ego"]))
        return np.zeros((len(obs["ego"]), 8, 2), np.float32)

    def values(self, obs):
        self.value_batches.append(obs["ego"].ravel().tolist())
        return torch.from_numpy(obs["ego"][:, 0])


@unittest.skipIf(torch is None, "requires torch")
class RolloutTest(unittest.TestCase):
    def setUp(self):
        self.reward = replace(RewardConfig.load(), discount=.5)
        self.env, self.policy = ScriptedReplay(), Policy()

    def test_mixed_boundaries_endpoint_values_and_cross_window_returns(self):
        track = TrackReturns(4)
        samples, stats = collect(self.env, self.policy, 2, self.reward, tracker=track)
        self.assertEqual(self.policy.action_batches, [4, 4])
        self.assertEqual(self.policy.value_batches, [[42., 12.]])  # Cut + last live slot, neither reset.
        self.assertEqual(self.env.resets, [[2], [2]])  # Slot 1 already reset at its red/horizon.
        self.assertEqual(samples["actions"].tolist(), [1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(samples["obs"]["ego"][:, 0].tolist(), [20, 30, 40, 11, 20, 30, 41])
        expected = [-40, -80, 10.75, 7., -40, -80, 21.]
        np.testing.assert_allclose(samples["returns"], expected)
        np.testing.assert_allclose(samples["advantages"] + samples["values"], expected)
        self.assertEqual(stats["episodes"], 5)
        self.assertAlmostEqual(stats["mean_episode_return"], (-80*2 - 40*2 + .25) / 5)
        self.assertEqual(stats["valid_ticks"], 7)
        self.assertEqual(stats["contacts"], 2)
        # Reward units per component, summed over the seven valid slot-ticks.
        self.assertEqual(stats["reward_parts"], dict(progress=1.75, offroad=-.5, oncoming=0.,
                         red_lights=-80., vehicle_contacts=-160., pedestrian_contacts=0.,
                         cyclist_contacts=0., object_contacts=0.))
        self.assertAlmostEqual(stats["reward_sum"], sum(stats["reward_parts"].values()))
        self.assertAlmostEqual(stats["reward_sum"], 5 * stats["mean_episode_return"] + track.totals.sum())
        self.assertAlmostEqual(stats["reward_mean_per_tick"], stats["reward_sum"] / 7)

        resume = TrackReturns(4)
        resume.load_state_dict(track.state_dict())
        _, follow = collect(self.env, self.policy, 1, self.reward, tracker=resume)
        self.assertEqual(self.policy.value_batches[-1], [13., 41.])  # Horizon endpoint + live slot 3.
        self.assertEqual(follow["episodes"], 3)
        self.assertAlmostEqual(follow["mean_episode_return"], (2.35 - 40 - 80) / 3)

    def test_fixed_start_rates_ignore_warmup_and_repeated_short_slots(self):
        pairs = np.stack([np.zeros(4, int), self.env.starts], axis=-1)
        result = evaluate(self.env, self.policy, pairs, self.reward)
        self.assertEqual(self.policy.action_batches, [4, 4, 4])
        self.assertEqual(self.env.resets, [[2]])
        self.assertEqual(result["fixed_start_count"], 4)
        self.assertEqual(result["episodes"], 4)
        self.assertEqual(result["valid_ticks"], 6)
        self.assertAlmostEqual(result["mean_episode_return"], (2.35 - 40 - 80 + .25) / 4)
        self.assertAlmostEqual(result["driving_hours"], .6 / 3600.)
        self.assertAlmostEqual(result["progress_m"], 2.25)
        self.assertAlmostEqual(result["progress_m_per_hour"], 2.25 * 6000)
        self.assertAlmostEqual(result["standing_share"], 2/6)
        for key in ("contacts", "vehicle_contacts", "red_lights"):
            self.assertEqual(result[key], 1)
            self.assertAlmostEqual(result[f"{key}_per_hour"], 6000)
        self.assertAlmostEqual(result["offroad_seconds_per_hour"], 600)
        self.assertAlmostEqual(result["oncoming_seconds_per_hour"], 600)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            evaluate(self.env, self.policy, pairs[:0], self.reward)

    def test_evaluation_short_final_batch_counts_each_requested_start_once(self):
        starts = np.column_stack([np.zeros(6, int), np.arange(10, 70, 10)])
        stats = evaluate(self.env, self.policy, starts, self.reward)
        self.assertEqual((stats["fixed_start_count"], stats["episodes"], stats["valid_ticks"]), (6, 6, 9))
        self.assertEqual(stats["red_lights"], 2)
        self.assertEqual(stats["contacts"], 1)  # Slot 2 is padding in batch two.
        self.assertAlmostEqual(stats["progress_m"], 4.25)
        expected = 2 * (2.35 - 40) - 80 + .25
        self.assertAlmostEqual(stats["mean_episode_return"], expected / 6)
        self.assertAlmostEqual(stats["reward_sum"], expected)
        self.assertAlmostEqual(stats["standing_share"], 4 / 9)
        self.assertEqual(self.env.resets, [[2]])

    def test_coverage_cut_cannot_contribute_reward_or_become_a_contact_terminal(self):
        step = self.env.step
        def cut(paths):
            result = step(paths)
            outside = result.terms["out_of_recording"]
            for key in ("progress_m", "vehicle_contacts", "red_lights", "offroad", "oncoming"):
                result.terms[key][outside] = 13
            return result
        self.env.step = cut
        samples, stats = collect(self.env, self.policy, 2, self.reward)
        self.assertAlmostEqual(stats["reward_sum"], -238.75)
        self.assertEqual(stats["reward_parts"]["oncoming"], 0.)
        self.assertEqual(stats["contacts"], 2)
        self.assertEqual(samples["returns"][-1].item(), 21.)  # Endpoint bootstrap remains in return.

    def test_warmup_requires_a_per_slot_boolean_mask(self):
        step = self.env.step
        for invalid in (True, "false", ["false"] * 4, np.ones((4, 1), bool)):
            def bad_warmup(paths):
                result = step(paths)
                result.warmup = invalid
                return result
            self.env.step = bad_warmup
            with self.subTest(mask=invalid), self.assertRaisesRegex(ValueError, "boolean array"):
                collect(self.env, self.policy, 1, self.reward)

    def test_all_contact_weights_and_independent_raw_progress(self):
        result = self.env.step(None)
        for i, kind in enumerate(CONTACT_KINDS):
            result.terms[f"{kind}_contacts"] = np.eye(4, dtype=int)[i]
        result.terms.update(red_lights=np.zeros(4), offroad=np.zeros(4), oncoming=np.zeros(4),
                            progress_m=np.array([-1., 0., 2., 1.]))
        scored = self.reward.score(result, np.array([1., 2., 3., 4.]))
        np.testing.assert_allclose(scored, [-48., -56., -108.5, -17.])

    def test_only_warmup_has_no_training_rows_and_no_rate_denominator(self):
        step = self.env.step
        def warm_step(paths):
            result = step(paths)
            result.warmup[:] = True
            return result
        self.env.step = warm_step
        samples, stats = collect(self.env, self.policy, 1, self.reward)
        self.assertEqual(samples["obs"]["ego"].shape, (0, 1))
        self.assertEqual(samples["returns"].numel(), 0)
        self.assertEqual(stats["episodes"], 0)
        self.assertIsNone(stats["mean_episode_return"])
        self.assertIsNone(stats["contacts_per_hour"])
        self.assertFalse(self.env.resets)

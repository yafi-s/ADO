"""Batched replay boundaries, reward accounting and fixed-start evaluation."""
from dataclasses import replace
import io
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
                     unseen_red=np.array([int(self.age[0] <= 2), 0, 0, 0]),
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


class MovingPolicy(Policy):
    """A fresh draw is unique to its tick and slot. Every waypoint also encodes the current state."""

    config = SimpleNamespace(gae_lambda=.25)

    def __init__(self):
        super().__init__()
        self.draws = []
        self.paths = []

    def act(self, obs, *, held_actions=None):
        width = len(obs["ego"])
        ids = np.full(width, -1) if held_actions is None else np.array(held_actions)
        draw = np.flatnonzero(ids < 0)
        ids[draw] = 10 * len(self.draws) + draw
        self.draws.append(draw.tolist())
        paths = np.tile(np.column_stack((ids, obs["ego"][:, 0]))[:, None, :], (1, 8, 1))
        self.paths.append(paths[:, 0].tolist())
        value = torch.from_numpy(obs["ego"][:, 0])
        return paths, torch.from_numpy(ids), -torch.tensor(ids, dtype=torch.float32), value


class FiveTickReplay:
    batch_size = 1

    def __init__(self):
        self.tick = 0

    def observe(self):
        return {"ego": np.array([[10 + self.tick]], np.float32)}

    def step(self, paths):
        self.tick += 1
        parts = {k: np.zeros(1, np.int32) for k in ("contacts", "red_lights", "unseen_red", "offroad", "oncoming",
                 "out_of_recording", *(f"{kind}_contacts" for kind in CONTACT_KINDS))}
        parts["progress_m"] = np.ones(1, np.float32)
        result = SimpleNamespace(done=np.array([self.tick == 5]), ego=np.zeros((1, 5)), terms=parts,
                                 endpoint=self.observe())
        if result.done[0]:
            self.tick = 0
        return result

    def terminal_observation(self, result):
        return result.endpoint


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
        self.assertEqual(stats["unseen_red"], 1)
        self.assertAlmostEqual(stats["unseen_red_per_hour"], 1. / stats["driving_hours"])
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

    def test_discounted_hold_and_short_truncation_use_one_lambda_per_choice(self):
        env, policy = FiveTickReplay(), MovingPolicy()
        samples, stats = collect(env, policy, 7, self.reward, hold_ticks=3)
        self.assertEqual(policy.draws, [[0], [], [], [0], [], [0], []])
        self.assertEqual([p[0] for p in policy.paths],
                         [[0, 10], [0, 11], [0, 12], [30, 13], [30, 14], [50, 10], [50, 11]])
        self.assertEqual(samples["obs"]["ego"][:, 0].tolist(), [10, 13])
        self.assertEqual(samples["actions"].tolist(), [0, 30])
        self.assertEqual(samples["logp"].tolist(), [0, -30])
        self.assertEqual(samples["durations"].tolist(), [3, 2])
        self.assertEqual(samples["rewards"].tolist(), [1 + .5 + .25, 1 + .5])
        self.assertEqual(samples["done"].tolist(), [False, True])
        # (1 + .5 + .25) + .125*13 - 10 = -6.625. The short truncation
        # contributes (1 + .5) + .25*15 - 13 = -7.75 with trace coefficient .125*.25.
        np.testing.assert_allclose(samples["advantages"], [-6.8671875, -7.75])
        np.testing.assert_allclose(samples["returns"], [3.1328125, 5.25])
        self.assertEqual((stats["decision_count"], stats["physical_ticks"], stats["valid_ticks"]), (2, 7, 7))
        self.assertEqual((stats["episodes"], stats["mean_episode_return"], stats["reward_sum"]), (1, 5, 7))

    def test_hold_longer_than_window_survives_weights_only_checkpoint(self):
        env, policy, tracker = FiveTickReplay(), MovingPolicy(), TrackReturns(1)
        first, stats = collect(env, policy, 1, self.reward, hold_ticks=3, tracker=tracker)
        self.assertEqual((len(first["actions"]), stats["valid_ticks"], stats["decision_count"]), (0, 1, 0))
        stream = io.BytesIO()
        torch.save({"tracker": tracker.state_dict(), "row": stats}, stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        self.assertEqual(saved["row"], stats)
        restored = TrackReturns(1)
        restored.load_state_dict(saved["tracker"])
        second, stats = collect(env, policy, 2, self.reward, hold_ticks=3, tracker=restored)
        self.assertEqual(policy.draws, [[0], [], []])
        self.assertEqual(second["actions"].tolist(), [0])
        self.assertEqual(second["obs"]["ego"].tolist(), [[10]])
        self.assertEqual(second["durations"].tolist(), [3])
        self.assertEqual(second["returns"].tolist(), [3.375])  # 1.75 + .125*13 at a live endpoint.
        self.assertEqual((stats["physical_ticks"], stats["valid_ticks"], stats["decision_count"]), (2, 2, 1))
        self.assertEqual(restored.totals.tolist(), [3])
        self.assertIsNone(restored.pending)

    def test_held_mixed_warmup_fatal_and_truncation(self):
        policy = MovingPolicy()
        samples, stats = collect(self.env, policy, 3, self.reward, hold_ticks=5)
        self.assertEqual(policy.draws, [[0, 1, 2, 3], [0, 1, 2], [1, 2, 3]])
        self.assertEqual(samples["obs"]["ego"][:, 0].tolist(), [20, 30, 20, 30, 40, 11, 20, 30])
        self.assertEqual(samples["durations"].tolist(), [1, 1, 1, 1, 2, 2, 1, 1])
        self.assertEqual(samples["logp"].tolist(), [-1, -2, -11, -12, -3, -10, -21, -22])
        np.testing.assert_allclose(samples["returns"], [-40, -80, -40, -80, 10.75, 4.925, -40, -80])
        self.assertEqual((stats["valid_ticks"], stats["warmup_ticks"], stats["physical_ticks"]), (11, 1, 12))
        for phase in ("observe_seconds", "model_seconds", "step_seconds"):
            self.assertIs(type(stats["warmup_" + phase]), float)
            self.assertGreater(stats["warmup_" + phase], 0)
            self.assertLess(stats["warmup_" + phase], stats[phase])
        self.assertEqual(stats["decision_count"], 8)
        self.assertEqual(self.env.resets, [[2]] * 3)

    def test_warm_transition_cuts_existing_choice_and_release_draws_again(self):
        env, policy = FiveTickReplay(), MovingPolicy()
        step = env.step
        def warm_on_second_tick(paths):
            result = step(paths)
            result.warmup = np.array([env.tick == 2])
            return result
        env.step = warm_on_second_tick
        samples, stats = collect(env, policy, 5, self.reward, hold_ticks=3)
        self.assertEqual(policy.draws, [[0], [], [0], [], []])
        self.assertEqual(samples["obs"]["ego"][:, 0].tolist(), [10, 12])
        self.assertEqual(samples["durations"].tolist(), [1, 3])
        self.assertEqual(samples["returns"].tolist(), [6.5, 3.625])
        self.assertEqual((stats["physical_ticks"], stats["warmup_ticks"], stats["valid_ticks"]), (5, 1, 4))

    def test_explicit_one_tick_hold_matches_default(self):
        original, stats = collect(self.env, self.policy, 4, self.reward)
        actual, explicit = collect(ScriptedReplay(), Policy(), 4, self.reward, hold_ticks=1)
        for k, value in original.items():
            torch.testing.assert_close(actual[k], value, rtol=0., atol=0.)
        for k in stats:
            if not k.endswith("_seconds"):
                self.assertEqual(explicit[k], stats[k])
        for invalid in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "hold_ticks"):
                collect(self.env, self.policy, 4, self.reward, hold_ticks=invalid)

    def test_fixed_start_rates_ignore_warmup_and_repeated_short_slots(self):
        pairs = np.stack([np.zeros(4, int), self.env.starts], axis=-1)
        result = evaluate(self.env, self.policy, pairs, self.reward)
        self.assertEqual(self.policy.action_batches, [4, 4, 4])
        self.assertEqual(self.env.resets, [])
        self.assertEqual(result["fixed_start_count"], 4)
        self.assertEqual(result["episodes"], 4)
        self.assertEqual(result["valid_ticks"], 6)
        self.assertAlmostEqual(result["mean_episode_return"], (2.35 - 40 - 80 + .25) / 4)
        self.assertAlmostEqual(result["driving_hours"], .6 / 3600.)
        self.assertAlmostEqual(result["progress_m"], 2.25)
        self.assertAlmostEqual(result["progress_m_per_hour"], 2.25 * 6000)
        self.assertAlmostEqual(result["standing_share"], 2/6)
        for key in ("contacts", "vehicle_contacts", "red_lights", "unseen_red"):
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
        self.assertEqual((stats["physical_ticks"], stats["warmup_ticks"], stats["executed_slot_ticks"]), (11, 2, 24))
        self.assertEqual(stats["red_lights"], 2)
        self.assertEqual(stats["contacts"], 1)  # Slot 2 is padding in batch two.
        self.assertAlmostEqual(stats["progress_m"], 4.25)
        expected = 2 * (2.35 - 40) - 80 + .25
        self.assertAlmostEqual(stats["mean_episode_return"], expected / 6)
        self.assertAlmostEqual(stats["reward_sum"], expected)
        self.assertAlmostEqual(stats["standing_share"], 4 / 9)
        self.assertEqual(self.env.resets, [])

    def test_coverage_cut_cannot_contribute_reward_or_become_a_contact_terminal(self):
        step = self.env.step
        def cut(paths):
            result = step(paths)
            outside = result.terms["out_of_recording"]
            for key in ("progress_m", "vehicle_contacts", "red_lights", "unseen_red", "offroad", "oncoming"):
                result.terms[key][outside] = 13
            return result
        self.env.step = cut
        samples, stats = collect(self.env, self.policy, 2, self.reward)
        self.assertAlmostEqual(stats["reward_sum"], -238.75)
        self.assertEqual(stats["reward_parts"]["oncoming"], 0.)
        self.assertEqual(stats["contacts"], 2)
        self.assertEqual(stats["unseen_red"], 1)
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
        self.assertEqual(stats["unseen_red"], 0)
        self.assertIsNone(stats["unseen_red_per_hour"])
        self.assertFalse(self.env.resets)

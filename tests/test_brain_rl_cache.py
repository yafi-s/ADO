"""Score-only PPO parity on generated decision starts and held choices."""

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene
from ado.brain.rl.reward import CONTACT_KINDS, RewardConfig

try:
    import torch
    from ado.brain.model import Brain
    from ado.brain.rl.learner import Learner, PPOConfig, _inputs
    from ado.brain.rl.rollout import TrackReturns, collect
except ImportError:
    torch = None


class Countdown:
    """Four different speeds on a nine-tick repeating synthetic episode."""

    batch_size = 4

    def __init__(self):
        self.tick = 0

    def observe(self):
        return self._observation(self.tick)

    def _observation(self, tick):
        obs = {key: np.zeros((self.batch_size, *shape), dtype=dtype)
               for key, (shape, dtype) in scene.ARRAYS.items()}
        obs["ego"][:, 0] = np.arange(1, self.batch_size + 1) + tick
        obs["route"][:, :, 0] = np.arange(scene.ROUTE_POINTS)
        return obs

    def step(self, paths):
        self.tick += 1
        terms = {name: np.zeros(self.batch_size, np.int32) for name in
                 ("contacts", "red_lights", "unseen_red", "offroad", "oncoming", "out_of_recording",
                  *(f"{kind}_contacts" for kind in CONTACT_KINDS))}
        terms["progress_m"] = .8 + .15 * np.tanh(paths[:, 0, 0]) + np.arange(self.batch_size) * .1
        done = np.full(self.batch_size, self.tick == 9)
        result = SimpleNamespace(done=done, ego=np.zeros((self.batch_size, 5)), terms=terms, endpoint=self.tick)
        if done.all():
            self.tick = 0
        return result

    def terminal_observation(self, result):
        return self._observation(result.endpoint)


@unittest.skipIf(torch is None, "requires torch")
class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def learner(self, cache=True, **kwargs):
        torch.manual_seed(473)
        brain = Brain(dim=12, heads=2, layers=1, decoder_layers=1, modes=3)
        cfg = PPOConfig(scope="score", epochs=3, minibatch=4, lr=.005, temperature=.7,
                        path_coef=.3, kl_coef=.4, **kwargs)
        return Learner(brain, cfg, score_cache=cache)

    def test_two_updates_match_full_forward_across_held_checkpoint(self):
        reward = RewardConfig.load()
        optimized, full = self.learner(), self.learner(False)
        trackers, envs = [TrackReturns(4), TrackReturns(4)], [Countdown(), Countdown()]
        initial = deepcopy(optimized.anchor.state_dict())
        for step, horizon in enumerate((7, 5)):
            batches, metrics = [], []
            for learner, env, tracker in zip((optimized, full), envs, trackers):
                torch.manual_seed(104 + step)
                samples, rollout = collect(env, learner, horizon, reward, tracker=tracker, hold_ticks=5)
                batches.append(samples)
                metrics.append({k: v for k, v in rollout.items() if not k.endswith("_seconds")})
            cached, reference = batches
            self.assertNotIn("obs", cached)
            self.assertNotIn("queries", reference)
            with torch.no_grad():
                expected = full.brain.normalized_queries(*_inputs(reference["obs"], "cpu"))
            torch.testing.assert_close(cached["queries"], expected, rtol=2e-6, atol=2e-6)
            for key in reference.keys() - {"obs"}:
                torch.testing.assert_close(cached[key], reference[key], rtol=1e-6, atol=1e-6, msg=key)
            self.assertEqual(metrics[0], metrics[1])
            # The second window closes the held choice at the nine-tick episode boundary.
            self.assertEqual(cached["durations"].tolist(), [5 if step == 0 else 4] * 4)
            torch.manual_seed(812 + step)
            with patch.object(optimized.brain, "normalized_queries", side_effect=AssertionError), \
                 patch.object(optimized.anchor, "normalized_queries", side_effect=AssertionError), \
                 patch.object(optimized.brain.steps, "forward", side_effect=AssertionError), \
                 patch.object(optimized.anchor.steps, "forward", side_effect=AssertionError):
                actual = optimized.update(cached)
            torch.manual_seed(812 + step)
            expected = full.update(reference)
            self.assertEqual(actual["path_distance_m"], 0.)
            self.assertGreater(actual["anchor_kl"], 1e-8)
            np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=2e-5, atol=2e-6)
            for module in ("brain", "value"):
                torch.testing.assert_close(getattr(optimized, module).state_dict(),
                                           getattr(full, module).state_dict(), rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(optimized.anchor.state_dict(), initial, rtol=0, atol=0)
            if step == 0:
                pending = trackers[0].state_dict()
                self.assertIn("queries", pending["pending"])
                self.assertNotIn("obs", pending["pending"])
                stream = BytesIO()
                torch.save((optimized.brain.state_dict(), optimized.value.state_dict(),
                            optimized.optimizer.state_dict(), pending), stream)
                stream.seek(0)
                brain, value, optimizer, held = torch.load(stream, weights_only=True)
                optimized = self.learner()
                optimized.brain.load_state_dict(brain)
                optimized.validate_score_cache()
                optimized.value.load_state_dict(value)
                optimized.optimizer.load_state_dict(optimizer)
                trackers[0] = TrackReturns(4)
                trackers[0].load_state_dict(held)

    def test_converts_older_pending_starts_and_preserves_supervised_loss(self):
        old, cached = self.learner(False, supervised_coef=.5), self.learner(supervised_coef=.5)
        env, tracker, reward = Countdown(), TrackReturns(4), RewardConfig.load()
        _, stats = collect(env, old, 2, reward, tracker=tracker, hold_ticks=5)
        self.assertEqual(stats["decision_count"], 0)
        saved = tracker.state_dict()
        resumed = TrackReturns(4)
        resumed.load_state_dict(saved)
        samples, _ = collect(env, cached, 3, reward, tracker=resumed, hold_ticks=5)
        with torch.no_grad():
            expected = cached.brain.normalized_queries(*_inputs(saved["pending"]["obs"], "cpu"))
        torch.testing.assert_close(samples["queries"], expected, rtol=1e-6, atol=1e-6)
        logged = (env.observe(), torch.ones(4, scene.FUTURE_STEPS, 2))
        with patch.object(cached.brain, "normalized_queries", wraps=cached.brain.normalized_queries) as features:
            stats = cached.update(samples, supervised=iter([logged] * 3))
        self.assertGreater(stats["supervised_loss"], 0.)
        self.assertEqual(features.call_count, 3)  # One logged minibatch per PPO minibatch.

    def test_warm_slots_and_asynchronous_query_rows(self):
        class Staggered(Countdown):
            def step(self, paths):
                result = super().step(paths)
                result.warmup = np.arange(self.batch_size) >= result.endpoint
                return result

        envs = [Staggered(), Staggered()]
        trackers = [TrackReturns(4), TrackReturns(4)]
        learners = [self.learner(), self.learner(False)]
        for horizon in (3, 6):
            batches = []
            for learner, env, tracker in zip(learners, envs, trackers):
                torch.manual_seed(633)
                samples, _ = collect(env, learner, horizon, RewardConfig.load(), tracker=tracker, hold_ticks=5)
                batches.append(samples)
            cached, reference = batches
            if horizon == 3:
                self.assertEqual(cached["queries"].shape, (0, 3, 12))
                self.assertEqual(trackers[0].pending.durations.tolist(), [3, 2, 1, 0])
                continue
            self.assertGreater(len(cached["actions"]), 4)
            self.assertGreater(len(torch.unique(cached["durations"])), 1)
            with torch.no_grad():
                expected = learners[1].brain.normalized_queries(*_inputs(reference["obs"], "cpu"))
            torch.testing.assert_close(cached["queries"], expected, rtol=2e-6, atol=2e-6)
            for key in reference.keys() - {"obs"}:
                torch.testing.assert_close(cached[key], reference[key], rtol=1e-6, atol=1e-6, msg=key)

    def test_cpu_amp_rejected_and_changed_frozen_weights_detected(self):
        learner = self.learner()
        with self.assertRaisesRegex(ValueError, "CUDA"):
            Learner(learner.brain, learner.config, device="cpu", amp=True)
        with torch.no_grad():
            learner.brain.score[-1].weight.add_(1.)
        learner.validate_score_cache()
        with torch.no_grad():
            learner.brain.steps[-1].bias.add_(1.)
        with self.assertRaisesRegex(ValueError, "steps"):
            learner.validate_score_cache()

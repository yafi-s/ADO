"""Candidate return corrections in held decisions, score-only PPO and full-policy training."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene
from ado.brain.rl.reward import RewardConfig
from tests.test_brain_rl_cache import Countdown

try:
    import torch
    from ado.brain.model import Brain
    from ado.brain.rl.learner import Learner, PPOConfig, _inputs
    from ado.brain.rl.rollout import TrackReturns, collect
    from ado.brain.rl.train import _starting_planner
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class CriticPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(368)
        self.brain = Brain(dim=12, heads=2, layers=1, decoder_layers=1, modes=3,
                           critic={"layers": 1, "tau": .7}).eval()
        self.obs = Countdown().observe()
        self.inputs = _inputs(self.obs, "cpu")
        # Fit a nonzero last projection that ranks mode 1 above mode 0 for the first scene.
        # Tied planner scores would otherwise select mode 0.
        projection = self.brain.critic.out[-1]
        features = []
        handle = projection.register_forward_pre_hook(lambda module, args: features.append(args[0]))
        with torch.no_grad():
            self.brain(*self.inputs)
            delta = features[0][0, 1] - features[0][0, 0]
            projection.weight[0].copy_(delta / delta.square().sum())
            self.brain.score[-1].weight.zero_()
        handle.remove()

    def learner(self, scope="score", cache=True):
        cfg = PPOConfig(scope=scope, epochs=2, minibatch=4, lr=.003, temperature=.53, supervised_coef=.2)
        torch.manual_seed(407)
        return Learner(deepcopy(self.brain), cfg, score_cache=cache)

    def test_init_greedy_sample_and_held_use_corrected_scores(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "planner.pt"
            torch.save(dict(config=self.brain.config, state=self.brain.state_dict(), pass_v2=True), path)
            brain, _, _ = _starting_planner(path, None)
        learner = Learner(brain, PPOConfig(scope="score", temperature=.61))
        with torch.no_grad():
            paths, logits, queries = brain.forward_with_features(*self.inputs)
            logp = (logits / .61).log_softmax(-1)
            values = learner.value(queries.mean(dim=1)).squeeze(-1)
        self.assertNotEqual(logits.argmax(-1)[0].item(), 0)
        with patch.object(brain, "forward", wraps=brain.forward) as forward:
            chosen, modes = learner.greedy(self.obs, return_modes=True)
        forward.assert_called_once()
        rows = torch.arange(len(logp))
        np.testing.assert_array_equal(modes, logits.argmax(-1))
        np.testing.assert_array_equal(chosen, paths[rows, modes])
        held = torch.tensor([2, -1, 0, -1])
        for cache in (False, True):
            torch.manual_seed(500)
            expected = held.clone()
            expected[held < 0] = torch.multinomial(logp[held < 0].exp(), 1).flatten()
            torch.manual_seed(500)
            selected, actions, likelihood, value, *_ = learner.act(self.obs, held_actions=held, return_cache=cache)
            torch.testing.assert_close(actions, expected)
            torch.testing.assert_close(likelihood, logp[rows, actions])
            torch.testing.assert_close(value, values)
            np.testing.assert_array_equal(selected, paths[rows, actions])

    def test_autocast_branch_keeps_critic_in_full_precision(self):
        learner = self.learner()
        # Exercise the mixed-precision branch with CPU bfloat16; CUDA hardware is optional.
        learner.amp = True
        autocast = torch.autocast
        with torch.no_grad(), autocast("cpu", dtype=torch.bfloat16):
            tokens, mask, q = learner.brain.scene_features(*self.inputs)
        with torch.no_grad():
            q = q.float()
            paths = learner.brain.candidate_paths(q)
            bias = learner.brain.critic(tokens.float(), mask, q, paths)[..., 0] / .7
            logits = learner.brain.score(q).squeeze(-1) + bias
        with patch("torch.autocast", side_effect=lambda *a, **kw: autocast("cpu", dtype=torch.bfloat16)):
            chosen, modes = learner.greedy(self.obs, return_modes=True)
            _, actions, likelihood, values, cache = learner.act(self.obs, return_cache=True)
        np.testing.assert_array_equal(chosen, paths[torch.arange(4), logits.argmax(-1)])
        np.testing.assert_array_equal(modes, logits.argmax(-1))
        self.assertEqual(cache["critic_bias"].dtype, torch.float32)
        torch.testing.assert_close(cache["critic_bias"], bias)
        torch.testing.assert_close(likelihood, (logits / .53).log_softmax(-1)[torch.arange(4), actions])
        torch.testing.assert_close(values, learner.value(q.mean(1)).squeeze(-1))

    def test_cached_updates_match_full_forward_across_pending_checkpoint(self):
        cached, full = self.learner(), self.learner(cache=False)
        envs, trackers = [Countdown(), Countdown()], [TrackReturns(4), TrackReturns(4)]
        logged = (self.obs, torch.ones(4, scene.FUTURE_STEPS, 2))
        for seed, ticks in enumerate((7, 5)):
            samples = []
            for model, env, tracker in zip((cached, full), envs, trackers):
                torch.manual_seed(seed)
                batch, _ = collect(env, model, ticks, RewardConfig.load(), tracker=tracker, hold_ticks=5)
                samples.append(batch)
            data, reference = samples
            for key in reference.keys() - {"obs"}:
                torch.testing.assert_close(data[key], reference[key])
            self.assertEqual(data["critic_bias"].shape, (4, 3))
            self.assertGreater((data["critic_bias"][:, 1] - data["critic_bias"][:, 0]).abs().max().item(), .1)
            torch.manual_seed(seed)
            with patch.object(cached.anchor.critic, "forward", side_effect=AssertionError), \
                    patch.object(cached.brain.critic, "forward", wraps=cached.brain.critic.forward) as forward:
                stats = cached.update(data, supervised=iter([logged] * 2))
                self.assertEqual(forward.call_count, 2)  # Only the separate logged minibatches.
            torch.manual_seed(seed)
            expected = full.update(reference, supervised=iter([logged] * 2))
            self.assertGreater(stats["supervised_loss"], 0.)
            np.testing.assert_allclose(list(stats.values()), list(expected.values()), atol=2e-6, rtol=2e-5)
            for head in ("brain", "value"):
                torch.testing.assert_close(getattr(cached, head).state_dict(), getattr(full, head).state_dict(),
                                           atol=2e-6, rtol=2e-5)
            with torch.no_grad():
                torch.testing.assert_close(cached.brain(*self.inputs)[0], self.brain(*self.inputs)[0], rtol=0, atol=0)
            if seed == 0:
                state = trackers[0].state_dict()
                self.assertIn("critic_bias", state["pending"])
                trackers[0] = TrackReturns(4)
                trackers[0].load_state_dict(state)

    def test_cached_rows_reject_missing_bias_and_stale_critic(self):
        learner = self.learner()
        data, _ = collect(Countdown(), learner, 1, RewardConfig.load())
        data.pop("critic_bias")
        with self.assertRaisesRegex(ValueError, "critic bias"):
            learner.update(data)
        with torch.no_grad():
            learner.brain.critic.out[-1].weight[0].add_(1.)
        with self.assertRaisesRegex(ValueError, "critic"):
            learner.validate_score_cache()
        learner.brain.critic.load_state_dict(learner.anchor.critic.state_dict())
        learner.brain.set_critic_tau(.2)
        with self.assertRaisesRegex(ValueError, "critic settings"):
            learner.validate_score_cache()

    def test_pending_observations_recover_the_starting_critic_bias(self):
        env, tracker = Countdown(), TrackReturns(4)
        reward = RewardConfig.load()
        collect(env, self.learner(cache=False), 2, reward, tracker=tracker, hold_ticks=5)
        saved = tracker.state_dict()
        inputs = _inputs(saved["pending"]["obs"], "cpu")
        cached = self.learner()
        with torch.no_grad():
            paths, _, pred = self.brain.forward_with_critic(*inputs)
        restored = TrackReturns(4)
        restored.load_state_dict(saved)
        data, _ = collect(env, cached, 3, reward, tracker=restored, hold_ticks=5)
        torch.testing.assert_close(data["critic_bias"], pred[..., 0] / .7)
        torch.testing.assert_close(cached.brain.candidate_paths(data["queries"]), paths)

    def test_full_update_respects_scope_and_anchor(self):
        logged = (self.obs, torch.ones(4, scene.FUTURE_STEPS, 2))
        for scope in ("decoder", "all"):
            learner = self.learner(scope=scope)
            data, _ = collect(Countdown(), learner, 1, RewardConfig.load())
            expected = self.brain(*self.inputs)[1]
            _, target = learner._anchor_targets(data, 4)
            torch.testing.assert_close(target, (expected / .53).log_softmax(-1))
            stats = learner.update(data, supervised=iter([logged] * 2))
            self.assertGreater(stats["anchor_kl"], 0.)
            self.assertGreater(stats["path_distance_m"], 0.)
            weight = learner.brain.critic.out[-1].weight
            self.assertEqual(weight.requires_grad, scope == "all")
            self.assertEqual(torch.equal(weight, self.brain.critic.out[-1].weight), scope == "decoder")
            torch.testing.assert_close(learner.anchor.state_dict(), self.brain.state_dict(), rtol=0, atol=0)

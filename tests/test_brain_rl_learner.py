"""Small synthetic regressions for replay policy optimization."""

import unittest

import numpy as np

from ado.brain import scene

try:
    import torch
    from ado.brain.model import Brain, INPUTS
    from ado.brain.rl.learner import Learner, PPOConfig, advantages
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class LearnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(180)
        self.obs = {name: torch.zeros((6, *shape), dtype=torch.bool if name.endswith("_mask") else torch.float32)
                    for name, (shape, _) in scene.ARRAYS.items()}
        self.obs["ego"][:, 0] = torch.arange(6)

    def learner(self, **kwargs):
        model = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=3, dropout=0.9, speed_dropout=0.8)
        return Learner(model, PPOConfig(**kwargs))

    def samples(self, learner):
        _, actions, logp, values = learner.act(self.obs)
        advantages = torch.tensor([-2., 0., 1., 4., -3., 0.25])
        return dict(obs=self.obs, actions=actions, logp=logp, values=values,
                    advantages=advantages, returns=values + advantages)

    def test_gae_terminal_horizon_and_invalid_trace(self):
        # Column 0 terminates, column 1 truncates at a valued endpoint,
        # and column 2 contains one invalid warmup tick followed by live data.
        rewards = torch.tensor([[1., 1., 1.], [2., 2., 99.], [6., 6., 6.]])
        values = torch.tensor([[1., 1., 1.], [2., 2., 2.], [4., 4., 4.]])
        next_values = torch.tensor([[2., 2., 2.], [0., 10., 4.], [0., 0., 0.]])
        boundaries = torch.tensor([[0, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        valid = torch.ones_like(boundaries)
        valid[1, 2] = False
        adv, returns = advantages(rewards, values, next_values, boundaries, valid, 0.5, 0.8)
        expected = torch.tensor([[1., 3., 1.], [0., 5., 0.], [2., 2., 2.]])
        torch.testing.assert_close(adv, expected)
        torch.testing.assert_close(returns, (expected + values).masked_fill(~valid, 0))

    def test_stochastic_and_greedy_use_same_paths_and_eval_mode(self):
        learner = self.learner(temperature=0.37)
        with torch.no_grad():
            paths, logits = learner.brain(*(self.obs[k] for k in INPUTS))
        chosen, action, logp, values = learner.act(self.obs)
        row = torch.arange(len(action))
        np.testing.assert_array_equal(chosen, paths[row, action].numpy())
        np.testing.assert_array_equal(learner.greedy(self.obs), paths[row, logits.argmax(-1)].numpy())
        torch.testing.assert_close(logp, (logits / 0.37).log_softmax(-1)[row, action])
        torch.testing.assert_close(values, learner.values(self.obs))
        self.assertFalse(values.requires_grad)

    def test_held_candidates_read_current_paths_and_consume_rng_only_for_new_choices(self):
        learner = self.learner(temperature=.7)
        held = np.array([2, -1, 0, -1, 1, 0], np.int64)
        new = torch.from_numpy(held < 0)
        with torch.no_grad():
            paths, logits = learner.brain(*(self.obs[k] for k in INPUTS))
        logp = (logits / .7).log_softmax(-1)
        torch.manual_seed(777)
        expected = torch.from_numpy(held.copy())
        expected[new] = torch.multinomial(logp[new].exp(), 1)[:, 0]
        end_rng = torch.get_rng_state()
        torch.manual_seed(777)
        chosen, action, likelihood, _ = learner.act(self.obs, held_actions=held)
        torch.testing.assert_close(end_rng, torch.get_rng_state())
        torch.testing.assert_close(action, expected)
        np.testing.assert_array_equal(chosen, paths[torch.arange(len(held)), expected].numpy())
        torch.testing.assert_close(likelihood, logp[torch.arange(len(held)), expected])
        learner.act(self.obs, held_actions=expected)
        torch.testing.assert_close(end_rng, torch.get_rng_state())

    def test_scope_controls_trainable_parameters_and_rates(self):
        for scope in ("score", "decoder", "all"):
            learner = self.learner(scope=scope, epochs=1, supervised_coef=.1)
            groups = learner.optimizer.param_groups
            rates = {id(p): group["lr"] for group in groups for p in group["params"]}
            before = {name: p.detach().clone() for name, p in learner.brain.named_parameters()}
            critic = learner.value[-1].weight.detach().clone()
            future = torch.ones(6, scene.FUTURE_STEPS, 2)
            learner.update(self.samples(learner), supervised=iter([(self.obs, future)]))
            changed = set()
            for name, param in learner.brain.named_parameters():
                top = name.split(".", 1)[0]
                decoder = top in ("score", "steps", "queries", "norm", "decoder")
                active = scope == "all" or (scope == "decoder" and decoder) or top == "score"
                self.assertEqual(active, param.requires_grad, name)
                self.assertEqual(active, id(param) in rates, name)
                if active:
                    self.assertEqual(rates[id(param)], learner.config.lr if decoder else learner.config.encoder_lr)
                if not torch.equal(param, before[name]):
                    self.assertTrue(active, name)
                    changed.add(top)
            self.assertIn("score", changed)
            self.assertEqual("steps" in changed, scope != "score")
            self.assertEqual("encoder" in changed, scope == "all")
            self.assertFalse(torch.equal(critic, learner.value[-1].weight))
            self.assertTrue(all(id(p) in rates for p in learner.value.parameters()))
            self.assertTrue(all(not p.requires_grad for p in learner.anchor.parameters()))

    def test_clipping_uses_pessimistic_surrogate_for_both_advantage_signs(self):
        learner = self.learner(scope="score", epochs=1, minibatch=6, clip=0.2)
        samples = self.samples(learner)
        # Ratios on either side of the clip interval, for good and bad actions.
        ratio = torch.tensor([1.5, 0.5, 1., 1.5, 0.5, 1.])
        samples["logp"] -= ratio.log()
        samples["advantages"] = torch.tensor([1., 1., 1., -1., -1., -1.])
        stats = learner.update(samples)
        self.assertAlmostEqual(stats["policy_loss"], -(1.2 + 0.5 + 1. - 1.5 - 0.8 - 1.) / 6, places=5)
        self.assertAlmostEqual(stats["clip_fraction"], 4 / 6, places=5)
        self.assertAlmostEqual(stats["value_loss"], (4. + 1. + 16. + 9. + 0.25**2) / 6, places=5)

    def test_anchor_metrics_zero_then_grow_and_reference_runs_once_per_row(self):
        learner = self.learner(scope="score", epochs=3, minibatch=2)
        samples = self.samples(learner)
        for group in learner.optimizer.param_groups:
            group["lr"] = 0.0
        seen = []
        handle = learner.anchor.register_forward_pre_hook(lambda m, inputs: seen.append(len(inputs[0])))
        baseline = learner.update(samples)
        self.assertEqual(seen, [2, 2, 2])
        self.assertEqual(baseline["path_distance_m"], 0.0)
        self.assertEqual(baseline["anchor_kl"], 0.0)
        self.assertGreater(baseline["choice_entropy"], 0.0)
        with torch.no_grad():
            learner.brain.steps[-1].bias.add_(1.0)
            learner.brain.score[-1].weight.mul_(-30.)
        samples["returns"].fill_(1.)
        moved = learner.update(samples)
        handle.remove()
        self.assertGreater(moved["path_distance_m"], 1.0)
        self.assertGreater(moved["anchor_kl"], 1e-6)
        self.assertIsNone(moved["explained_variance"])
        self.assertEqual(moved["supervised_loss"], 0)

    def test_supervised_update_reaches_waypoint_head(self):
        learner = self.learner(scope="decoder", supervised_coef=1., epochs=1, minibatch=6)
        samples = self.samples(learner)
        with self.assertRaisesRegex(ValueError, "supervised"):
            learner.update(samples)
        before = learner.brain.steps[-1].weight.detach().clone()
        encoder = learner.brain.kind.detach().clone()
        future = torch.full((6, scene.FUTURE_STEPS, 2), 7.0)
        stats = learner.update(samples, supervised=iter([(self.obs, future, None, None)]))
        self.assertGreater(stats["supervised_loss"], 0.)
        self.assertTrue(torch.isfinite(torch.tensor(list(stats.values()))).all())
        self.assertFalse(torch.equal(before, learner.brain.steps[-1].weight))
        torch.testing.assert_close(encoder, learner.brain.kind, rtol=0, atol=0)
        torch.testing.assert_close(before, learner.anchor.steps[-1].weight, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

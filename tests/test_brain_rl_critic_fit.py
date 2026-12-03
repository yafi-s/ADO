"""Frozen-planner fitting and held-out metrics on planted, candidate-specific contacts."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.model import Brain, INPUTS
    from ado.brain.replay.runner import _load_checkpoint
    from ado.brain.rl import critic_fit


def _obstacles(seed, n):
    """The left and right path fork. A box blocks one branch at the final station."""
    rng = np.random.default_rng(seed)
    data = {"obs_" + key: np.zeros((n, *shape), dtype=dtype) for key, (shape, dtype) in scene.ARRAYS.items()}
    side = np.where(np.arange(n) % 2 == 0, -1., 1.)
    cand = (np.arange(n) // 2) % 2
    contact = (cand == 1) == (side > 0)
    data["obs_agent_mask"][:, 0] = True
    data["obs_agents"][:, 0, 0] = 8 + rng.uniform(-.25, .25, n)
    data["obs_agents"][:, 0, 1] = 4 * side + rng.uniform(-.2, .2, n)
    data["obs_agents"][:, 0, 2] = 1.
    data["obs_agents"][:, 0, 6:9] = [2., 1., 1.]
    data["obs_route"][:, :, 0] = np.arange(1, scene.ROUTE_POINTS + 1) * 3
    data.update(seed=np.full(n, seed), cand=cand, contact=contact, ret=np.where(contact, -1., 1.),
                progress=np.where(contact, 2., 10.))
    return data


@unittest.skipIf(torch is None, "requires PyTorch")
class CriticFitTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)

    def planner(self):
        # Explicit geometry makes the contact labels independent of random network initialization.
        dim = 12
        brain = Brain(dim=dim, heads=2, modes=2, layers=1, decoder_layers=1, dropout=.5, speed_dropout=.5)
        with torch.no_grad():
            for param in brain.parameters():
                param.zero_()
            for module in brain.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    module.weight.fill_(1)
            brain.queries[0, 0] = 1.
            brain.queries[1, 1] = 1.
            brain.agents[0].weight[2, 1] = 25.
            brain.agents[0].weight[3, 1] = -25.
            brain.agents[-1].weight.copy_(torch.eye(dim))
            brain.steps[0].weight.copy_(torch.eye(dim))
            brain.steps[-1].bias[::2] = .2   # one metre forward per step
            scaled = torch.nn.functional.gelu(brain.norm(brain.queries))
            turn = .1 / (scaled[1, 1] - scaled[1, 0])
            brain.steps[-1].weight[1::2, 0] = -turn
            brain.steps[-1].weight[1::2, 1] = turn
        return brain

    def test_fit_frozen_planner_and_score_held_out_obstacles(self):
        brain = self.planner()
        before = {name: tensor.clone() for name, tensor in brain.state_dict().items()}
        parser = argparse.ArgumentParser()
        critic_fit.add_arguments(parser)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "chunk-00000.npz", **_obstacles(15, 65))
            np.savez(root / "chunk-00001.npz", **_obstacles(16, 64))
            held = _obstacles(17, 32)
            replay = root / "held.npz"
            np.savez(replay, **held)
            init, out = root / "base.pt", root / "fitted.pt"
            torch.save(dict(state=before, config=brain.config, pass_v2=True), init)
            args = parser.parse_args([str(root), str(replay), "--init", str(init), "--out", str(out), "--epochs", "16",
                                      "--lr", ".008", "--batch", "16", "--test-seeds", "17:18", "--tau", ".75"])
            def check_frozen(module, _inputs):
                self.assertFalse(module.training)

            # Watch both sources of stochastic planner features while the critic is fitting.
            for module in (brain.ego[0], brain.encoder[0].drop, brain.decoder[0].drop):
                module.register_forward_pre_hook(check_frozen)
            with patch.object(critic_fit, "_starting_planner", return_value=(brain, "raw", True)), redirect_stdout(io.StringIO()):
                report = critic_fit.run(args)
            self.assertFalse(any(p.grad is not None for key, p in brain.named_parameters() if not key.startswith("critic.")))
            restored, weights, lane = _load_checkpoint(out, None)
            self.assertEqual((weights, lane), ("raw", True))
            self.assertEqual(restored.config["critic"], {"tau": .75, "layers": 2})
            self.assertEqual(torch.load(out, weights_only=True)["metrics"]["critic_fit"], report)
            for key, tensor in before.items():
                self.assertTrue(torch.equal(restored.state_dict()[key], tensor), key)
            self.assertEqual((report["training_examples"], report["training_seeds"]), (129, [15, 16]))
            self.assertEqual((report["held_out_examples"], report["held_out_seeds"]), (32, [17]))
            self.assertEqual(len(report["passes"]), 16)
            scores = report["passes"][-1]["held_out"]
            self.assertEqual((scores["examples"], scores["contacts"]), (32, 16))
            self.assertGreater(scores["return_r2"], .8)
            self.assertGreater(scores["contact_auc"], .95)
            self.assertAlmostEqual(scores["mean_observed_return"], 0.)
            self.assertAlmostEqual(scores["mean_predicted_return"], 0., delta=.3)
            inputs = tuple(torch.as_tensor(held["obs_" + k]).to(torch.bool if k.endswith("_mask") else torch.float32)
                           for k in INPUTS)
            with torch.no_grad():
                paths, plain, predictions = restored.eval().forward_with_critic(*inputs)
                _, scored = restored(*inputs)
            target_y = torch.tensor([-4., 4.]).expand(len(held["cand"]), -1)
            torch.testing.assert_close(paths[:, :, -1, 1], target_y)
            torch.testing.assert_close(scored, plain + predictions[..., 0] / .75)
            safe = torch.as_tensor((held["obs_agents"][:, 0, 1] < 0).astype(np.int64))
            self.assertTrue(torch.equal(scored.argmax(1), safe))

    def test_authoritative_targets_and_legacy_bootstrap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _obstacles(20, 8)
            data["boot"] = np.full(8, 12., dtype=np.float32)
            np.savez(root / "old.npz", **data)
            np.savez(root / "new.npz", **data, target=data["ret"] + 1)
            examples = critic_fit.Examples([root / "old.npz", root / "new.npz"], 2, .5, True)
            np.testing.assert_allclose(examples.labels["target"][:8], data["ret"] + 6)
            np.testing.assert_allclose(examples.labels["target"][8:], data["ret"] + 1)
            np.testing.assert_allclose(examples.labels["ret"], np.tile(data["ret"], 2))
            native = json.dumps(dict(schema="ado-kept-examples-1", pass_v2=True, modes=2))
            np.savez(root / "incomplete.npz", **data, metadata=native)
            with self.assertRaisesRegex(ValueError, "final target"):
                critic_fit.Examples([root / "incomplete.npz"], 2, 0, True)
            data["seed"][0] = 12
            np.savez(root / "reserved.npz", **data)
            with self.assertRaisesRegex(ValueError, "13 and above"):
                critic_fit.Examples([root / "reserved.npz"], 2, 0, True)

    def test_one_partial_batch_and_no_held_out_examples(self):
        parser = argparse.ArgumentParser()
        critic_fit.add_arguments(parser)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = self.planner()
            torch.save(dict(state=brain.state_dict(), config=brain.config, pass_v2=False), root / "start.pt")
            np.savez(root / "train.npz", **_obstacles(13, 1))
            args = parser.parse_args([str(root / "train.npz"), "--init", str(root / "start.pt"), "--out", str(root),
                                      "--batch", "32", "--epochs", "1"])
            with redirect_stdout(io.StringIO()):
                report = critic_fit.run(args)
            self.assertEqual(report["training_examples"], 1)
            self.assertEqual(report["passes"][0]["held_out"]["examples"], 0)
            self.assertIsNone(report["passes"][0]["held_out"]["mean_observed_return"])
            fitted, _, lane = _load_checkpoint(root / "critic.pt", None)
            self.assertFalse(lane)
            self.assertGreater(fitted.critic.out[-1].weight.abs().sum().item(), 0.)
            args.test_seeds = (20, 20)
            with self.assertRaisesRegex(ValueError, "held-out seeds have no examples"):
                critic_fit.run(args)

    def test_auc_ties_and_undefined_metrics(self):
        metrics = critic_fit.held_out_metrics(np.array([1, 2, 3]), np.array([0, 0, 1]),
                                              np.array([1, 2, 3]), [0, 1, 1], np.zeros(3))
        self.assertEqual((metrics["contact_auc"], metrics["return_r2"]), (.75, 1.))
        self.assertEqual((metrics["mean_predicted_return"], metrics["mean_observed_return"]), (2., 0.))
        for n in (0, 3):
            values = np.zeros(n)
            metrics = critic_fit.held_out_metrics(values, values, values, values, values)
            self.assertEqual((metrics["examples"], metrics["noncontacts"]), (n, n))
            self.assertIsNone(metrics["contact_auc"])
            self.assertIsNone(metrics["return_r2"])
            self.assertEqual(metrics["mean_predicted_return"], 0. if n else None)

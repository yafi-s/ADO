"""Candidate critic training outputs, checkpoint compatibility and deployed planner scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain import scene

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.model import Brain, INPUTS, POSITION, add_critic
    from ado.brain.replay.runner import _load_checkpoint

try:
    import onnx
    import onnxruntime
except ImportError:
    onnx = None


@unittest.skipIf(torch is None, "requires PyTorch")
class CandidateCriticTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(29)
        self.options = dict(dim=8, heads=2, layers=1, decoder_layers=1, modes=4, dropout=0.0)
        self.brain = Brain(**self.options).eval()
        self.inputs = tuple(
            (torch.rand(4, *scene.ARRAYS[name][0]) > 0.5 if name.endswith("_mask")
             else torch.randn(4, *scene.ARRAYS[name][0])) for name in INPUTS)

    def test_plain_planner_and_zero_projection(self):
        plain = self.brain
        self.assertIsNone(plain.critic)
        self.assertEqual(plain.config, dict(self.options, scene=scene.VERSION))
        before = {name: p.clone() for name, p in plain.state_dict().items()}
        self.assertFalse(any(name.startswith("critic.") for name in before))
        with torch.no_grad():
            expected = plain.forward_with_features(*self.inputs)
        self.assertIs(add_critic(plain), plain)
        self.assertFalse(plain.critic.training)
        self.assertEqual(plain.config["critic"], dict(layers=2, tau=1.0))
        for name, weight in before.items():
            self.assertTrue(torch.equal(plain.state_dict()[name], weight))
        for a, b in zip(plain.forward_with_features(*self.inputs), expected):
            self.assertTrue(torch.equal(a, b))
        paths, raw, pred = plain.forward_with_critic(*self.inputs)
        self.assertTrue(torch.equal(paths, expected[0]))
        self.assertTrue(torch.equal(raw, expected[1]))
        self.assertEqual(pred.shape, (4, 4, 3))
        self.assertEqual(pred.count_nonzero().item(), 0)
        # At the very first step each output can already learn candidate-specific weights.
        pred[:, 0].sum().backward()
        grads = plain.critic.out[-1].weight.grad
        self.assertTrue((grads.abs().sum(1) > 0).all())

    def test_scores_match_critic_with_scaled_path_and_masked_scene(self):
        brain = add_critic(self.brain, layers=1, tau=0.25)
        critic = brain.critic
        with torch.no_grad():
            critic.out[-1].reset_parameters()
            tokens, mask, q = brain.scene_features(*self.inputs)
            paths, raw, pred = brain.forward_with_critic(*self.inputs)
            x = q + critic.path(paths.flatten(2) / POSITION)
            block = critic.blocks[0]
            y = block.norm1(x)
            x = x + block.attend(y, y)
            x = x + block.look(block.norm2(x), tokens, mask)
            x = x + block.mlp(block.norm3(x))
            self.assertTrue(torch.equal(pred, critic.out(critic.norm(x))))
            self.assertGreater(pred[..., 0].std(dim=1).max().item(), 0)
            self.assertTrue(torch.equal(raw, brain.score(q).squeeze(-1)))
            for tau in (0.25, 2.0):
                brain.set_critic_tau(tau)
                actual_paths, scores = brain(*self.inputs)
                self.assertTrue(torch.equal(actual_paths, paths))
                self.assertTrue(torch.equal(scores, raw + pred[..., 0] / tau))
            for invalid in (0, -1, float("nan"), float("inf")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    brain.set_critic_tau(invalid)
            self.assertEqual(brain.config["critic"]["tau"], 2.0)

    @unittest.skipIf(onnx is None, "requires ONNX and ONNX Runtime")
    def test_checkpoint_and_dynamic_onnx_round_trip(self):
        from ado.brain.train import export
        brain = add_critic(self.brain, layers=1, tau=0.5)
        with torch.no_grad():
            brain.critic.out[-1].reset_parameters()
        with TemporaryDirectory() as directory:
            ckpt = Path(directory) / "checkpoint.pt"
            onnx_path = Path(directory) / "brain.onnx"
            torch.save(dict(config=brain.config, state=brain.state_dict(), pass_v2=True), ckpt)
            loaded, _, lane = _load_checkpoint(ckpt, None)
            self.assertTrue(lane)
            self.assertEqual(loaded.config, brain.config)
            self.assertEqual(set(loaded.state_dict()), set(brain.state_dict()))
            sample = {name: x[:1] for name, x in zip(INPUTS, self.inputs)}
            self.assertLess(export(loaded, onnx_path, sample, pass_v2=lane, threads=1), 1e-4)
            self.assertEqual(onnx.load(onnx_path).opset_import[0].version, 17)
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = onnxruntime.InferenceSession(str(onnx_path), sess_options=options,
                                                   providers=["CPUExecutionProvider"])
            self.assertEqual(tuple(t.name for t in session.get_inputs()), INPUTS)
            self.assertEqual(tuple(t.name for t in session.get_outputs()), ("paths", "logits"))
            for tensor in (*session.get_inputs(), *session.get_outputs()):
                self.assertEqual(tensor.shape[0], "batch")
            metadata = session.get_modelmeta().custom_metadata_map
            self.assertEqual(metadata["scene"], scene.VERSION)
            self.assertEqual(metadata["pass_v2"], "1")
            self.assertEqual(json.loads(metadata["config"]), brain.config)
            for batch in (1, 4):
                inputs = tuple(x[:batch] for x in self.inputs)
                paths, scores = session.run(None, {name: x.numpy() for name, x in zip(INPUTS, inputs)})
                with torch.no_grad():
                    expected = brain(*inputs)
                    for original, restored in zip(expected, loaded.eval()(*inputs)):
                        self.assertTrue(torch.equal(original, restored))
                np.testing.assert_allclose(paths, expected[0].numpy(), atol=1e-4, rtol=1e-5)
                np.testing.assert_allclose(scores, expected[1].numpy(), atol=1e-5, rtol=1e-5)

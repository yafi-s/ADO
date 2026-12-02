"""Synthetic checks for masking measured speed during planner training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ado.brain import scene

try:
    import torch
    from ado.brain import model
except ImportError:
    torch = None

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    ort = None


SMALL = dict(dim=16, layers=1, decoder_layers=1, dropout=0)


def _inputs(count):
    rng = np.random.default_rng(12)
    inputs = {}
    for name, (shape, dtype) in scene.ARRAYS.items():
        values = rng.normal(size=(count, *shape))
        inputs[name] = torch.from_numpy(values > 0 if dtype == np.bool_ else values.astype(np.float32))
    inputs["ego"] = torch.tensor([scene.ego_features(3.0 * i, 12.0 if i % 2 else None).tolist()
                                  for i in range(count)])
    return inputs


def _baseline_v2():
    # Recreate the original projection and initialization independently of the masking implementation.
    class OriginalEgo(torch.nn.Linear):
        def forward(self, ego):
            speed = torch.nn.functional.linear(ego[:, :1].contiguous() / model.SPEED,
                                               self.weight[:, :1].contiguous(), self.bias)
            limit = torch.cat([ego[:, 1:2] / 30.0, ego[:, 2:3]], dim=1)
            return speed + torch.nn.functional.linear(limit, self.weight[:, 1:].contiguous())

    with patch.object(model, "_EgoInput", lambda inputs, dim, **_: OriginalEgo(inputs, dim)):
        return model.Brain(**SMALL)


@unittest.skipIf(torch is None, "requires PyTorch")
class SpeedDropout(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_per_sample_mask_preserves_stops_limits_flags_and_input(self):
        ego_layer = model._EgoInput(3, 3)
        with torch.no_grad():
            ego_layer.weight.copy_(torch.eye(3))
            ego_layer.bias.zero_()
        ego = torch.tensor([[0.0, 0.0, 0.0], [9.0, 14.0, 1.0]] * 512, requires_grad=True)
        before = ego.detach().clone()
        expected = ego_layer.eval()(ego).detach()
        torch.testing.assert_close(ego_layer.train()(ego), expected, rtol=0, atol=0)
        self.assertEqual((expected[:, 0] < 0).sum().item(), 0)
        ego_layer.speed_dropout = 0.5
        torch.manual_seed(21)
        encoded = ego_layer(ego)
        missing = encoded[:, 0] < 0
        self.assertAlmostEqual(missing.float().mean().item(), 0.5, delta=0.06)
        for stopped in (True, False):
            rows = (ego[:, 0] == 0) == stopped
            self.assertTrue(missing[rows].any() and (~missing[rows]).any())
        torch.testing.assert_close(encoded[~missing], expected[~missing], rtol=0, atol=0)
        torch.testing.assert_close(encoded[:, 1:], expected[:, 1:], rtol=0, atol=0)
        self.assertEqual(encoded[missing, 0].unique().numel(), 1)
        encoded.sum().backward()
        self.assertTrue((ego.grad[missing, 0] == 0).all())
        self.assertTrue((ego.grad[~missing, 0] > 0).all())
        torch.testing.assert_close(ego, before, rtol=0, atol=0)

    def test_seeded_initialization_and_strict_v1_v2_checkpoint_parity(self):
        torch.manual_seed(9)
        baseline = _baseline_v2()
        init_rng = torch.get_rng_state()
        inputs = _inputs(3)
        for p in (0.0, 1.0):
            with self.subTest(p=p), torch.no_grad():
                torch.manual_seed(9)
                current = model.Brain(**SMALL, speed_dropout=p)
                torch.testing.assert_close(torch.get_rng_state(), init_rng)
                self.assertEqual(current.state_dict().keys(), baseline.state_dict().keys())
                for key, weight in baseline.state_dict().items():
                    torch.testing.assert_close(current.state_dict()[key], weight, rtol=0, atol=0)
                current.load_state_dict(baseline.state_dict(), strict=True)
                current.train(p == 0)
                expected = baseline(**inputs)
                rng = torch.get_rng_state()
                for actual, original in zip(current(**inputs), expected):
                    torch.testing.assert_close(actual, original, rtol=0, atol=0)
                torch.testing.assert_close(torch.get_rng_state(), rng)

        with torch.no_grad():
            baseline.ego[0] = torch.nn.Linear(1, SMALL["dim"])
            baseline.ego.register_forward_pre_hook(lambda _, args: (args[0][:, :1].contiguous() / model.SPEED,))
            current.load_state_dict(baseline.state_dict(), strict=True)
            for actual, original in zip(current.eval()(**inputs), baseline(**inputs)):
                torch.testing.assert_close(actual, original, rtol=0, atol=0)

    def test_all_masked_ignores_speed_in_training_and_uses_it_in_eval(self):
        layer = model._EgoInput(3, 8, speed_dropout=1)
        ego = torch.tensor([[0.0, 12.0, 1.0], [15.0, 12.0, 1.0]])
        masked = layer(ego)
        torch.testing.assert_close(masked[0], masked[1], rtol=0, atol=0)
        normal = layer.eval()(ego)
        self.assertFalse(torch.equal(normal[0], normal[1]))
        for p in (-0.1, 1.1, float("nan")):
            with self.subTest(p=p), self.assertRaises(ValueError):
                model.Brain(**SMALL, speed_dropout=p)

    @unittest.skipIf(ort is None, "requires ONNX and ONNX Runtime")
    def test_cpu_export_keeps_graph_contract_and_outputs_for_dynamic_batches(self):
        from ado.brain.train import export
        torch.manual_seed(7)
        baseline = _baseline_v2()
        current = model.Brain(**SMALL, speed_dropout=0.65)
        current.load_state_dict(baseline.state_dict(), strict=True)
        inputs = _inputs(5)
        example = {name: value[:1] for name, value in inputs.items()}
        # Keep the actual CPU sessions small, including the verification inside the exporter.
        create_session = ort.InferenceSession
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            sessions = []
            for label, network in (("baseline", baseline), ("masked", current)):
                path = Path(folder) / (label + ".onnx")
                with patch.object(ort, "InferenceSession", side_effect=lambda *a, **kw:
                                  create_session(*a, sess_options=options, **kw)):
                    self.assertLess(export(network, path, example), 1e-4)
                self.assertFalse(any(node.op_type.startswith("Random") or node.op_type == "Dropout"
                                     for node in onnx.load(path).graph.node))
                sessions.append(create_session(str(path), options, providers=["CPUExecutionProvider"]))
            for session in sessions:
                self.assertEqual([i.name for i in session.get_inputs()], list(model.INPUTS))
                for i in session.get_inputs():
                    self.assertEqual(i.shape, ["batch", *scene.ARRAYS[i.name][0]])
                self.assertEqual([o.name for o in session.get_outputs()], ["paths", "logits"])
            for count in (1, 5):
                batch = {name: value[:count] for name, value in inputs.items()}
                feed = {name: value.numpy() for name, value in batch.items()}
                original, actual = (s.run(None, feed) for s in sessions)
                with torch.no_grad():
                    eager = baseline.eval()(**batch)
                self.assertEqual(actual[0].shape, (count, model.MODES, scene.FUTURE_STEPS, 2))
                self.assertEqual(actual[1].shape, (count, model.MODES))
                for got, before, reference in zip(actual, original, eager):
                    np.testing.assert_array_equal(got, before)
                    np.testing.assert_allclose(got, reference.numpy(), rtol=1e-5, atol=1e-4)

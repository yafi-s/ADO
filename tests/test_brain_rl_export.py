"""Keep training-only features outside the two-output planner export."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain import scene
from ado.brain.runtime import Planner

try:
    import onnx
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.model import Brain, POSITION, STEP_SCALE
    from ado.brain.train import export


PLANNER_INPUTS = ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")
PLANNER_OUTPUTS = ("paths", "logits")


if torch is not None:
    class OriginalForwardBrain(Brain):
        """The planner forward pass before the training feature output was added."""

        def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
            batch = ego.shape[0]
            tokens = torch.cat([
                (self.ego(ego) + self.kind[0])[:, None],
                (self.route(route.reshape(batch, -1) / POSITION) + self.kind[1])[:, None],
                self.agents(agents / self.agent_scale) + self.kind[2],
                self.lanes(lanes.reshape(batch, scene.LANES, -1) / POSITION) + self.kind[3],
                self.controls(controls / self.control_scale) + self.kind[4],
            ], dim=1)
            always = torch.ones_like(agent_mask[:, :2])
            mask = torch.cat([always, agent_mask, lane_mask, control_mask], dim=1)
            for block in self.encoder:
                tokens = block(tokens, mask)
            queries = self.queries[None].expand(batch, -1, -1)
            for block in self.decoder:
                queries = block(queries, None, tokens, mask)
            queries = self.norm(queries)
            steps = self.steps(queries).reshape(batch, -1, scene.FUTURE_STEPS, 2) * STEP_SCALE
            return steps.cumsum(dim=2), self.score(queries).squeeze(-1)


@unittest.skipIf(torch is None or not find_spec("onnxruntime"), "requires PyTorch, ONNX and ONNX Runtime")
class BrainRLExportTests(unittest.TestCase):
    def test_current_brain_preserves_original_planner_export(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(49)
            original = OriginalForwardBrain(dim=8, heads=2, layers=1, decoder_layers=1).eval()

        rng = np.random.default_rng(491)
        observations = {
            name: (rng.random((4, *shape)) > 0.55 if name.endswith("_mask") else
                   rng.normal(size=(4, *shape)).astype(np.float32))
            for name, (shape, _) in scene.ARRAYS.items() if name in PLANNER_INPUTS
        }
        example = {name: torch.from_numpy(value[:1]) for name, value in observations.items()}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            checkpoint_path = folder / "checkpoint.pt"
            torch.save({"state": original.state_dict(), "config": original.config}, checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            config = dict(checkpoint["config"])
            self.assertEqual(config.pop("scene"), scene.VERSION)
            with torch.random.fork_rng(devices=[]):
                current = Brain(**config).eval()
            current.load_state_dict(checkpoint["state"], strict=True)

            original_path, current_path = folder / "original.onnx", folder / "current.onnx"
            self.assertLess(export(original, original_path, example, pass_v2=True, threads=1), 1e-4)
            self.assertLess(export(current, current_path, example, pass_v2=True, threads=1), 1e-4)
            self.assertEqual(onnx.load(current_path).opset_import[0].version, 17)

            original_planner = Planner(original_path, threads=1)
            current_planner = Planner(current_path, threads=1)
            session = current_planner.session
            inputs, outputs = session.get_inputs(), session.get_outputs()
            self.assertEqual(tuple(tensor.name for tensor in inputs), PLANNER_INPUTS)
            self.assertEqual(tuple(tensor.name for tensor in outputs), PLANNER_OUTPUTS)
            for tensor in (*inputs, *outputs):
                with self.subTest(tensor=tensor.name):
                    self.assertEqual(tensor.shape[0], "batch")
                    kind = "bool" if tensor.name.endswith("_mask") else "float"
                    self.assertEqual(tensor.type, f"tensor({kind})")
            for tensor in inputs:
                self.assertEqual(tuple(tensor.shape[1:]), observations[tensor.name].shape[1:])
            self.assertEqual([tensor.shape for tensor in outputs],
                             [tensor.shape for tensor in original_planner.session.get_outputs()])
            metadata = session.get_modelmeta().custom_metadata_map
            self.assertEqual(metadata, original_planner.session.get_modelmeta().custom_metadata_map)
            self.assertEqual(metadata["scene"], scene.VERSION)
            self.assertEqual(json.loads(metadata["config"]), checkpoint["config"])
            self.assertTrue(current_planner.pass_v2)

            for batch in (1, 4):
                with self.subTest(batch=batch):
                    feed = {name: value[:batch] for name, value in observations.items()}
                    expected = original_planner.session.run(list(PLANNER_OUTPUTS), feed)
                    actual = session.run(list(PLANNER_OUTPUTS), feed)
                    self.assertEqual(actual[0].shape, (batch, config["modes"], scene.FUTURE_STEPS, 2))
                    self.assertEqual(actual[1].shape, (batch, config["modes"]))
                    for original_result, current_result in zip(expected, actual):
                        np.testing.assert_array_equal(current_result, original_result)
                    with torch.no_grad():
                        paths, logits, features = current.forward_with_features(
                            *(torch.from_numpy(feed[name]) for name in PLANNER_INPUTS)
                        )
                    np.testing.assert_allclose(actual[0], paths.numpy(), atol=1e-4, rtol=1e-5)
                    np.testing.assert_allclose(actual[1], logits.numpy(), atol=1e-4, rtol=1e-5)
                    self.assertEqual(features.shape, (batch, config["modes"], config["dim"]))

            sample = {name: value[-1] for name, value in observations.items()}
            expected_paths, expected_weights = original_planner.plan(sample)
            paths, weights = current_planner.plan(sample)
            np.testing.assert_array_equal(paths, expected_paths)
            np.testing.assert_array_equal(weights, expected_weights)

"""Exercise the trainer on tiny synthetic shards, including its default optimizer step."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import model, train


ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(dim=8, heads=2, layers=1, decoder_layers=1, modes=3)
SEED = 21


def road(count, speed):
    data = {key: np.zeros((count, *shape), dtype=dtype) for key, (shape, dtype) in scene.ARRAYS.items()}
    data["ego"][:, 0] = speed
    data["ego"][:, 1:] = (12.0, 1.0)
    data["route"][..., 0] = scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1)
    data["lane_mask"][:, 0] = True
    data["lanes"][:, 0, :, 0] = np.linspace(-20, 60, scene.LANE_POINTS)
    data["agent_mask"][:, 0] = True
    data["agents"][:, 0] = [-2.5, 0, 1, 0, 0, 0, 4.6, 2.0, 1, 0, 0]
    data["future"] = np.zeros((count, *scene.FUTURE[0]), dtype=scene.FUTURE[1])
    data["future"][..., 0] = speed * scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    return data


def tensors(data):
    return {key: torch.from_numpy(value) for key, value in data.items()}


def original_loss(paths, logits, future):
    distance = ((paths - future[:, None]) ** 2).sum(-1).add(1e-6).sqrt().mean(-1)
    best = distance.argmin(1)
    regression = torch.nn.functional.smooth_l1_loss(paths[torch.arange(len(paths)), best], future, beta=0.5)
    classification = torch.nn.functional.cross_entropy(logits, best)
    return regression + 0.5 * classification, regression.detach(), classification.detach()


def original_ego_projection(layer, ego):
    linear = torch.nn.functional.linear
    speed = linear(ego[:, :1].contiguous() / 15.0, layer.weight[:, :1].contiguous(), layer.bias)
    limit = torch.cat([ego[:, 1:2] / 30.0, ego[:, 2:3]], dim=1)
    return speed + linear(limit, layer.weight[:, 1:].contiguous())


@unittest.skipIf(torch is None, "requires PyTorch")
class TrainingObjective(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        self.out = self.data / "run"
        self.training = road(5, 8)
        self.training["agents"][0, 0, 0] = 12      # one logged path hits the stationary car
        self.training["future"][1:3, :, 1] = 6     # two logged paths leave the lane
        self.selection = road(3, 6)
        self.held = road(2, 10)
        for name, shard in (("train-0", self.training), ("val-0", self.selection), ("val-1", self.held)):
            np.savez(self.data / (name + ".npz"), **shard)

    def run_trainer(self, batch, *options):
        # ONNX graph parity has its own test. The trainer still writes its real checkpoint and report.
        def stub_export(network, target, example):
            self.assertFalse(network.training)
            target.write_bytes(b"export stub")
            return 0.0

        argv = ["--data", str(self.data), "--out", str(self.out), "--epochs", "1", "--device", "cpu",
                "--batch", str(batch), "--seed", str(SEED)]
        for name, value in SMALL.items():
            argv.extend(["--" + name.replace("_", "-"), str(value)])
        with patch.object(train, "export", side_effect=stub_export), redirect_stdout(StringIO()):
            self.assertEqual(train.main(argv + list(options)), 0)
        return json.loads((self.out / "metrics.json").read_text(encoding="utf8"))

    def test_default_training_matches_original_one_step_and_scoring(self):
        # Freeze the old speed projection, loss, parameter groups, first scheduled rate and clip.
        torch.manual_seed(SEED)
        reference = model.Brain(**SMALL)
        first = reference.ego[0].weight
        optimizer = torch.optim.AdamW([dict(params=[p for p in reference.parameters() if p is not first]),
                                       dict(params=[first], weight_decay=0.0)], lr=1e-6, weight_decay=0.01)
        data = tensors(self.training)
        order = torch.randperm(len(data["ego"]))
        inputs, future = train.perturb(train.inputs_at(data, order), data["future"][order])
        inputs = train.drop_limits(inputs, 0.15)
        with patch.object(model._EgoInput, "forward", original_ego_projection):
            paths, scores = reference(**inputs)
            expected = original_loss(paths, scores, future)
            actual = model.planning_loss(paths, scores, future)
            for result, original in zip(actual, expected, strict=True):
                torch.testing.assert_close(result, original, rtol=0, atol=0)
            expected[0].backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            optimizer.step()
            reference.eval()
            selection, held = tensors(self.selection), tensors(self.held)
            with torch.no_grad():
                expected_paths, expected_scores = reference(**train.inputs_at(held, slice(None)))
                val_top, val_all = train.predict(reference, selection)
                validation = train.evaluate(reference, held)
                probe = train.obstacle_probe(reference, held)
        rng_after_step = torch.get_rng_state()
        report = self.run_trainer(5)
        torch.testing.assert_close(torch.get_rng_state(), rng_after_step, rtol=0, atol=0)
        checkpoint = torch.load(self.out / "checkpoint.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["state"].keys(), reference.state_dict().keys())
        for key, weight in reference.state_dict().items():
            torch.testing.assert_close(checkpoint["state"][key], weight, rtol=0, atol=0, msg=key)
        current = model.Brain(**SMALL)
        current.load_state_dict(checkpoint["state"])
        with torch.no_grad():
            paths, scores = current.eval()(**train.inputs_at(held, slice(None)))
        torch.testing.assert_close(paths, expected_paths, rtol=0, atol=0)
        torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
        self.assertEqual(report["steps"], 1)
        epoch, = report["history"]
        self.assertEqual(epoch["loss"], expected[0].item())
        self.assertEqual(epoch["imitation_loss"], epoch["loss"])
        self.assertEqual(epoch["val_ade"], train._ade(val_top, selection["future"]).mean().item())
        val_min_ade = train._ade(val_all, selection["future"][:, None]).amin(1).mean().item()
        self.assertEqual(epoch["val_min_ade"], val_min_ade)
        self.assertEqual(report["validation"],
                         dict(validation, obstacle_probe=probe, scored_on_separate_shards=True))
        self.assertEqual(epoch["samples"], len(self.training["ego"]))
        for term in ("collision", "offroad"):
            self.assertEqual(epoch[term + "_loss"], 0)
            self.assertIsNone(epoch[term + "_masked_fraction"])

    def test_enabled_objective_reports_row_weighted_terms_and_masks_speed_only_in_training(self):
        batches = []
        phases = set()
        project = model._EgoInput.forward
        objective = model.planning_loss

        def observe_projection(layer, ego):
            output = project(layer, ego)
            phases.add(layer.training)
            with torch.no_grad():
                measured = original_ego_projection(layer, ego)
                if layer.training:
                    self.assertFalse(torch.equal(measured, output))
                else:
                    torch.testing.assert_close(output, measured, rtol=0, atol=0)
            return output

        def observe_objective(paths, logits, future, *args, **kwargs):
            self.assertEqual((kwargs["collision_weight"], kwargs["offroad_weight"], kwargs["aux_all_modes"]),
                             (0.7, 0.4, 0.2))
            result = objective(paths, logits, future, *args, **kwargs)
            metrics = kwargs["metrics"]
            batches.append((len(paths), {name: float(value) for name, value in metrics.items()}))
            base = original_loss(paths, logits, future)[0]
            torch.testing.assert_close(metrics["imitation_loss"], base, rtol=0, atol=0)
            combined = base + 0.7 * metrics["collision_loss"] + 0.4 * metrics["offroad_loss"]
            torch.testing.assert_close(result[0], combined)
            return result

        with (patch.object(train, "planning_loss", observe_objective),
              patch.object(model._EgoInput, "forward", observe_projection)):
            report = self.run_trainer(3, "--no-augment", "--collision-weight", "0.7", "--offroad-weight", "0.4",
                                      "--aux-all-modes", "0.2", "--speed-dropout", "1")
        self.assertEqual(phases, {True, False})
        self.assertEqual([rows for rows, _ in batches], [3, 2])
        self.assertEqual(report["config"]["speed_dropout"], 1.0)
        for name, value in (("collision_weight", 0.7), ("offroad_weight", 0.4),
                            ("aux_all_modes", 0.2), ("speed_dropout", 1.0)):
            self.assertEqual(report["arguments"][name], value)
        self.assertEqual(report["steps"], 2)
        epoch, = report["history"]
        self.assertEqual(epoch["samples"], 5)
        expected_imitation = sum(rows * metrics["imitation_loss"] for rows, metrics in batches) / 5
        self.assertAlmostEqual(epoch["imitation_loss"], expected_imitation, places=6)
        for term, masked in (("collision", 1), ("offroad", 2)):
            value = sum(rows * metrics[term + "_loss"] for rows, metrics in batches) / 5
            self.assertGreater(value, 0)
            self.assertAlmostEqual(epoch[term + "_loss"], value, places=6)
            self.assertEqual(sum(metrics[term + "_masked"] for _, metrics in batches), masked)
            self.assertEqual(epoch[term + "_masked_fraction"], masked / 5)

"""Synthetic regression tests for held-out hold scoring and closed-loop checkpoint gates."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from ado.brain import scene


def _data():
    arrays = {name: torch.zeros((6, *shape), dtype=torch.bool if name.endswith("mask") else torch.float32)
              for name, (shape, _) in scene.ARRAYS.items()}
    arrays["future"] = torch.zeros(6, scene.FUTURE_STEPS, 2)
    arrays["route"][:, :, 0] = scene.ROUTE_SPACING * torch.arange(1, scene.ROUTE_POINTS + 1)
    arrays["ego"][:, 1] = torch.arange(6)
    arrays["ego"][5, 0] = .5                     # outside the ego-speed boundary
    arrays["future"][4, 1:, 0] = .5              # outside the logged-travel boundary
    arrays["future"][0, :, 0] = 1.               # inter-waypoint travel zero despite first point far from origin
    arrays["agents"][:3, 0, [0, 2, 8]] = torch.tensor([8., 1., 1.])
    arrays["agents"][2, 0, 4] = .5               # moving, so does not take precedence over walker
    arrays["agents"][:3, 1, [0, 2, 9]] = torch.tensor([6., 1., 1.])
    arrays["agent_mask"][:3, :2] = True
    arrays["controls"][:, 0, [0, 3, 6]] = torch.tensor([10., 1., 1.])
    arrays["control_mask"][0, 0] = True
    return arrays


def _script(inputs):
    ids = inputs["ego"][:, 1].long()
    candidates = torch.zeros(6, 2, scene.FUTURE_STEPS, 2)
    candidates[0, 1, :, 0] = .5                  # exact threshold including first step
    candidates[1, 1, 1:, 0] = -.1
    candidates[2, 1, 1:, 0] = .3
    candidates[3, :, 1:, 0] = .6
    return candidates[ids], torch.tensor([0., 1.]).expand(len(ids), -1)


@unittest.skipIf(torch is None, "requires PyTorch")
class PlannerProbes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hold_metrics_and_exclusive_cues(self):
        from ado.brain.planner_probes import hold_probe
        data = _data()
        report = hold_probe(_script, data, batch_size=2)
        self.assertEqual(report, hold_probe(_script, data, batch_size=5))
        self.assertEqual(report["scanned_rows"], 6)
        overall = report["overall"]
        self.assertEqual(overall["samples"], 4)
        self.assertEqual(overall["chosen_true_stand_rate"], .5)
        self.assertEqual(overall["any_mode_true_stand_rate"], .75)
        self.assertEqual(overall["chosen_backward_rate"], .25)
        self.assertAlmostEqual(overall["median_command_mps"], .4)
        for group in report["by_cue"].values():
            self.assertEqual(group["samples"], 1)
        self.assertEqual(report["by_cue"]["red_yellow"]["chosen_true_stand_count"], 0)
        self.assertEqual(report["by_cue"]["standing_vehicle"]["chosen_backward_count"], 1)
        self.assertAlmostEqual(report["by_cue"]["walker"]["median_command_mps"], .6)
        self.assertEqual(report["by_cue"]["nothing"]["any_mode_true_stand_count"], 0)

    def test_batch_predictions_must_be_finite(self):
        from ado.brain.planner_probes import hold_probe

        def invalid(inputs):
            paths, scores = _script(inputs)
            paths[0, 0, 0] = torch.nan
            return paths, scores
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            hold_probe(invalid, _data())

    def test_failure_is_limited_to_the_probe_that_saw_nonfinite_predictions(self):
        from ado.brain import planner_probes as probes
        data = _data()

        def predictor(inputs):
            paths = torch.zeros(len(inputs["ego"]), 1, scene.FUTURE_STEPS, 2)
            # The logged fixture has no mapped lane. Every synthetic rollout has a lane.
            scores = torch.zeros(len(paths), 1)
            scores[inputs["lane_mask"].any(dim=1) == bad_on_mapped] = torch.nan
            return paths, scores

        bad_on_mapped = True
        result = probes.score_probes(predictor, data, per_cohort=1)
        self.assertIn("nonfinite", result["rollout_probe"]["error"])
        self.assertEqual(result["hold_probe"]["overall"]["chosen_true_stand_rate"], 1.)
        verdict = probes.evaluate_gates(result["hold_probe"], result["rollout_probe"])
        self.assertFalse(verdict["passed"])
        self.assertTrue(verdict["gates"]["median_command_mps"]["passed"])

        bad_on_mapped = False
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            folder = Path(tmp)
            np.savez(folder / "val-0.npz", **{k: v.numpy() for k, v in data.items()})
            output = folder / "scores.json"
            with patch.object(probes, "load_predictor", return_value=(predictor, "raw")), contextlib.redirect_stdout(io.StringIO()):
                probes.main(["--model", "fixture.pt", "--data", str(folder), "--out", str(output),
                             "--rollout-per-cohort", "1"])
            report = json.loads(output.read_text())
            self.assertIn("nonfinite", report["hold"]["error"])
            self.assertEqual(report["rollout"]["cohorts"]["red_line"]["samples"], 1)
            self.assertFalse(report["eligibility"]["passed"])
            self.assertTrue(report["eligibility"]["gates"]["red_crossings"]["passed"])

        def malformed(inputs):
            return torch.zeros(1), torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Expected candidate paths"):
            probes.score_probes(malformed, data)

    def test_gates_require_observations_and_fail_independently(self):
        from ado.brain.planner_probes import evaluate_gates, hold_probe
        from ado.brain.rollout_probe import COHORTS
        data = _data()
        data["ego"][:, 0] = .5
        empty = hold_probe(_script, data)
        self.assertIsNone(empty["overall"]["median_command_mps"])
        cohorts = {name: dict(samples=5, crept_over_line=0, max_total_creep_m=0.,
                              walker_touch_events=0, lead_touch_events=0, target_touch_events=0) for name in COHORTS}
        rollout = {"cohorts": cohorts}
        self.assertFalse(evaluate_gates(empty, rollout)["passed"])
        hold = {"overall": dict(samples=2, chosen_true_stand_rate=.88, median_command_mps=.1)}
        self.assertTrue(evaluate_gates(hold, rollout)["passed"])
        self.assertFalse(evaluate_gates(hold, rollout, min_hold_samples=3)["passed"])
        weak = {"overall": dict(samples=5, chosen_true_stand_rate=.8, median_command_mps=.101)}
        failures = [k for k, v in evaluate_gates(weak, rollout)["gates"].items() if not v["passed"]]
        self.assertEqual(failures, ["chosen_true_stand_rate", "median_command_mps"])
        cohorts["red_line"]["crept_over_line"] = 1
        self.assertFalse(evaluate_gates(hold, rollout)["gates"]["red_crossings"]["passed"])
        self.assertTrue(evaluate_gates(hold, rollout, max_red_crossings=1)["passed"])
        cohorts["red_line"]["crept_over_line"] = 0
        cohorts["red_line"]["max_total_creep_m"] = .5
        failed = evaluate_gates(hold, rollout)
        self.assertEqual([k for k, v in failed["gates"].items() if not v["passed"]], ["red_max_total_creep_m"])
        cohorts["red_line"]["max_total_creep_m"] = .49
        cohorts["cone_bend"].update(target_touched=1, target_touch_events=3)
        gate = evaluate_gates(hold, rollout, max_taper_touches=2)["gates"]["taper_touches"]
        self.assertEqual(gate["actual"], 3)
        self.assertFalse(gate["passed"])
        cohorts["cone_bend"]["target_touch_events"] = 0
        cohorts["double_parked_van"]["walker_touch_events"] = 1
        cohorts["red_line"]["lead_touch_events"] = 1
        failed = evaluate_gates(hold, rollout)["gates"]
        self.assertEqual(failed["walker_touches"]["actual"], 1)
        self.assertFalse(failed["walker_touches"]["passed"])
        self.assertFalse(failed["lead_touches"]["passed"])
        cohorts["red_line"]["lead_touch_events"] = 0
        del cohorts["stalled_moving"]
        self.assertFalse(evaluate_gates(hold, rollout)["gates"]["lead_touches"]["passed"])
        self.assertFalse(evaluate_gates(hold, {})["passed"])

    def test_exported_planner_scores_same_chosen_modes(self):
        try:
            import onnx
            import onnxruntime
        except ImportError:
            self.skipTest("requires ONNX and ONNX Runtime")
        from ado.brain import planner_probes as probes
        from ado.brain.model import Brain, INPUTS

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            model = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=2).eval()
        data = _data()
        inputs = {k: data[k] for k in INPUTS}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "brain.onnx"
            torch.onnx.export(model, tuple(inputs.values()), str(path), dynamo=False,
                              input_names=list(INPUTS), output_names=["paths", "logits"], opset_version=17,
                              dynamic_axes={name: {0: "batch"} for name in (*INPUTS, "paths", "logits")})
            predict, weights = probes.load_predictor(path)
            self.assertEqual(weights, "onnx")
            expected = probes.torch_predictor(model)(inputs)
            actual = predict(inputs)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
            report = probes.hold_probe(predict, data, batch_size=2)["overall"]
            direct = probes.hold_probe(probes.torch_predictor(model), data)["overall"]
            self.assertAlmostEqual(report.pop("median_command_mps"), direct.pop("median_command_mps"), places=4)
            self.assertEqual(report, direct)

    def test_checkpoint_cli_uses_evaluated_weights_and_trainer_scoring_split(self):
        from ado.brain import planner_probes as probes
        from ado.brain.model import Brain
        from ado.brain.rollout_probe import rollout_probe
        data = _data()
        model = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=2).eval()
        averaged = copy.deepcopy(model)
        with torch.no_grad():
            for param in averaged.parameters():
                param.zero_()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            folder = Path(tmp)
            model_path = folder / "epoch.pt"
            output_path = folder / "scores.json"
            for index, subset in enumerate((slice(5, 6), slice(None))):
                np.savez(folder / f"val-{index}.npz", **{k: v[subset].numpy() for k, v in data.items()})
            checkpoint = dict(config=model.config, state=model.state_dict(), ema_state=averaged.state_dict())
            inputs = {k: v for k, v in data.items() if k != "future"}
            for name, reference in (("raw", model), ("ema", averaged)):
                checkpoint["metrics"] = {"evaluated_weights": name}
                torch.save(checkpoint, model_path)
                predict, weights = probes.load_predictor(model_path)
                self.assertEqual(weights, name)
                expected = probes.torch_predictor(reference)(inputs)
                actual = predict(inputs)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b)
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                probes.main(["--model", str(model_path), "--data", str(folder), "--probe", "both",
                             "--rollout-per-cohort", "1", "--gate-min-stand", ".95", "--out", str(output_path)])
            saved = json.loads(output_path.read_text())
            self.assertEqual(json.loads(stdout.getvalue()), saved)
            self.assertIn("touched", stderr.getvalue().splitlines()[0])
            self.assertEqual(len(stderr.getvalue().strip().splitlines()), 10)
            reference = probes.torch_predictor(averaged)
            self.assertEqual(saved["hold"], probes.hold_probe(reference, data))
            self.assertEqual(saved["validation_split"], dict(shards=["val-1.npz"], rows=6))
            self.assertEqual(saved["rollout"], json.loads(json.dumps(rollout_probe(reference, data, per_cohort=1))))
            self.assertEqual(saved["eligibility"], probes.evaluate_gates(saved["hold"], saved["rollout"],
                                                                         min_true_stand=.95))
            with contextlib.redirect_stdout(io.StringIO()):
                synthetic = probes.main(["--model", str(model_path), "--probe", "rollout", "--rollout-per-cohort", "1"])
            self.assertTrue(synthetic["rollout"]["cohorts"])
            self.assertNotIn("hold", synthetic)
            torch.save(dict(config=model.config, state=averaged.state_dict()), model_path)
            self.assertEqual(probes.load_predictor(model_path)[1], "stored_state")

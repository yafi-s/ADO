"""Synthetic full-recipe checks for the new training targets and epoch diagnostics."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import scene, train
    from tests.test_brain_pass_probes import road


@unittest.skipIf(torch is None, "requires PyTorch")
class PassTraining(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(441)

    def test_component_projection_matches_finite_segments_and_the_extended_ends(self):
        points = 25 * torch.randn(7, 63, 2)
        path = torch.randn(7, 21, 2).cumsum(1)
        path[:, 0] = path[:, 1]
        path[:, 9:11] = path[:, 8:9]
        path[:, -1] = path[:, -2]
        path[0] = 0
        points[:, :path.shape[1]] = path
        reference = train._route_coordinates(points, path)
        for chunk in (2, 128):
            for value, expected in zip(train._pass_coordinates(points, path, chunk), reference):
                torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-5)

    def test_recovery_quota_leaves_the_next_batchs_pass_draws_alone(self):
        inputs, future = road(24)
        opts = ["--data", ".", "--out", ".", "--pass-v2", "--passes", ".35", "--obstacles", ".3"]
        def sequence(share):
            args = train.training_parser().parse_args([*opts, "--route-offsets", str(share)])
            torch.manual_seed(541)
            labels, recoveries = [], 0
            for _ in range(3):
                results = {}
                _, targets, _ = train.training_examples(inputs, future, args, outcomes=results)
                assigned = results["pass"] | results["wait"]
                labels.extend((results["pass"], results["wait"], results["stationary_stop"], targets[assigned]))
                recoveries += int(results["recovery"].sum())
            return [*labels, torch.get_rng_state()], recoveries
        baseline, none = sequence(0.)
        with_recovery, recovered = sequence(.5)
        self.assertEqual(none, 0)
        self.assertGreater(recovered, 0)
        for a, b in zip(baseline, with_recovery):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_heading_jitter_respects_a_parked_cars_corner(self):
        from ado.brain.pass_targets import label_box_gaps

        inputs, future = road(64)
        agents = inputs["agents"]
        agents[:, 0] = torch.tensor([11, 2.75, 1, 0, 0, 0, 8, 2, 1, 0, 0])
        agents[:, 1] = torch.tensor([15, -9, 1, 0, 0, 0, 8, 2, 1, 0, 0])
        inputs["agent_mask"][:, :2] = True
        result = train.turn_standing(inputs, 1.0, target=future)
        angles = torch.rad2deg(torch.atan2(result["agents"][:, :2, 3], result["agents"][:, :2, 2]))
        self.assertLessEqual(angles.abs().max().item(), 30)
        self.assertTrue((angles[:, 0] == 0).any())
        self.assertTrue((angles[:, 0].abs() > 0).any())
        self.assertTrue((angles[:, 1].abs() > 20).any())
        time = torch.arange(65) * (scene.FUTURE_DT / 8)
        self.assertGreaterEqual(label_box_gaps(future, time, result["agents"][:, :2]).min().item(), 0.19)
        torch.testing.assert_close(agents[:, :2, 3], torch.zeros_like(angles))

    def test_every_at_rest_target_obeys_the_launch_bound_after_all_augmentation(self):
        from ado.brain.pass_kinematics import within_launch_bound

        inputs, future = road(64)
        inputs["ego"][:, 0] = 0
        future[:16, :, 0] = 6.8 * torch.arange(1, scene.FUTURE_STEPS + 1)
        future[16:32, :3] = 0.                # even a jump after an initial wait must be feasible
        future[32:48, 3:, 1] = 4.             # preserve the turn while sampling earlier stations
        future[48:] = 0.
        args = train.training_parser().parse_args(["--data", ".", "--out", ".", "--route-offsets", "0"])
        args.no_augment = True
        _, original, _ = train.training_examples(inputs, future, args)
        torch.testing.assert_close(original, future, rtol=0, atol=0)
        self.assertFalse(within_launch_bound(original, inputs["ego"][:, 0]).all())
        args.pass_v2 = True
        for perturb in (False, True):
            args.no_augment = not perturb
            outcomes = {}
            batch, target, _ = train.training_examples(inputs, future, args, outcomes=outcomes)
            self.assertTrue(within_launch_bound(target, batch["ego"][:, 0]).all())
            self.assertLessEqual(float(target[:, 0].norm(dim=-1).max()), .5001)
            self.assertGreater(float(target[:16, -1, 0].min()), 6.)
            if not perturb:
                torch.testing.assert_close(target[16:32, :3], torch.zeros_like(target[16:32, :3]))
                torch.testing.assert_close(target[48:], future[48:], rtol=0, atol=0)
            else:
                self.assertTrue(outcomes["perturbed"].any())

    def test_native_bend_sampling_reserves_extra_mass_and_real_road_geometry(self):
        main, straight = road(12)
        extra, bent = road(4, bend=True)
        data = {k: torch.cat((v, extra[k])) for k, v in main.items()}
        data["future"] = torch.cat((straight, bent))
        weights = torch.ones(16)
        eligible = train._extra_bend_pool(data, 8, weights, .75)
        self.assertEqual(eligible, 4)
        torch.testing.assert_close(weights[:8], torch.ones(8))
        self.assertAlmostEqual(float(weights[8:].sum()), 8.)
        self.assertAlmostEqual(float(weights[12:].sum()), 6.)
        args = train.training_parser().parse_args(["--data", ".", "--out", ".", "--pass-v2", "--passes", "1",
                                                  "--route-offsets", "0", "--pass-bend-share", "1",
                                                  "--passes-occupied", "0", "--passes-crawling", "0", "--no-augment"])
        masks = {}
        inputs = {k: data[k] for k in train.INPUTS}
        is_extra = torch.arange(16) >= 8
        staged, _, _ = train.training_examples(inputs, data["future"], args, extra_rows=is_extra, outcomes=masks)
        self.assertTrue(masks["extra_bend_pass"].any())
        self.assertTrue(masks["synthetic_bend_pass"].any())
        self.assertFalse((masks["synthetic_bend_pass"] & is_extra).any())
        torch.testing.assert_close(staged["route"][is_extra], inputs["route"][is_extra], rtol=0, atol=0)

    def test_obstacle_only_recipe_passes_vehicles_on_bends_and_stops_for_people(self):
        args = train.training_parser().parse_args(["--data", ".", "--out", ".", "--pass-v2", "--route-offsets", "0",
                                                  "--obstacles", "1", "--limit-dropout", "0", "--no-augment"])
        inputs, future = road(96, bend=True)
        decisions = {}
        output, targets, _ = train.training_examples(inputs, future, args, outcomes=decisions)
        passing, stopping = decisions["pass"], decisions["stop"]
        self.assertGreater(int(passing.sum()), 0)
        self.assertGreater(int(stopping.sum()), 0)
        self.assertTrue((output["agents"][stopping, -1, 9] == 1).all())
        self.assertFalse(decisions["wait"].any())
        self.assertEqual(train._pass_mask_counts(output, targets, passing).tolist(), [int(passing.sum()), 0, 0])
        self.assertTrue((targets[passing] - future[passing]).abs().amax(dim=(1, 2)).gt(0.5).all())

        inputs["lane_mask"][:, 1::2] = False
        output, _, _ = train.training_examples(inputs, future, args, outcomes=decisions)
        self.assertFalse(decisions["pass"].any())
        self.assertTrue((output["agents"][decisions["stop"], -1, 8] == 1).any())

    def test_both_probes_run_every_enabled_epoch_and_export_keeps_its_contract(self):
        import onnxruntime as ort

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root) as folder:
            data = Path(folder)
            straight, logged = road(8)
            curves, curved = road(8, bend=True)
            batch = {k: torch.cat((v, curves[k])) for k, v in straight.items()}
            arrays = {k: v.numpy().astype(scene.ARRAYS[k][1]) for k, v in batch.items()}
            arrays["future"] = torch.cat((logged, curved)).numpy()
            for split in ("train-0", "val-0"):
                np.savez(data / (split + ".npz"), **arrays)
            out = data / "training"
            argv = ["--data", str(data), "--out", str(out), "--device", "cpu", "--epochs", "2", "--batch", "16",
                    "--dim", "8", "--heads", "2", "--layers", "1", "--decoder-layers", "1", "--pass-v2",
                    "--passes", "1", "--passes-occupied", "0", "--route-offsets", "0", "--probe-minutes", "999",
                    "--collision-weight", "1", "--offroad-weight", ".5"]
            with redirect_stdout(StringIO()):
                train.main(argv)
            report = json.loads((out / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual(len(report["history"]), 2)
            for epoch in report["history"]:
                self.assertIn("samples", epoch["probe"])
                for name in ("bend_pass", "close_pass", "from_rest_pass", "offroute_freeze"):
                    self.assertGreater(epoch["pass_probe"][name + "_samples"], 0)
                    self.assertIsNotNone(epoch["pass_probe"][name + "_rate"])
                self.assertGreater(epoch["pass_targets"]["passes"], 0)
                self.assertEqual(epoch["pass_targets"]["collision_masked_fraction"], 0)
                self.assertEqual(epoch["pass_targets"]["offroad_masked_fraction"], 0)
                weighted = epoch["collision_loss"] + .5 * epoch["offroad_loss"]
                self.assertAlmostEqual(epoch["auxiliary_fraction_of_loss"], weighted / (epoch["imitation_loss"] + weighted))
                self.assertLessEqual(epoch["offroad_supervised_fraction"], epoch["offroad_rows_with_coverage_fraction"])
                self.assertLessEqual(epoch["offroad_supervised_waypoint_fraction"], epoch["offroad_waypoints_with_coverage_fraction"])
            self.assertIn("pass_probe", report["validation"])
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            exported = ort.InferenceSession(str(out / "brain.onnx"), options, providers=["CPUExecutionProvider"])
            self.assertEqual(exported.get_modelmeta().custom_metadata_map["pass_v2"], "1")
            self.assertEqual([item.name for item in exported.get_inputs()], list(train.INPUTS))
            self.assertEqual([item.name for item in exported.get_outputs()], ["paths", "logits"])
            for item in exported.get_inputs():
                self.assertEqual(item.shape, ["batch", *scene.ARRAYS[item.name][0]])
            paths, scores = exported.run(None, {k: v[:2].numpy() for k, v in batch.items()})
            self.assertEqual(paths.shape, (2, 6, scene.FUTURE_STEPS, 2))
            self.assertEqual(scores.shape, (2, 6))

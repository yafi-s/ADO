"""Exercise rollout replay through the trainer on synthetic roads."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from tests.test_brain_serial_parity import (
    ROOT, TrainingParity, baseline_sources, epoch_metrics, metrics, passing_data, torch,
)


ROUND_SIX = "0e8763f414ff7c5366f0c98bc81faf2f5a5ff6a5"
LEGACY_PROBE = ["--legacy-rollout", "--legacy-rollout-sampling"]
SMALL_CPU_MODEL = ["--device", "cpu", "--dim", "8", "--heads", "2", "--layers", "1",
                   "--decoder-layers", "1", "--modes", "2"]


def write_shards(folder):
    from tests.test_brain_pass_targets import actor, road

    train = passing_data("empty through road", "straight stalled car", "single lane",
                         "half-parked van", "red stop line", "compact parking at rest",
                         "open left bend")
    holds = passing_data("single lane")
    holds["ego"][:, 0] = 0.
    holds["future"][:] = 0.
    approach, future = road(3, 10.)
    approach["agents"][:, 2] = actor(17., 0.)
    approach["agent_mask"][:, 2] = True
    braking = dict(approach, future=future)
    train = {name: np.concatenate((value, holds[name], braking[name].numpy().astype(value.dtype)))
             for name, value in train.items()}
    selection = passing_data("empty through road", "open left bend")
    held = passing_data("red stop line", "compact parking at rest", "straight stalled car")
    for name, pack in (("train-00000", train), ("val-00000", selection), ("val-00001", held)):
        np.savez(folder / f"{name}.npz", **pack)
    return held


def without_changed_diagnostics(record):
    return {key: value for key, value in record.items() if key not in ("rollout_probe", "gates")}


def training_metrics(report):
    return dict(report, history=[without_changed_diagnostics(row) for row in report["history"]],
                validation=without_changed_diagnostics(report["validation"]))


@unittest.skipIf(torch is None, "requires PyTorch, ONNX and ONNX Runtime")
class RolloutZeroShareParity(TrainingParity):
    @classmethod
    def setUpClass(cls):
        try:
            found = subprocess.run(["git", "cat-file", "-e", f"{ROUND_SIX}^{{commit}}"], cwd=ROOT,
                                   capture_output=True, check=False)
        except FileNotFoundError:
            raise unittest.SkipTest("Git is required for the training baseline")
        if found.returncode:
            raise unittest.SkipTest("The round-six baseline commit is unavailable")

    def assert_checkpoint_bits(self, old, new):
        self.assertEqual(old.keys(), new.keys())
        self.assertEqual(old["config"], new["config"])
        for key in ("state", "ema_state"):
            if key not in old:
                continue
            self.assertEqual(old[key].keys(), new[key].keys())
            for name, expected in old[key].items():
                actual = new[key][name]
                self.assertEqual((expected.shape, expected.dtype), (actual.shape, actual.dtype), name)
                self.assertTrue(torch.equal(expected.contiguous().reshape(-1).view(torch.uint8),
                                            actual.contiguous().reshape(-1).view(torch.uint8)), f"{key}.{name}")

    def test_zero_share_matches_round_six_with_both_diagnostic_modes(self):
        from ado.brain.model import INPUTS

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            baseline = root / "baseline"
            with zipfile.ZipFile(io.BytesIO(baseline_sources(ROUND_SIX))) as archive:
                archive.extractall(baseline)
            held = write_shards(root)
            inputs = {name: held[name].astype(np.bool_ if held[name].dtype == bool else np.float32)
                      for name in INPUTS}
            argv = [
                "--data", str(root), "--epochs", "2", "--batch", "12", "--seed", "19", *SMALL_CPU_MODEL,
                "--workers", "0", "--export-every-epoch", "--pass-v2", "--passes", "1",
                "--passes-occupied", "0", "--stalls", ".2", "--obstacles", ".4", "--ema", ".9",
                "--speed-dropout", ".3", "--collision-weight", ".2", "--offroad-weight", ".2",
                "--stillness-weight", ".4", "--stable-offroad-heading", "--pass-stop-short",
                "--pass-mid-share", ".5", "--safety-probes", "--gates",
            ]
            before = root / "before"
            self.run_trainer(baseline, before, root, argv)
            expected_report = metrics(before / "metrics.json")
            self.assertEqual(expected_report["steps"], 6)
            self.assertEqual(expected_report["unusable_batches"], 0)
            self.assertTrue(expected_report["validation"]["scored_on_separate_shards"])
            self.assertTrue(any(epoch["stillness_loss"] > 0 for epoch in expected_report["history"]))
            self.assertGreater(sum(epoch["pass_targets"]["mid_pass"] for epoch in expected_report["history"]), 0)
            self.assertGreater(sum(epoch["pass_targets"]["stop_short"] for epoch in expected_report["history"]), 0)

            for name, probe_flags in (("legacy", LEGACY_PROBE), ("current", [])):
                with self.subTest(diagnostics=name):
                    after = root / name
                    self.run_trainer(ROOT, after, root, [*argv, "--rollout-rows", "0", *probe_flags])
                    actual_report = metrics(after / "metrics.json")
                    for report in (actual_report, expected_report):
                        self.assertTrue(all("gates" in item for item in report["history"]))
                        self.assertIn("gates", report["validation"])
                    self.assertNotIn("rollout_training", actual_report)
                    self.assertTrue(all("rollout_training" not in epoch for epoch in actual_report["history"]))
                    if probe_flags:
                        for argument in ("legacy_rollout", "legacy_rollout_sampling"):
                            self.assertTrue(actual_report["arguments"].pop(argument))
                        self.assertEqual(expected_report, actual_report)
                    else:
                        scoring = actual_report["validation"]["rollout_probe"]
                        self.assertEqual(scoring["per_cohort"], 16)
                        self.assertEqual(scoring["cohorts"]["red_line"]["samples"], 20)
                        self.assertEqual(scoring["cohorts"]["walker"]["samples"], 16)
                        self.assertEqual(expected_report["arguments"], actual_report["arguments"])
                        # Probe-only changes may alter the rollout summary and verdict at each epoch.
                        self.assertEqual(training_metrics(expected_report), training_metrics(actual_report))

                    for suffix in ("", "-epoch1", "-epoch2"):
                        old, new = (torch.load(out / f"checkpoint{suffix}.pt", map_location="cpu",
                                               weights_only=True) for out in (before, after))
                        self.assert_checkpoint_bits(old, new)
                        self.assert_onnx_equal(before / f"brain{suffix}.onnx", after / f"brain{suffix}.onnx", inputs)
                        if suffix:
                            for out, checkpoint in ((before, old), (after, new)):
                                epoch = json.loads((out / f"metrics{suffix}.json").read_text(encoding="utf8"))
                                self.assertEqual(checkpoint["metrics"], epoch)
                            wanted, got = (epoch_metrics(checkpoint["metrics"]) for checkpoint in (old, new))
                            if not probe_flags:
                                wanted, got = (without_changed_diagnostics(row) for row in (wanted, got))
                            self.assertEqual(wanted, got)


@unittest.skipIf(torch is None, "requires PyTorch, ONNX and ONNX Runtime")
class RolloutWorkerTraining(unittest.TestCase):
    def run_trainer(self, data, out):
        from ado.brain import rollout_training, train
        from torch.optim.optimizer import register_optimizer_step_post_hook

        prepare = rollout_training.RolloutTraining.prepare
        predictor = rollout_training.torch_predictor
        planning_loss = train.planning_loss
        updates, snapshots, batches = [], [], []
        evaluated_model = None

        def batch_digest(inputs, future):
            digest = hashlib.sha256()
            for value in (*inputs.values(), future):
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()

        def observe_prepare(replay, batch, indices, model, average):
            nonlocal evaluated_model
            self.assertTrue(model.training)
            self.assertIsNotNone(average)
            evaluated_model = average
            torch_rng = torch.get_rng_state()
            numpy_rng = np.random.get_state()
            mixed, summary = prepare(replay, batch, indices, model, average)
            self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
            rng_after = np.random.get_state()
            np.testing.assert_array_equal(numpy_rng[1], rng_after[1])
            self.assertEqual(numpy_rng[:1] + numpy_rng[2:], rng_after[:1] + rng_after[2:])
            self.assertTrue(model.training)
            self.assertFalse(average.training)
            combined, future, _, outcomes = mixed
            replaced = outcomes["rollout_replay"]
            self.assertEqual(int(replaced.sum()), summary["replaced"])
            self.assertEqual(int(outcomes["rollout_pre_contact"].sum()), summary["pre_contact"])
            self.assertEqual(summary["replaced"], summary["pre_contact"] + summary["ordinary_replay"])
            batches.append((indices.tolist(), batch_digest(combined, future), replaced.tolist(), summary))
            return mixed, summary

        def observe_loss(paths, logits, future, *args, inputs, **kwargs):
            self.assertEqual(batch_digest(inputs, future), batches[-1][1])
            return planning_loss(paths, logits, future, *args, inputs=inputs, **kwargs)

        def observe_predictor(model):
            self.assertIs(model, evaluated_model)
            self.assertFalse(model.training)
            self.assertFalse(any(param.requires_grad for param in model.parameters()))
            weights = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
            snapshots.append((len(updates), weights))
            return predictor(model)

        def stub_export(model, target, example, *, pass_v2):
            self.assertFalse(model.training)
            self.assertTrue(pass_v2)
            target.write_bytes(b"export stub")
            return 0.

        threads = torch.get_num_threads()
        hook = register_optimizer_step_post_hook(lambda *unused: updates.append(None))
        try:
            torch.set_num_threads(1)
            with (torch.random.fork_rng(devices=[]),
                  patch.dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                  patch.object(rollout_training.RolloutTraining, "prepare", observe_prepare),
                  patch.object(rollout_training, "torch_predictor", observe_predictor),
                  patch.object(train, "planning_loss", observe_loss),
                  patch.object(train, "export", stub_export), redirect_stdout(io.StringIO())):
                self.assertEqual(train.main([
                    "--data", str(data), "--out", str(out), "--seed", "19", "--workers", "2",
                    *SMALL_CPU_MODEL, "--epochs", "1", "--batch", "5", "--ema", ".9", "--pass-v2",
                    "--passes", "1", "--passes-occupied", "0", "--pass-bend-share", "0", "--route-offsets", "0",
                    "--rollout-rows", ".4", "--rollout-every", "2", "--rollout-scenes", "2",
                    "--rollout-buffer", "7", *LEGACY_PROBE,
                ]), 0)
        finally:
            hook.remove()
            torch.set_num_threads(threads)
        self.assertEqual(len(updates), 6)
        self.assertEqual([step for step, _ in snapshots], [0, 2, 4])
        for (_, earlier), (_, later) in zip(snapshots[:-1], snapshots[1:], strict=True):
            self.assertFalse(torch.equal(earlier, later))
        return metrics(out / "metrics.json"), batches

    def test_worker_batches_train_with_periodic_on_policy_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            write_shards(root)
            first, second = root / "run-first", root / "run-second"
            a, batches_a = self.run_trainer(root, first)
            # Change only the scoring split. Collector selections and optimizer
            # inputs must remain identical on the repeated seed.
            np.savez(root / "val-00001.npz", **passing_data("open left bend", "moving flank far"))
            b, batches_b = self.run_trainer(root, second)
            self.assertEqual(batches_a, batches_b)
            self.assertEqual(a["steps"], 6)
            self.assertEqual(a["unusable_batches"], 0)
            self.assertNotEqual(a["validation"]["hold_probe"], b["validation"]["hold_probe"])
            trained_a, trained_b = (
                {key: value for key, value in report["history"][0].items()
                 if key not in ("hold_probe", "rollout_probe", "gates")}
                for report in (a, b))
            self.assertEqual(trained_a, trained_b)
            epoch = a["history"][0]
            self.assertEqual(epoch["samples"], 27)
            replay = epoch["rollout_training"]
            self.assertEqual(replay["mix"]["batch_rows"], 27)
            self.assertEqual(replay["mix"]["requested"], 10)
            self.assertEqual(replay["mix"]["replaced"], 10)
            self.assertEqual(replay["buffer"]["capacity"], 7)
            self.assertEqual(replay["buffer"]["size"], 7)
            events = replay["collections"]
            self.assertEqual([event["optimizer_step"] for event in events], [0, 2, 4])
            self.assertEqual([event["weights"] for event in events], ["ema"] * 3)
            self.assertEqual(replay["buffer"]["added"], sum(event["labelled"] for event in events))
            self.assertGreater(replay["buffer"]["added"], replay["buffer"]["capacity"])
            sources = {source for event in events for source in event["by_source"]}
            self.assertEqual(sources, {"train_augmented", "train_random"})
            for event in events:
                self.assertEqual(event["scenes"], 2)
                self.assertGreaterEqual(event["visited"], event["labelled"])
                self.assertTrue(all(0 <= row < epoch["samples"] for row in event["train_row_ids"]))
            old, new = (torch.load(out / "checkpoint-epoch1.pt", map_location="cpu", weights_only=True)
                        for out in (first, second))
            for key in ("state", "ema_state"):
                torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)

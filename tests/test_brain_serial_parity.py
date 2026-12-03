"""Compare current serial CPU training with the last two trainer revisions."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

try:
    import onnx
    import onnxruntime as ort
    import torch
except ImportError:
    torch = None

from tests.test_brain_model import synthetic
from tests.test_brain_pass_mix import _sample


ROOT = Path(__file__).resolve().parents[1]
PRE_WORKER = "c4e4942f4de55eb10cf7560e1fc91370e5aff77b"
ROUND_FIVE = "bbba046fc9211bf9a40b882013baa86d66512dc2"
TRAIN = """
import sys
import onnxruntime as ort
import torch
from ado.brain import train

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
session_factory = ort.InferenceSession
options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
ort.InferenceSession = lambda path, **kwargs: session_factory(path, options, **kwargs)
raise SystemExit(train.main(sys.argv[1:]))
"""


def baseline_sources(commit):
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "ado"], cwd=ROOT)
    sources = [name for name in names.decode().splitlines() if name.endswith(".py")]
    return subprocess.check_output(["git", "archive", "--format=zip", commit, *sources], cwd=ROOT)


def passing_data(*names):
    from ado.brain import scene

    samples, targets = zip(*(_sample(name, scale) for name in names for scale in (-.75, 0., .75)))
    return scene.stack(samples, targets)


def metrics(path):
    report = json.loads(path.read_text(encoding="utf8"))
    for key in ("train_seconds", "total_seconds", "onnx_sha256"):
        report.pop(key)
    report["arguments"].pop("out")
    report["history"] = [epoch_metrics(epoch) for epoch in report["history"]]
    return report


def epoch_metrics(record):
    result = dict(record)
    result.pop("seconds")
    return result


def onnx_signature(session):
    def ports(ports):
        return [(port.name, port.type, port.shape) for port in ports]

    return (ports(session.get_inputs()), ports(session.get_outputs()), session.get_modelmeta().custom_metadata_map)


class TrainingParity(unittest.TestCase):
    def run_trainer(self, source, out, tmp, options):
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1", PYTHONPATH=str(source),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
        run = subprocess.run([sys.executable, "-c", TRAIN, "--out", str(out), *options], cwd=source,
                             env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def assert_onnx_equal(self, expected, actual, inputs):
        expected_graph, actual_graph = (onnx.load(str(path)) for path in (expected, actual))
        self.assertEqual(expected_graph.opset_import, actual_graph.opset_import)
        ort_options = ort.SessionOptions()
        ort_options.intra_op_num_threads = ort_options.inter_op_num_threads = 1
        sessions = [ort.InferenceSession(str(path), ort_options, providers=["CPUExecutionProvider"])
                    for path in (expected, actual)]
        self.assertEqual(onnx_signature(sessions[0]), onnx_signature(sessions[1]))
        wanted, got = (session.run(None, inputs) for session in sessions)
        for value, target in zip(got, wanted, strict=True):
            np.testing.assert_array_equal(value, target)


@unittest.skipIf(torch is None, "PyTorch, onnx and onnxruntime are only installed where training runs")
class SerialParity(TrainingParity):
    @classmethod
    def setUpClass(cls):
        cls.references = []
        for commit in (PRE_WORKER, ROUND_FIVE):
            try:
                found = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT,
                                       capture_output=True, check=False)
            except FileNotFoundError:
                raise unittest.SkipTest("Git is required for the training baselines")
            if found.returncode == 0:
                cls.references.append(commit)
        if not cls.references:
            raise unittest.SkipTest("Neither training baseline commit is available")

    def assert_epoch_artifacts_equal(self, before, after, epochs, inputs):
        for epoch in range(1, epochs + 1):
            with self.subTest(epoch=epoch):
                checkpoint, report, export = (f"checkpoint-epoch{epoch}.pt", f"metrics-epoch{epoch}.json",
                                              f"brain-epoch{epoch}.onnx")
                old, new = (torch.load(out / checkpoint, map_location="cpu", weights_only=True)
                            for out in (before, after))
                self.assertEqual(old.keys(), new.keys())
                self.assertEqual(old["epoch"], epoch)
                self.assertEqual(new["epoch"], epoch)
                self.assertEqual(old["config"], new["config"])
                self.assertEqual(old["metrics"], json.loads((before / report).read_text(encoding="utf8")))
                self.assertEqual(new["metrics"], json.loads((after / report).read_text(encoding="utf8")))
                self.assertEqual(epoch_metrics(old["metrics"]), epoch_metrics(new["metrics"]))
                torch.testing.assert_close(old["state"], new["state"], rtol=0, atol=0)
                if "ema_state" in old:
                    torch.testing.assert_close(old["ema_state"], new["ema_state"], rtol=0, atol=0)
                self.assert_onnx_equal(before / export, after / export, inputs)

    def test_serial_training_matches_earlier_commits(self):
        from ado.brain.model import INPUTS

        options = ["--epochs", "2", "--batch", "4", "--dim", "16", "--layers", "1", "--decoder-layers", "1",
                   "--modes", "2", "--device", "cpu", "--probe-minutes", "0"]
        recipes = [
            ("default", ["--seed", "5"]),
            ("passing", ["--seed", "19", "--pass-v2", "--passes", "0.8", "--stalls", "0.25",
                         "--obstacles", "0.4", "--ema", "0.9", "--speed-dropout", "0.3",
                         "--collision-weight", "0.2", "--offroad-weight", "0.2", "--extra-share", "0.4"]),
        ]
        export_epochs = ["--workers", "0", "--export-every-epoch"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for commit in self.references:
                with zipfile.ZipFile(io.BytesIO(baseline_sources(commit))) as archive:
                    archive.extractall(root / commit)
            for recipe, overrides in recipes:
                with self.subTest(recipe=recipe):
                    data, extra = root / recipe, root / "extra"
                    data.mkdir()
                    train = synthetic(13, 21)
                    validation = synthetic(7, 22)
                    held = synthetic(5, 23)
                    if recipe == "passing":
                        train = passing_data("empty through road", "straight stalled car", "red stop line",
                                             "half-parked van", "single lane")
                        extra.mkdir()
                        np.savez(extra / "train-00000.npz", **passing_data("open left bend", "open right bend"))
                        np.savez(extra / "val-00000.npz", **passing_data("open right bend"))
                        overrides = [*overrides, "--extra", str(extra)]
                    for name, pack in (("train-00000", train), ("val-00000", validation), ("val-00001", held)):
                        np.savez(data / f"{name}.npz", **pack)
                    command = ["--data", str(data), *options, *overrides]
                    after = data / "after"
                    self.run_trainer(ROOT, after, root, [*command, *export_epochs])
                    report = metrics(after / "metrics.json")
                    self.assertEqual(report["epochs"], 2)
                    self.assertEqual(report["unusable_batches"], 0)
                    self.assertTrue(report["validation"]["scored_on_separate_shards"])
                    self.assertTrue(all("probe" in epoch for epoch in report["history"]))
                    if recipe == "passing":
                        self.assertEqual(report["extra_train_samples"], 6)
                        for epoch in report["history"]:
                            self.assertGreater(epoch["pass_targets"]["passes"], 0)
                            self.assertGreater(epoch["pass_targets"]["extra_bend_pool"], 0)
                            self.assertIn("pass_probe", epoch)

                    new = torch.load(after / "checkpoint.pt", map_location="cpu", weights_only=True)
                    # The last epoch's evaluated weights are the final weights when EMA is active.
                    if recipe == "passing":
                        last = torch.load(after / "checkpoint-epoch2.pt", map_location="cpu", weights_only=True)
                        torch.testing.assert_close(last["ema_state"], new["state"], rtol=0, atol=0)

                    # Use the held-out shard and a different batch size from the export example.
                    inputs = {name: held[name].astype(bool if held[name].dtype == bool else np.float32)
                              for name in INPUTS}
                    for commit in self.references:
                        with self.subTest(reference=commit[:7]):
                            before = data / commit
                            flags = export_epochs if commit == ROUND_FIVE else []
                            self.run_trainer(root / commit, before, root, [*command, *flags])
                            expected = metrics(before / "metrics.json")
                            actual = report
                            if commit == PRE_WORKER:
                                worker_args = {"workers", "export_every_epoch"}
                                actual = dict(report, arguments={key: value for key, value in report["arguments"].items()
                                                                 if key not in worker_args})
                            self.assertEqual(actual, expected)
                            old = torch.load(before / "checkpoint.pt", map_location="cpu", weights_only=True)
                            self.assertEqual(old.keys(), new.keys())
                            self.assertEqual(old["config"], new["config"])
                            torch.testing.assert_close(old["state"], new["state"], rtol=0, atol=0)
                            self.assert_onnx_equal(before / "brain.onnx", after / "brain.onnx", inputs)
                            if commit == ROUND_FIVE:
                                self.assert_epoch_artifacts_equal(before, after, report["epochs"], inputs)

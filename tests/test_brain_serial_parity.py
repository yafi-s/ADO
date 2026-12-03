"""Train on synthetic CPU packs and compare the serial path with the pre-worker trainer."""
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
BASELINE = "c4e4942f4de55eb10cf7560e1fc91370e5aff77b"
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


def baseline_sources():
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASELINE, "ado"], cwd=ROOT)
    sources = [name for name in names.decode().splitlines() if name.endswith(".py")]
    return subprocess.check_output(["git", "archive", "--format=zip", BASELINE, *sources], cwd=ROOT)


def passing_data(*names):
    from ado.brain import scene

    samples, targets = zip(*(_sample(name, scale) for name in names for scale in (-.75, 0., .75)))
    return scene.stack(samples, targets)


def metrics(path):
    report = json.loads(path.read_text(encoding="utf8"))
    for key in ("train_seconds", "total_seconds", "onnx_sha256"):
        report.pop(key)
    report["arguments"].pop("out")
    report["arguments"].pop("workers", None)
    report["arguments"].pop("export_every_epoch", None)
    for epoch in report["history"]:
        epoch.pop("seconds")
    return report


def onnx_signature(session):
    def ports(ports):
        return [(port.name, port.type, port.shape) for port in ports]

    return (ports(session.get_inputs()), ports(session.get_outputs()), session.get_modelmeta().custom_metadata_map)


@unittest.skipIf(torch is None, "PyTorch, onnx and onnxruntime are only installed where training runs")
class SerialParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            found = subprocess.run(["git", "cat-file", "-e", f"{BASELINE}^{{commit}}"], cwd=ROOT,
                                   capture_output=True, check=False)
        except FileNotFoundError:
            raise unittest.SkipTest("Git is required for the pre-worker training baseline")
        if found.returncode:
            raise unittest.SkipTest(f"Pre-worker training commit {BASELINE[:7]} is unavailable")

    def run_trainer(self, source, out, tmp, options):
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1", PYTHONPATH=str(source),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
        run = subprocess.run([sys.executable, "-c", TRAIN, "--out", str(out), *options], cwd=source,
                             env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_serial_training_matches_pre_worker_commit(self):
        from ado.brain.model import INPUTS

        options = ["--epochs", "2", "--batch", "4", "--dim", "16", "--layers", "1", "--decoder-layers", "1",
                   "--modes", "2", "--device", "cpu", "--probe-minutes", "0"]
        recipes = [
            ("default", ["--seed", "5"]),
            ("passing", ["--seed", "19", "--pass-v2", "--passes", "0.8", "--stalls", "0.25",
                         "--obstacles", "0.4", "--ema", "0.9", "--speed-dropout", "0.3",
                         "--collision-weight", "0.2", "--offroad-weight", "0.2", "--extra-share", "0.4"]),
        ]
        ort_options = ort.SessionOptions()
        ort_options.intra_op_num_threads = ort_options.inter_op_num_threads = 1
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            reference = root / "baseline"
            with zipfile.ZipFile(io.BytesIO(baseline_sources())) as archive:
                archive.extractall(reference)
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
                    before, after = data / "before", data / "after"
                    self.run_trainer(reference, before, root, command)
                    self.run_trainer(ROOT, after, root, [*command, "--workers", "0"])
                    report = metrics(after / "metrics.json")
                    self.assertEqual(report, metrics(before / "metrics.json"))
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

                    old, new = (torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
                                for out in (before, after))
                    self.assertEqual(old.keys(), new.keys())
                    self.assertEqual(old["config"], new["config"])
                    torch.testing.assert_close(old["state"], new["state"], rtol=0, atol=0)
                    # The last epoch's evaluated weights are the final weights when EMA is active.
                    if recipe == "passing":
                        last = torch.load(after / "checkpoint-epoch2.pt", map_location="cpu", weights_only=True)
                        torch.testing.assert_close(last["ema_state"], new["state"], rtol=0, atol=0)

                    exports = [out / "brain.onnx" for out in (before, after)]
                    graphs = [onnx.load(str(path)) for path in exports]
                    self.assertEqual(graphs[0].opset_import, graphs[1].opset_import)
                    sessions = [ort.InferenceSession(str(path), ort_options, providers=["CPUExecutionProvider"])
                                for path in exports]
                    self.assertEqual(onnx_signature(sessions[0]), onnx_signature(sessions[1]))
                    # Use the held-out shard and a different batch size from the export example.
                    inputs = {name: held[name].astype(bool if held[name].dtype == bool else np.float32)
                              for name in INPUTS}
                    expected, actual = (session.run(None, inputs) for session in sessions)
                    for value, wanted in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(value, wanted)

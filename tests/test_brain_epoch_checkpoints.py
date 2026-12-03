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
    import onnxruntime
except ImportError:
    torch = None

from tests.test_brain_model import synthetic


@unittest.skipIf(torch is None, "PyTorch and onnxruntime are only installed where training runs")
class EpochCheckpoints(unittest.TestCase):
    def assert_states_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    def test_training_checkpoints_match_epoch_validation_and_keep_final_selection(self):
        from ado.brain import train
        from ado.brain.epoch_artifacts import generations

        exported = {}

        def record_export(model, path, example, **options):
            if path.name.startswith("brain-epoch"):
                torch.rand(3)  # tracing may consume CPU random draws
            exported[path.name] = copy.deepcopy(model.state_dict())
            path.write_bytes(b"synthetic ONNX")
            return 0.0

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data"
            data.mkdir()
            np.savez_compressed(data / "train-00000.npz", **synthetic(12, 11))
            np.savez_compressed(data / "val-00000.npz", **synthetic(8, 12))
            options = ["--data", str(data), "--epochs", "2", "--batch", "4", "--dim", "16",
                       "--layers", "1", "--decoder-layers", "1", "--modes", "2", "--device", "cpu",
                       "--seed", "5", "--ema", "0.9", "--speed-dropout", "0.3", "--probe-minutes", "0"]
            baseline, per_epoch = root / "baseline", root / "per_epoch"
            with patch.object(train, "export", side_effect=record_export), contextlib.redirect_stdout(io.StringIO()):
                train.main([*options, "--out", str(baseline)])
                self.assertEqual(set(exported), {"brain.onnx"})
                train.main([*options, "--out", str(per_epoch), "--export-every-epoch"])

            names = {p.name for p in baseline.iterdir()}
            self.assertEqual(len(generations(names)), 1)
            self.assertEqual(names - generations(names), {
                "brain.onnx", "checkpoint.pt", "metrics.json", "checkpoint-epoch1.pt", "checkpoint-epoch2.pt",
                "metrics-epoch1.json", "metrics-epoch2.json",
            })
            before = torch.load(baseline / "checkpoint.pt", weights_only=True)
            after = torch.load(per_epoch / "checkpoint.pt", weights_only=True)
            self.assertEqual(after.keys(), before.keys())
            self.assert_states_equal(after["state"], before["state"])
            self.assert_states_equal(exported["brain.onnx"], after["state"])
            history = json.loads((per_epoch / "metrics.json").read_text(encoding="utf8"))["history"]
            for epoch, record in enumerate(history, start=1):
                checkpoint = torch.load(per_epoch / f"checkpoint-epoch{epoch}.pt", weights_only=True)
                metrics = json.loads((per_epoch / f"metrics-epoch{epoch}.json").read_text(encoding="utf8"))
                default = torch.load(baseline / f"checkpoint-epoch{epoch}.pt", weights_only=True)
                default_metrics = json.loads((baseline / f"metrics-epoch{epoch}.json").read_text(encoding="utf8"))
                self.assertEqual(default["metrics"], default_metrics)
                self.assertEqual(default_metrics["epoch"], epoch)
                self.assertEqual(default_metrics["val_ade"], metrics["val_ade"])
                self.assert_states_equal(checkpoint["state"], default["state"])
                self.assert_states_equal(checkpoint["ema_state"], default["ema_state"])
                self.assertEqual(checkpoint["epoch"], epoch)
                self.assertEqual(checkpoint["config"], after["config"])
                self.assertEqual(checkpoint["metrics"], metrics)
                self.assertEqual(metrics, dict(record, evaluated_weights="ema"))
                self.assertIn("probe", metrics)
                self.assertTrue(any(not torch.equal(value, checkpoint["ema_state"][key])
                                    for key, value in checkpoint["state"].items()))
                self.assert_states_equal(exported[f"brain-epoch{epoch}.onnx"], checkpoint["ema_state"])
            self.assertEqual(len(history), 2)
            last = torch.load(per_epoch / "checkpoint-epoch2.pt", weights_only=True)
            self.assert_states_equal(after["state"], last["ema_state"])

    def test_reused_run_preserves_earlier_epochs_and_initializes_before_rotation(self):
        from ado.brain import train
        from ado.brain.epoch_artifacts import generations

        def record_export(model, path, example, **options):
            path.write_bytes(b"synthetic ONNX")
            return 0.0

        def abort_export(model, path, example, **options):
            path.write_bytes(b"partial ONNX")
            raise RuntimeError("export interrupted")

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            data, out = root / "data", root / "run"
            data.mkdir()
            np.savez_compressed(data / "train-00000.npz", **synthetic(8, 13))
            np.savez_compressed(data / "val-00000.npz", **synthetic(8, 14))
            options = ["--data", str(data), "--out", str(out), "--batch", "4", "--dim", "16",
                       "--layers", "1", "--decoder-layers", "1", "--modes", "2", "--device", "cpu"]
            with patch.object(train, "export", side_effect=record_export):
                train.main([*options, "--epochs", "2", "--export-every-epoch"])
            old_markers = generations(path.name for path in out.iterdir())
            old_files = {path.name: path.read_bytes() for path in out.glob("*-epoch[12].*")}
            initial_path = out / "checkpoint-epoch2.pt"
            initial_state = torch.load(initial_path, weights_only=True)["state"]

            with patch.object(train, "export", side_effect=abort_export):
                with self.assertRaisesRegex(RuntimeError, "export interrupted"):
                    train.main([*options, "--epochs", "1", "--lr", "0", "--init", str(initial_path),
                                "--export-every-epoch"])
            current = out / "checkpoint-epoch1.pt"
            self.assert_states_equal(torch.load(current, weights_only=True)["state"], initial_state)
            self.assertFalse(initial_path.exists())
            self.assertFalse((out / "brain-epoch1.onnx").exists())
            self.assertFalse((out / "metrics.json").exists())
            archived = list((out / "previous-epochs").iterdir())
            self.assertEqual(len(archived), 1)
            self.assertEqual(generations(path.name for path in archived[0].iterdir()), old_markers)
            for filename, content in old_files.items():
                self.assertEqual((archived[0] / filename).read_bytes(), content)

            aborted_bytes = current.read_bytes()
            with patch.object(train, "export", side_effect=record_export):
                train.main([*options, "--epochs", "1", "--init", str(current)])
            preserved = list((out / "previous-epochs").glob("*/checkpoint-epoch1.pt"))
            self.assertCountEqual([path.read_bytes() for path in preserved],
                                  [aborted_bytes, old_files["checkpoint-epoch1.pt"]])
            self.assertTrue((out / "metrics.json").is_file())
            self.assertFalse((out / "brain-epoch1.onnx").exists())

    def test_raw_checkpoint_has_a_runnable_onnx_planner(self):
        from ado.brain import train
        from ado.brain.model import Brain, INPUTS

        model = Brain(dim=16, layers=1, decoder_layers=1, modes=2).eval()
        batch = synthetic(2, 9)
        example = train.inputs_at({name: torch.from_numpy(batch[name]) for name in INPUTS}, slice(None))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            train.save_epoch(out, model, None, {"epoch": 1, "val_ade": 1.0}, example, pass_v2=True)
            checkpoint = torch.load(out / "checkpoint-epoch1.pt", weights_only=True)
            self.assertNotIn("ema_state", checkpoint)
            self.assertEqual(checkpoint["metrics"]["evaluated_weights"], "raw")
            self.assert_states_equal(checkpoint["state"], model.state_dict())
            session_options = onnxruntime.SessionOptions()
            session_options.intra_op_num_threads = 1
            session = onnxruntime.InferenceSession(str(out / "brain-epoch1.onnx"), session_options,
                                                   providers=["CPUExecutionProvider"])
            self.assertEqual(session.get_modelmeta().custom_metadata_map["pass_v2"], "1")
            actual = session.run(None, {name: value.numpy() for name, value in example.items()})
            with torch.no_grad():
                expected = model(*(example[name] for name in INPUTS))
            for value, wanted in zip(actual, expected):
                np.testing.assert_allclose(value, wanted.numpy(), atol=1e-4)

    def test_bad_onnx_leaves_weights_and_metrics_available(self):
        from ado.brain import train
        from ado.brain.model import Brain

        def bad_export(model, path, example, **options):
            path.write_bytes(b"bad ONNX")
            return 0.5

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            model = Brain(dim=16, layers=1, decoder_layers=1, modes=2).eval()
            with patch.object(train, "export", side_effect=bad_export):
                with self.assertRaisesRegex(SystemExit, "Epoch 1 ONNX export differs"):
                    train.save_epoch(out, model, None, {"epoch": 1}, {})
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["checkpoint-epoch1.pt", "metrics-epoch1.json"])

"""Exercise epoch diagnostics and their checkpoint selection on synthetic shards."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import train
    from ado.brain.epoch_artifacts import EPOCH_ARTIFACT
    from tests.test_brain_training_objective import road, tensors


@unittest.skipIf(torch is None, "requires PyTorch")
class SafetyTraining(unittest.TestCase):
    def test_gates_and_step_metrics_survive_a_failed_gate_for_two_epochs(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            data, log = Path(temp), StringIO()
            out = data / "run"
            for split, speed in (("train-0", 0.), ("val-0", 6.), ("val-1", 0.)):
                batch = road(3, speed)
                batch["agent_mask"][:] = False
                np.savez(data / f"{split}.npz", **batch)
            with redirect_stdout(log):
                train.main(["--data", str(data), "--out", str(out), "--epochs", "2", "--batch", "2",
                            "--device", "cpu", "--dim", "8", "--heads", "2", "--layers", "1",
                            "--decoder-layers", "1", "--modes", "2", "--ema", ".9", "--stillness-weight", "1",
                            "--stable-offroad-heading", "--offroad-weight", "5", "--collision-weight", "4",
                            "--no-augment", "--limit-dropout", "0", "--gates", "--gate-max-red-creep", "0"])
            terms = [float(line.split()[-2]) for line in log.getvalue().splitlines() if line.startswith("step ")]
            self.assertEqual(len(terms), 4)
            report = json.loads((out / "metrics.json").read_text())
            for number, epoch in enumerate(report["history"], 1):
                gates = out / f"gates-epoch{number}.json"
                self.assertTrue(EPOCH_ARTIFACT.fullmatch(gates.name))
                verdict = json.loads(gates.read_text())
                self.assertFalse(verdict["passed"])
                self.assertEqual(verdict["evaluated_weights"], "ema")
                self.assertEqual(verdict["epoch"], number)
                self.assertEqual(verdict["gates"], epoch["gates"]["gates"])
                self.assertFalse(verdict["gates"]["red_max_total_creep_m"]["passed"])
                self.assertEqual(epoch["hold_probe"]["overall"]["samples"], 3)
                self.assertGreater(epoch["rollout_probe"]["cohorts"]["cone_bend"]["samples"], 0)
                first, last = terms[2*number-2:2*number]
                self.assertAlmostEqual(epoch["stillness_loss"], (2*first + last)/3, places=5)
            self.assertEqual(report["validation"]["hold_probe"], report["history"][-1]["hold_probe"])
            self.assertEqual(report["validation"]["model"]["hold_rate"],
                             report["validation"]["hold_probe"]["overall"]["chosen_true_stand_rate"])

    def test_validation_uses_travel_for_rocking_plans(self):
        data = tensors(road(2, 0.))
        data["future"][1, ::2, 0] = .2   # Zero end displacement, over a metre of logged travel.
        plans = torch.zeros_like(data["future"])
        plans[:, ::2, 0] = .2
        with patch.object(train, "predict", return_value=(plans, plans[:, None])):
            legacy = train.evaluate(None, data)
            scored = train.evaluate(None, data, path_holds=True)
        self.assertEqual((legacy["groups"]["hold"], legacy["model"]["hold_rate"]), (2, 1.))
        self.assertEqual((scored["groups"]["hold"], scored["model"]["hold_rate"]), (1, 0.))

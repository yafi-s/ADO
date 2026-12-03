"""End-to-end restart and serial-reference checks on small, generated replay archives."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from ado.brain.replay.synthetic import write_synthetic

try:
    import torch
    from ado.brain.model import Brain
    from ado.brain.rl import train
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
_WALL_TIME = {"observe_seconds", "model_seconds", "step_seconds", "warmup_observe_seconds",
              "warmup_model_seconds", "warmup_step_seconds", "collection_seconds", "learn_seconds",
              "train_seconds", "evaluation_seconds", "env_ticks_per_second", "physical_env_ticks_per_second"}


@unittest.skipIf(torch is None, "requires torch")
class WorkerTrainingTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".local"
        scratch.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(train.restore_rng, train.capture_rng("cpu"), "cpu")
        torch.set_num_threads(1)
        torch.manual_seed(913)
        model = Brain(dim=8, heads=2, layers=1, decoder_layers=1)
        initial = self.root / "initial.pt"
        torch.save(dict(config=model.config, state=model.state_dict(), pass_v2=True), initial)
        bank = self.root / "bank"
        _, town = write_synthetic(bank, seeds=(13, 14, 15), ticks=80)
        starts = self.root / "eval.json"
        starts.write_text(json.dumps([dict(scenario="synthetic-015.npz", tick=k) for k in (35, 40, 45)]))
        self.flags = ["--bank", str(bank), "--map", str(town), "--init", str(initial),
                      "--eval-starts", str(starts), "--envs", "5", "--eval-batch", "2", "--eval-every", "2",
                      "--horizon", "3", "--warmup-ticks", "2", "--episode-ticks", "5", "--hold-ticks", "5",
                      "--epochs", "1", "--minibatch", "4", "--threads", "1", "--no-export"]

    def run_trainer(self, out, extra):
        with redirect_stdout(StringIO()):
            train.main([*self.flags, "--out", str(self.root / out), *extra])
        return torch.load(self.root / out / "last.pt", map_location="cpu", weights_only=True)

    def same(self, a, b, path="checkpoint"):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b), path)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys(), path)
            for k in a:
                if k not in _WALL_TIME:
                    self.same(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b), path)
            for i, (x, y) in enumerate(zip(a, b)):
                self.same(x, y, f"{path}[{i}]")
        else:
            self.assertEqual(a, b, path)

    def test_seeded_workers_and_mid_choice_resume(self):
        focus = self.root / "focus.json"
        focus.write_text('[{"scenario":"synthetic-013.npz","tick":40},{"scenario":"synthetic-014.npz","tick":42}]')
        options = ["--env-workers", "2", "--scope", "score", "--focus-starts", str(focus), "--focus-share", "1"]
        first = self.run_trainer("whole", [*options, "--iters", "4"])
        second = self.run_trainer("repeat", [*options, "--iters", "4"])
        self.same(first, second)
        partial = self.run_trainer("restart", [*options, "--iters", "1"])
        self.assertIn("pending", partial["tracker"])
        self.assertEqual(partial["row"]["warmup_ticks"], 10)
        self.assertEqual(partial["row"]["focus_starts"], 5)
        resumed = self.run_trainer("restart", [*options, "--iters", "4", "--resume"])
        self.same(first, resumed)
        rows = [json.loads(s) for s in (self.root / "restart" / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(sum(r["focus_starts"] for r in rows), 5 + sum(r["episodes"] for r in rows))
        self.assertEqual(resumed["baseline"]["fixed_start_count"], 3)
        self.assertEqual(resumed["settings"]["env_workers"], 2)

    def test_serial_default_matches_original_checkpoint_and_metrics(self):
        git = shutil.which("git")
        if git is None:
            self.skipTest("the pinned reference commit requires a local Git checkout")
        ref = subprocess.run([git, "--no-optional-locks", "archive", "--format=zip", "77702c2", "ado"],
                             cwd=ROOT, capture_output=True, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
        if ref.returncode:
            self.skipTest("local reference commit 77702c2 is unavailable")
        code = self.root / "reference"
        with ZipFile(BytesIO(ref.stdout)) as archive:
            archive.extractall(code)
        original = self.root / "original"
        subprocess.run([sys.executable, "-B", "-m", "ado.brain.rl.train", *self.flags,
                        "--out", str(original), "--iters", "4"], cwd=code,
                       env=dict(os.environ, PYTHONPATH=str(code)), check=True, stdout=subprocess.DEVNULL)
        actual = self.run_trainer("in-process", ["--env-workers", "0", "--iters", "4"])
        expected = torch.load(original / "last.pt", map_location="cpu", weights_only=True)

        def original_metrics(report):
            fields = dict(report)
            self.assertEqual(fields.pop("unseen_red"), 0)
            self.assertEqual(fields.pop("unseen_red_per_hour"), 0. if fields["driving_hours"] else None)
            if "evaluation" in fields:
                fields["evaluation"] = original_metrics(fields["evaluation"])
            return fields

        replay = dict(actual["replay"])
        self.assertEqual(replay["version"], 3)
        self.assertEqual(expected["replay"]["version"], 1)
        history = replay.pop("seen_history")
        self.assertEqual(history["shape"], replay["slow_tick"]["shape"])
        self.assertEqual(np.dtype(history["dtype"]), np.dtype(np.uint64))
        replay["version"] = expected["replay"]["version"]
        actual = dict(actual, replay=replay, baseline=original_metrics(actual["baseline"]),
                      best_evaluation=original_metrics(actual["best_evaluation"]), row=original_metrics(actual["row"]))
        self.same(expected, actual)
        logs = [(f / "metrics.jsonl").read_text().splitlines() for f in (original, self.root / "in-process")]
        self.same([json.loads(x) for x in logs[0]], [original_metrics(json.loads(x)) for x in logs[1]], "metrics")

    def test_cli_refuses_amp_on_cpu(self):
        args = train.parser().parse_args([*self.flags, "--amp", "--device", "cpu",
                                         "--out", str(self.root / "amp"), "--iters", "1"])
        with self.assertRaisesRegex(ValueError, "amp.*CUDA"):
            train.run(args)

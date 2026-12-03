"""Exercise the candidate critic commands and the existing PPO initializer on a small replay bank."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain.replay.synthetic import write_synthetic

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain.model import Brain
    from ado.brain.replay.runner import _load_checkpoint
    from ado.brain.rl import critic, train


@unittest.skipIf(torch is None, "requires PyTorch")
class CriticCommandsTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / ".local"
        root.mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(train.restore_rng, train.capture_rng("cpu"), "cpu")
        torch.set_num_threads(1)
        torch.manual_seed(813)
        self.base = self.root / "planner.pt"
        brain = Brain(dim=12, heads=2, layers=1, decoder_layers=1)
        torch.save(dict(state=brain.state_dict(), config=brain.config, pass_v2=True), self.base)
        self.bank = self.root / "bank"
        paths, map_path = write_synthetic(self.bank, seeds=(13, 14, 15), ticks=80)
        release = 42
        with np.load(paths[-1]) as archive:
            fields = dict(archive)
        hazard = dict(kind="stalled", placed=True, station_m=float(fields["station"][release]) + 15., tow_tick=-1)
        np.savez_compressed(paths[-1], **dict(fields, hazards=json.dumps([hazard])))
        self.starts = self.root / "eval.json"
        self.starts.write_text(json.dumps([dict(scenario=paths[-1].name, tick=t) for t in (release, release + 1)]))
        self.replay = ["--bank", str(self.bank), "--map", str(map_path), "--eval-starts", str(self.starts),
                       "--threads", "1", "--episode-ticks", "8", "--warmup-ticks", "2"]
        self.collect = ["collect", *self.replay, "--cars", "16", "--hold", "4", "--k", "3",
                        "--own", "1", "--pre", "0", "--every", "1"]
        self.fitted = self.root / "fitted.pt"

    def command(self, flags):
        with redirect_stdout(StringIO()):
            self.assertEqual(critic.main(flags), 0)

    def test_collect_fit_drive_and_ppo_init(self):
        archive = self.root / "examples.npz"
        self.command([*self.collect, "--init", str(self.base), "--out", str(archive)])
        with np.load(archive, allow_pickle=False) as rows:
            self.assertEqual(set(rows["seed"]), {13, 14})
            meta = json.loads(rows["metadata"].item())
            self.assertEqual(meta["stats"]["kept"], len(rows["target"]))
            np.testing.assert_array_equal(rows["target"], rows["ret"])
        self.command(["fit", str(archive), "--init", str(self.base), "--out", str(self.fitted),
                      "--epochs", "2", "--batch", "8", "--layers", "1", "--tau", ".75", "--test-seeds", "14"])
        fitted, _, _ = _load_checkpoint(self.fitted, None)
        self.assertEqual(fitted.config["critic"], {"layers": 1, "tau": .75})
        self.assertGreater(fitted.critic.out[-1].weight.abs().sum().item(), 0.)

        for answer, window, cost in (("bootstrap", "3", 0.), ("long", "6", .03)):
            self.command([*self.collect, "--answer", answer, "--k", window,
                          "--init", str(self.fitted), "--out", str(archive)])
            with np.load(archive, allow_pickle=False) as rows:
                meta = json.loads(rows["metadata"].item())
                self.assertEqual(meta["over_limit_cost"], cost)
                self.assertGreater(len(rows["target"]), 0)
                np.testing.assert_allclose(rows["target"], rows["ret"] + meta["discount"]**int(window) * rows["boot"],
                                           atol=1e-5)
        report = self.root / "drive.json"
        self.command(["drive", *self.replay, "--init", str(self.fitted), "--batch-size", "2",
                      "--env-workers", "2", "--taus", ".5", "2", "--json", str(report)])
        sweep = json.loads(report.read_text())
        self.assertEqual([row["tau"] for row in sweep["runs"]], [None, .5, 2.])
        for row in sweep["runs"]:
            self.assertEqual(row["episodes"], 2)
            self.assertEqual(row["obstacles"]["eligible_starts"], 2)
            self.assertEqual([s["start_index"] for s in row["obstacles"]["starts"]], [0, 1])

        out = self.root / "ppo"
        with redirect_stdout(StringIO()):
            train.main([*self.replay, "--init", str(self.fitted), "--out", str(out), "--envs", "3",
                        "--horizon", "5", "--iters", "1", "--epochs", "1", "--minibatch", "4",
                        "--scope", "score", "--no-export"])
        saved = torch.load(out / "last.pt", weights_only=True)
        self.assertEqual(saved["config"]["critic"], fitted.config["critic"])
        self.assertEqual(saved["row"]["decision_count"], 9)
        self.assertEqual(saved["baseline"]["obstacles"]["eligible_starts"], 2)
        for key, tensor in fitted.critic.state_dict().items():
            self.assertTrue(torch.equal(saved["state"]["critic." + key], tensor))

    def test_drive_exports_selected_temperature_without_changing_the_checkpoint(self):
        try:
            import onnx
            import onnxruntime
        except ImportError:
            self.skipTest("requires ONNX and ONNX Runtime")
        from ado.brain.model import add_critic
        from ado.brain.runtime import INPUTS

        model, _, _ = _load_checkpoint(self.base, None)
        add_critic(model, tau=2.)
        with torch.no_grad():
            model.critic.out[-1].reset_parameters()
        torch.save(dict(config=model.config, state=model.state_dict(), pass_v2=True), self.fitted)
        export, metrics = self.root / "driver.onnx", self.root / "result.json"
        self.command(["drive", *self.replay, "--init", str(self.fitted), "--tau", ".5",
                      "--onnx", str(export), "--json", str(metrics)])
        self.assertLess(json.loads(metrics.read_text())["onnx_max_abs_error"], 1e-4)
        proto = onnx.load(str(export))
        metadata = {entry.key: entry.value for entry in proto.metadata_props}
        self.assertEqual(json.loads(metadata["config"])["critic"], {"layers": 2, "tau": .5})
        self.assertEqual([x.name for x in proto.graph.input], list(INPUTS))
        self.assertEqual([x.name for x in proto.graph.output], ["paths", "logits"])
        self.assertEqual(_load_checkpoint(self.fitted, None)[0].config["critic"]["tau"], 2.)

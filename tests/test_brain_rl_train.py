"""Exercise the CLI, selection and resume through real, synthetic replay episodes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain import scene
from ado.brain.replay.synthetic import write_synthetic

try:
    import torch
    from ado.brain.model import Brain
    from ado.brain.rl import train
    from ado.brain.rl.inputs import load_pools, seed_range
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class ReplayTrainingTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / ".local"
        scratch.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bank = self.root / "bank"
        _, self.map = write_synthetic(self.bank, seeds=(1, 13, 14, 15), ticks=65)
        self.starts = self.root / "starts.json"
        self.starts.write_text(json.dumps([dict(scenario="synthetic-014.npz", tick=23),
                                          dict(scenario=2, tick=30), dict(scenario=3, tick=25)]))

    def test_seed_selection_and_fixed_indices(self):
        pools = load_pools(self.bank, self.map, self.starts)
        self.assertEqual(pools.manifest["training_seeds"], [13])
        self.assertEqual(pools.manifest["evaluation_seeds"], [14, 15])
        self.assertEqual(pools.pairs.tolist(), [[0, 23], [0, 30], [1, 25]])
        overlapping = load_pools(self.bank, self.map, self.starts, train_seeds=seed_range("13:15"))
        self.assertEqual(overlapping.manifest["training_seeds"], [13])
        with self.assertRaisesRegex(ValueError, "outside"):
            load_pools(self.bank, self.map, self.starts, eval_seeds=seed_range("14"))
        self.starts.write_text('[{"scenario":0,"tick":24}]')
        with self.assertRaisesRegex(ValueError, "outside"):
            load_pools(self.bank, self.map, self.starts)

    def assert_tree_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_tree_equal(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_resumed_run_matches_every_weight_action_and_metric(self):
        try:
            import onnxruntime
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("requires ONNX and ONNX Runtime")
        initial = self.root / "initial.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            brain = Brain(dim=8, heads=2, layers=1, decoder_layers=1, dropout=.2, speed_dropout=.2)
        ema = dict(brain.state_dict())
        ema["score.2.bias"] = ema["score.2.bias"] + 1
        plain = self.root / "checkpoint.pt"
        torch.save(dict(state=brain.state_dict(), config=brain.config), plain)
        (self.root / "metrics.json").write_text(json.dumps({"config": brain.config, "arguments": {"pass_v2": True}}))
        self.assertTrue(train._starting_planner(plain, None)[2])
        torch.save(dict(state=brain.state_dict(), config=brain.config, pass_v2=False), plain)
        self.assertFalse(train._starting_planner(plain, None)[2])
        torch.save(dict(state=brain.state_dict(), ema_state=ema, config=brain.config,
                        metrics={"evaluated_weights": "ema", "arguments": {"pass_v2": True}}), initial)
        logged = self.root / "logged"
        logged.mkdir()
        arrays = {key: np.zeros((7, *shape), dtype=dtype) for key, (shape, dtype) in scene.ARRAYS.items()}
        arrays["ego"] = np.arange(7, dtype=np.float32)[:, None]
        np.savez(logged / "train-0.npz", **arrays, future=np.ones((7, 8, 2), dtype=np.float32))

        flags = ["--bank", str(self.bank), "--map", str(self.map), "--eval-starts", str(self.starts),
                 "--init", str(initial), "--envs", "3", "--eval-batch", "2", "--horizon", "3",
                 "--episode-ticks", "5", "--warmup-ticks", "2", "--eval-every", "2", "--epochs", "2", "--minibatch", "4",
                 "--supervised", str(logged), "--supervised-coef", ".05", "--threads", "1",
                 "--train-seeds", "13:13", "--eval-seeds", "14:15"]
        full, split = self.root / "full", self.root / "split"
        prior_threads = torch.get_num_threads()
        prior_determinism = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(train.restore_rng, train.capture_rng("cpu"), "cpu")
        self.addCleanup(torch.set_num_threads, prior_threads)
        self.addCleanup(torch.use_deterministic_algorithms, prior_determinism)
        train.main([*flags, "--out", str(full), "--iters", "5"])
        train.main([*flags, "--out", str(split), "--iters", "2"])
        # Emulate a power loss during the append after checkpoint 2 was published.
        log = split / "metrics.jsonl"
        log.write_bytes(log.read_bytes().splitlines(keepends=True)[0] + b'{"iteration"')
        train.main([*flags, "--out", str(split), "--iters", "5", "--resume"])
        filenames = {p.name for p in split.glob("*.pt")}
        self.assertEqual(filenames, {"start.pt", "best.pt", "last.pt", "last-1.pt", "last-2.pt"})
        for name in sorted(filenames):
            a = torch.load(full / name, map_location="cpu", weights_only=True)
            b = torch.load(split / name, map_location="cpu", weights_only=True)
            for field in ("state", "value", "optimizer", "iteration", "baseline", "best_evaluation",
                          "best_iteration", "replay", "rng", "tracker"):
                self.assert_tree_equal(a[field], b[field])
            if name == "start.pt":
                self.assert_tree_equal(a["state"], ema)
                self.assertEqual(a["baseline"]["initial_weights"], "ema")
            if name == "last.pt":
                self.assertEqual(a["iteration"], 5)
                self.assertGreater(a["row"]["supervised_loss"], 0)

        for file in ("best.onnx", "last.onnx", "baseline.json"):
            self.assertEqual((full / file).read_bytes(), (split / file).read_bytes())
        def learning_rows(path):
            rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            return [{k: v for k, v in row.items() if not k.endswith(("_seconds", "_per_second"))
                     or k in ("offroad_seconds", "oncoming_seconds")} for row in rows]
        rows = learning_rows(split)
        self.assertEqual(rows, learning_rows(full))
        self.assertEqual([r["iteration"] for r in rows], [1, 2, 3, 4, 5])
        self.assertEqual([r["iteration"] for r in rows if "evaluation" in r], [2, 4])
        self.assertIsNone(rows[0]["mean_episode_return"])

    def small_run(self):
        self.addCleanup(train.restore_rng, train.capture_rng("cpu"), "cpu")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        torch.manual_seed(6)
        brain = Brain(dim=8, heads=2, layers=1, decoder_layers=1)
        initial = self.root / "small.pt"
        torch.save(dict(state=brain.state_dict(), config=brain.config, pass_v2=True), initial)
        return ["--bank", str(self.bank), "--map", str(self.map), "--eval-starts", str(self.starts),
                "--init", str(initial), "--envs", "1", "--eval-batch", "1", "--episode-ticks", "5",
                "--horizon", "2", "--epochs", "1", "--minibatch", "2", "--threads", "1", "--no-export"]

    def test_named_responses_and_parameter_file_with_default_warmup(self):
        flags = self.small_run()
        self.starts.write_text('[{"scenario":"synthetic-014.npz","tick":42}]')
        config = {"version": 1, "braking_per_unit_mps2": 4.5}
        path = self.root / "response.json"
        path.write_text(json.dumps(config))
        for label, choice, expected in (("default", [], "ado-ego-response-1"),
                                        ("baseline", ["--response", "follower-table"], "follower-table"),
                                        ("file", ["--response", str(path)], config)):
            with self.subTest(choice=label):
                out = self.root / label
                train.main([*flags, *choice, "--out", str(out), "--iters", "1"])
                saved = torch.load(out / "last.pt", weights_only=True)
                settings, row, evaluation = saved["settings"], saved["row"], saved["baseline"]
                self.assertEqual(settings["response"], expected)
                self.assertEqual((settings["warmup_ticks"], settings["hold_ticks"]), (20, 1))
                self.assertEqual((row["physical_ticks"], row["warmup_ticks"], row["valid_ticks"]), (2, 2, 0))
                self.assertEqual((row["decision_count"], row["driving_hours"], row["env_ticks_per_second"]), (0, 0, 0))
                self.assertGreater(row["physical_env_ticks_per_second"], 0)
                self.assertIsNone(row["policy_loss"])
                self.assertEqual(evaluation["warmup_ticks"], 20)
                self.assertEqual(evaluation["physical_ticks"] - evaluation["valid_ticks"], 20)

    def test_resume_mid_warmup_and_mid_choice(self):
        flags = self.small_run() + ["--warmup-ticks", "3", "--hold-ticks", "4"]
        # Keep this short episode free of early contact or light terminations.
        # The third action reaches release, and the next four make one decision.
        for path in self.bank.glob("synthetic-*.npz"):
            with np.load(path) as data:
                arrays = dict(data)
            arrays["actor_kind"].fill(0)
            arrays["route_signals"] = arrays["route_signals"][:0]
            np.savez_compressed(path, **arrays)
        full, split = self.root / "whole", self.root / "resumed"
        train.main([*flags, "--out", str(full), "--iters", "4"])
        train.main([*flags, "--out", str(split), "--iters", "1"])
        train.main([*flags, "--out", str(split), "--iters", "2", "--resume"])
        second = torch.load(split / "last.pt", weights_only=True)
        self.assertEqual((second["row"]["valid_ticks"], second["row"]["decision_count"]), (1, 0))
        train.main([*flags, "--out", str(split), "--iters", "4", "--resume"])
        rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["valid_ticks"] for r in rows], [0, 1, 2, 2])
        self.assertEqual([r["decision_count"] for r in rows], [0, 0, 0, 2])
        self.assertEqual([r["episodes"] for r in rows], [0, 0, 0, 1])
        for row in rows:
            self.assertAlmostEqual(row["env_ticks_per_second"] * row["train_seconds"], row["valid_ticks"])
            self.assertAlmostEqual(row["physical_env_ticks_per_second"] * row["train_seconds"], 2)
        last = [torch.load(out / "last.pt", weights_only=True) for out in (full, split)]
        for field in ("state", "value", "optimizer", "tracker", "replay", "rng"):
            self.assert_tree_equal(last[0][field], last[1][field])
        for change in (["--warmup-ticks", "2"], ["--hold-ticks", "1"], ["--response", "follower-table"]):
            changed = train.parser().parse_args([*flags, *change, "--out", str(split), "--iters", "4", "--resume"])
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "settings differ"):
                train.run(changed)

    def test_selection_uses_progress_floor_and_combined_event_rate(self):
        base = dict(valid_ticks=10, progress_m=100., contacts_per_hour=3., red_lights_per_hour=1.,
                    mean_episode_return=20.)
        key = lambda row, rule="safety": train.selection_key(row, base, rule, .9)
        self.assertIsNone(key(dict(base, progress_m=89.99, contacts_per_hour=0)))
        self.assertGreater(key(dict(base, progress_m=90, red_lights_per_hour=0)), key(base))
        self.assertLess(key(dict(base, contacts_per_hour=1, red_lights_per_hour=4)), key(base))
        self.assertGreater(key(dict(base, mean_episode_return=21), "return"), key(base, "return"))
        self.assertGreater(key(dict(base, progress_m=101), "progress"), key(base, "progress"))
        backwards = dict(base, progress_m=-10.)
        self.assertIsNone(train.selection_key(dict(backwards, progress_m=-9.5), backwards, "safety", .9))
        hourly = dict(base, progress_m_per_hour=1000.)
        self.assertIsNone(train.selection_key(dict(hourly, progress_m_per_hour=899.), hourly, "safety", .9, "per-hour"))

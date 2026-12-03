"""Synthetic resume equivalence and recovery at checkpoint publication boundaries."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ado.brain.replay.synthetic import write_synthetic

try:
    import torch
    from ado.brain.rl.checkpoint import (capture_rng, latest, replay_state, restore_replay, restore_rng,
                                         save_last, save_start, update_best)
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        root = Path(".local")
        root.mkdir(exist_ok=True)
        work = TemporaryDirectory(dir=root)
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)

    def test_replay_roundtrip_preserves_tracks_rng_and_future_transitions(self):
        paths, map_path = write_synthetic(self.out, seeds=(13,), ticks=45)
        bank, town = ScenarioBank(Scenario.load(p) for p in paths), MapPack.load(map_path)
        args = dict(episode_ticks=4, sampler="uniform")
        env = ReplayEnv(bank, town, 3, seed=92, **args)
        drive = np.zeros((3, 8, 2), np.float32)
        drive[:, :, 0] = np.arange(1, 9) * 1.5
        env.step(drive)
        tick = env.ticks[1]
        env.scorer.history[1][np.int32(-8)] = (tick, np.bool_(True))
        env.scorer.tracks[np.int64(1)] = {np.int32(-8): (tick, np.int8(1), np.int64(-1),
                                                         env._frame.actors[1, 0].copy())}
        env.scorer.next_key = -9
        env.scorer.has_anonymous[np.int32(0)] = True
        env.extra_warmup_ticks = np.array([1, 2, 0], dtype=np.uint8)
        packed = replay_state(env)
        replay_file = save_start(self.out, packed)
        self.assertLess(replay_file.stat().st_size, 100_000)
        loaded = torch.load(replay_file, weights_only=True)
        restored = ReplayEnv(bank, town, 3, seed=111, **args)
        restore_replay(restored, loaded)
        self.assertEqual(packed, replay_state(restored))
        for _ in range(10):  # Includes two independent sampler autoresets per slot.
            obs = restored.observe()
            for name, actual in env.observe().items():
                np.testing.assert_array_equal(actual, obs[name])
            left, right = env.step(drive), restored.step(drive)
            for key in ("controls", "ego", "station", "scenario_ids", "ticks", "done", "reason"):
                np.testing.assert_array_equal(getattr(left, key), getattr(right, key))
            for key, term in left.terms.items():
                np.testing.assert_array_equal(term, right.terms[key])
        self.assertEqual(replay_state(env), replay_state(restored))

    def test_process_rng_survives_weights_only_roundtrip(self):
        previous = capture_rng("cpu")
        self.addCleanup(restore_rng, previous, "cpu")
        checkpoint = save_start(self.out, previous)
        a = random.random(), np.random.normal(), torch.rand(8)
        restore_rng(torch.load(checkpoint, weights_only=True), "cpu")
        b = random.random(), np.random.normal(), torch.rand(8)
        self.assertEqual(a[:2], b[:2])
        torch.testing.assert_close(a[2], b[2], rtol=0, atol=0)

    def test_rotates_and_recovers_from_failed_last_write_and_best_copy(self):
        start = save_start(self.out, {"i": 0})
        self.assertEqual(latest(self.out), start)
        with self.assertRaises(FileExistsError):
            save_start(self.out, {"i": 99})
        for i in range(1, 6):
            source = save_last(self.out, {"i": i})
            if i == 1:
                update_best(self.out, source)
        expected = {"start.pt": 0, "best.pt": 1, "last-2.pt": 3, "last-1.pt": 4, "last.pt": 5}
        self.assertEqual({p.name: torch.load(p, weights_only=True)["i"] for p in self.out.iterdir()}, expected)
        with patch("torch.save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            save_last(self.out, {"i": 6})
        self.assertEqual(torch.load(latest(self.out), weights_only=True)["i"], 5)
        source = save_last(self.out, {"i": 6})
        with patch("os.link", side_effect=OSError("link unsupported")):
            with patch("shutil.copyfileobj", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                update_best(self.out, source)
            self.assertEqual(torch.load(latest(self.out), weights_only=True)["i"], 6)
            update_best(self.out, source)
        expected.update({"best.pt": 6, "last-2.pt": 4, "last-1.pt": 5, "last.pt": 6})
        self.assertEqual({p.name: torch.load(p, weights_only=True)["i"] for p in self.out.iterdir()}, expected)

"""Check focused sampling against the same capture and tick rules as replay."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np

from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ado.brain.replay.synthetic import write_synthetic
from ado.brain.rl.focus import FocusedStartSampler
from ado.brain.rl.inputs import load_selection, seed_range


class FocusedStartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = Path(__file__).resolve().parents[1] / ".local"
        scratch.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.bank = cls.root / "bank"
        _, cls.map = write_synthetic(cls.bank, seeds=(1, 13, 14, 15, 16), ticks=70)
        nested = cls.bank / "district"
        nested.mkdir()
        (cls.bank / "synthetic-013.npz").rename(nested / "synthetic-013.npz")
        shutil.copyfile(cls.bank / "synthetic-014.npz", cls.bank / "another-014.npz")
        cls.fixed = cls.root / "fixed.json"
        cls.fixed.write_text('[{"scenario":"synthetic-014.npz","tick":25}]', encoding="utf-8")

    def setUp(self):
        self.starts = self.root / "focus.json"

    def _write(self, *pairs):
        self.starts.write_text(json.dumps([dict(scenario=sid, tick=tick) for sid, tick in pairs]),
                               encoding="utf-8-sig")

    def _selection(self, **options):
        return load_selection(self.bank, self.map, self.fixed, eval_seeds=seed_range("14:15"), **options)

    def _focus(self, selection, probability=1., **options):
        return selection.load_focus(self.starts, probability, episode_ticks=5, warmup_ticks=2, **options)

    def test_ordered_selection_and_streamed_focus_resolution(self):
        with patch.object(Scenario, "load", side_effect=AssertionError("selection unpacked an archive")):
            selected = self._selection()
        self.assertEqual(selected.manifest["training"], ["district/synthetic-013.npz", "synthetic-016.npz"])
        self.assertEqual(selected.manifest["evaluation_seeds"], [14])
        np.testing.assert_array_equal(selected.pairs, [[0, 25]])

        self._write(("district\\synthetic-013.npz", 25), (1, 25), ("synthetic-016.npz", 27))
        load = Scenario.load
        captures = []

        def tracked_load(path):
            self.assertTrue(all(previous() is None for previous in captures))
            scenario = load(path)
            captures.append(ref(scenario))
            return scenario

        with patch.object(Scenario, "load", side_effect=tracked_load) as unpack:
            sampler = self._focus(selected)
        self.assertEqual([call.args[0] for call in unpack.call_args_list], list(selected.training_paths))
        self.assertTrue(all(previous() is None for previous in captures))
        self.assertEqual(sampler.entry_count, 3)
        self.assertEqual(sampler.content_sha256, hashlib.sha256(self.starts.read_bytes()).hexdigest())
        expected = np.array([[0, 25], [0, 25], [1, 27]])[np.random.default_rng(311).integers(3, size=64)]
        np.testing.assert_array_equal(sampler(None, 64, np.random.default_rng(311)), expected)
        self.assertEqual(sampler.focus_starts, 64)

    def test_rejects_withheld_seeds_and_invalid_windows_at_zero_probability(self):
        selected = self._selection(train_seeds=seed_range("13"))
        cases = [
            (("another-014.npz", 26), r"another-014\.npz at tick 26 uses withheld evaluation seed 14"),
            (("synthetic-015.npz", 25), r"synthetic-015\.npz at tick 25 uses withheld evaluation seed 15"),
            (("synthetic-016.npz", 25), r"synthetic-016\.npz at tick 25 is outside"),
            (("synthetic-001.npz", 25), r"synthetic-001\.npz at tick 25 is outside"),
            ((1, 21), r"district/synthetic-013\.npz at tick 21 is not a legal start"),
            ((1, 67), r"district/synthetic-013\.npz at tick 67 is not a legal start"),
            ((1, True), r"invalid tick True for district/synthetic-013\.npz"),
            (("missing.npz", 25), r"unknown scenario 'missing\.npz' at tick 25"),
        ]
        for pair, message in cases:
            with self.subTest(pair=pair):
                self._write((1, 25), pair)
                with self.assertRaisesRegex(ValueError, r"focus\.json: " + message):
                    self._focus(selected, 0.)
        for probability in (float("nan"), -.1, 1.1):
            with self.subTest(probability=probability):
                self._write((1, 25))
                with self.assertRaisesRegex(ValueError, "probability must be between"):
                    self._focus(selected, probability)

    def test_focus_count_tracks_branch_even_when_both_draw_the_same_release(self):
        class SameStartPool:
            def sample(self, count, rng):
                return np.tile([0, 25], (count, 1))

        probability = .4
        sampler = FocusedStartSampler([(0, 25)], probability, content_sha256="fixture")
        expected = np.random.default_rng(736).random(64) < probability
        starts = sampler(SameStartPool(), 64, np.random.default_rng(736))
        np.testing.assert_array_equal(starts, np.tile([0, 25], (64, 1)))
        self.assertEqual(sampler.focus_starts, int(expected.sum()))

    def test_rejects_capture_clearance_inside_warmup(self):
        selected = self._selection(train_seeds=seed_range("13"))
        source = selected.load_training().scenarios[0]
        actors, kinds = source.actors.copy(), source.actor_kind.copy()
        actors[39, 0, :5] = source.ego[39]
        actors[39, 0, 5:] = [2., 1., 0., 0.]
        kinds[39, 0] = 1
        scenario = replace(source, actors=actors, actor_kind=kinds)
        self.assertTrue(scenario.tick_ok[39:46].all())
        self.assertTrue(scenario.start_ok[40])
        self.assertFalse(scenario.start_ok[39])
        self._write((1, 40))
        with self.assertRaisesRegex(ValueError, r"district/synthetic-013\.npz at tick 40 is not a legal start"):
            self._focus(selected, training=ScenarioBank([scenario]))

    def test_replay_reset_and_snapshot_count_all_sampled_starts(self):
        self._write((1, 25), (1, 31), ("synthetic-016.npz", 27))
        selection = self._selection()
        bank = selection.load_training()
        town = MapPack.load(self.map)

        def environment(probability):
            sampler = self._focus(selection, probability, training=bank)
            return ReplayEnv(bank, town, 3, episode_ticks=5, warmup_ticks=2, sampler=sampler)

        original = environment(1.)
        self.assertEqual(original.sampler.focus_starts, 3)
        original.reset(slots=[2])
        self.assertEqual(original.sampler.focus_starts, 4)
        original.reset([(0, 25)], slots=[1])
        self.assertEqual(original.sampler.focus_starts, 4)
        state = original.snapshot()
        restored = environment(1.)
        restored.restore(state)
        self.assertEqual(restored.sampler.focus_starts, 4)
        with self.assertRaisesRegex(ValueError, "snapshot sampler differs"):
            environment(.5).restore(state)

        paths = np.zeros((3, 8, 2), dtype=np.float32)
        paths[:, :, 0] = np.arange(1, 9) * 2
        for _ in range(7):
            left, right = original.step(paths), restored.step(paths)
            np.testing.assert_array_equal(left.done, right.done)
        np.testing.assert_array_equal(original.start_ticks, restored.start_ticks)
        np.testing.assert_array_equal(original.scenario_ids, restored.scenario_ids)
        self.assertEqual(original.sampler.focus_starts, 7)
        self.assertEqual(restored.sampler.focus_starts, 7)

    def test_zero_probability_preserves_uniform_rng_draws(self):
        self._write((1, 25))
        selection = self._selection()
        bank = selection.load_training()
        town = MapPack.load(self.map)
        options = dict(episode_ticks=5, warmup_ticks=2, seed=254)
        sampler = self._focus(selection, 0., training=bank)
        focused = ReplayEnv(bank, town, 12, sampler=sampler, **options)
        uniform = ReplayEnv(bank, town, 12, sampler="uniform", **options)
        np.testing.assert_array_equal(focused.scenario_ids, uniform.scenario_ids)
        np.testing.assert_array_equal(focused.start_ticks, uniform.start_ticks)
        self.assertEqual(focused.rng.bit_generator.state, uniform.rng.bit_generator.state)
        self.assertEqual(sampler.focus_starts, 0)


if __name__ == "__main__":
    unittest.main()

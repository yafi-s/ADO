"""Check the counts behind the synthetic throughput report."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain import scene
from ado.brain.replay.bench import options, run_case
from ado.brain.replay.data import MapPack, Scenario, ScenarioBank
from ado.brain.replay.synthetic import write_synthetic


class ReplayBenchTests(unittest.TestCase):
    def test_every_vector_step_observes_and_replans_and_resets_are_counted(self):
        batches = []

        class CountingPolicy:
            def act(self, observation):
                batches.append(len(observation["ego"]))
                return np.zeros((batches[-1], scene.FUTURE_STEPS, 2), np.float32)

        args = options(["--warmup", "1", "--ticks", "2", "--repeats", "2", "--episode-ticks", "2",
                        "--warmup-ticks", "2"])
        with TemporaryDirectory() as tmp:
            paths, map_path = write_synthetic(Path(tmp), seeds=(13,), ticks=48)
            bank = ScenarioBank([Scenario.load(paths[0])])
            map_pack = MapPack.load(map_path)
            run = run_case(bank, map_pack, CountingPolicy(), 3, args)
            args.warmup_ticks = 0
            rollback = run_case(bank, map_pack, None, 3, args)
        self.assertEqual(batches, [3] * 5)
        self.assertEqual(run["env_ticks"], 12)
        self.assertEqual(run["reset_slots"], 3)
        self.assertEqual(run["warmup_ticks"], 6)
        self.assertEqual(run["scored_ticks"], 6)
        self.assertEqual(run["scored_fraction"], .5)
        self.assertAlmostEqual(run["scored_ticks_per_s"], 6 / run["wall_s"])
        self.assertEqual(rollback["scored_ticks"], rollback["env_ticks"])
        self.assertEqual(rollback["warmup_ticks"], 0)
        self.assertEqual(rollback["reset_slots"], 6)
        self.assertAlmostEqual(run["nonmodel_ms_per_vector_step"] +
                               run["policy_transfer_model_argmax_ms_per_vector_step"], run["mean_vector_step_ms"])
        self.assertEqual(run["legal_release_ranges"][0]["seed"], 13)
        self.assertEqual([sample["env_ticks"] for sample in run["samples"]], [6, 6])
        self.assertAlmostEqual(sum(run["phase_s"].values()), run["wall_s"])
        self.assertAlmostEqual(sum(run["phase_pct"].values()), 100)
        self.assertAlmostEqual(run["env_ticks_per_s"], 12 / run["wall_s"])
        self.assertGreater(run["phase_s"]["policy"], 0)
        self.assertGreater(run["initial_active_tokens"]["lane"]["min"], 0)


if __name__ == "__main__":
    unittest.main()

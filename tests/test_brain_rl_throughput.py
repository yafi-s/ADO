"""Dense replay benchmark fixtures and like-for-like time comparisons."""
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain.replay import Scenario
from ado.brain.rl.throughput import comparisons, write_dense


class DenseBenchmarkTest(unittest.TestCase):
    def test_dense_fixture_uses_tracked_road_users_and_legal_training_starts(self):
        with TemporaryDirectory() as folder:
            paths, _ = write_dense(folder, ticks=44)
            for path in paths:
                scenario = Scenario.load(path)
                self.assertEqual(scenario.split, "train")
                self.assertEqual(scenario.actors.shape, (44, 96, 9))
                np.testing.assert_array_equal((scenario.actor_kind > 0).sum(axis=1), np.full(44, 80))
                self.assertEqual(len(np.unique(scenario.actor_id[0, :80])), 80)
                self.assertTrue((scenario.actor_id[:, 80:] == -1).all())
                self.assertGreater(len(scenario.valid_starts(4, 1)), 0)

    def test_ratios_require_matching_ppo_rows(self):
        hosts = [dict(workers=0, seconds=[.8]), dict(workers=4, seconds=[.23, .27]),
                 dict(workers=0, seconds=[.7])]
        cases = [dict(workers=4, cache=c, choices=n, phase_s={"learn": t})
                 for c, n, t in [(False, 512, 20.), (True, 512, 2.)]]
        data = dict(host=hosts, runs=cases)
        self.assertEqual(comparisons(data), dict(host_speedup_vs_zero_workers={"0": 1., "4": 3.},
                                                 learn_speedup_vs_cache_off={"4": 10.}))
        cases[1]["choices"] = 128
        self.assertEqual(comparisons(data)["learn_speedup_vs_cache_off"], {})


if __name__ == "__main__":
    unittest.main()

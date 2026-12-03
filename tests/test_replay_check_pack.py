"""Subsampled recorded-pose comparisons on synthetic captures."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ado.brain import scene
from ado.brain.replay import check_pack
from ado.brain.replay.data import MapPack, Scenario
from ado.brain.replay.observation import ObservationBuilder
from ado.brain.replay.synthetic import write_synthetic


class CheckReplayPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = Path(__file__).resolve().parents[1] / ".local" / "replay-round2"
        scratch.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(directory.cleanup)
        scenarios, map_pack = write_synthetic(Path(directory.name), seeds=(13,))
        cls.args = [str(scenarios[0]), str(map_pack)]
        cls.scenario = Scenario.load(scenarios[0])
        cls.first_usable = int(np.flatnonzero(cls.scenario.tick_ok)[0])

    def run_check(self, *arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            status = check_pack.main([*self.args, *arguments])
        return status, output.getvalue()

    def test_both_lane_variants_compare_every_field(self):
        status, output = self.run_check("--every", "3")
        usable = int(np.count_nonzero(self.scenario.tick_ok))
        self.assertEqual(status, 0, output)
        for variant in ("v1", "v2"):
            self.assertIn(f"{variant} PASS compared={(usable + 2) // 3} invalid=0", output)
        for name in scene.ARRAYS:
            self.assertEqual(output.count(f"{name} max_abs="), 2, output)
        self.assertEqual(output.count("max_abs=0 exact"), 6, output)

    def test_scalar_reference_obeys_world_listing_and_keeps_all_valid_poses(self):
        row = self.scenario
        lights = np.repeat(row.ego[:, None, :2], 2, axis=1)
        lights[:, 0, 0] += 5.
        lights[:, 1, 0] += 10.
        truth = np.broadcast_to(np.array([[1, 3]], np.int8), lights.shape[:2])
        seen = np.broadcast_to(np.array([[0, 2]], np.int8), lights.shape[:2])
        # A close box rules out every release, but the original capture still
        # supplies both the visible and hidden heads at every valid pose.
        actors = np.zeros((len(row), 1, 9), np.float32)
        actors[:, 0, :3] = row.ego[:, :3]
        actors[:, 0, 5:7] = row.ego_half
        actors[:, 0, 7:9] = row.ego_offset
        scenario = replace(row, meta=dict(row.meta, scope_lights="world"),
                           actors=actors, actor_kind=np.ones((len(row), 1), np.int8),
                           actor_id=np.zeros((len(row), 1), np.int32), lights=lights,
                           light_id=np.zeros_like(truth, dtype=np.int32), light_state=truth, light_seen=seen)
        self.assertFalse(scenario.start_ok.any())
        reports = check_pack.check_pack(scenario, MapPack.load(self.args[1]), every=17, variant="both")
        for report in reports.values():
            self.assertTrue(report.passed)
            self.assertEqual(report.compared, (scenario.tick_ok.sum() + 16) // 17)

    def test_mismatch_fails_single_variant(self):
        real_pack = ObservationBuilder.pack

        def mismatched(builder, *args):
            result = real_pack(builder, *args)
            result["ego"][0, 0] += 1.0
            result["agent_mask"][0, 0] = ~result["agent_mask"][0, 0]
            return result

        with patch.object(ObservationBuilder, "pack", mismatched):
            status, output = self.run_check("--every", "1000", "--variant", "v2")
        self.assertEqual(status, 1, output)
        self.assertIn("v2 FAIL compared=1 invalid=0", output)
        self.assertIn(f"First mismatch tick={self.first_usable}", output)
        self.assertIn("ego max_abs=1", output)
        self.assertIn("agent_mask max_abs=1", output)
        self.assertNotIn("v1", output)

    def test_stride_tracks_usable_rank_across_chunks(self):
        usable = np.ones(8500, dtype=bool)
        usable[[0, 3, 34, 61, 4094, 4097, 5000, 8192]] = False
        batches = list(check_pack._selected_ticks(usable, 3))
        self.assertTrue(all(len(batch) <= check_pack.CHUNK for batch in batches))
        np.testing.assert_array_equal(np.concatenate(batches), np.flatnonzero(usable)[::3])

    def test_nonfinite_or_absent_coverage_fails(self):
        real_pack = ObservationBuilder.pack

        def nonfinite(builder, *args):
            result = real_pack(builder, *args)
            result["controls"][0, 0, 0] = np.nan
            return result

        with patch.object(ObservationBuilder, "pack", nonfinite):
            status, output = self.run_check("--every", "1000", "--variant", "v1")
        self.assertEqual(status, 1, output)
        self.assertIn("v1 FAIL compared=0 invalid=1", output)
        self.assertIn(f"First invalid tick={self.first_usable}", output)

        empty = replace(self.scenario, tick_ok=np.zeros_like(self.scenario.tick_ok))
        with patch.object(Scenario, "load", return_value=empty):
            status, output = self.run_check("--variant", "v1")
        self.assertEqual(status, 1, output)
        self.assertIn("v1 FAIL compared=0 invalid=0", output)
        self.assertIn("No comparable ticks", output)


if __name__ == "__main__":
    unittest.main()

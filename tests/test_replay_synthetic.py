"""Exercise the simulator-free fixture archives through the replay reader."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.brain import scene, sim
from ado.brain.replay.data import DT, MapPack, Scenario
from ado.brain.replay.dynamics import BatchedFollower, FittedResponse, TableResponse
from ado.brain.replay.synthetic import IDLE_TICKS, recorded_paths, write_synthetic


class SyntheticReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.folder = Path(directory.name)
        paths, map_path = write_synthetic(cls.folder / "world", seeds=(13, 14))
        cls.scenarios = tuple(Scenario.load(path) for path in paths)
        cls.map = MapPack.load(map_path)

    def test_map_and_road_coordinates(self):
        straight, bent = self.scenarios
        road_segments = np.diff(bent.route_xy, axis=0)
        np.testing.assert_allclose(np.linalg.norm(road_segments[:-1], axis=1), 2.0, atol=0.003)
        self.assertEqual(np.ptp(straight.route_xy[:, 1]), 0.0)
        self.assertGreater(np.ptp(bent.route_xy[:, 1]), 19.0)
        self.assertGreater(np.ptp(bent.ego[:, 2]), 20.0)
        self.assertLess(len(self.map.pieces_v2), len(self.map.pieces_v1))
        self.assertEqual(self.map.cell, 0.25)

        for scenario in self.scenarios:
            with self.subTest(seed=scenario.seed):
                ego = scenario.ego[IDLE_TICKS]
                centre = np.array(sim.box_centre(*ego[:3], *scenario.ego_offset))
                col, row = np.floor((centre - self.map.origin) / self.map.cell).astype(int)
                self.assertEqual(self.map.lane_type[row, col], 1)
                self.assertAlmostEqual(float(self.map.lane_yaw_deg[row, col]), float(ego[2]), delta=2.0)
                frame = sim.ego_frame(*ego[:3], *scenario.ego_offset)
                lanes, active = scene.pack_lanes(self.map.pieces_v2, frame)
                self.assertGreaterEqual(active.sum(), 20)
                self.assertLess(np.linalg.norm(lanes[active], axis=2).min(), 1.0)
                np.testing.assert_allclose(scenario.ego_half, [2.446, 0.918], atol=1e-6)
                route = sim.Route(scenario.route_xy)
                self.assertAlmostEqual(scenario.station[IDLE_TICKS], route.station(*ego[:2]), places=4)
                self.assertGreater(abs(scenario.station[IDLE_TICKS] - route.station(*centre)), 0.2)

        self.assertEqual(set(np.unique(self.map.lane_type)), {0, 1, 2, 3})
        self.assertTrue(self.map.junction.any())

    def test_actor_and_light_scopes_store_different_inputs(self):
        paths, _ = write_synthetic(self.folder / "perceived", seeds=(2,), scope="perceived")
        truth_paths, _ = write_synthetic(self.folder / "truth", seeds=(2,))
        sensed, truth = Scenario.load(paths[0]), Scenario.load(truth_paths[0])
        self.assertEqual(sensed.split, "eval")
        self.assertEqual(truth.meta["source"], "synthetic")
        self.assertEqual((truth.scope_actors, truth.scope_lights), ("world", "world"))
        self.assertEqual((sensed.scope_actors, sensed.scope_lights), ("perceived", "readable"))
        np.testing.assert_array_equal(sensed.ego, truth.ego)
        t = IDLE_TICKS
        self.assertGreater(np.count_nonzero(truth.actor_kind[t]), np.count_nonzero(sensed.actor_kind[t]))
        self.assertGreater(np.count_nonzero(truth.light_state[t]), np.count_nonzero(sensed.light_state[t]))
        self.assertEqual(set(truth.actor_kind[t]), {0, 1, 2, 3, 4})
        self.assertIn(114, truth.actor_id[t])
        self.assertNotIn(114, sensed.actor_id[t])
        self.assertIn(105, sensed.actor_id[t])
        rear_first = np.linalg.norm(truth.actors[0, truth.actor_id[0] == 105, :2] - truth.ego[0, :2])
        rear_later = np.linalg.norm(truth.actors[t, truth.actor_id[t] == 105, :2] - truth.ego[t, :2])
        self.assertLess(rear_later, rear_first)
        slot = np.flatnonzero(truth.actor_id[t] == 103).item()
        self.assertNotEqual(slot, np.flatnonzero(truth.actor_id[0] == 103).item())
        x, y, yaw, _, _, _, _, offset_x, offset_y = truth.actors[t, slot]
        centre = sim.box_centre(x, y, yaw, offset_x, offset_y)
        self.assertGreater(np.linalg.norm(np.asarray(centre) - [x, y]), 0.1)
        self.assertTrue(np.any((truth.actor_id[t] == -1) & (truth.actor_kind[t] == 4)))
        for tick in range(len(truth)):
            present = np.flatnonzero(truth.actor_kind[tick])
            candidates = [(index, *truth.actors[tick, index, :2]) for index in present]
            expected = [row[0] for row in sim.within_reach(candidates, truth.ego[tick])]
            observed = sensed.actor_kind[tick] > 0
            np.testing.assert_array_equal(sensed.actors[tick, observed], truth.actors[tick, expected])
            ids = truth.actor_id[tick, expected]
            np.testing.assert_array_equal(sensed.actor_id[tick, observed], np.where(ids == 103, -1, ids))

        self.assertEqual(truth.light_seen.dtype, np.int8)
        np.testing.assert_array_equal(sensed.light_seen, sensed.light_state)
        np.testing.assert_array_equal(truth.light_seen[truth.light_state == 0], 0)
        for tick in range(len(truth)):
            visible = truth.light_seen[tick] != 0
            observed = sensed.light_state[tick] != 0
            np.testing.assert_array_equal(sensed.light_id[tick, observed], truth.light_id[tick, visible])
            np.testing.assert_array_equal(sensed.light_state[tick, observed], truth.light_seen[tick, visible])
        primary_slot = truth.light_id == 301
        primary_colors = set(zip(truth.light_state[primary_slot], truth.light_seen[primary_slot]))
        self.assertTrue({(3, 3), (2, 3), (1, 3), (1, 1), (3, 1)} <= primary_colors)
        junction_slot = np.flatnonzero(truth.light_id[t] == 302).item()
        self.assertEqual(truth.light_state[t, junction_slot], 3)
        self.assertEqual(truth.light_seen[t, junction_slot], 0)

        primary = truth.light_state[primary_slot]
        self.assertEqual(set(primary), {1, 2, 3})
        red = np.flatnonzero(primary == 1)
        speed = np.linalg.norm(truth.ego[:, 3:], axis=1)
        self.assertLess(speed[red[-1]], 0.3)
        self.assertLess(truth.station[red[-1]] + 2.8, truth.route_signals[0, 0])
        self.assertGreater(truth.station[-1], truth.route_signals[0, 0])

    def test_mask_boundaries_and_tow_remove_actor(self):
        paths, _ = write_synthetic(self.folder / "masked", seeds=(1,), ticks=464, tow=True, missing=True)
        scenario = Scenario.load(paths[0])
        self.assertEqual(self.scenarios[0].valid_starts(64)[0], IDLE_TICKS)
        self.assertFalse(self.scenarios[0].tick_ok[:IDLE_TICKS].any())
        self.assertTrue(self.scenarios[0].tick_ok[IDLE_TICKS:].all())
        after_missing = IDLE_TICKS + 10
        hazard = scenario.hazards[0]
        tow = hazard["tow_tick"]
        entered = hazard["entered_tick"]
        self.assertEqual(hazard["kind"], "double-parked")
        self.assertLess(0, entered)
        self.assertLess(entered, tow)
        self.assertGreaterEqual(scenario.station[entered], hazard["station_m"] - 40.0 - 1e-5)
        self.assertLess(scenario.station[entered - 1], hazard["station_m"] - 40.0)
        self.assertEqual(hazard["passed_tick"], -1)
        excluded_start, excluded_end = tow - round(20.0 / DT), tow + round(1.0 / DT)
        self.assertTrue(scenario.tick_ok[excluded_start - 1])
        self.assertFalse(scenario.tick_ok[excluded_start:excluded_end + 1].any())
        self.assertTrue(scenario.tick_ok[excluded_end + 1])
        self.assertTrue(np.isnan(scenario.ego[after_missing - 1]).all())
        np.testing.assert_array_equal(scenario.valid_starts(1)[:12], np.arange(20, 28).tolist() + [30, 243, 244, 245])
        self.assertIn(305, scenario.actor_id[tow - 1])
        self.assertNotIn(305, scenario.actor_id[tow])

    def test_recording_radius_and_distance_order_for_long_drives(self):
        for scope in ("world", "perceived"):
            paths, _ = write_synthetic(self.folder / f"long-{scope}", seeds=(13, 14), ticks=464, scope=scope)
            for path in paths:
                scenario = Scenario.load(path)
                with self.subTest(scope=scope, seed=scenario.seed):
                    xy = scenario.ego[:, None, :2].astype(np.float64)
                    for rows, codes, ids in (
                        (scenario.actors, scenario.actor_kind, scenario.actor_id),
                        (scenario.lights, scenario.light_state, scenario.light_id),
                    ):
                        occupied = codes > 0
                        distance = np.linalg.norm(rows[..., :2] - xy, axis=-1)
                        self.assertTrue(np.all(distance[occupied] <= sim.SceneReader.REACH))
                        self.assertTrue(np.all(ids[~occupied] == -1))
                        occupied_pairs = occupied[:, 1:] & occupied[:, :-1]
                        self.assertTrue(np.all(np.diff(distance, axis=1)[occupied_pairs] >= 0.0))
                    self.assertIn(301, scenario.light_id[IDLE_TICKS])
                    self.assertNotIn(301, scenario.light_id[-1])
                    self.assertIn(103 if scope == "world" else 106, scenario.actor_id[IDLE_TICKS])
                    self.assertNotIn(103 if scope == "world" else 106, scenario.actor_id[-1])

    def test_fitted_replay_from_legal_stop_with_fresh_follower(self):
        response = FittedResponse()
        captures = self.scenarios
        start = min(scenario.valid_starts(64)[0] for scenario in captures)
        ego = np.stack([scenario.ego[start] for scenario in captures]).astype(np.float64)
        paths = np.stack([recorded_paths(scenario.seed, len(scenario)) for scenario in captures])
        follower = BatchedFollower(len(captures), dt=DT)
        state = response.initial_state(len(captures))
        for tick in range(start, min(map(len, captures)) - 1):
            controls = follower.control(paths[:, tick], np.hypot(ego[:, 3], ego[:, 4]))
            np.testing.assert_allclose(controls, np.stack([s.controls[tick] for s in captures]), atol=5e-7)
            ego, state = response.step(ego, controls, state, dt=DT)
            np.testing.assert_allclose(ego, np.stack([s.ego[tick + 1] for s in captures]), atol=8e-6, rtol=0)

    def test_explicit_table_response_and_legacy_light_storage(self):
        paths, _ = write_synthetic(self.folder / "legacy", seeds=(14,), response="follower-table",
                                   include_light_seen=False)
        with np.load(paths[0], allow_pickle=False) as archive:
            self.assertNotIn("light_seen", archive.files)
        legacy = Scenario.load(paths[0])
        np.testing.assert_array_equal(legacy.light_seen, legacy.light_state)
        at = IDLE_TICKS
        response = TableResponse()
        state = response.initial_state(1)
        path = recorded_paths(legacy.seed, len(legacy), response="follower-table")[at:at + 1]
        controls = BatchedFollower(1, dt=DT).control(path, np.zeros(1))
        expected, _ = response.step(legacy.ego[at:at + 1], controls, state, dt=DT)
        np.testing.assert_allclose(expected[0], legacy.ego[at + 1], atol=2e-6)
        self.assertGreater(np.linalg.norm(legacy.ego[at + 1] - self.scenarios[1].ego[at + 1]), 0.1)

    def test_regeneration_produces_the_same_archives(self):
        duplicated, map_path = write_synthetic(self.folder / "duplicate", seeds=(13,))
        self.assertEqual(duplicated[0].read_bytes(), self.scenarios[0].path.read_bytes())
        self.assertEqual(map_path.read_bytes(), (self.folder / "world" / "town10_map.npz").read_bytes())


if __name__ == "__main__":
    unittest.main()

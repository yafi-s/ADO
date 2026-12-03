"""Scenario and map replay inputs using small synthetic NPZ archives."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ado.brain.replay.data import MapPack, Scenario, ScenarioBank, seed_split


def scenario_arrays(seed=1, ticks=7, actors=2, lights=1):
    meta = dict(format="ado-replay-1", map="fixture-town", seed=seed, source="fixture batch", model="fixture",
                dt=0.1, scope_actors="perceived", scope_lights="readable", city_version="fixture")
    ego = np.zeros((ticks, 5), np.float32, order="F")
    ego[:, 0] = seed * 100 + np.arange(ticks)
    actor_rows = np.zeros((ticks, actors, 9), np.float32)
    actor_rows[:, :, 0] = ego[:, :1] + 4.0
    light_rows = np.zeros((ticks, lights, 2), np.float32)
    light_rows[:, :, 0] = ego[:, :1] + 15.0
    return dict(
        meta=np.array(json.dumps(meta)),
        hazards=np.array(b'[{"kind":"synthetic object","placed":true,"tow_tick":-1}]'),
        recorded=np.array('{"contacts":[],"outcome":"complete"}'),
        route_xy=np.array([[0, 3], [150, 3]], np.float32),
        ego_offset=np.array([0.4, -0.2], np.float32),
        ego_half=np.array([2.4, 1.0], np.float32),
        ego=ego,
        station=np.arange(ticks, dtype=np.float32),
        limit_kmh=np.full(ticks, np.nan, np.float32),
        controls=np.zeros((ticks, 3), np.float32),
        chosen=np.full(ticks, -1, np.int8),
        tick_ok=np.ones(ticks, bool),
        actors=actor_rows,
        actor_kind=np.ones((ticks, actors), np.int8),
        actor_id=np.full((ticks, actors), 9, np.int32),
        lights=light_rows,
        light_state=np.full((ticks, lights), 2, np.int8),
        light_id=np.full((ticks, lights), 18, np.int32),
        route_signals=np.zeros((0, 3), np.float32),
    )


def map_arrays():
    p1 = np.zeros((2, 10, 2), np.float64, order="F")
    p1[..., 1] = -17.0
    return dict(
        pieces_v1=p1, pieces_v2=np.zeros((0, 10, 2), np.float32),
        origin=np.array([3.0, 17.0], np.float32), cell=np.array(0.25),
        lane_type=np.array([[0, 2, 3], [1, 1, 1]], np.uint8),
        lane_yaw_deg=np.array([[np.nan, np.nan, np.nan], [90, 90, 180]], np.float32),
        junction=np.array([[False, False, False], [False, True, True]]),
    )


class ReplayDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write(self, name, fields):
        path = self.directory / name
        np.savez_compressed(path, **fields)
        return path

    def test_scenario_uses_widths_and_decodes_scalar_metadata(self):
        rows = scenario_arrays()
        rows["tick_ok"][3] = False
        rows["ego"][3] = np.nan
        rows["station"][3] = np.nan
        rows["limit_kmh"][2] = 30.0
        scenario = Scenario.load(self.write("arbitrary filename.npz", rows))

        self.assertEqual(len(scenario), 7)
        self.assertEqual(scenario.seed, 1)
        self.assertEqual(scenario.split, "eval")
        self.assertEqual(scenario.actor_scope, "perceived")
        self.assertEqual(scenario.light_scope, "readable")
        self.assertEqual(scenario.meta["map"], "fixture-town")
        self.assertEqual(scenario.hazards[0]["tow_tick"], -1)
        self.assertEqual(scenario.recorded["outcome"], "complete")
        for name, original in rows.items():
            if name not in ("meta", "hazards", "recorded"):
                value = getattr(scenario, name)
                np.testing.assert_array_equal(value, original)
                self.assertEqual(value.dtype, original.dtype)
                self.assertTrue(value.flags.c_contiguous)

    def test_valid_starts_respect_internal_gaps_and_final_endpoints(self):
        rows = scenario_arrays(ticks=9)
        rows["tick_ok"][:] = [False, True, True, True, False, True, True, True, True]
        scenario = Scenario.load(self.write("gaps.npz", rows))
        np.testing.assert_array_equal(scenario.valid_starts(0), [1, 2, 3, 5, 6, 7, 8])
        np.testing.assert_array_equal(scenario.valid_starts(1), [1, 2, 5, 6, 7])
        np.testing.assert_array_equal(scenario.valid_starts(2), [1, 5, 6])
        np.testing.assert_array_equal(scenario.valid_starts(3), [5])
        self.assertEqual(scenario.valid_starts(4).size, 0)
        self.assertEqual(scenario.valid_starts(99).size, 0)
        self.assertIs(scenario.valid_starts(3), scenario.valid_starts(3))
        with self.assertRaisesRegex(ValueError, "length_ticks"):
            scenario.valid_starts(-1)

    def test_gather_groups_heterogeneous_captures_preserving_requested_order(self):
        first = Scenario.load(self.write("short.npz", scenario_arrays(seed=13, ticks=2, actors=0, lights=2)))
        rows = scenario_arrays(seed=12, ticks=9, actors=3, lights=0)
        rows["tick_ok"][-1] = False
        second = Scenario.load(self.write("long.npz", rows))
        bank = ScenarioBank([first, second])
        batch = bank.gather([1, 0, 1, 1, 0], [8, 0, 0, 8, 1])

        self.assertIs(bank.scenarios[0], first)
        self.assertEqual(first.actors.shape, (2, 0, 9))
        self.assertEqual(second.lights.shape, (9, 0, 2))
        self.assertEqual(batch.actors.shape, (5, 3, 9))
        self.assertEqual(batch.lights.shape, (5, 2, 2))
        np.testing.assert_array_equal(batch.ego[:, 0], [1208, 1300, 1200, 1208, 1301])
        np.testing.assert_array_equal(batch.tick_ok, [False, True, True, False, True])
        np.testing.assert_array_equal(batch.actor_kind[:, 0], [1, 0, 1, 1, 0])
        np.testing.assert_array_equal(batch.actor_id[:, 0], [9, -1, 9, 9, -1])
        np.testing.assert_array_equal(batch.light_state[:, 0], [0, 2, 0, 0, 2])
        np.testing.assert_array_equal(batch.light_id[:, 0], [-1, 18, -1, -1, 18])
        np.testing.assert_array_equal(bank.indices_for_split("train"), [0])
        np.testing.assert_array_equal(bank.indices_for_split("eval"), [1])
        self.assertEqual(bank.gather([], []).actors.shape, (0, 3, 9))
        with self.assertRaisesRegex(IndexError, "scenario 0"):
            bank.gather([0], [2])
        with self.assertRaisesRegex(IndexError, "bank index"):
            bank.gather([2], [0])
        with self.assertRaisesRegex(ValueError, "array of integers"):
            bank.gather([0.1], [0])

    def test_world_light_truth_and_listing_survive_mixed_gather(self):
        old = Scenario.load(self.write("old.npz", scenario_arrays(lights=1)))
        self.assertIs(old.light_seen, old.light_state)
        readable = scenario_arrays(lights=1)
        readable["light_seen"] = readable["light_state"].copy()
        Scenario.load(self.write("readable.npz", readable))

        rows = scenario_arrays(lights=2)
        rows["meta"] = np.array(json.dumps(dict(json.loads(rows["meta"].item()), scope_lights="world")))
        rows["light_state"][:] = [1, 3]
        rows["light_seen"] = np.zeros_like(rows["light_state"])
        rows["light_seen"][1] = [0, 2]
        world = Scenario.load(self.write("world.npz", rows))
        bank = ScenarioBank([old, world])
        frame = bank.gather([1, 0, 1], [1, 0, 0])
        np.testing.assert_array_equal(frame.light_state, [[1, 3], [2, 0], [1, 3]])
        np.testing.assert_array_equal(frame.light_seen, [[0, 2], [2, 0], [0, 0]])
        self.assertFalse(world.light_seen.flags.writeable)

    def test_light_seen_rejects_invalid_types_codes_and_readable_mismatches(self):
        rows = scenario_arrays()
        for seen, message in (
            (np.zeros((7, 1), np.uint8), "dtype"),
            (np.zeros((7, 2), np.int8), "shape"),
            (np.full((7, 1), -1, np.int8), "codes"),
            (np.full((7, 1), 4, np.int8), "codes"),
            (np.ones((7, 1), np.int8), "readable"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "light_seen.*" + message):
                Scenario.load(self.write("invalid-seen.npz", dict(rows, light_seen=seen)))
        rows["meta"] = np.array(json.dumps(dict(json.loads(rows["meta"].item()), scope_lights="world")))
        rows["light_state"][3] = 0
        rows["lights"][3, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "lights must be finite"):
            Scenario.load(self.write("missing-seen-position.npz", dict(rows, light_seen=np.ones((7, 1), np.int8))))

    def test_held_red_with_unknown_world_phase_is_listed_and_scores_an_unknown_crossing(self):
        from ado.brain.replay.observation import ObservationBuilder
        from ado.brain.replay.routes import RouteGeometry
        from ado.brain.replay.scoring import ReplayScorer

        rows = scenario_arrays(ticks=2, actors=0, lights=1)
        rows["meta"] = np.array(json.dumps(dict(json.loads(rows["meta"].item()), scope_lights="world")))
        rows["light_state"][:, 0] = [1, 0]
        rows["light_seen"] = np.ones((2, 1), np.int8)
        rows["lights"][:] = [10., 0.]
        rows["route_signals"] = np.array([[10., 10., 0.]], np.float32)
        rows["route_xy"] = np.array([[0., 0.], [100., 0.]], np.float32)
        rows["ego_half"][:] = [1., .5]
        rows["ego_offset"][:] = 0.
        rows["ego"][:] = [[11., 0., 0., 5., 0.], [12., 0., 0., 5., 0.]]
        rows["station"][:] = [11., 12.]
        row = Scenario.load(self.write("held-stop.npz", rows))
        bank = ScenarioBank([row])
        raster = MapPack.load(self.write("map.npz", map_arrays()))
        previous, current = bank.gather([0], [0]), bank.gather([0], [1])
        obs = ObservationBuilder(bank, raster).pack([0], [1], current.ego, current.station, current)
        self.assertEqual(obs["control_mask"].sum(), 1)
        np.testing.assert_array_equal(obs["controls"][0, 0, 2:5], [1., 0., 0.])
        scorer = ReplayScorer(bank, raster, [RouteGeometry(row.route_xy)], 1)
        scorer.reset([0], [0], [0], previous.ego, previous.station, previous)
        terms = scorer.step([0], [1], previous.ego, current.ego, previous.station,
                            current.station, previous, current)
        self.assertEqual(terms["unknown_light_crossings"].item(), 1)
        self.assertEqual(terms["red_lights"].item(), 0)

    def test_physical_boxes_use_closed_euclidean_clearance_and_offsets(self):
        rows = scenario_arrays(ticks=12, actors=2)
        rows["actor_kind"][:, 1] = 0
        rows["actors"][:, 1] = np.nan
        rows["ego"][:] = [100., 7., 0., 2., 0.]
        rows["ego_half"][:] = [1., .5]
        rows["ego_offset"][:] = [1., .5]
        # Ego centre (101, 7.5). Face-to-point, corner-to-point, penetrating,
        # crossed rectangles with no corner inside, and a rotated offset box.
        rows["actors"][:, 0] = 0.
        a = rows["actors"][:, 0]
        a[0, :2] = [102.15, 7.5]
        a[1, :2] = [np.nextafter(a[0, 0], np.float32(np.inf)), 7.5]
        a[2, :2] = [102.09, 8.12]   # 3:4:5 triangle, 15 cm diagonal
        a[3, :2] = [102.12, 8.12]   # each axis < 15 cm, Euclidean gap > 15 cm
        a[4, :2] = [101., 7.5]
        a[5, :3] = [101., 7.5, 90.]
        a[5, 5:7] = [3., .05]
        a[6, :3] = [104., 5.5, 90.]
        a[6, 5:9] = [.25, .9, 2., 1.]  # centre (103, 7.5), left face 102.1
        a[7] = a[6]
        a[7, 0] += .1
        rows["actor_kind"][6:8, 0] = 4
        a[8, :2] = [102.3, 7.5]
        a[8, 5:7] = .1
        rows["actor_kind"][8, 0] = 2  # physical extent, before pedestrian planner expansion
        a[9, :2] = [101., 7.5]
        rows["actor_kind"][9, 0] = 0
        # Ego offset rotates 90 degrees: centre (99.5, 8), top face at y=9.
        rows["ego"][10:, 2] = 90.
        a[10:, :2] = [[99.5, 9.14], [99.5, 9.16]]
        scenario = Scenario.load(self.write("clearance.npz", rows))
        np.testing.assert_array_equal(scenario.valid_starts(0), [1, 3, 7, 8, 9, 11])
        self.assertTrue(scenario.tick_ok.all())

    def test_rotated_corner_to_edge_clearance(self):
        rows = scenario_arrays(ticks=3, actors=1)
        rows["ego"][:] = 0
        rows["ego_half"][:] = [2., .5]
        rows["ego_offset"][:] = 0.
        rows["ego"][:, 2] = 37.
        a = rows["actors"][:, 0]
        a[:] = 0.
        a[:, 2] = 82.
        a[:, 5:7] = [.5, .5]
        # A square at 45 degrees to the ego has a single closest corner
        # above the long side. All ego corners are farther from the square.
        normal = np.array([-np.sin(np.deg2rad(37.)), np.cos(np.deg2rad(37.))])
        a[:, :2] = (.5 + np.sqrt(.5) + np.array([.14, .15, .16]))[:, None] * normal
        scenario = Scenario.load(self.write("rotated.npz", rows))
        np.testing.assert_array_equal(scenario.valid_starts(0), [2])

    def test_pinned_spells_include_the_first_and_last_frame(self):
        rows = scenario_arrays(ticks=48, actors=0)
        rows["ego"][:, 3:] = [.049, 0.]
        rows["controls"][:, 1] = .3
        rows["controls"][10, 2] = .01        # [0,10) qualifies
        rows["ego"][20, 3] = .05             # [11,20) lasts only nine frames
        rows["controls"][31, 1] = .299       # [21,31) qualifies
        rows["ego"][36, 3:] = [.04, .04]    # two-dimensional speed breaks [32,36)
        scenario = Scenario.load(self.write("pinned.npz", rows))
        np.testing.assert_array_equal(scenario.valid_starts(0), [*range(10, 21), *range(31, 37)])
        self.assertTrue(scenario.tick_ok.all())

    def test_release_ticks_require_safe_warmup_but_allow_scored_interactions(self):
        rows = scenario_arrays(ticks=15, actors=1)
        rows["tick_ok"][8] = False
        rows["actors"][4, 0, :2] = rows["ego"][4, :2]
        scenario = Scenario.load(self.write("warmup.npz", rows))
        for horizon in range(5):
            for warmup in range(5):
                expected = [k for k in range(warmup, len(scenario) - horizon)
                            if 8 not in range(k - warmup, k + horizon + 1)
                            and 4 not in range(k - warmup, k + 1)]
                np.testing.assert_array_equal(scenario.valid_starts(horizon, warmup), expected)
        self.assertIn(3, scenario.valid_starts(episode_ticks=2, warmup_ticks=2))
        self.assertNotIn(5, scenario.valid_starts(2, 2))
        self.assertIs(scenario.valid_starts(2, 2), scenario.valid_starts(2, 2))
        self.assertFalse(scenario.start_ok.flags.writeable)
        with self.assertRaisesRegex(ValueError, "warmup_ticks"):
            scenario.valid_starts(1, -1)

    def test_seed_split_is_frozen(self):
        self.assertEqual([seed_split(seed) for seed in range(1, 15)], ["eval"] * 12 + ["train"] * 2)
        for value in (True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be an integer"):
                seed_split(value)
        for seed in (0, -3):
            scenario = Scenario.load(self.write(f"unassigned-{seed}.npz", scenario_arrays(seed=seed)))
            self.assertIsNone(scenario.split)
            bank = ScenarioBank([scenario])
            self.assertEqual(bank.indices_for_split("train").size, 0)
            self.assertEqual(bank.indices_for_split("eval").size, 0)
            np.testing.assert_array_equal(bank.gather([0], [0]).ego[0], scenario.ego[0])

    def test_scenario_rejects_malformed_storage_and_metadata(self):
        baseline = scenario_arrays()
        meta = json.loads(baseline["meta"].item())
        cases = (
            ("ego", baseline["ego"].astype(np.float64), "ego must have dtype float32"),
            ("actor_kind", baseline["actor_kind"][:, :1], "actor_kind must have shape"),
            ("light_state", np.full((7, 1), 4, np.int8), "light_state must contain codes"),
            ("meta", np.array(json.dumps(dict(meta, dt=0.2))), "meta.dt"),
            ("meta", np.array(json.dumps(dict(meta, seed=False))), "meta.seed"),
            ("meta", np.array(json.dumps(dict(meta, scope_actors="unknown"))), "meta.scope_actors"),
            ("hazards", np.array([{"pickle": 1}]), "hazards: Object arrays cannot be loaded"),
            ("recorded", np.array("{"), "invalid JSON in recorded"),
        )
        for index, (name, value, message) in enumerate(cases):
            path = self.write(f"invalid-{index}.npz", dict(baseline, **{name: value}))
            with self.subTest(name=name, message=message), self.assertRaisesRegex(ValueError, message):
                Scenario.load(path)
        del baseline["route_signals"]
        with self.assertRaisesRegex(ValueError, "missing 'route_signals'"):
            Scenario.load(self.write("missing.npz", baseline))

    def test_negative_box_extent_is_rejected_only_in_occupied_slots(self):
        rows = scenario_arrays()
        rows["actors"][0, 0, 5] = -0.5
        with self.assertRaisesRegex(ValueError, "nonnegative box half-extents"):
            Scenario.load(self.write("negative-box.npz", rows))
        rows["actor_kind"][0, 0] = 0
        scenario = Scenario.load(self.write("empty-slot.npz", rows))
        self.assertEqual(scenario.actors[0, 0, 5], -0.5)
        self.assertEqual(scenario.actors[0, 1, 5], 0)

    def test_map_keeps_right_handed_pieces_and_raster_values(self):
        rows = map_arrays()
        map_pack = MapPack.load(self.write("arbitrary-map.npz", rows))
        np.testing.assert_array_equal(map_pack.pieces_v1, rows["pieces_v1"])
        np.testing.assert_array_equal(map_pack.origin, [3.0, 17.0])
        np.testing.assert_array_equal(map_pack.lane_type, rows["lane_type"])
        np.testing.assert_array_equal(map_pack.lane_yaw_deg, rows["lane_yaw_deg"])
        np.testing.assert_array_equal(map_pack.junction, rows["junction"])
        self.assertTrue(map_pack.pieces_v1.flags.c_contiguous)
        self.assertEqual(map_pack.cell, 0.25)
        self.assertEqual(map_pack.pieces_v2.shape, (0, 10, 2))

    def test_map_allows_integer_origin(self):
        rows = dict(map_arrays(), origin=np.array([3, 17]))
        map_pack = MapPack.load(self.write("integer-origin.npz", rows))
        np.testing.assert_array_equal(map_pack.origin, [3, 17])

    def test_map_rejects_wrong_grid_shape_lane_code_and_cell_size(self):
        baseline = map_arrays()
        cases = (
            ("junction", np.zeros((3, 2), bool), "junction must have shape"),
            ("lane_type", np.full((2, 3), 4, np.uint8), "lane_type must be a nonempty grid"),
            ("cell", np.array(0.5), "cell must be 0.25 metres"),
            ("origin", np.array([0j, 0j]), "origin must contain real coordinates"),
            ("origin", np.array([0, np.nan]), "origin must be finite"),
            ("lane_yaw_deg", np.full((2, 3), np.nan, np.float32), "lane_yaw_deg must be finite"),
        )
        for index, (name, value, message) in enumerate(cases):
            path = self.write(f"invalid-map-{index}.npz", dict(baseline, **{name: value}))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                MapPack.load(path)


if __name__ == "__main__":
    unittest.main()

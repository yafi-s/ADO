"""Offline OpenDRIVE verification for Town05_Opt Hazardous City Grand-Tour routes and hazard sites."""
import json
import math
import unittest
from pathlib import Path

import carla

from ado.brain import hazardous_city, roam, sim

ROOT = Path(__file__).resolve().parents[1]
TOWN05_XODR = (
    ROOT / ".local/carla-1.0/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/Town05_Opt.xodr"
)
TOWN05_FEATURES = ROOT / "web/media/map-features/Town05_Opt.json"


def _right_sidewalk_offset(wp):
    lane = wp.get_right_lane()
    for _ in range(6):
        if lane is None:
            return None
        if lane.lane_type == carla.LaneType.Sidewalk:
            return wp.transform.location.distance(lane.transform.location)
        lane = lane.get_right_lane()
    return None


def _non_junction_stretches(wps):
    stretches, i = [], 0
    while i < len(wps):
        if wps[i].is_junction:
            i += 1
            continue
        key = (wps[i].road_id, wps[i].lane_id)
        j = i
        while j < len(wps) and not wps[j].is_junction and (wps[j].road_id, wps[j].lane_id) == key:
            j += 1
        stretches.append(key)
        i = j
    return stretches


def _signalized_multilane_junctions(wps, signals):
    count, i = 0, 0
    while i < len(wps):
        if not wps[i].is_junction:
            i += 1
            continue
        j = i
        while j < len(wps) and wps[j].is_junction:
            j += 1
        mx = sum(wp.transform.location.x for wp in wps[i:j]) / (j - i)
        my = sum(wp.transform.location.y for wp in wps[i:j]) / (j - i)
        has_signal = any(math.hypot(sig["post"][0] - mx, sig["post"][1] - my) < 35.0 for sig in signals)
        approach = wps[max(0, i - 1)]
        if has_signal and roam.lane_beside(approach) in ("left", "right"):
            count += 1
        i = j
    return count


@unittest.skipUnless(TOWN05_XODR.is_file(), "requires Town05_Opt.xodr")
class HazardousCityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road_map = carla.Map("Town05_Opt", TOWN05_XODR.read_text(encoding="utf8"))
        cls.signals = (
            json.loads(TOWN05_FEATURES.read_text(encoding="utf8")).get("signals", [])
            if TOWN05_FEATURES.is_file()
            else []
        )
        cls.routes = {v: hazardous_city.hazardous_route(cls.road_map, variant=v, length=1550.0) for v in hazardous_city.VARIANTS}

    def test_variants_are_deterministic_and_distinct(self):
        starts = set()
        signatures = set()
        for variant, wps in self.routes.items():
            again = hazardous_city.hazardous_route(self.road_map, variant=variant, length=1550.0)
            self.assertEqual(
                [(w.road_id, w.lane_id, round(w.s, 2)) for w in wps],
                [(w.road_id, w.lane_id, round(w.s, 2)) for w in again],
            )
            loc = wps[0].transform.location
            starts.add((round(loc.x, 1), round(loc.y, 1)))
            signatures.add(tuple(_non_junction_stretches(wps)))
        self.assertEqual(len(starts), 3)
        self.assertEqual(len(signatures), 3)

    def test_route_geometry_spacing_and_no_repeated_stretches(self):
        for variant, wps in self.routes.items():
            with self.subTest(variant=variant):
                self.assertGreaterEqual((len(wps) - 1) * roam.STEP, 1550.0)
                self.assertFalse(any(wp.is_junction for wp in wps[:26]), "first 50 m must be clear of junctions")
                stretches = _non_junction_stretches(wps)
                self.assertEqual(len(stretches), len(set(stretches)), "must not repeat (road_id, lane_id) stretches")
                dists = [a.transform.location.distance(b.transform.location) for a, b in zip(wps, wps[1:])]
                self.assertTrue(all(1.0 <= d <= 2.6 for d in dists), (min(dists), max(dists)))
                self.assertAlmostEqual(sum(dists) / len(dists), roam.STEP, delta=0.25)

                # Supports roam.drive()'s length + 80 m and default 1800 + 80 m with identical 1550 m prefix.
                extended = hazardous_city.hazardous_route(self.road_map, variant=variant, length=1880.0)
                self.assertGreaterEqual((len(extended) - 1) * roam.STEP, 1880.0)
                ext_stretches = _non_junction_stretches(extended)
                self.assertEqual(len(ext_stretches), len(set(ext_stretches)))
                self.assertEqual(
                    [(w.road_id, w.lane_id, round(w.s, 2)) for w in wps],
                    [(w.road_id, w.lane_id, round(w.s, 2)) for w in extended[: len(wps)]],
                )

    def test_turns_and_signalized_multilane_intersections(self):
        for variant, wps in self.routes.items():
            with self.subTest(variant=variant):
                turns = roam.route_turns(wps)
                self.assertGreaterEqual(turns.count("Left"), 2)
                self.assertGreaterEqual(turns.count("Right"), 2)
                if self.signals:
                    self.assertGreaterEqual(_signalized_multilane_junctions(wps, self.signals), 4)

    def test_hazardous_sites_requirements(self):
        for variant, wps in self.routes.items():
            with self.subTest(variant=variant):
                sites = hazardous_city.hazardous_sites(wps, variant=variant)
                self.assertTrue(7 <= len(sites) <= 8)
                indices = [idx for idx, _ in sites]
                self.assertEqual(indices, sorted(indices))
                self.assertEqual({kind for _, kind in sites}, set(roam.HAZARDS))

                pass_dirs = set()
                for pos, (idx, kind) in enumerate(sites):
                    station = idx * roam.STEP
                    self.assertGreaterEqual(station, 120.0)
                    self.assertLessEqual(station, (len(wps) - 1) * roam.STEP - 160.0)
                    self.assertGreaterEqual(idx, 15)
                    self.assertLess(idx + 20, len(wps))
                    self.assertFalse(
                        any(w.is_junction for w in wps[idx - 15 : idx + 21]),
                        f"hazard {kind} at {station} m overlaps junction window",
                    )
                    if pos > 0:
                        spacing = (idx - sites[pos - 1][0]) * roam.STEP
                        self.assertGreaterEqual(spacing, 140.0)
                        self.assertLessEqual(spacing, 230.0)

                    wp = wps[idx]
                    if kind in roam.PASSING:
                        beside = roam.lane_beside(wp)
                        self.assertIn(beside, ("left", "right"))
                        pass_dirs.add(beside)
                        if kind == "double-parked":
                            self.assertEqual(beside, "left")
                        if kind == "cones":
                            nxt = wp.next(5.0)
                            self.assertTrue(nxt and not nxt[0].is_junction)
                            self.assertEqual(roam.lane_beside(nxt[0]), beside)
                    else:
                        off = _right_sidewalk_offset(wp)
                        self.assertIsNotNone(off)
                        self.assertGreater(off, wp.lane_width / 2.0 + 1.0)
                        self.assertLess(wp.transform.location.z, 2.0)

                self.assertEqual(pass_dirs, {"left", "right"})

                # Extended route keeps the exact same sites.
                extended = hazardous_city.hazardous_route(self.road_map, variant=variant, length=1630.0)
                self.assertEqual(hazardous_city.hazardous_sites(extended, variant=variant), sites)

    def test_sim_route_and_progress_compatibility(self):
        for variant, wps in self.routes.items():
            with self.subTest(variant=variant):
                pts = [(w.transform.location.x, w.transform.location.y) for w in wps]
                route = sim.Route(pts)
                self.assertGreater(float(route.along[-1]), 1450.0)
                progress = roam._RouteProgress(pts)
                last = 0.0
                for wp in wps[1::10]:
                    loc = wp.transform.location
                    s = progress.step(loc.x, loc.y, 12.0, 2.0)
                    self.assertGreaterEqual(s, last)
                    last = s

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            hazardous_city.hazardous_route(self.road_map, variant=3)
        with self.assertRaises(ValueError):
            hazardous_city.hazardous_route(self.road_map, variant=True)
        with self.assertRaises(ValueError):
            hazardous_city.hazardous_route(self.road_map, variant=0, length=-10.0)
        with self.assertRaises(ValueError):
            hazardous_city.hazardous_sites([], variant=0)
        with self.assertRaises(ValueError):
            hazardous_city.hazardous_sites(self.routes[0][:100], variant=0)


if __name__ == "__main__":
    unittest.main()

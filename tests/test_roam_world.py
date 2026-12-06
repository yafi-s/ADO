"""The free-roam city's own rules (ado.brain.roam.City): no simulator runs here."""
import math
import os
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ado.brain import roam


class Blueprint:
    def __init__(self, name, base_type=None, wheels=None):
        self.id = name
        self.attributes = {}
        if base_type is not None:
            self.attributes["base_type"] = base_type
        if wheels is not None:
            self.attributes["number_of_wheels"] = wheels

    def has_attribute(self, key):
        return key in self.attributes

    def get_attribute(self, key):
        value = self.attributes[key]
        return SimpleNamespace(as_str=lambda: str(value), as_int=lambda: int(value))

    def set_attribute(self, key, value):
        self.attributes[key] = value


class Library:
    def __init__(self, blueprints):
        self.blueprints = blueprints

    def filter(self, pattern):
        return [bp for bp in self.blueprints if bp.id.startswith(pattern.removesuffix("*"))]

    def find(self, name):
        return Blueprint(name)


def city(rules):
    made = roam.City.__new__(roam.City)
    made.rules = dict(rules)
    return made


class Fleet(unittest.TestCase):
    LIBRARY = Library([Blueprint("vehicle.fuso.mitsubishi", "bus", 6), Blueprint("vehicle.lincoln.mkz", "car", 4),
                       Blueprint("vehicle.sprinter.mercedes", "van", 4), Blueprint("vehicle.yamaha.yzf", "motorcycle", 2),
                       Blueprint("vehicle.bh.crossbike", "bicycle", 2), Blueprint("vehicle.unknown", wheels=2),
                       Blueprint("vehicle.carlacola.actors", "truck", 6), Blueprint("vehicle.ambulance.ford", "truck", 4),
                       Blueprint("vehicle.unmarked")])

    def test_the_city_leaves_out_vehicles_wider_than_road_legal_and_keeps_the_rest_of_the_mix(self):
        models, weights = city(roam.CITY)._fleet(self.LIBRARY)
        self.assertEqual(dict(zip([bp.id for bp in models], weights)),
                         {"vehicle.lincoln.mkz": 1.0, "vehicle.sprinter.mercedes": 1.5, "vehicle.ambulance.ford": 0.8,
                          "vehicle.unmarked": 1.0})
        self.assertTrue(all(width > roam.WIDEST_VEHICLE_M for width in roam.TOO_WIDE.values()))

    def test_every_city_preset_filters_two_wheels_by_declaration(self):
        library = Library(self.LIBRARY.blueprints + [Blueprint("vehicle.mislabeled", "van", 2),
                                                     Blueprint("vehicle.trike", "motorcycle", 3)])
        for name, rules in roam.PRESETS.items():
            if rules["fleet"] == "all":
                continue
            with self.subTest(preset=name):
                models, weights = city(rules)._fleet(library)
                share = dict(zip([bp.id for bp in models], weights))
                self.assertTrue({"vehicle.yamaha.yzf", "vehicle.bh.crossbike", "vehicle.unknown", "vehicle.mislabeled"}
                                .isdisjoint(share))
                self.assertEqual(share["vehicle.trike"], 0.35)

    def test_the_city_populates_the_requested_35_from_the_filtered_fleet(self):
        spots = [SimpleNamespace(location=SimpleNamespace(x=i, y=0.0)) for i in range(36)]
        world = Mock()
        world.get_map.return_value.get_crosswalks.return_value = []
        world.get_map.return_value.get_spawn_points.return_value = spots
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        world.get_blueprint_library.return_value = self.LIBRARY
        world.try_spawn_actor.side_effect = [None] + [Mock(id=i) for i in range(35)]

        with patch.object(roam, "_carla"), patch.object(roam, "parked_in_lane", return_value={}):
            made = roam.City(world, Mock(), random.Random(7), seed=7)
            _, counts = made.populate(35, 0, ())

        self.assertEqual(counts["vehicles"], 35)
        self.assertEqual(len(made.vehicles), 35)
        self.assertEqual(world.try_spawn_actor.call_count, 36)
        for call in world.try_spawn_actor.call_args_list:
            self.assertNotEqual(call.args[0].attributes.get("number_of_wheels"), 2)

    def test_the_large_preset_brings_the_oversize_models_back_at_a_small_share(self):
        models, weights = city(roam.LARGE)._fleet(self.LIBRARY)
        share = dict(zip([bp.id for bp in models], weights))
        self.assertEqual(share["vehicle.fuso.mitsubishi"], roam.LARGE["oversize"])
        self.assertLess(share["vehicle.carlacola.actors"], share["vehicle.lincoln.mkz"])

    def test_the_city_keeps_the_traffic_managers_own_lane_changes_off(self):
        self.assertIs(roam.CITY["auto_lane_change"], False)
        self.assertIsNone(roam.PRESETS["city-lane-changes"]["auto_lane_change"])
        self.assertTrue(roam.CITY["keep_clear"])

    def test_the_legacy_city_draws_every_model_alike(self):
        models, weights = city(roam.LEGACY)._fleet(self.LIBRARY)
        self.assertEqual(models, sorted(self.LIBRARY.blueprints, key=lambda bp: bp.id))
        self.assertIsNone(weights)

    def test_the_legacy_preset_minds_nothing(self):
        for key in ("walkers_on_pavement", "keep_walking", "yield_to_walkers", "walkers_look", "merge_at_closures"):
            self.assertFalse(roam.LEGACY[key])
            self.assertTrue(roam.CITY[key])
        self.assertEqual(roam.CITY["cross_factor"], 0.0)
        self.assertEqual(roam.PRESETS[roam.DEFAULT_PRESET], roam.CITY)


class Parking(unittest.TestCase):
    CARLA = SimpleNamespace(CityObjectLabel=SimpleNamespace(Car="Car", Truck="Truck", Buildings="Buildings"),
                            LaneType=SimpleNamespace(Driving="Driving"))

    @staticmethod
    def box(ident, x, y, yaw=0.0, half_length=2.0, half_width=1.0):
        return SimpleNamespace(id=ident, bounding_box=SimpleNamespace(
            location=SimpleNamespace(x=x, y=y, z=0.0), rotation=SimpleNamespace(yaw=yaw),
            extent=SimpleNamespace(x=half_length, y=half_width)))

    @staticmethod
    def road(y_at=lambda x: 0.0, junction_at=None):
        def waypoint(at, *, project_to_road, lane_type):
            def junction(distance):
                return [SimpleNamespace(is_junction=abs(at.x + distance - junction_at) < 0.2)] if junction_at is not None else []

            return SimpleNamespace(lane_width=3.5, is_junction=False, next=junction, previous=lambda d: junction(-d),
                                   transform=SimpleNamespace(location=SimpleNamespace(x=at.x, y=y_at(at.x)),
                                                             get_right_vector=lambda: SimpleNamespace(x=0.0, y=1.0)))

        return SimpleNamespace(get_waypoint=waypoint, get_crosswalks=lambda: [], get_spawn_points=lambda: [])

    @staticmethod
    def world(road, objects, episode=1):
        world = Mock(id=episode)
        world.get_map.return_value = road
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        world.get_blueprint_library.return_value = Fleet.LIBRARY
        world.get_environment_objects.side_effect = lambda label: objects.get(label, [])
        return world

    def setUp(self):
        carla = SimpleNamespace(**vars(self.CARLA), Location=lambda x, y, z: SimpleNamespace(x=x, y=y, z=z))
        self.enterContext(patch.object(roam, "_carla", return_value=carla))
        self.addCleanup(roam.HIDDEN_PARKED.clear)

    def test_clearance_uses_the_oriented_box_and_ignores_other_labels(self):
        intrusion = self.box(1, 0.0, 2.70)
        close = self.box(2, 0.0, 3.04)
        boundary = self.box(3, 0.0, 3.05)
        clear = self.box(4, 0.0, 3.06)
        turned = self.box(5, 0.0, 3.90, yaw=90.0)
        little = self.box(6, 0.0, 0.0, half_length=0.2)
        building = self.box(7, 0.0, 0.0)
        world = self.world(self.road(), {"Car": [intrusion, close, boundary, clear, turned, little],
                                         "Truck": [close], "Buildings": [building]})
        self.assertEqual(roam.parked_in_lane(world), {1: "0.05 m into a lane", 2: "0.29 m from a lane", 3: "0.30 m from a lane",
                                                      5: "0.15 m from a lane"})

    def test_a_bend_can_approach_a_long_edge_between_the_old_probes(self):
        def bend(x):
            return 0.27 * math.exp(-((x - 1.25) / 0.45) ** 2)

        world = self.world(self.road(bend), {"Car": [self.box(1, 0.0, 3.24, half_length=4.0)]})
        self.assertEqual(roam.parked_in_lane(world), {1: "0.22 m from a lane"})

    def test_junction_mouth_keeps_the_extra_clearance(self):
        world = self.world(self.road(junction_at=6.0), {"Car": [self.box(1, 0.0, 3.34), self.box(2, 0.0, 3.35),
                                                              self.box(3, -10.0, 3.34), self.box(4, 12.0, 3.34)]})
        self.assertEqual(roam.parked_in_lane(world), {1: "0.59 m from a lane at a junction",
                                                      4: "0.59 m from a lane at a junction"})

    def populate(self, world, preset, seed=1):
        made = roam.City(world, Mock(), random.Random(seed), seed, rules=roam.PRESETS[preset])
        _, counts = made.populate(0, 0, ())
        self.assertEqual(made.stats["parked_removed"], counts["parked_removed"])
        return counts["parked_removed"]

    def test_each_seed_counts_disabled_ids_and_legacy_restores_them_once(self):
        close = self.box(3, 0.0, 3.0)
        world = self.world(self.road(), {"Car": [close, self.box(7, 0.0, 2.5)], "Truck": [close]})
        self.assertEqual(self.populate(world, "legacy"), 0)
        world.enable_environment_objects.assert_not_called()
        for seed, preset in enumerate(name for name in roam.PRESETS if name != "legacy"):
            self.assertEqual(self.populate(world, preset, seed), 2)
            world.enable_environment_objects.assert_called_with([3, 7], False)
            self.assertEqual(roam.HIDDEN_PARKED, {3, 7})
        self.assertEqual(self.populate(world, "legacy"), 0)
        world.enable_environment_objects.assert_called_with([3, 7], True)
        self.assertEqual(self.populate(world, "legacy", seed=2), 0)
        self.assertEqual(world.enable_environment_objects.call_count, len(roam.PRESETS))
        self.assertFalse(roam.HIDDEN_PARKED)

    def test_world_and_episode_changes_do_not_inherit_disabled_ids(self):
        old = self.world(self.road(), {"Car": [self.box(7, 0.0, 2.5)]})
        new = self.world(self.road(), {"Car": [self.box(7, 0.0, 5.0), self.box(12, 0.0, 2.5)]})
        self.assertEqual(self.populate(old, "city"), 1)
        self.assertEqual(self.populate(new, "legacy"), 0)
        new.enable_environment_objects.assert_not_called()
        self.assertFalse(roam.HIDDEN_PARKED)
        self.assertEqual(self.populate(new, "city"), 1)
        new.enable_environment_objects.assert_called_once_with([12], False)
        with patch.object(roam.sim.SceneReader, "__init__", return_value=None):
            self.assertEqual(roam.CityReader(old, None, []).parked, [])
            self.assertEqual([row[2] for row in roam.CityReader(new, None, []).parked], [5.0])
        self.assertEqual(self.populate(old, "legacy"), 0)
        old.enable_environment_objects.assert_called_with([7], True)
        new.id = 2
        self.assertEqual(self.populate(new, "legacy"), 0)
        new.enable_environment_objects.assert_called_once_with([12], False)
        self.assertFalse(roam.HIDDEN_PARKED)

    def test_visibility_state_changes_only_after_an_api_call_succeeds(self):
        world = self.world(self.road(), {"Car": [self.box(7, 0.0, 2.5)]})
        world.enable_environment_objects.side_effect = RuntimeError("server refused")
        with self.assertRaisesRegex(RuntimeError, "server refused"):
            self.populate(world, "city")
        self.assertFalse(roam.hidden_parked(world))
        self.assertFalse(roam.HIDDEN_PARKED)
        self.assertEqual(self.populate(world, "legacy"), 0)
        world.enable_environment_objects.assert_called_once_with([7], False)
        world.enable_environment_objects.side_effect = None
        self.assertEqual(self.populate(world, "city"), 1)
        world.enable_environment_objects.side_effect = RuntimeError("server refused")
        with self.assertRaisesRegex(RuntimeError, "server refused"):
            self.populate(world, "legacy")
        self.assertEqual(roam.hidden_parked(world), {7})
        self.assertEqual(roam.HIDDEN_PARKED, {7})

    def test_clearance_on_the_town10hd_bend_where_traffic_hit_a_parked_car(self):
        local = Path(__file__).resolve().parents[1] / ".local/maps/Town10HD_Opt.xodr"
        configured = os.environ.get("ADO_MAP_XODR")
        candidates = (Path(configured), local) if configured else (local,)
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            self.skipTest("Town10HD OpenDRIVE is required")
        import carla

        road = carla.Map("Town10HD_Opt", source.read_text(encoding="utf-8"))
        contact = carla.Location(x=106.3, y=111.9)
        wp = road.get_waypoint(contact, lane_type=carla.LaneType.Driving)
        self.assertEqual((wp.road_id, wp.lane_id, wp.is_junction), (1, -2, False))

        # The audit gives the Audi's contact position. Reconstruct nearby parked boxes using the real lane edge.
        def parked(ident, clearance):
            pose = wp.transform
            centre = pose.location + (wp.lane_width / 2 + 0.95 + clearance) * pose.get_right_vector()
            return self.box(ident, centre.x, centre.y, pose.rotation.yaw, half_length=2.15, half_width=0.95)

        world = self.world(road, {carla.CityObjectLabel.Car: [parked(1, 0.12), parked(2, 0.45)]})
        with patch.object(roam, "_carla", return_value=carla):
            self.assertEqual(roam.parked_in_lane(world, depth=0.15), {})
            self.assertEqual(roam.parked_in_lane(world), {1: "0.12 m from a lane"})


class Geometry(unittest.TestCase):
    def test_crossings_are_read_as_closed_polygons(self):
        square = [(0, 0), (4, 0), (4, 3), (0, 3), (0, 0)]
        other = [(10, 0), (12, 0), (12, 2), (10, 0)]
        points = [SimpleNamespace(x=float(x), y=float(y)) for x, y in square + other]
        polygons = roam.crossing_polygons(SimpleNamespace(get_crosswalks=lambda: points))
        self.assertEqual(len(polygons), 2)
        self.assertEqual(len(polygons[0]), 4)
        self.assertTrue(roam._inside(polygons[0], 2.0, 1.5))
        self.assertFalse(roam._inside(polygons[0], 5.0, 1.5))
        self.assertFalse(roam._inside(polygons[1], 10.5, 1.5))

    def test_a_point_is_placed_along_and_off_a_path(self):
        path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        along, off = roam.City._along(path, 4.0, 1.5)
        self.assertAlmostEqual(along, 4.0)
        self.assertAlmostEqual(off, 1.5)
        along, off = roam.City._along(path, 11.0, 6.0)      # round the corner of a turning path
        self.assertAlmostEqual(along, 16.0)
        self.assertAlmostEqual(off, 1.0)

    def test_many_points_are_placed_along_a_path_as_one_is(self):
        path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        points = np.array([[4.0, 1.5], [11.0, 6.0], [-3.0, 0.5]])
        along, off = roam.City._along_many(path, points)
        for (x, y), a, o in zip(points, along, off):
            self.assertAlmostEqual(a, roam.City._along(path, x, y)[0])
            self.assertAlmostEqual(o, roam.City._along(path, x, y)[1])

    def test_a_vehicle_is_on_a_closed_lane_only_near_its_centre_line(self):
        line = np.array([[0.0, -float(b), float(b)] for b in range(0, 62, 2)])
        self.assertEqual(roam.City._on_line(line, 0.3, -20.0), 20.0)
        self.assertIsNone(roam.City._on_line(line, 3.5, -20.0))        # the lane beside
        self.assertIsNone(roam.City._on_line(None, 0.0, 0.0))


def marked_crossing_caps(test, engine):
    """Run complete yield decisions for crossings with analytically known stations."""
    def rectangle(x0, x1, y0, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    straight = [(0, 0), (25, 0)]
    first = rectangle(12, 16, -1.5, 1.5)
    standing = (15., 0., 0., 0., True)
    person_cap = math.sqrt(7.0 * (15.0 - 2.0 - 2.5))
    # Half-length 2, so the box first touches x=12 at station 10. Leaving
    # 3 m clear gives a 7 m runout, and sqrt(2 * 3.5 * 7) = 7 m/s.
    cases = [
        ("inside", [first], straight, 6.9, standing, 7.0),
        ("comfortable equality", [first], straight, 7.0, standing, 7.0),
        ("too fast by a fraction", [first], straight, 7.0001, standing, None),
        ("too late keeps person cap", [first], straight, 9.0, standing, person_cap),
        ("stepping in", [first], straight, 6.9, (15., 2.8, 0., -1.6, False), 7.0),
        ("on road beside paint", [rectangle(12, 16, -1., 1.)], straight, 6.9, (15., 1.75, 0., 0., True), 7.0),
        ("on pavement beside paint", [rectangle(12, 16, -1., 1.)], straight, 6.9, (15., 1.75, 0., 0., False), None),
        ("already across edge", [rectangle(1.8, 16, -2, 2)], straight, 5., standing, 0.0),
        ("no marking", [], straight, 9., standing, person_cap),
        ("another crossing", [first, rectangle(16.6, 20, -1.5, 1.5)], straight, 6.9,
         (18., 0., 0., 0., True), None),
        ("nearby parallel crossing", [rectangle(10, 16, 1.1, 2.2)], straight, 6.9,
         (15., 1.5, 0., 0., True), None),
        ("path only touches a vertex", [[(10, 0), (20, 1), (20, 2)]], straight, 6.9,
         (15., 0.75, 0., 0., True), None),
        ("path ends short", [first], [(0, 0), (8, 0)], 8.0, (10.1, 0., 0., 0., True), math.sqrt(7 * 3.5)),
        ("duplicate vertices", [[first[0], first[1], first[1], first[2], first[3]]],
         [(0, 0), (7, 0), (7, 0), (10, 0), (25, 0)], 6.9, standing, 7.0),
        ("collinear adjacent edges", [[(12, -2), (16, -2), (16, 2), (12, 2), (12, 0)]],
         straight, 6.9, standing, 7.0),
    ]
    results = []
    for name, polygons, path, speed, person, expected in cases:
        with test.subTest(engine=engine, scene=name):
            closed = [SimpleNamespace(x=x, y=y) for poly in polygons for x, y in [*poly, poly[0]]]
            road = SimpleNamespace(get_crosswalks=lambda: closed)
            world = SimpleNamespace(get_map=lambda: road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1))
            made = roam.City(world, None, None, 0, rules_engine=engine)
            made._path = made._arc = lambda *args: np.asarray(path, dtype=float)
            car = vehicle(4, 0.0, 0.0, speed=speed, half_length=2.0, half_width=1.0)
            want = {}
            made._yield([car], {4}, [(SimpleNamespace(id=5), *person)], want)
            if expected is None:
                test.assertEqual(want, {})
                test.assertEqual(made.why, {})
            else:
                test.assertEqual(made.why, {4: "pedestrian 5"})
                test.assertAlmostEqual(want[4], expected, delta=1e-9)
            results.append((want, made.why, made.stats["yield_ticks"]))
    return results


def tracked_crossing_stop(test, engine):
    """A comfortable approach starts before the cap first limits speed and survives the next observation."""
    points = [SimpleNamespace(x=x, y=y) for x, y in [(12, -2), (16, -2), (16, 2), (12, 2), (12, -2)]]
    road = SimpleNamespace(get_crosswalks=lambda: points)
    world = SimpleNamespace(get_map=lambda: road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1))
    person = (SimpleNamespace(id=5), 15., 0., 0., 0., True)

    def replay(already_seen):
        made = roam.City(world, None, None, 0, rules_engine=engine)
        sequence = [(0., 3.), (6., 4.)] if already_seen else [(6., 4.)]
        targets = []
        for tick, (x, speed) in enumerate(sequence):
            car = vehicle(4, x, 0., speed=speed, half_length=2., half_width=1.)
            made._path = made._arc = lambda *args: np.array([[x, 0.], [25., 0.]])
            made.now, made._tick = 2.0 * tick, tick + 1
            want = {}
            made._yield([car], {4}, [person], want)
            targets.append(want)
        return targets

    # At x=0 the 7 m/s cap is above the actual 3 m/s. At x=6 only 1 m
    # remains to the chosen stop. A first observation there is already too late.
    tracked = replay(True)
    test.assertEqual(tracked[0], {})
    test.assertAlmostEqual(tracked[1][4], math.sqrt(7.0), delta=1e-9)
    test.assertEqual(replay(False), [{}])
    return tracked


def two_marked_crossings(test, engine):
    points = []
    for x, y in ((12, 0), (14, 10)):
        points.extend(SimpleNamespace(x=px, y=py) for px, py in
                      [(x, y - 2), (x + 6, y - 2), (x + 6, y + 2), (x, y + 2), (x, y - 2)])
    road = SimpleNamespace(get_crosswalks=lambda: points)
    world = SimpleNamespace(get_map=lambda: road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1))
    made = roam.City(world, None, None, 0, rules_engine=engine)
    # The second vehicle's lane turns away. Only its current arc enters the second marking.
    made._path = lambda v, x, y, yaw, reach: np.array([[x, y], [x + 25, y] if v.id == 4 else [x, y + 25]])
    made._arc = lambda v, x, y, *args: np.array([[x, y], [x + 25, y]])
    cars = [vehicle(1, -5., 0.), vehicle(4, 0., 0., speed=6.9, half_length=2.),
            vehicle(9, 0., 10., speed=7.8, half_length=2.)]
    people = [(SimpleNamespace(id=90), 17., 10., 0., 0., True), (SimpleNamespace(id=40), 15., 0., 0., 0., True)]
    want = {}
    made._yield(cars, {4, 9}, people, want)
    test.assertEqual(made.why, {4: "pedestrian 40", 9: "pedestrian 90"})
    test.assertAlmostEqual(want[4], 7.0, delta=1e-9)
    test.assertAlmostEqual(want[9], math.sqrt(63.0), delta=1e-9)
    test.assertEqual(made.stats["yield_ticks"], 3)
    return want


class MarkedCrossing(unittest.TestCase):
    def test_comfortable_crossing_stop_and_person_fallback(self):
        marked_crossing_caps(self, "python")

    def test_selected_stop_survives_until_the_speed_cap_binds(self):
        tracked_crossing_stop(self, "python")

    def test_each_driver_yields_to_the_walker_using_its_crossing(self):
        two_marked_crossings(self, "python")


def gap_city():
    made = city(dict(roam.LEGACY, gap_acceptance=True))
    made._paths, made.why, made.stats, made._waiting_gap = {}, {}, {}, {}
    made._junction_entry, made._out_now = {}, set()
    made.now, made._hero = 0.0, None
    return made


def crossroads(entry_x=0.0):
    """An eastbound lane with two crossing roads and an opposing left turn."""
    made = gap_city()

    def lane_at(x, y, project=False):
        lanes = [(1, -1, 0.0, x, 0.0), (2, -1, 90.0, 7.0, y),
                 (3, -1, 90.0, 18.0, y), (4, 1, 180.0, x, -3.5), (5, -1, 0.0, x, 14.0)]
        road, lane, yaw, cx, cy = min(lanes, key=lambda run: math.hypot(x - run[3], y - run[4]))
        if not project and math.hypot(x - cx, y - cy) > 1.75:
            return None
        in_junction = entry_x <= x <= 22.0 and -7.0 <= y <= 7.0
        return SimpleNamespace(road_id=road + 10 * in_junction, section_id=0, lane_id=lane,
                               is_junction=in_junction, junction_id=1 if in_junction else None, lane_width=3.5,
                               transform=SimpleNamespace(location=SimpleNamespace(x=cx, y=cy),
                                                         rotation=SimpleNamespace(yaw=yaw)))

    def path(vehicle, x, y, yaw, reach, *, lane, junctions):
        if vehicle.id == 1 and abs(yaw) < 45.0:
            return [np.array([(x, y), (14.0, 0.0), (17.0, 1.0), (20.0, 4.0), (20.0, 4.0 + reach)])]
        if yaw == 180.0:
            return [np.array([(x, y), (5.0, -3.5), (3.0, -1.5), (3.0, reach)])]
        angle = math.radians(yaw)
        return [np.array([(x, y), (x + reach * math.cos(angle), y + reach * math.sin(angle))])]

    made._lane_at, made._path = lane_at, path
    return made


def vehicle(vid, x, y, yaw=0.0, speed=0.0, half_length=2.4, half_width=0.9):
    angle = math.radians(yaw)
    velocity = SimpleNamespace(x=speed * math.cos(angle), y=speed * math.sin(angle), z=0.0)
    transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.0), rotation=SimpleNamespace(yaw=yaw))
    actor = SimpleNamespace(id=vid, type_id=f"vehicle.{vid}", is_alive=True, get_velocity=lambda: velocity,
                            get_transform=lambda: transform, is_at_traffic_light=lambda: False, get_traffic_light=lambda: None,
                            bounding_box=SimpleNamespace(extent=SimpleNamespace(x=half_length, y=half_width)))
    return actor, x, y, yaw, speed, half_length, half_width


def gaps(made, *cars, commanded=None, want=None):
    commanded = {1} if commanded is None else commanded
    want = {} if want is None else want
    made._gaps(cars, commanded, want)
    return want


class GapRule(unittest.TestCase):
    def assert_waits_for(self, made, want, vid):
        self.assertEqual(want.get(1), 0.0)
        self.assertEqual(made.why.get(1), f"waiting for a gap (vehicle.{vid})")
        self.assertNotIn(1, made._out_now)

    def assert_clears(self, made, want):
        self.assertNotIn(1, want)
        self.assertNotIn(1, made.why)
        self.assertIn(1, made._out_now)

    def test_the_round_three_van_waits_with_a_follower_on_the_approach_or_connector_or_with_neither(self):
        for follower_x in (None, -15.0, -4.0):
            with self.subTest(follower_x=follower_x):
                made = crossroads(entry_x=-6.0)
                gaps(made, vehicle(1, -9.0, 0.0), vehicle(2, -15.0, 0.0, speed=7.0), commanded=set())
                cars = [vehicle(1, 3.0, 0.0), vehicle(3, 7.0, -22.0, 90.0, 7.3)]
                if follower_x is not None:
                    cars.append(vehicle(2, follower_x, 0.0, speed=7.0))
                self.assert_waits_for(made, gaps(made, *cars), 3)

    def test_an_angled_van_does_not_gain_priority_from_a_follower_on_the_same_connector(self):
        for follower_x in (None, -15.0, 2.8):
            with self.subTest(follower_x=follower_x):
                made = crossroads()
                gaps(made, vehicle(1, -5.0, 0.0), vehicle(2, -15.0, -0.8, speed=7.0), commanded=set())
                cars = [vehicle(1, 11.4, -0.5, 20.0), vehicle(3, 18.0, -20.0, 90.0, 7.3)]
                if follower_x is not None:
                    cars.append(vehicle(2, follower_x, -0.8, speed=7.0))
                self.assert_waits_for(made, gaps(made, *cars), 3)

    def test_a_leader_pulling_away_does_not_hold_the_follower(self):
        made = crossroads()
        want = gaps(made, vehicle(1, -5.0, 0.0), vehicle(2, -0.1, 0.0, speed=5.0))
        self.assertEqual(want, {})
        self.assertEqual(made.why, {})
        self.assertEqual(made._out_now, set())

    def test_without_a_lane_the_coming_vehicle_is_seen_along_its_velocity(self):
        made = gap_city()
        made._lane_at = lambda x, y, project=False: None
        made.tm = SimpleNamespace(get_next_action=lambda v: ("LaneFollow", None))
        van, mover = vehicle(1, 0.0, 0.0), vehicle(2, 8.0, -22.0, 0.0, 7.3)
        mover[0].get_velocity = lambda: SimpleNamespace(x=0.0, y=7.3)
        self.assert_waits_for(made, gaps(made, van, mover), 2)
        mover[0].get_velocity = lambda: SimpleNamespace(x=0.0, y=-7.3)
        self.assertNotIn(1, gaps(made, van, mover))

    def test_a_failed_read_of_the_connectors_is_retried(self):
        lane = SimpleNamespace(is_junction=True, junction_id=9, road_id=10, lane_id=-1)
        ends = (lane, lane)
        junction = SimpleNamespace(get_waypoints=lambda kind: [ends])
        with patch.object(roam, "_carla", return_value=SimpleNamespace(LaneType=SimpleNamespace(Driving=1))):
            with patch.object(lane, "get_junction", side_effect=[RuntimeError("unavailable"), junction], create=True):
                cache = {}
                self.assertIsNone(roam.City._connector(lane, cache))
                self.assertEqual(roam.City._connector(lane, cache), ends)

    def test_a_crossing_car_beyond_the_horizon_or_driving_away_does_not_hold_the_van(self):
        for y in (-60.0, 22.0):
            with self.subTest(y=y):
                made = crossroads()
                gaps(made, vehicle(1, -5.0, 0.0), commanded=set())
                want = gaps(made, vehicle(1, 3.0, 0.0), vehicle(3, 7.0, y, 90.0, 7.3))
                self.assertEqual(want, {})
                self.assertEqual(made.why, {})
                self.assertEqual(made._out_now, set())

    def test_the_van_already_in_one_movers_way_clears_even_with_another_way_ahead(self):
        across = vehicle(3, 7.0, -22.0, 90.0, 7.3)
        ahead = vehicle(4, 18.0, -20.0, 90.0, 7.3)
        van = vehicle(1, 6.2, 0.0)
        for movers in ((ahead,), (across,), (across, ahead), (ahead, across)):
            with self.subTest(order=[row[0].id for row in movers]):
                made = crossroads()
                gaps(made, vehicle(1, -5.0, 0.0), commanded=set())
                want = gaps(made, van, *movers)
                if movers[0] is ahead and len(movers) == 1:
                    self.assert_waits_for(made, want, 4)
                else:
                    self.assert_clears(made, want)

    def test_a_long_body_across_a_movers_way_is_free_to_clear(self):
        made = crossroads()
        gaps(made, vehicle(1, 7.0, -12.0, 90.0), commanded=set())
        bus = vehicle(1, 7.0, 3.0, 90.0, half_length=6.0)
        self.assert_clears(made, gaps(made, bus, vehicle(3, -22.0, 0.0, speed=7.3),
                                     vehicle(4, -16.0, 14.0, speed=7.3)))

    def test_a_van_on_a_waiting_left_turners_path_still_waits_for_cross_traffic(self):
        van = vehicle(1, 3.0, 0.0)
        crossing = vehicle(3, 7.0, -21.9, 90.0, 7.3)  # three seconds from the van's way
        for speed in (0.0, roam.GAP_MOVING, roam.GAP_MOVING + 0.1):
            with self.subTest(turner_speed=speed):
                made = crossroads()
                gaps(made, vehicle(1, -5.0, 0.0), vehicle(2, 24.0, -3.5, 180.0), commanded=set())
                turner = vehicle(2, 9.0, -3.5, 180.0, speed)
                want = gaps(made, van, crossing, turner)
                if speed <= roam.GAP_MOVING:
                    self.assert_waits_for(made, want, 3)
                else:
                    self.assert_clears(made, want)

    def test_an_existing_zero_keeps_its_reason(self):
        for x in (3.0, 6.2):
            with self.subTest(x=x):
                made = crossroads()
                gaps(made, vehicle(1, -5.0, 0.0), commanded=set())
                made.why[1] = "pedestrian 7"
                want = gaps(made, vehicle(1, x, 0.0), vehicle(3, 7.0, -22.0, 90.0, 7.3), want={1: 0.0})
                self.assertEqual(want[1], 0.0)
                self.assertEqual(made.why[1], "pedestrian 7")

    def test_the_step_removes_a_gap_only_hold_the_tick_the_vehicle_is_out(self):
        made = crossroads()
        made._tick, made.held, made.last_cmd, made.fixed_kmh, made.pace = 0, {}, {}, {}, {1: 12.0}
        mover = vehicle(3, 7.0, -22.0, 90.0, 7.3)[0]
        made.world = SimpleNamespace(get_actors=lambda: SimpleNamespace(filter=lambda pattern: [mover]))
        made._people = lambda staged: []
        made._forget_gone = lambda now: None
        commands = []
        made.tm = SimpleNamespace(set_desired_speed=lambda actor, speed: commands.append(("speed", actor.id, speed)),
                                  vehicle_percentage_speed_difference=lambda actor, pace: commands.append(("pace", actor.id, pace)))
        gaps(made, vehicle(1, -5.0, 0.0), commanded=set())
        made.last_cmd[1] = 0.1                       # even a small earlier cap must actually be changed to zero
        made.vehicles = [vehicle(1, 3.0, 0.0)[0]]
        made._step(0.0, None, [], False)
        self.assertEqual(made.held, {1: 1})
        made.vehicles = [vehicle(1, 6.2, 0.0)[0]]
        made._step(0.1, None, [], False)
        self.assertIn(1, made._out_now)
        self.assertEqual(commands, [("speed", 1, 0.0), ("pace", 1, 12.0)])
        self.assertEqual((made.held, made.last_cmd, made.why), ({}, {}, {}))

        # If another rule asks for a creeping speed while the car is out, send it even this close to zero.
        made.last_cmd[1], made.held[1] = 0.0, made._tick
        made.why[1] = "waiting for a gap (vehicle.3)"
        made.rules["curve_speed"] = True
        made._bends = lambda cars, commanded, want: want.update({1: 0.1})
        made._step(0.2, None, [], False)
        self.assertEqual(commands[-1][:2], ("speed", 1))
        self.assertAlmostEqual(commands[-1][2], 0.36)

    def test_a_real_turn_can_hold_a_car_short_of_the_crossing_or_let_it_clear(self):
        local = Path(__file__).resolve().parents[1] / ".local/maps/Town10HD_Opt.xodr"
        configured = os.environ.get("ADO_MAP_XODR")
        candidates = (Path(configured), local) if configured else (local,)
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            self.skipTest("Town10HD OpenDRIVE is required")
        road_map = roam._carla().Map("Town10HD_Opt", source.read_text(encoding="utf-8"))

        def on_lane(vid, road, lane, station, speed=0.0):
            pose = road_map.get_waypoint_xodr(road, lane, station).transform
            return vehicle(vid, pose.location.x, pose.location.y, pose.rotation.yaw, speed)

        # Junction 189: a westbound car waits short of the left turn from road 19, then moves across it.
        # The northbound lane 466/2 crosses farther along the westbound route.
        turning = on_lane(2, 19, -1, 9.2, 7.3)
        ahead = on_lane(3, 466, 2, 44.0, 7.3)
        for station, movers, wait_for in ((24.0, (), None), (24.0, (turning,), 2), (19.0, (turning,), None),
                                          (19.0, (ahead,), 3), (19.0, (turning, ahead), None)):
            with self.subTest(station=station, movers=[row[0].id for row in movers]):
                made = gap_city()
                made.map = road_map
                made.tm = SimpleNamespace(get_next_action=lambda actor: ("Left" if actor.id == 2 else "Straight", None))
                actor, x, y, yaw, *_ = turning
                path = made._path(actor, x, y, yaw, 30.0)
                self.assertLess(path[-1, 1], y - 10.0)
                want = gaps(made, on_lane(1, 254, 4, station), *movers)
                if wait_for:
                    self.assert_waits_for(made, want, wait_for)
                elif movers:
                    self.assert_clears(made, want)
                else:
                    self.assertEqual((want, made.why, made._out_now), ({}, {}, set()))

        # The two left turns from the northbound approach still share the mover's present lane.
        # Only the turn onto connector 382 is obstructed by this eastbound car.
        van, turning = on_lane(1, 255, -1, 25.0), on_lane(2, 466, 1, 39.24, 7.3)
        for connector in (None, 375, 382):
            with self.subTest(reported_connector=connector):
                made = gap_city()
                made.map = road_map
                target = road_map.get_waypoint_xodr(connector, 1, 3.0) if connector else None
                made.tm = SimpleNamespace(get_next_action=lambda v: ("Left", target) if v.id == 2 else ("Straight", None))
                want = gaps(made, van, turning)
                if connector == 382:
                    self.assert_clears(made, want)
                else:
                    self.assert_waits_for(made, want, 2)

        # Round 5, seed 11 at 50.2 s. The nearest connector points against the approaching car's travel.
        # Its observed motion alone puts the Mini in its way.
        made = gap_city()
        made.map = road_map
        made.tm = SimpleNamespace(get_next_action=lambda v: ("Right" if v.id == 1 else "LaneFollow", None))
        mini = vehicle(1, 100.5084, 34.3416, 44.5, 0.0, 2.28, 1.05)
        approaching = vehicle(2, 99.09, 16.31, 90.8, 6.86, 2.45, 0.92)
        self.assert_clears(made, gaps(made, mini, approaching))


class JaywalkerGate(unittest.TestCase):
    dt = 0.1

    class Actors(list):
        def filter(self, pattern):
            return [actor for actor in self if actor.type_id.startswith(pattern.removesuffix("*"))]

        def find(self, actor_id):
            return next((actor for actor in self if actor.id == actor_id), None)

    def setUp(self):
        try:
            self.carla = roam._carla()
        except ImportError:
            self.skipTest("CARLA is required for bounding-box geometry")

    def pose(self, x, y, yaw=0.0, z=0.0):
        return self.carla.Transform(self.carla.Location(x, y, z), self.carla.Rotation(yaw=yaw))

    def car(self, actor_id, x, y, *, speed=6.0, yaw=0.0, z=0.0, size=(2.4, 0.9), offset=0.0, box_yaw=0.0):
        box = self.carla.BoundingBox(self.carla.Location(offset, 0.0, 0.8), self.carla.Vector3D(*size, 0.8))
        box.rotation = self.carla.Rotation(yaw=box_yaw)
        actor = SimpleNamespace(id=actor_id, type_id="vehicle.test", is_alive=True,
                                bounding_box=box, pose=self.pose(x, y, yaw, z))
        actor.get_transform = lambda: actor.pose
        actor.get_location = lambda: actor.pose.location
        actor.get_velocity = lambda: actor.pose.get_forward_vector() * speed
        return actor

    def stage(self, *, far_side=True, fixed=True, kind="jaywalker", traffic=()):
        kerb = self.carla.LaneType.Sidewalk
        near = SimpleNamespace(transform=self.pose(0.0, 6.0), lane_id=-2, lane_type=kerb, lane_width=2.0)
        far = SimpleNamespace(transform=self.pose(0.0, -12.0, 180.0), lane_id=2, lane_type=kerb, lane_width=2.0)
        opposing = SimpleNamespace(transform=self.pose(0.0, -3.5, 180.0), lane_id=1, lane_width=3.5,
                                   lane_type=self.carla.LaneType.Driving, get_right_lane=lambda: None)
        waypoints = [SimpleNamespace(transform=self.pose((i - 30) * roam.STEP, 0.0), lane_id=-1,
                                     lane_type=self.carla.LaneType.Driving, lane_width=3.5, is_junction=False,
                                     get_right_lane=lambda: near,
                                     get_left_lane=lambda: far if far_side else opposing) for i in range(61)]
        self.hero = self.car(1, -20.0, 0.0)
        self.walker = Mock(id=2, type_id="walker.pedestrian.test", is_alive=True)
        self.actors = self.Actors([self.hero, *traffic])

        def spawn(_blueprint, pose):
            self.walker.get_transform.return_value = pose
            self.walker.get_location.return_value = pose.location
            self.actors.append(self.walker)
            return self.walker

        world = SimpleNamespace(get_actors=lambda *_: self.actors, get_actor=self.actors.find,
                                try_spawn_actor=Mock(side_effect=spawn),
                                get_blueprint_library=lambda: Library([Blueprint(self.walker.type_id)]))
        self.hazard = roam.Hazard(world, None, waypoints, 30, kind, random.Random(0), fixed=fixed, ego=self.hero.id)

    def step(self, now, *, relative_station=-20.0, speed=6.0):
        pose = self.hero.pose
        self.hazard.ego_at = (pose.location.x, pose.location.y)
        self.hazard.step(now, self.hazard.station + relative_station, speed, self.dt, ego=self.hero.id)

    def assert_walks(self):
        control = self.walker.apply_control.call_args.args[0]
        self.assertEqual(control.speed, 1.5)
        self.assertAlmostEqual(control.direction.x, 0.0)
        self.assertAlmostEqual(control.direction.y, -1.0)

    def test_occupied_pavement_retries_before_the_approach_and_keeps_the_walkers_pose(self):
        for kind in ("jaywalker", "bystander"):
            for fixed in (True, False):
                with self.subTest(kind=kind, fixed=fixed):
                    traffic = self.car(3, 0.0 if fixed else -10.0, 6.0)
                    if kind == "bystander" and fixed:
                        traffic.type_id = "walker.pedestrian.other"
                    self.stage(kind=kind, fixed=fixed, traffic=[traffic])
                    spawn = self.hazard.world.try_spawn_actor
                    drawn = self.hazard.rng.getstate()
                    spawn.assert_not_called()
                    self.step(0.1, relative_station=-52.0)
                    spawn.assert_not_called()
                    self.assertFalse(self.hazard.ready)

                    # Only the stationary hero remains at the proposed spot, outside the scoring approach.
                    self.actors.remove(traffic)
                    self.hero.pose = self.pose(0.0, 6.0)
                    self.hero.get_velocity = self.carla.Vector3D
                    self.step(0.2, relative_station=-51.0)
                    bp, pose = spawn.call_args.args
                    self.assertEqual((bp.id, pose.location.x, pose.location.y, pose.location.z, pose.rotation.yaw),
                                     (self.walker.type_id, 0.0, 6.0, 1.0, -90.0))
                    self.assertEqual(self.hazard.actors, [self.walker])
                    self.assertTrue(self.hazard.ready)
                    self.step(0.3, relative_station=-50.0)
                    spawn.assert_called_once()
                    self.assertEqual(self.hazard.rng.getstate(), drawn)
                    self.walker.apply_control.assert_not_called()

    def test_occupied_pavement_is_skipped_once_approach_scoring_or_departure_is_due(self):
        for kind, speed, ahead in (("bystander", 4.0, 40.0), ("jaywalker", 4.0, 40.0),
                                   ("jaywalker", 12.0, 54.0)):
            with self.subTest(kind=kind, speed=speed):
                traffic = self.car(3, 0.0, 6.0)
                self.stage(kind=kind, traffic=[traffic])
                self.step(0.1, relative_station=-ahead - 1.0, speed=speed)
                self.actors.remove(traffic)
                self.step(0.2, relative_station=-ahead, speed=speed)
                self.step(0.3, relative_station=15.0, speed=speed)
                self.step(0.4, relative_station=-60.0, speed=speed)
                self.hazard.world.try_spawn_actor.assert_not_called()
                row = self.hazard.summary(0.4, speed)
                self.assertFalse(row["placed"] or row["reached"] or row["passed"])
                self.assertIsNone(self.hazard.triggered)

    def test_a_rotated_offset_rear_quarter_blocks_until_the_full_box_clears(self):
        self.stage()
        # The box centre is already 3.5 m past x=0, but its rear quarter still crosses x=0.
        yaw = math.radians(15.0)
        van = self.car(3, 3.5 + 0.8 * math.cos(yaw), -3.5 + 0.8 * math.sin(yaw), yaw=15.0,
                       size=(3.8, 1.0), offset=-0.8, box_yaw=10.0)
        self.actors.append(van)
        self.step(1.0)
        self.assertIsNone(self.hazard.triggered)
        self.assertFalse(self.hazard.in_encounter)
        self.walker.apply_control.assert_not_called()

        # Dropping the box's local offset would make its closest corner appear more than 3 m away here.
        van.pose = self.pose(7.3, -3.5, 15.0)
        self.step(1.1)
        self.assertIsNone(self.hazard.triggered)
        # Composing the actor and box yaw puts its closest corner just over 3 m away now.
        van.pose = self.pose(7.67, -3.5, 15.0)
        self.step(1.2)
        self.assertEqual(self.hazard.triggered, 1.2)
        self.assertTrue(self.hazard.in_encounter)
        self.assertEqual(self.hazard.summary(1.2, 6.0)["gated_s"], 0.2)
        self.assert_walks()

    def test_stationary_and_slow_traffic_need_one_metre_of_swept_clearance(self):
        self.stage()
        self.hero.pose = self.pose(-2.7, 0.0)
        van = self.car(3, 2.6, -3.5, speed=0.0, size=(2., 1.))
        self.actors.extend([van, self.car(4, 3.5, 3.5, speed=0.5)])
        self.step(1.0, relative_station=-2.7)
        self.assertIsNone(self.hazard.triggered)    # a 0.6 m gap cleared the former stationary gate
        van.pose = self.pose(3., -3.5)           # the one-metre boundary also holds
        self.step(1.1, relative_station=-2.7)
        self.assertIsNone(self.hazard.triggered)
        van.pose = self.pose(3.01, -3.5)
        self.step(1.2, relative_station=-2.7)
        self.assertEqual(self.hazard.triggered, 1.2)
        self.assert_walks()

    def test_four_seconds_of_approaching_traffic_gates_step_off_but_leaves_the_hero_stageable(self):
        for distance, use_hero, walks in ((25., False, False), (60., False, True), (25., True, True)):
            with self.subTest(distance=distance, use_hero=use_hero):
                self.stage()
                actor = self.car(self.hero.id if use_hero else 3, -distance, 0., speed=8.)
                if use_hero:
                    self.hero = self.actors[0] = actor
                else:
                    self.actors.append(actor)
                self.step(1., relative_station=-25., speed=8.)
                self.assertEqual(self.hazard.triggered, 1. if walks else None)
                if walks:
                    self.assert_walks()
                else:
                    self.walker.apply_control.assert_not_called()

    def test_only_nonhero_motion_is_projected_midwalk(self):
        for use_hero in (False, True):
            with self.subTest(use_hero=use_hero):
                self.stage()
                self.step(1.)
                actor = self.car(self.hero.id if use_hero else 3, -8., 5., speed=10.)
                if use_hero:
                    self.hero = self.actors[0] = actor
                else:
                    self.actors.append(actor)
                self.step(1.1)
                self.assertEqual(self.walker.apply_control.call_args.args[0].speed, 1.5 if use_hero else 0.)
                actor.pose = self.pose(8., 5.)
                self.step(1.2)
                self.assert_walks()
                self.assertEqual(self.hazard.walk_held_s, 0. if use_hero else self.dt)

    def test_one_second_walk_stops_at_the_end_and_includes_the_turn_back(self):
        for returns, car_y, holds in ((False, -2., False), (True, -2., False), (True, 2., True)):
            with self.subTest(returns=returns, car_y=car_y):
                self.stage(far_side=False, fixed=returns)
                self.step(1.)
                self.hazard.walked = self.hazard.cross - 0.1
                self.walker.get_location.return_value = self.carla.Location(0., 0., 1.)
                self.actors.append(self.car(3, 0., car_y, speed=0., size=(0.25, 0.25)))
                self.step(1.1)
                self.assertEqual(self.walker.apply_control.call_args.args[0].speed, 0. if holds else 1.5)

    def test_seed24_departure_and_conditional_midwalk_replay(self):
        self.stage()
        # Seed 24, 359.0 s: the first movement appears at 359.1. The track gives a pavement point
        # and traffic lanes, so translate the fixture's crossing to span them at the recorded x.
        self.hazard.crossing_line[:, :2] += (7.9, -56.02)
        self.walker.get_location.return_value = self.carla.Location(7.9, -50.02, 1.)
        traffic = self.car(3, -0.81, -60.99, yaw=0.8, speed=4.93, size=(2.958, 0.994))
        self.actors.append(traffic)
        self.step(359.)
        self.assertIsNone(self.hazard.triggered)
        self.walker.apply_control.assert_not_called()

        # Independently start an already-triggered walk one tick before the nearest car changes.
        # Recorded nearest box centre x/y, yaw (degrees), and speed every 0.1 s from 361.4 to 363.3.
        # Reconstruct its velocity along yaw and place both actors on level ground.
        samples = (
            (11.03, -60.90, 0.2, 4.95), (0.56, -57.46, 2.4, 7.99), (1.36, -57.43, 2.2, 7.99),
            (2.13, -57.41, 2.0, 7.53), (2.84, -57.39, 1.8, 6.81), (3.48, -57.37, 1.7, 6.10),
            (4.05, -57.36, 1.5, 5.39), (4.55, -57.35, 1.3, 4.68), (4.98, -57.35, 1.1, 3.98),
            (5.34, -57.35, 1.0, 3.28), (5.63, -57.35, 0.8, 2.59), (5.85, -57.35, 0.7, 1.90),
            (6.04, -57.35, 0.6, 1.91), (6.24, -57.35, 0.4, 1.98), (6.45, -57.35, 0.3, 2.12),
            (6.63, -57.35, 0.3, 1.70), (6.78, -57.35, 0.2, 1.22), (6.87, -57.35, 0.2, 0.74),
            (6.92, -57.35, 0.1, 0.26), (6.93, -57.35, 0.1, 0.00))
        self.stage()
        self.hazard.triggered, self.hazard.walked = 359., 3.6
        y = -53.62
        changes, walking, gaps = [], True, []
        for i, (cx, cy, yaw, speed) in enumerate(samples):
            half = (2.958, 0.994) if i == 0 else (2.446, 0.918)
            car = self.car(3, cx, cy, yaw=yaw, speed=speed, size=half)
            self.actors[:] = (self.hero, self.walker, car)
            self.walker.get_location.return_value = self.carla.Location(7.9, y, 1.)
            now = round(361.4 + i * self.dt, 1)
            self.step(now)
            pace = self.walker.apply_control.call_args.args[0].speed
            if (pace > 0.) != walking:
                walking = pace > 0.
                changes.append((now, round(y, 2), walking))
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            dx, dy = 7.9 - cx, y - cy
            gaps.append(math.hypot(max(0., abs(dx * c + dy * s) - half[0]),
                                   max(0., abs(dy * c - dx * s) - half[1])))
            y -= pace * self.dt
        self.assertEqual(changes, [(361.5, -53.77, False), (361.7, -53.77, True), (361.8, -53.92, False),
                                   (362.7, -53.92, True), (362.8, -54.07, False)])
        self.assertAlmostEqual(min(gaps), 2.354, places=3)
        self.assertAlmostEqual(self.hazard.walk_held_s, 1.7)
        # The recording ends with the Lincoln standing. Give it a separate, cleared exit pose.
        car.pose = self.pose(15.0, -57.35, 0.1)
        self.walker.get_location.return_value = self.carla.Location(7.9, y, 1.)
        self.step(365.0)
        self.assert_walks()
        self.assertAlmostEqual(self.hazard.walk_held_s, 1.7)

    def test_standing_van_holds_the_kerb_until_its_box_clears(self):
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                self.stage(fixed=fixed)
                van = self.car(3, 2.7, -3.5, speed=0.0)   # the side of the box is 0.3 m from the line
                self.actors.append(van)
                get_actors = self.hazard.world.get_actors = Mock(return_value=self.actors)
                self.step(1.0)
                self.assertIsNone(self.hazard.triggered)
                self.assertFalse(self.hazard.in_encounter)
                self.walker.apply_control.assert_not_called()
                self.actors.remove(van)
                self.step(1.1)
                self.assert_walks()
                self.assertEqual(get_actors.call_count, 2)
                self.assertEqual(self.hazard.triggered, 1.1)
                row = self.hazard.summary(1.1, 6.0)
                self.assertEqual((row["gated_s"], row["walk_held_s"]), (0.1, 0.0))

    def test_walking_holds_the_actual_next_step_for_a_van_or_hero_then_resumes(self):
        for fixed in (True, False):
            for use_hero in (True, False):
                with self.subTest(fixed=fixed, use_hero=use_hero):
                    self.stage(fixed=fixed)
                    self.step(1.0)
                    self.assert_walks()
                    progress = self.hazard.walked
                    # The observed pose is off the original line. Only the end of the next step
                    # comes within 0.4 m of the box, which covers this height.
                    at = self.carla.Location(5.0, 3.0, 2.0)
                    self.walker.get_transform.return_value = self.carla.Transform(at)
                    self.walker.get_location.return_value = at
                    vehicle = self.hero if use_hero else self.car(3, 10.0, 0.0, speed=0.0)
                    if not use_hero:
                        self.actors.append(vehicle)
                    vehicle.pose = self.pose(5.0, 1.61, z=1.1)
                    for now in (1.1, 1.2):
                        self.step(now)
                        self.assertEqual(self.walker.apply_control.call_args.args[0].speed, 0.0)
                        self.assertEqual(self.hazard.walked, progress)
                        self.assertTrue(self.hazard.in_encounter)
                        self.assertEqual(self.hazard.triggered, 1.0)
                    self.walker.set_transform.assert_not_called()
                    vehicle.pose = self.pose(5.0, 1.61, z=6.0)    # clears the 3D chord
                    self.step(1.3)
                    self.assert_walks()
                    self.assertAlmostEqual(self.hazard.walked, progress + 1.5 * self.dt)
                    row = self.hazard.summary(1.3, 6.0)
                    self.assertEqual((row["walk_held_s"], row["gated_s"]), (0.2, 0.0))

    def test_guards_the_whole_crossing_and_measures_from_finite_endpoints(self):
        # With sidewalks the gate extends from y=7 to -13. Without a far sidewalk it ends at y=-7.25.
        cases = ((True, 3.5, -3.5, 0.0, True), (True, 0.2, -10.9, 0.0, True),
                 (False, 0.2, -10.9, 0.0, False), (False, 0.2, -9.6, 0.0, True),
                 (True, 0.2, -14.9, 0.0, True), (True, 0.2, 8.9, 0.0, True),
                 (True, 2.95, 9.95, 0.0, False), (True, 2.95, -15.95, 0.0, False), (True, 0.0, -3.5, 7.0, False))
        for far_side, x, y, z, blocked in cases:
            with self.subTest(far_side=far_side, x=x, y=y, z=z):
                self.stage(far_side=far_side)
                self.actors.append(self.car(3, x, y, z=z, size=(0.5, 0.5)))
                self.step(1.0)
                self.assertEqual(self.hazard.triggered, None if blocked else 1.0)
                if not blocked:
                    self.assert_walks()
        self.stage()
        self.walker.get_location.return_value = self.carla.Location(4.0, 6.0, 0.9)
        self.actors.append(self.car(3, 6.5, -3.5, size=(0.5, 0.5)))
        self.step(1.0)                           # the walker's actual line is now x=4
        self.assertIsNone(self.hazard.triggered)

    def test_clear_start_matches_legacy_timing_and_later_traffic_within_the_next_second_holds(self):
        for fixed, speed, threshold in ((False, 6.0, 27.0), (True, 6.0, 27.0),
                                        (False, 0.0, 11.25), (True, 0.0, 11.25)):
            with self.subTest(fixed=fixed, speed=speed):
                self.stage(fixed=fixed)
                self.step(1.0, relative_station=-threshold, speed=speed)
                self.assertIsNone(self.hazard.triggered)
                self.assertFalse(self.hazard.in_encounter)
                self.walker.apply_control.assert_not_called()
                self.step(1.1, relative_station=-threshold + 0.1, speed=speed)
                self.assertEqual(self.hazard.triggered, 1.1)
                self.assert_walks()
                self.actors.append(self.car(3, 0.0, 3.5))
                self.step(1.2, relative_station=-threshold + 0.1 + speed * self.dt, speed=speed)
                self.assertEqual(self.hazard.triggered, 1.1)
                self.assertEqual(self.walker.apply_control.call_count, 2)
                # Traffic outside the old single-step clearance now occupies the next second of walking.
                self.assertAlmostEqual(self.hazard.walked, 1.5 * self.dt)
                self.assertEqual(self.walker.apply_control.call_args.args[0].speed, 0.)
                self.assertEqual(self.hazard.walk_held_s, self.dt)

    def assert_skipped(self):
        self.walker.apply_control.assert_not_called()
        self.assertIsNone(self.hazard.triggered)
        self.assertFalse(self.hazard.in_encounter)
        row = self.hazard.summary(5.0, 6.0)
        self.assertTrue(row["placed"])
        self.assertTrue(row["gate_expired"])
        self.assertFalse(row["triggered"] or row["passed"] or row["reached"])
        self.assertGreater(row["gated_s"], 0.0)
        self.assertEqual(row["gated_s"], self.hazard.summary(50.0, 6.0)["gated_s"])
        self.assertIsNone(row["took_s"])
        self.assertNotIn("lost_s", row)

    def test_skips_permanently_when_the_hero_footprint_reaches_the_line(self):
        for clears_at_arrival in (False, True):
            with self.subTest(clears_at_arrival=clears_at_arrival):
                self.stage()
                traffic = self.car(3, 0.0, -3.5)
                self.actors.append(traffic)
                self.hero.pose = self.pose(-6.0, 0.0)
                self.step(1.0, relative_station=-6.0)
                self.hero.pose = self.pose(-2.3, 0.0)
                if clears_at_arrival:
                    self.actors.remove(traffic)
                self.step(1.1, relative_station=-2.3)
                if not clears_at_arrival:
                    self.actors.remove(traffic)
                self.hero.pose = self.pose(-10.0, 0.0)
                self.step(1.2, relative_station=-10.0)
                self.hero.pose = self.pose(15.0, 0.0)
                self.step(5.0, relative_station=15.0)
                self.assert_skipped()

    def test_waiting_expires_after_the_hero_moves_more_than_its_length_from_the_trigger(self):
        for distance, skipped in ((4.8, False), (4.9, True)):
            with self.subTest(distance=distance):
                self.stage()
                traffic = self.car(3, 0.0, -3.5)
                self.actors.append(traffic)
                self.step(1.0, relative_station=-20.0)
                self.hero.pose = self.pose(-19.0, 0.0)
                self.step(1.1, relative_station=-19.0)
                self.actors.remove(traffic)
                self.hero.pose = self.pose(-20.0 + distance, 0.0)
                self.step(1.2, relative_station=-20.0 + distance)
                if skipped:
                    self.hero.pose = self.pose(-19.0, 0.0)
                    self.step(1.3, relative_station=-19.0)
                    self.hero.pose = self.pose(15.0, 0.0)
                    self.step(5.0, relative_station=15.0)
                    self.assert_skipped()
                else:
                    self.assertEqual(self.hazard.triggered, 1.2)
                    self.assert_walks()

    def test_world_audit_soak_gates_each_departure_and_keeps_clear_timing(self):
        for first_departure in (5.1, 5.4):
            with self.subTest(first_departure=first_departure):
                repeat_due = round(first_departure + 45.1, 1)
                repeat_departure = round(repeat_due + 0.2, 1)
                motion, result = self.soak_departures(first_departure, repeat_due, repeat_departure)
                self.assertEqual(next(iter(motion)), first_departure)
                self.assertEqual(motion[round(first_departure + self.dt, 1)], -1.0)
                repeat_started = next((when for when in motion if when > first_departure + 44.0), None)
                self.assertEqual(repeat_started, repeat_departure)
                self.assertEqual(motion[repeat_departure], 1.0)
                self.assertTrue(result["placed"] and result["triggered"])
                self.assertFalse(result["gate_expired"])
                self.assertAlmostEqual(result["gated_s"], first_departure - 5.1 + repeat_departure - repeat_due)

    def soak_departures(self, first_departure, repeat_due, repeat_departure):
        from ado.brain import world_audit

        self.stage()
        self.hero.pose = self.pose(-50.0, 0.0)
        self.hero.set_autopilot = Mock()
        traffic = self.car(3, 0.0, -3.5)
        self.actors.append(traffic)
        world = self.hazard.world
        world.reset_all_traffic_lights = Mock()
        world.tick = Mock()
        world.get_settings = lambda: SimpleNamespace(fixed_delta_seconds=self.dt)
        world.get_map = lambda: SimpleNamespace(get_crosswalks=lambda: [])
        world.spawn_actor = Mock(return_value=self.hero)
        made = Mock(rules={"fleet": "all"}, pace={}, stats={}, red_entries=[])
        made.populate.return_value = ([], {})
        contacts = Mock()
        contacts.take.return_value = []
        ticks = iter(range(511))
        motion, now = {}, 0.0

        def snapshot():
            nonlocal now
            now = round(next(ticks) * self.dt, 1)
            busy = (first_departure > 5.1 and now < first_departure) or first_departure < now < first_departure + 0.5
            busy |= repeat_due <= now < repeat_departure
            traffic.pose = self.pose(0.0 if busy else 10.0, -3.5)
            return SimpleNamespace(timestamp=SimpleNamespace(elapsed_seconds=now))

        def move(control):
            if control.speed > 0.0:
                motion[now] = control.direction.y
                at = self.walker.get_location() + control.direction * (control.speed * self.dt)
                self.walker.get_location.return_value = at
                self.walker.get_transform.return_value = self.carla.Transform(at)

        world.get_snapshot = snapshot
        self.walker.apply_control.side_effect = move

        with (patch.multiple(roam, choose_route=Mock(return_value=self.hazard.wps),
                             hazard_sites=Mock(return_value=[(30, "jaywalker")]),
                             Hazard=Mock(return_value=self.hazard), City=Mock(return_value=made)),
              patch.object(world_audit, "Contacts", return_value=contacts), patch.object(roam.sim, "watch_memory")):
            record = world_audit.audit(world, Mock(), seed=1, minutes=0.85, soak=True, rules_engine="python")
        return motion, record["hazards"][0]


class Town10RememberedLight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local = Path(__file__).resolve().parents[1] / ".local/maps/Town10HD_Opt.xodr"
        path = Path(os.environ.get("ADO_MAP_XODR") or local)
        if not path.is_file():
            raise unittest.SkipTest("Town10HD OpenDRIVE is required (set ADO_MAP_XODR)")
        try:
            from tests.city_rules_benchmark import load_map
        except ImportError as exc:
            raise unittest.SkipTest("Town10HD light tests require the CARLA Python module") from exc
        cls.road = load_map(path)

    def test_seed22_ambulance_loses_its_red_light_before_junction_entry(self):
        from tests.test_city_native import seed22_light
        for phase in ("Red", "Yellow"):
            with self.subTest(phase=phase), patch.object(roam.sim, "STOP_AT_JUNCTION", True):
                seed22_light(self, self.road, "python", phase)

    def test_each_car_follows_its_own_last_light_and_releases_on_green(self):
        from tests.test_city_native import light_associations
        light_associations(self, self.road, "python")

    def test_invalid_current_and_remembered_light_handles(self):
        from tests.test_city_native import invalid_light_handles
        invalid_light_handles(self, self.road, "python")

    def test_stopped_ambulance_expires_on_time_and_clears_by_physical_front(self):
        from tests.test_city_native import stationary_light
        stationary_light(self, self.road, "python")

    def test_legacy_observes_red_entry_without_commanding_a_stop(self):
        from tests.test_city_native import LightReplay
        replay = LightReplay(self, self.road, "python", preset=roam.LEGACY)
        self.assertEqual(replay.tick(67.5, replay.lamp), [])
        replay.pose(76.65, 24.90, 0.59)
        self.assertEqual(replay.tick(67.6), [])
        self.assertEqual(replay.city.red_entries, [])
        replay.pose(83.10, 24.91, 4.21)
        self.assertEqual(replay.tick(70.2), [])
        self.assertEqual(replay.city.red_entries, [dict(t=70.2, vehicle_id=778, vehicle_type="vehicle.ambulance.ford",
                                                       vehicle_mps=4.21, light_id=11)])

    def test_light_retries_empty_stop_list_and_shares_successful_reads_across_cars(self):
        from tests.city_rules_benchmark import Actor
        from tests.test_city_native import LightReplay
        replay = LightReplay(self, self.road, "python")
        lamp = replay.lamp
        lamp.get_stop_waypoints = Mock(side_effect=[[], [replay.stop]])
        other = Actor(779, "vehicle.test", [], reads=None)
        other.transform = replay.car.get_transform()
        replay.city.vehicles.append(other)
        replay.associate(other, lamp)
        self.assertEqual(replay.tick(1.0, lamp), [])
        self.assertEqual(lamp.get_stop_waypoints.call_count, 1)
        self.assertEqual(replay.tick(1.1), [("set_desired_speed", 778, 0.0), ("set_desired_speed", 779, 0.0)])
        self.assertEqual(replay.tick(1.2), [])
        replay.associate(other, None)
        self.assertEqual(replay.tick(1.3), [])
        self.assertEqual(lamp.get_state.call_count, 4)           # one phase check on each of four ticks
        self.assertEqual(lamp.get_stop_waypoints.call_count, 2)  # one empty read, one successful read

    def test_opposing_direction_light_bleed_is_discarded_not_logged(self):
        from tests.test_city_native import LightReplay
        replay = LightReplay(self, self.road, "python")
        # Car heading opposite (yaw=180 deg) to eastbound light 11 (stop yaw=0 deg): trigger-volume bleed.
        replay.pose(76.65, 24.90, 7.5)
        replay.car.transform.rotation.yaw = 180.0
        self.assertEqual(replay.tick(1.0, replay.lamp), [])
        self.assertNotIn(778, replay.city._lights.reads)
        replay.pose(83.10, 24.91, 7.5)
        replay.car.transform.rotation.yaw = 180.0
        self.assertEqual(replay.tick(1.1, None), [])
        self.assertEqual(replay.city.red_entries, [])


class HazardSetDown(unittest.TestCase):
    def setUp(self):
        try:
            self.carla = roam._carla()
        except ImportError:
            self.skipTest("CARLA is required for bounding-box geometry")
        self.enterContext(patch.object(roam, "lane_beside", return_value="left"))

    def body(self, type_id, x, y, *, yaw=0.0, velocity=(0.0, 0.0), extent=(2.4, 0.9),
             offset=0.0, box_yaw=0.0):
        carla = self.carla
        pose = carla.Transform(carla.Location(x, y, 0.0), carla.Rotation(yaw=yaw))
        box = carla.BoundingBox(carla.Location(offset, 0.0, 0.8), carla.Vector3D(*extent, 0.8))
        box.rotation = carla.Rotation(yaw=box_yaw)
        actor = Mock(id=len(self.actors) + 1, type_id=type_id, is_alive=True, bounding_box=box,
                     attributes={"number_of_wheels": "4"})
        actor.get_transform.return_value = pose
        actor.get_location.return_value = pose.location
        actor.get_velocity.return_value = carla.Vector3D(*velocity, 0.0)
        actor.destroy.side_effect = lambda: setattr(actor, "is_alive", False)
        self.actors.append(actor)
        return actor

    def move(self, actor, x, y):
        pose = actor.get_transform()
        pose.location = self.carla.Location(x, y, pose.location.z)
        actor.get_location.return_value = pose.location

    def stage(self, kind="double-parked", *, fixed=True, x=0.0, y=0.0, yaw=0.0):
        carla = self.carla
        rotation = carla.Rotation(yaw=yaw)
        forward = rotation.get_forward_vector()

        def waypoint(along):
            pose = carla.Transform(carla.Location(x, y, 0.0) + forward * along, rotation)
            return SimpleNamespace(transform=pose, lane_width=3.5, is_junction=False,
                                   next=lambda distance: [waypoint(along + distance)])

        route = [waypoint((i - 80) * roam.STEP) for i in range(100)]
        self.actors = JaywalkerGate.Actors()
        self.hero = self.body("vehicle.hero", x - 120.0 * forward.x, y - 120.0 * forward.y)
        self.spawned = []
        dimensions = {"vehicle.sprinter.mercedes": (2.958, 0.994), "vehicle.audi.a2": (1.9, 0.9),
                      "static.prop.trafficcone01": (0.48, 0.48)}

        def spawn(bp, pose):
            actor = self.body(bp.id, pose.location.x, pose.location.y, yaw=pose.rotation.yaw,
                              extent=dimensions[bp.id])
            actor.get_transform.return_value = pose
            actor.get_location.return_value = pose.location
            self.spawned.append(actor)
            return actor

        library = Library([Blueprint(name) for name in dimensions])
        world = SimpleNamespace(get_actors=lambda: self.actors, get_actor=self.actors.find,
                                get_blueprint_library=lambda: library, try_spawn_actor=spawn,
                                get_map=lambda: SimpleNamespace(get_waypoint=lambda at: waypoint(0.0)))
        self.hazard = roam.Hazard(world, Mock(), route, 80, kind, random.Random(0), fixed=fixed)
        self.site_station = self.hazard.station

    def step(self, now, ahead=80.0):
        at = self.hero.get_location()
        self.hazard.ego_at = (at.x, at.y)
        self.hazard.step(now, self.site_station - ahead, 6.0, 0.1, ego=self.hero.id)

    def assert_waiting(self):
        self.assertIsNone(self.hazard.triggered)
        self.assertFalse(self.hazard.ready)
        self.assertEqual(self.spawned, [])

    def assert_staged(self, now, count=1):
        self.assertEqual(self.hazard.triggered, now)
        self.assertTrue(self.hazard.ready)
        self.assertEqual(len(self.spawned), count)
        self.assertEqual(self.hazard.actors, self.spawned)

    def test_parked_van_waits_for_a_rotated_offset_body_or_pedestrian_then_retries(self):
        for fixed in (True, False):
            for vehicle in (True, False):
                with self.subTest(fixed=fixed, vehicle=vehicle):
                    self.stage(fixed=fixed)
                    if vehicle:
                        # Nearest edge is at y=3.06 after both rotations and the local offset.
                        blocker = self.body("vehicle.van", 0.0, 6.9, yaw=40.0, extent=(3.2, 0.9),
                                            offset=-1.0, box_yaw=50.0)
                    else:
                        blocker = self.body("walker.pedestrian.0001", 0.0, 3.4, extent=(0.3, 0.3))
                    # The Sprinter's right side is at y=2.34. Neither body covers its spawn origin.
                    self.step(1.0)
                    self.assert_waiting()
                    self.move(blocker, 0.0, 9.0)
                    self.step(1.1)
                    self.assert_staged(1.1)

    def test_clearance_uses_the_selected_models_box_and_the_distance_around_its_corner(self):
        self.stage()
        # A live copy supplies the box at the new pose, including its one-metre local offset.
        model = self.body("vehicle.sprinter.mercedes", -50.0, 30.0, yaw=77.0, extent=(3.0, 1.0), offset=1.0)
        blocker = self.body("walker.pedestrian.0001", 5.25, 1.35, extent=(0.25, 0.25))
        spawn = self.hazard.world.try_spawn_actor

        def spawn_model(bp, pose):
            actor = spawn(bp, pose)
            actor.bounding_box = model.bounding_box
            return actor

        self.hazard.world.try_spawn_actor = spawn_model
        self.step(1.0)                             # exactly 1 m beyond the nose at x=4
        self.assert_waiting()
        self.move(blocker, 5.0, 3.35)              # 0.75 m on each axis, 1.06 m corner to corner
        self.step(1.1)
        self.assert_staged(1.1)

    def test_off_route_vehicle_crossing_within_three_seconds_holds_the_spawn(self):
        # Yaw points east in every case. At x=4.85 only the vehicle's rear crosses the Sprinter.
        for x, y, vy, blocked in ((0.0, 16.35, -7.0, True), (4.85, 16.35, -7.0, True), (0.0, 16.35, 7.0, False),
                                  (0.0, 31.35, -7.0, False), (12.0, 16.35, -7.0, False)):
            with self.subTest(x=x, y=y, vy=vy):
                self.stage()
                self.body("vehicle.tesla", x, y, velocity=(0.0, vy))
                self.step(1.0)
                if blocked:
                    self.assert_waiting()
                else:
                    self.assert_staged(1.0)

    def test_seed_nine_turning_tesla_prevents_the_double_parked_sprinter(self):
        # In seed 9 the Sprinter appeared at (-103.9, 94.4), yaw -105, 105.8 m ahead.
        yaw = -105.0
        right = self.carla.Rotation(yaw=yaw).get_right_vector()
        self.stage(x=-103.9 - 1.35 * right.x, y=94.4 - 1.35 * right.y, yaw=yaw)
        # The Tesla moved from (-100.8, 98.3) to (-101.1, 97.6) in the preceding 0.1 s.
        scale = 7.3 / math.hypot(0.3, 0.7)
        self.body("vehicle.tesla.model3", -101.1, 97.6, yaw=-108.0,
                  velocity=(-0.3 * scale, -0.7 * scale))
        self.assertTrue(self.hazard._clear(self.hero.id, self.site_station - 105.8))
        self.step(375.4, ahead=105.8)
        self.assert_waiting()

    def test_taper_waits_for_its_last_cone_before_spawning_its_first(self):
        for fixed in (True, False):
            with self.subTest(fixed=fixed):
                self.stage("cones", fixed=fixed)
                blocker = self.body("walker.pedestrian.0001", 5.0, -2.45, extent=(0.3, 0.3))
                self.step(1.0)
                self.assert_waiting()
                self.actors.remove(blocker)
                self.step(1.1)
                self.assert_staged(1.1, count=3)
                for actor, (x, y) in zip(self.spawned, ((0.0, 1.575), (2.5, 0.0), (5.0, -1.575))):
                    self.assertAlmostEqual(actor.get_location().x, x, places=4)
                    self.assertAlmostEqual(actor.get_location().y, y, places=4)

    def test_refused_middle_cone_removes_the_partial_taper_before_retry(self):
        self.stage("cones")
        spawn = self.hazard.world.try_spawn_actor

        def try_spawn(bp, pose):
            return None if pose.location.x == 2.5 else spawn(bp, pose)

        self.hazard.world.try_spawn_actor = try_spawn
        self.step(1.0)
        self.assertIsNone(self.hazard.triggered)
        self.assertFalse(self.hazard.ready)
        self.assertEqual(self.hazard.actors, [])
        self.assertEqual(len(self.spawned), 1)
        self.spawned[0].destroy.assert_called_once_with()
        self.assertFalse(self.spawned[0].is_alive)
        self.hazard.world.try_spawn_actor = spawn
        self.step(1.1)
        self.assertEqual(self.hazard.triggered, 1.1)
        self.assertTrue(self.hazard.ready)
        live_cones = [a for a in self.actors if a.is_alive and a.type_id.startswith("static.prop.")]
        self.assertEqual(self.hazard.actors, live_cones)
        self.assertEqual([a.get_location().x for a in live_cones], [0.0, 2.5, 5.0])

    def test_slow_van_waits_for_a_crossing_mover_outside_its_twenty_metre_guard(self):
        self.stage("slow-lead")
        mover = self.body("vehicle.tesla", 0.0, 23.0, velocity=(0.0, -8.0))
        self.step(1.0, ahead=125.0)
        self.assert_waiting()
        self.actors.remove(mover)
        # This standing vehicle misses the proposed van but remains inside the existing 20 m guard.
        parked = self.body("vehicle.parked", 16.0, 6.0)
        self.step(1.1, ahead=124.0)
        self.assert_waiting()
        self.actors.remove(parked)
        self.step(1.2, ahead=123.0)
        self.assert_staged(1.2)
        self.hazard.tm.set_desired_speed.assert_called_once_with(self.spawned[0], roam.SLOW_LEAD_KMH)

    def test_legacy_slow_vehicle_retries_while_its_approach_is_still_ahead(self):
        self.stage("slow-lead", fixed=False)
        blocker = self.body("walker.pedestrian.0001", 0.0, 1.4, extent=(0.3, 0.3))
        self.step(1.0, ahead=80.0)
        self.assert_waiting()
        self.actors.remove(blocker)
        self.step(1.1, ahead=79.0)
        self.assert_staged(1.1)
        self.assertEqual(self.spawned[0].type_id, "vehicle.audi.a2")

    def test_stalled_car_uses_the_guard_when_there_is_no_lead_to_claim(self):
        self.stage("stalled")
        blocker = self.body("walker.pedestrian.0001", 0.0, 1.5, extent=(0.3, 0.3))
        self.step(1.0)
        self.assert_waiting()
        self.actors.remove(blocker)
        self.step(1.1)
        self.assert_staged(1.1)
        self.assertEqual(self.spawned[0].type_id, "vehicle.audi.a2")
        self.assertFalse(self.hazard.broke_down)

    def test_stationary_hero_is_exempt_but_traffic_between_hero_and_site_still_holds(self):
        self.stage()
        # A route that doubles back can pass close to the hero at an earlier route station.
        self.move(self.hero, 0.0, 1.35)
        traffic = self.body("vehicle.traffic", -30.0, 0.0)
        self.step(1.0)
        self.assert_waiting()
        self.actors.remove(traffic)
        self.step(1.1)
        self.assert_staged(1.1)

    def test_hero_on_a_crossing_route_holds_the_spawn_until_its_track_clears(self):
        self.stage()
        self.move(self.hero, 0.0, 16.35)
        self.hero.get_velocity.return_value = self.carla.Vector3D(0.0, -7.0, 0.0)
        self.step(1.0)
        self.assert_waiting()
        self.hero.get_velocity.return_value = self.carla.Vector3D(0.0, 7.0, 0.0)
        self.step(1.1)
        self.assert_staged(1.1)

    def test_blocked_site_expires_without_a_scored_encounter(self):
        for kind, fixed, start, expires in (("double-parked", True, 80.0, 45.0), ("cones", True, 80.0, 45.0),
                                            ("slow-lead", True, 120.0, 89.9), ("slow-lead", False, 80.0, 39.9)):
            with self.subTest(kind=kind, fixed=fixed):
                self.stage(kind, fixed=fixed)
                blocker = self.body("walker.pedestrian.0001", 0.0, 1.35, extent=(0.3, 0.3))
                self.step(1.0, start)
                self.assert_waiting()
                self.step(4.0, expires)
                self.actors.remove(blocker)
                self.step(5.0, start)  # Even a return to the staging window cannot reopen it.
                self.step(20.0, -15.0)
                self.assertEqual(self.spawned, [])
                row = self.hazard.summary(20.0, 6.0)
                self.assertFalse(row["placed"])
                self.assertFalse(row["reached"])
                self.assertFalse(row["passed"])
                self.assertIsNone(row["took_s"])
                self.assertNotIn("lost_s", row)
                placed = dict(row, placed=True, reached=True)
                self.assertEqual(roam._scored_passing_hazards([row, placed]), [placed])


class StalledLeadOwnership(unittest.TestCase):
    def setUp(self):
        self.carla = self.enterContext(patch.object(roam, "_carla")).return_value
        self.enterContext(patch.object(roam, "lane_beside", return_value="left"))
        self.world, self.tm = Mock(), Mock()
        self.tm.get_port.return_value = 8000
        self.waypoints = [Mock(transform=SimpleNamespace(
            location=SimpleNamespace(x=i * roam.STEP, y=0.0), get_right_vector=Mock()))
            for i in range(60)]
        self.world.get_map.return_value.get_waypoint.return_value = Mock(
            is_junction=False, next=Mock(return_value=[]))
        self.traffic = []
        self.world.get_actors.return_value.filter.return_value = self.traffic
        self.hero = self.car(1, 18.0)

    def car(self, ident, x):
        pose = SimpleNamespace(location=SimpleNamespace(x=x, y=0.0))
        actor = Mock(id=ident, is_alive=True, attributes={"number_of_wheels": "4"})
        actor.get_location.return_value = pose.location
        actor.get_transform.return_value = pose
        self.traffic.append(actor)
        return actor

    def hazard(self, kind, staged, fixed=True):
        hazard = roam.Hazard(self.world, self.tm, self.waypoints, 40, kind, None, fixed=fixed, staged=staged)
        hazard.ego_at = (0.0, 0.0)
        return hazard

    def test_stalled_uses_only_unclaimed_traffic_with_the_slow_van_in_front(self):
        for fixed in (True, False):
            for slow_first in (True, False):
                for eligible in (True, False):
                    with self.subTest(fixed=fixed, slow_first=slow_first, eligible=eligible):
                        self.traffic[:] = [self.hero]
                        staged = []
                        stalled = self.hazard("stalled", staged, fixed)
                        slow = self.hazard("slow-lead", staged, fixed)
                        staged.extend((slow, stalled) if slow_first else (stalled, slow))
                        self.assertIsNone(stalled._lead(self.hero.id, 0.0))

                        van = self.car(2, 22.0)
                        slow.actors.append(van)
                        candidate = self.car(3, 34.0) if eligible else None
                        stalled.step(1.0, 0.0, 4.0, 0.1, self.hero.id)

                        self.assertEqual(stalled.actors, [candidate] if eligible else [])
                        self.assertEqual(stalled.broke_down, eligible)
                        self.assertEqual(slow.actors, [van])
                        van.set_autopilot.assert_not_called()
                        van.apply_control.assert_not_called()
                        if eligible:
                            candidate.set_autopilot.assert_called_once_with(False, 8000)
                            candidate.apply_control.assert_called_once_with(self.carla.VehicleControl.return_value)
        self.hero.set_autopilot.assert_not_called()
        self.hero.apply_control.assert_not_called()

    def test_second_stalled_hazard_cannot_take_a_car_claimed_this_tick(self):
        staged = []
        first = self.hazard("stalled", staged)
        second = self.hazard("stalled", staged)
        staged.extend((first, second))
        candidate = self.car(2, 22.0)

        first.step(1.0, 0.0, 4.0, 0.1, self.hero.id)
        second.step(1.0, 0.0, 4.0, 0.1, self.hero.id)

        self.assertEqual(first.actors, [candidate])
        self.assertEqual(second.actors, [])
        candidate.set_autopilot.assert_called_once_with(False, 8000)


class ActorLifetime(unittest.TestCase):
    def test_van_disappearing_during_a_read_ends_only_that_hazard(self):
        with patch.object(roam, "_carla"), patch.object(roam, "lane_beside", return_value="left"):
            hazard = roam.Hazard(Mock(), Mock(), [Mock()], 0, "slow-lead", None, fixed=False)
            actor = Mock(id=732, is_alive=True)
            hazard.actors, hazard.ready, hazard.triggered = [actor], True, 184.0
            actor.get_transform.side_effect = RuntimeError("unrelated map failure")
            with self.assertRaisesRegex(RuntimeError, "unrelated map failure"):
                hazard.step(341.0, 0.0, 0.0, 0.1)
            self.assertIsNone(hazard.missing_at)

            def disappear():
                actor.is_alive = False
                raise RuntimeError("trying to operate on a destroyed actor")

            actor.get_transform.side_effect = disappear
            hazard.step(341.1, 0.0, 0.0, 0.1)
            self.assertEqual(hazard.summary(345.0, 6.0)["actor_missing_at_s"], 341.1)
            self.assertEqual(hazard.actors, [])

    def test_missing_van_ends_the_hazard_on_its_first_absent_tick(self):
        wp = Mock()
        with patch.object(roam, "_carla"), patch.object(roam, "lane_beside", return_value="left"):
            hazard = roam.Hazard(Mock(), Mock(), [wp], 0, "slow-lead", None)
        # A vanished handle only exposes its ID and liveness. Any transform, velocity or control read fails.
        hazard.actors = [SimpleNamespace(id=732, is_alive=False)]
        hazard.ready, hazard.entered, hazard.stopped_s = True, 320.0, 4.0
        for now in (341.1, 341.2, 450.0):
            hazard.step(now, 900.0, 0.0, 0.1)
        row = hazard.summary(500.0, 6.0)
        self.assertEqual(hazard.actors, [])
        self.assertEqual((row["actor_missing_at_s"], row["took_s"], row["stopped_s"]), (341.1, 21.1, 4.0))
        self.assertTrue(row["placed"])
        self.assertFalse(row["towed"] or row["passed"])

    def test_intentional_tow_is_distinct_from_a_missing_actor(self):
        with patch.object(roam, "_carla"), patch.object(roam, "lane_beside", return_value="left"):
            hazard = roam.Hazard(Mock(), Mock(), [Mock()], 0, "double-parked", None)
        actor = Mock(is_alive=True)
        hazard.actors, hazard.ready, hazard.towed = [actor], True, True
        hazard.destroy()
        row = hazard.summary(100.0, 6.0)
        actor.destroy.assert_called_once_with()
        self.assertTrue(row["towed"])
        self.assertIsNone(row["actor_missing_at_s"])

    def test_dead_and_duplicate_world_handles_do_not_hide_surviving_commands(self):
        self.check_surviving_commands("python")

    def test_native_frame_uses_the_same_live_vehicles(self):
        if not (Path(roam.__file__).parent / "city_rules/city_rules.dll").is_file():
            self.skipTest("city-rules library is absent")
        self.check_surviving_commands("native")

    def check_surviving_commands(self, engine):
        vanished = SimpleNamespace(id=732, is_alive=False)
        late, survivor = vehicle(3, 0, 0)[0], vehicle(5, 10, 0)[0]
        listed = [vanished, late, survivor, survivor]
        world = Mock()
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        world.get_map.return_value.get_crosswalks.return_value = []
        world.get_actors.return_value.filter.return_value = listed
        rules = dict(roam.LEGACY, curve_speed=True)
        made = roam.City(world, Mock(), None, 10, rules, rules_engine=engine)
        made.vehicles = [vanished, survivor, survivor]
        staged = [SimpleNamespace(kind="slow-lead", fixed=True, actors=[vanished, late, late])]

        def speed_caps(cars, commanded, want):
            self.assertEqual([row[0].id for row in cars], [5, 3])
            self.assertEqual(commanded, {3, 5})
            if engine == "native":
                np.testing.assert_array_equal(made._native_frame.cars[:, 0], [10, 0])
            late.is_alive = False
            want.update({3: 1.0, 5: 2.0})

        made._bends = speed_caps
        made.step(341.1, hero=vanished, staged=staged, command_hero=True)
        made.tm.set_desired_speed.assert_called_once_with(survivor, 7.2)
        self.assertEqual(made.held, {5: 1})
        self.assertNotIn("lost_commands", made.stats)

    def test_partially_missing_closure_uses_only_remaining_obstacles(self):
        made = city(roam.CITY)
        vanished = SimpleNamespace(id=10, is_alive=False)
        cone = SimpleNamespace(id=11, is_alive=True)
        hazard = SimpleNamespace(kind="cones", actors=[vanished, cone, cone])
        made._closure = Mock(return_value="remaining cone")
        self.assertEqual(list(made._active_closures([hazard])), [("cones", "remaining cone", {11})])
        made._closure.assert_called_once_with(hazard, [cone])
        cone.is_alive = False
        self.assertEqual(list(made._active_closures([hazard])), [])

    def test_shared_reader_and_recorder_get_only_distinct_live_handles(self):
        live = SimpleNamespace(id=1, is_alive=True)
        dead = SimpleNamespace(id=2, is_alive=False)
        world = Mock()
        world.get_actors.side_effect = [[dead, live, live], [live]]
        self.assertEqual(roam._ReaderWorld(world).get_actors(), [live])
        world.get_actors.assert_called_with([1])


class Teardown(unittest.TestCase):
    def test_each_controller_is_stopped_once_while_its_walker_is_there_then_all_are_destroyed(self):
        log = []

        class Actor:
            def __init__(self, aid, type_id, alive=True, stop_fails=False):
                self.id, self.type_id, self.is_alive, self.stop_fails = aid, type_id, alive, stop_fails

            def stop(self):
                log.append(("stop", self.id))
                if self.stop_fails:
                    raise RuntimeError("navigation")

            def destroy(self):
                log.append(("destroy", self.id))
                self.is_alive = False

        walkers = [Actor(1, "walker.a"), Actor(2, "walker.b"), Actor(3, "walker.c", alive=False)]
        brains = [Actor(11, "controller.ai.walker"), Actor(12, "controller.ai.walker", stop_fails=True),
                  Actor(13, "controller.ai.walker")]
        car = Actor(20, "vehicle.x")
        made = roam.City.__new__(roam.City)
        made.pairs, made.goal = list(zip(brains, walkers)), {}
        made.world = SimpleNamespace(tick=lambda: log.append(("tick",)), get_actors=lambda *ids: [walkers[2]])
        left = made.tear_down([], [car] + walkers + brains, None)
        made.close()                                             # a second close stops nothing again
        stops = [e[1] for e in log if e[0] == "stop"]
        self.assertEqual(stops, [11, 12])                        # not 13: its walker had gone
        destroyed = [e[1] for e in log if e[0] == "destroy"]
        self.assertEqual(destroyed, [11, 12, 13, 1, 2, 20])      # controllers, then walkers, then the rest
        self.assertEqual(left, [])
        self.assertLess(max(i for i, e in enumerate(log) if e[0] == "destroy"), log.index(("tick",)))

    def test_a_walker_whose_controller_has_gone_is_no_longer_minded(self):
        made = roam.City.__new__(roam.City)
        walker, other = SimpleNamespace(id=1, is_alive=True), SimpleNamespace(id=2, is_alive=True)
        brain, fine = SimpleNamespace(is_alive=False), SimpleNamespace(is_alive=True)
        made.walker_of, made.gone, made.stats = {1: walker, 2: other}, {}, {}
        made.goal = {1: (brain, None, 1.2), 2: (fine, None, 1.2)}
        made.paused, made.sent_off, made.on_road_since, made.still, made.released = {1: 0}, {1: 0}, {}, {}, {}
        made._blocked_nudges = {1}
        made._forget_gone(5.0)
        self.assertEqual(set(made.goal), {2})
        self.assertNotIn(1, made.sent_off)
        self.assertNotIn(1, made._blocked_nudges)
        self.assertEqual(made.stats, {"walkers_gone_controller": 1})
        walker.is_alive = False
        made._forget_gone(9.0)
        self.assertEqual(made.gone[1]["body_gone_after_s"], 4.0)


class Kerb(unittest.TestCase):
    @staticmethod
    def point(x, y, z=0.0):
        return SimpleNamespace(x=x, y=y, z=z)

    def setUp(self):
        carla = SimpleNamespace(Location=self.point, LaneType=SimpleNamespace(Driving="driving", Sidewalk="sidewalk"))
        substitute = patch.object(roam, "_carla", return_value=carla)
        substitute.start()
        self.addCleanup(substitute.stop)
        self.at = self.point(0.0, -0.5)
        self.target = self.point(0.0, 5.0)
        self.walker = SimpleNamespace(id=1, is_alive=True, get_location=lambda: self.at)
        self.commands = []
        self.brain = SimpleNamespace(is_alive=True, set_max_speed=lambda speed: self.commands.append(("speed", speed)),
                                     go_to_location=lambda place: self.commands.append(("go", place)))
        self.road = SimpleNamespace(get_crosswalks=lambda: [], get_waypoint=self.sidewalk)
        world = SimpleNamespace(get_map=lambda: self.road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1))
        self.made = roam.City(world, None, None, 11)
        self.made.walker_of = {1: self.walker}
        self.made.goal[1] = (self.brain, self.target, 1.5)
        self.made.on_road = lambda at: at.y >= 0.0
        self.approaching = [(self.walker, self.at.x, self.at.y, 0.0, 1.5, False)]
        self.stopped = [(self.walker, self.at.x, self.at.y, 0.0, 0.0, False)]
        self.near = [self.car(2, 7.82, self.at.y, 90.0, 2.28)]

    @staticmethod
    def car(actor_id, x, y, yaw, speed):
        return SimpleNamespace(id=actor_id, is_alive=True), x, y, yaw, speed, 2.4, 0.9

    def sidewalk(self, at, *, project_to_road, lane_type):
        if not project_to_road and lane_type == "sidewalk" and at.y < 0.0:
            return self.pavement([], [])
        return None

    def pavement(self, before, after):
        def waypoint(at):
            return SimpleNamespace(lane_type="sidewalk", transform=SimpleNamespace(location=at))
        return SimpleNamespace(previous=lambda _: [waypoint(at) for at in before],
                               next=lambda _: [waypoint(at) for at in after])

    def test_standing_room_requires_connected_off_road_ground(self):
        self.road.get_waypoint = Mock(return_value=self.pavement([], []))
        self.made.on_road = lambda at: at.y >= 0.0
        self.assertTrue(self.made._standing_room(self.point(0.0, -0.10, 2.0)))
        self.assertFalse(self.made._standing_room(self.point(0.0, 0.01, 2.0)))
        for args, kwargs in self.road.get_waypoint.call_args_list:
            self.assertEqual(kwargs, {"project_to_road": False, "lane_type": "sidewalk"})
            self.assertEqual(args[0].z, 2.0)

        self.made.on_road = lambda at: not (abs(at.x - 4.0) < 0.4 or 4.6 < at.x < 5.2) or abs(at.y) > 0.4
        far_sidewalk = SimpleNamespace(transform=SimpleNamespace(location=self.point(5.0, 0.0)))
        self.road.get_waypoint = Mock(side_effect=lambda at, *, project_to_road, lane_type:
                                      far_sidewalk if project_to_road or at.x >= 5.0 else None)
        self.assertFalse(self.made._standing_room(self.point(4.0, 0.0)))
        self.assertTrue(self.made._standing_room(self.point(4.75, 0.0)))

        self.made.on_road = lambda at: at.x < 8.0 or abs(at.y) > 0.4
        self.road.get_waypoint = Mock(return_value=None)
        self.assertTrue(self.made._standing_room(self.point(8.0, 0.0)))

    def test_standing_room_reuses_map_queries_on_the_same_patch(self):
        self.made.on_road = Mock(side_effect=lambda at: math.hypot(at.x, at.y + 0.5) > 0.4)
        self.road.get_waypoint = Mock(return_value=None)
        self.assertFalse(self.made._standing_room(self.at))
        sidewalk_queries = self.road.get_waypoint.call_count
        ground_queries = self.made.on_road.call_count
        self.assertGreater(sidewalk_queries, 0)
        for at in (self.at, self.point(0.01, -0.49), self.point(0.25, -0.5)):
            self.assertFalse(self.made._standing_room(at))
        # Only the new off-grid position needs an exact sidewalk check. The component is already known.
        self.assertLessEqual(self.road.get_waypoint.call_count - sidewalk_queries, 1)
        self.assertLess(self.made.on_road.call_count - ground_queries, ground_queries)

    def test_a_strip_of_road_between_grid_centres_separates_the_sidewalk(self):
        def ground(at):
            return -2.4 < at.x < -1.4 and abs(at.y) < 0.4 and not (-1.91 < at.x < -1.84)
        self.made.on_road = lambda at: not ground(at)
        sidewalk = SimpleNamespace(transform=SimpleNamespace(location=self.point(-1.75, 0.0)))
        self.road.get_waypoint = lambda at, *, project_to_road, lane_type: (
            sidewalk if project_to_road or at.x >= -1.75 else None)
        self.assertFalse(self.made._standing_room(self.point(-2.0, 0.0)))
        self.assertTrue(self.made._standing_room(self.point(-1.75, 0.0)))

    def test_an_unreadable_component_is_retried_before_waiving_the_stop(self):
        self.made.on_road = lambda at: math.hypot(at.x, at.y + 0.5) > 0.4
        self.road.get_waypoint = Mock(side_effect=RuntimeError("map unavailable"))
        self.assertTrue(self.made._standing_room(self.at))
        self.road.get_waypoint = Mock(return_value=None)
        self.assertFalse(self.made._standing_room(self.at))

    def test_a_walker_crosses_an_enclosed_patch_while_the_driver_yields(self):
        self.made.on_road = lambda at: math.hypot(at.x, at.y + 0.5) > 0.4
        self.road.get_waypoint = Mock(return_value=None)
        waiting = self.car(3, -3.7, 0.1, 0.0, 0.0)
        waiting[0].get_angular_velocity = lambda: SimpleNamespace(z=0.0)
        self.made._path = lambda v, x, y, yaw, reach: np.array([[x, y], [x + reach, y]])
        for cars, priority in ((self.near, ()), ([waiting], [(-3.7, 0.1, 0.0)])):
            with self.subTest(priority=bool(priority)):
                self.made._look(cars, self.approaching, roam.TURN_S + 0.1, priority)
                self.assertNotIn(1, self.made.paused)
                self.assertEqual(self.commands, [])
                self.assertIs(self.made.goal[1][1], self.target)
                want = {}
                self.made._yield([waiting], {3}, self.approaching, want)
                self.assertEqual(want, {3: 0.0})
                self.assertEqual(self.made.why[3], "pedestrian 1")

    def test_a_first_step_must_move_out_or_along_the_edge_even_at_a_lane_end(self):
        # A driving lane extends up to x=0. The point is beyond its end, within the width of its lane.
        self.made.on_road = lambda at: at.x <= 0.0 and abs(at.y) <= 1.75
        def waypoint(at, **kwargs):
            return SimpleNamespace(lane_width=3.5, transform=SimpleNamespace(
                location=self.point(min(at.x, 0.0), 0.0), get_right_vector=lambda: self.point(0.0, 1.0)))
        self.road.get_waypoint = waypoint
        at = self.point(0.2, 0.0)
        moves = self.made._step_back_points(at, (None, -4.0, 0.0), [])
        self.assertTrue(any(p.x > at.x + 2.9 for p in moves))
        self.assertTrue(all(p.x >= at.x - 1e-10 for p in moves))

    def test_a_tight_kerb_can_retreat_straight_out_between_two_search_directions(self):
        # At one millimetre from a straight boundary only the perpendicular has room for both shoulders.
        self.made.on_road = lambda at: at.y <= 0.0
        self.road.get_waypoint = lambda at, **_: SimpleNamespace(lane_width=3.5, transform=SimpleNamespace(
            location=self.point(at.x, -1.75), get_right_vector=lambda: self.point(0.0, 1.0)))
        at = self.point(0.0, 0.001)
        angle = math.radians(7.5)
        waiting = (None, at.x - 4 * math.cos(angle), at.y - 4 * math.sin(angle))
        points = self.made._step_back_points(at, waiting, [])
        self.assertTrue(points)
        for place in points:
            self.assertAlmostEqual(place.x, at.x)
            self.assertGreater(place.y, at.y)

    def test_a_paused_walker_observed_on_an_enclosed_patch_is_released(self):
        self.made.on_road = lambda at: not (at.x < 1.0 and at.y < 0.0 or
                                           math.hypot(at.x - 3.0, at.y + 0.5) < 0.4)
        self.road.get_waypoint = lambda at, **options: self.sidewalk(at, **options) if at.x < 1.0 else None
        self.made._look(self.near, self.approaching, 1.0)
        self.assertIn(1, self.made.paused)
        self.at = self.point(3.0, -0.5)
        people = [(self.walker, self.at.x, self.at.y, 0.0, 0.0, False)]
        self.made._look(self.near, people, 1.1)
        self.made._look(self.near, people, 1.2)
        self.assertNotIn(1, self.made.paused)
        self.assertIs(self.made.goal[1][1], self.target)
        self.assertEqual(self.commands, [("speed", 0.0), ("speed", 1.5)])

    def test_a_walker_waits_for_moving_traffic_in_any_direction(self):
        for dx, dy, yaw in ((7.82, 0.0, 0.0), (-7.82, 0.0, 90.0), (0.0, 7.82, 180.0), (0.0, -7.82, 270.0)):
            with self.subTest(dx=dx, dy=dy, yaw=yaw):
                self.made.paused.clear()
                self.commands.clear()
                traffic = [self.car(3, 2.0, 0.0, 90.0, 0.0), self.car(2, self.at.x + dx, self.at.y + dy, yaw, 2.28)]
                self.made._look(traffic, self.approaching, 1.0)
                self.assertIn(1, self.made.paused)
                self.assertEqual(self.commands, [("speed", 0.0)])

    def test_standing_and_walking_pace_traffic_allow_crossing_and_a_new_mover_stops_it_again(self):
        self.made._look(self.near, self.approaching, 1.0)
        slow = [self.car(2, 1.0, 0.0, 90.0, 0.0), self.car(3, 2.0, 0.0, 90.0, roam.KERB_DANGER_MPS)]
        self.made._look(slow, self.stopped, 1.1)
        self.assertNotIn(1, self.made.paused)
        self.assertIs(self.made.goal[1][1], self.target)
        # Moving at 1.76 m/s (above KERB_DANGER_MPS) still holds the kerb walker.
        creeping = [self.car(3, 2.0, 0.0, 90.0, 1.76)]
        self.made._look(creeping, self.stopped, 1.2)
        self.assertIn(1, self.made.paused)
        self.assertEqual(self.commands, [("speed", 0.0), ("speed", 1.5), ("speed", 0.0)])

    def test_a_continuous_wait_across_pedestrians_gets_priority_at_the_projected_crossing(self):
        made = self.made
        made.rules = dict(roam.LEGACY, yield_to_walkers=True, walkers_look=True)
        made.vehicles = [vehicle(3, 0.5, 1.3)[0]]   # approaching walker is clear of the body, its next step still ahead
        made.vehicles[0].get_angular_velocity = lambda: SimpleNamespace(z=0.0)
        made.world.get_actors = lambda: SimpleNamespace(filter=lambda _: [])
        made.tm = SimpleNamespace(set_desired_speed=lambda *args: None)
        made._forget_gone = lambda now: None
        made._path = lambda v, x, y, yaw, reach: np.array([[x, y], [x + reach, y]])
        approaching = (self.walker, self.at.x, self.at.y, 1.0, 1.5, False)
        blocker = (SimpleNamespace(id=4), 2.5, 0.1, 0.0, 0.0, True)
        people = [approaching, blocker]
        made._people = lambda staged: people
        made._step(0.0, None, (), False)
        self.assertEqual(self.commands, [])                  # stopped for a pedestrian, but it has just arrived
        people[1] = (SimpleNamespace(id=5), *blocker[1:])
        made._step(5.0, None, (), False)
        self.assertEqual(made.waiting[3], (5.0, 5))
        self.assertEqual(made.waited[3], 0.0)
        made._step(roam.TURN_S + 0.1, None, (), False)
        self.assertEqual(self.commands, [("speed", 0.0)])    # walker is behind the car, projected step is ahead
        people[0] = self.stopped[0]
        made._step(roam.TURN_S + 0.2, None, (), False)
        self.assertIn(1, made.paused)
        self.assertEqual(self.commands, [("speed", 0.0)])
        people.pop()
        made._step(roam.TURN_S + 0.3, None, (), False)
        self.assertNotIn(3, made.waited)
        self.assertEqual(self.commands, [("speed", 0.0), ("speed", 1.5)])

    def test_a_waiting_drivers_turn_is_only_at_the_crossing_just_ahead(self):
        priority = [(0.0, 0.0, 90.0)]   # facing +y
        self.assertTrue(self.made._their_turn(priority, -3.0, 8.0))
        self.assertFalse(self.made._their_turn(priority, -3.0, -5.0))
        self.assertFalse(self.made._their_turn(priority, 9.0, 8.0))
        self.assertFalse(self.made._their_turn(priority, -3.0, 18.1))

    def test_a_stop_for_another_reason_resets_the_continuous_pedestrian_wait(self):
        cars = [self.car(3, -3.0, 0.0, 0.0, 0.0)]
        self.made.why[3] = "pedestrian 1"
        self.made._crossing_waits(cars, {3}, {3: 0.0}, 0.0)
        self.made.why[3] = "closure cones"
        self.assertEqual(self.made._crossing_waits(cars, {3}, {3: 0.0}, 9.9), [])
        self.made.why[3] = "pedestrian 1"
        now = roam.TURN_S + 0.1
        self.assertEqual(self.made._crossing_waits(cars, {3}, {3: 0.0}, now), [])
        self.assertEqual(self.made.waited[3], now)

    def test_distance_is_from_the_walker_and_does_not_apply_in_the_road_or_along_the_pavement(self):
        # This car is closer to the projected crossing point than to the walker.
        far = [self.car(2, 0.0, self.at.y + roam.KERB_REACH_M + 0.01, 270.0, 12.0)]
        self.made._look(far, self.approaching, 1.0)
        self.made._look(self.near, [(self.walker, 0.0, 0.1, 0.0, 1.5, True)], 1.1)
        self.made._look(self.near, [(self.walker, 0.0, -0.5, 1.5, 0.0, False)], 1.2)
        self.assertEqual(self.commands, [])

    def test_a_walker_whose_stop_was_ignored_is_left_to_clear_the_road(self):
        self.made._look(self.near, self.approaching, 1.0)
        self.made._look(self.near, [(self.walker, 0.0, 0.1, 0.0, 1.5, True)], 1.6)
        self.assertEqual(self.commands, [("speed", 0.0), ("speed", 1.5)])
        self.assertNotIn(1, self.made.paused)

    def test_a_timed_out_walker_is_sent_along_the_pavement_before_walking_again(self):
        wrong_side = self.point(-4.0, -0.5)
        fresh = self.point(4.0, -0.5)
        self.road.get_waypoint = lambda *args, **kwargs: self.pavement([wrong_side], [fresh])
        self.made.on_road = lambda at: at.y >= 0.0 or -2.5 < at.x < -1.5
        self.made._look(self.near, self.approaching, 1.0)
        self.made._look(self.near, self.stopped, roam.PAUSE_MAX_S)
        self.assertEqual(self.commands, [("speed", 0.0)])
        self.made._look(self.near, self.stopped, 1.0 + roam.PAUSE_MAX_S)
        self.assertEqual(self.commands, [("speed", 0.0), ("go", fresh), ("speed", 1.5)])
        self.assertNotIn(1, self.made.paused)
        self.assertIs(self.made.goal[1][1], fresh)

    def test_a_walker_stays_held_without_a_pavement_destination_then_retries(self):
        checks = []
        def waypoint(at, *, project_to_road, lane_type):
            if project_to_road:
                checks.append(at)
                return None
            return self.sidewalk(at, project_to_road=project_to_road, lane_type=lane_type)
        self.road.get_waypoint = waypoint
        self.made._look(self.near, self.approaching, 0.0)
        self.made._look(self.near, self.stopped, roam.PAUSE_MAX_S)
        self.made._look(self.near, self.stopped, roam.PAUSE_MAX_S + 0.1)
        self.assertEqual(checks, [self.at])
        self.assertIn(1, self.made.paused)
        self.assertEqual(self.commands, [("speed", 0.0)])
        fresh = self.point(4.0, -0.5)
        self.road.get_waypoint = lambda *args, **kwargs: self.pavement([], [fresh])
        self.made._look(self.near, self.stopped, 2.0 * roam.PAUSE_MAX_S)
        self.assertEqual(self.commands[-2:], [("go", fresh), ("speed", 1.5)])

    def test_a_failed_destination_command_leaves_the_old_route_held(self):
        def unavailable(place):
            raise RuntimeError("walker has no route")

        fresh = self.point(4.0, -0.5)
        self.road.get_waypoint = lambda *args, **kwargs: self.pavement([], [fresh])
        self.brain.go_to_location = unavailable
        self.made._look(self.near, self.approaching, 0.0)
        with self.assertRaises(RuntimeError):
            self.made._look(self.near, self.stopped, roam.PAUSE_MAX_S)
        self.made._look(self.near, self.stopped, roam.PAUSE_MAX_S + 0.1)
        self.assertIn(1, self.made.paused)
        self.assertIs(self.made.goal[1][1], self.target)
        self.assertEqual(self.commands, [("speed", 0.0)])

    def test_a_waiting_driver_cannot_nudge_a_walker_into_other_moving_traffic(self):
        waiting = self.car(3, 1.0, 3.0, 90.0, 0.0)
        self.made.why[3] = "pedestrian 1"
        cars = self.near + [waiting]
        fresh = self.point(4.0, -0.5)
        self.made._pavement_point = lambda: fresh
        self.made._crossing_waits(cars, {3}, {3: 0.0}, 0.0)
        now = roam.NUDGE_S + 1.0
        priority = self.made._crossing_waits(cars, {3}, {3: 0.0}, now)
        self.made._nudge(cars, now, priority)
        self.assertEqual(self.commands, [])
        self.made._look(self.near, self.approaching, now)
        self.made._nudge(cars, now + 0.1, priority)
        self.assertEqual(self.commands, [("speed", 0.0)])
        # The previous mutual wait has ended. A later ordinary nudge can now send the unpaused walker on.
        self.made._crossing_waits([waiting], {3}, {}, now + 0.2)
        self.made._look([waiting], self.stopped, now + 0.2)
        self.made._crossing_waits([waiting], {3}, {3: 0.0}, now + 0.3)
        self.made._nudge([waiting], now + 0.4 + roam.NUDGE_S, [])
        self.assertEqual(self.commands[-2:], [("go", fresh), ("speed", 1.5)])

    def test_nudging_a_walker_already_in_the_road_keeps_the_drivers_priority(self):
        cars = [self.car(3, -3.0, 0.0, 0.0, 0.0)]
        self.made.why[3] = "pedestrian 1"
        self.made._pavement_point = Mock(return_value=self.target)
        self.made._crossing_waits(cars, {3}, {3: 0.0}, 0.0)
        now = max(roam.TURN_S, roam.NUDGE_S) + 0.1
        priority = self.made._crossing_waits(cars, {3}, {3: 0.0}, now)
        self.made._nudge(cars, now, priority)
        self.assertEqual(self.commands, [])                 # still on the pavement, its crossing stays held
        self.made._pavement_point.assert_not_called()
        self.at = self.point(0.0, 0.1)
        self.made._nudge(cars, now + 0.1, priority)
        self.made._pavement_point.assert_not_called()       # no local sidewalk: keep the existing goal
        self.assertIs(self.made.goal[1][1], self.target)
        self.assertEqual(self.commands, [("speed", 1.5)])
        self.assertEqual(self.made.waiting[3], (now + 0.1, 1))
        self.assertEqual(self.made.waited[3], 0.0)

    def run_blocked_kerb(self, *, refuge, obey=False, destroy_ok=True, lose_controller=False):
        """Observe a city-held walker ahead of a stopped car, with moving traffic preventing a crossing."""
        self.at = self.point(3.7, -0.5)
        # A short sidewalk has standing room but is too small for a three-metre retreat.
        self.made.on_road = lambda at: at.y >= 0.0 or (
            not refuge and math.hypot(at.x - 3.7, at.y + 0.5) > 0.6)
        waiting = vehicle(3, 0.0, 1.3)[0]
        waiting.get_angular_velocity = lambda: SimpleNamespace(z=0.0)
        moving = vehicle(4, 1.0, 5.0, speed=4.0)[0]
        self.made.world.get_actors = lambda: SimpleNamespace(filter=lambda _: [moving])
        self.made.world.get_random_location_from_navigation = lambda: None
        self.made.rules = dict(roam.LEGACY, walkers_look=True, yield_to_walkers=True, keep_walking=True)
        self.made.vehicles, self.made.walkers = [waiting], [self.walker]
        self.made._path = lambda v, x, y, yaw, reach: np.array([[x, y], [x + reach, y]])
        self.made.trail[1] = (self.at.x, self.at.y - 0.15)
        self.made.tm = Mock()
        self.made.world.get_actor = lambda ident: {1: self.walker, 11: self.brain}.get(ident)
        self.brain.id = 11
        self.brain.stop = Mock()
        def destroy(actor):
            if destroy_ok:
                actor.is_alive = False
            return destroy_ok
        self.walker.destroy = Mock(side_effect=lambda: destroy(self.walker))
        self.brain.destroy = Mock(side_effect=lambda: destroy(self.brain))
        self.made.brains = [self.brain]
        self.made.pairs = [(self.brain, self.walker)]

        destination, pace, attempts, retired_at = None, 0, [], None
        for frame in range(320):
            now = frame / 10
            if frame == 100 and lose_controller:
                self.brain.is_alive = False
            if obey and destination is not None and pace > 0:
                dx, dy = destination.x - self.at.x, destination.y - self.at.y
                distance = math.hypot(dx, dy)
                if distance:
                    fraction = min(pace * self.made.dt / distance, 1.0)
                    self.at = self.point(self.at.x + dx * fraction, self.at.y + dy * fraction)
            self.assertFalse(self.made.on_road(self.at))
            unsafe = self.walker.is_alive and abs(self.at.y - 1.3) < 0.9 + roam.SIDE_ROOM
            self.commands.clear()
            self.made.tm.reset_mock()
            if not destroy_ok and now == 24.0:
                with self.assertRaisesRegex(roam.KerbRecoveryError, "1"):
                    self.made.step(now)
                self.assertEqual(self.made.last_cmd.get(3), 0.0)
                self.made.tm.vehicle_percentage_speed_difference.assert_not_called()
                self.made.tm.set_desired_speed.assert_not_called()
                break
            self.made.step(now)
            self.assertNotIn("lost_commands", self.made.stats)
            if frame == 0:
                self.assertEqual(self.made.waiting[3], (0.0, 1))
                self.assertIn(("speed", 0.0), self.commands)
            for name, value in self.commands:
                if name == "go":
                    destination = value
                    attempts.append(now)
                    dx, dy = value.x - self.at.x, value.y - self.at.y
                    samples = max(1, math.ceil(math.hypot(dx, dy) / 0.15))
                    self.assertTrue(all(not self.made.on_road(self.point(self.at.x + dx * i / samples,
                                                                         self.at.y + dy * i / samples))
                                        for i in range(samples + 1)))
                if name == "speed":
                    pace = value
                    if pace > 0:
                        self.assertIsNotNone(destination, "crossing reopened under moving traffic")
            if unsafe:
                self.assertEqual(self.made.waiting.get(3, (None, None))[1], 1, now)
                self.assertEqual(self.made.last_cmd.get(3), 0.0, now)
                self.made.tm.vehicle_percentage_speed_difference.assert_not_called()
                for args in self.made.tm.set_desired_speed.call_args_list:
                    self.assertEqual(args.args[1], 0.0)
            if retired_at is None and not self.walker.is_alive:
                retired_at = now
            if not unsafe and 3 not in self.made.held:
                self.assertLess(now, 30.0)
                break
        return attempts, retired_at

    def test_circular_wait_clears_after_the_walker_follows_a_safe_retreat(self):
        attempts, retired_at = self.run_blocked_kerb(refuge=True, obey=True)
        self.assertTrue(attempts)
        self.assertIsNone(retired_at)
        self.assertNotIn(3, self.made.waiting)
        self.assertNotIn(3, self.made.held)
        self.walker.destroy.assert_not_called()
        self.brain.destroy.assert_not_called()

    def test_an_ignored_retreat_retires_the_off_road_walker_after_the_deadline(self):
        attempts, retired_at = self.run_blocked_kerb(refuge=True)
        self.assertTrue(attempts)
        self.assertIsNotNone(retired_at)
        self.assertGreaterEqual(retired_at, 24.0)
        self.assertLess(retired_at, 30.0)
        self.assertFalse(self.brain.is_alive)
        self.assertNotIn(3, self.made.held)

    def test_a_kerb_without_a_safe_refuge_expires_without_reopening_the_crossing(self):
        attempts, retired_at = self.run_blocked_kerb(refuge=False)
        self.assertEqual(attempts, [])
        self.assertIsNotNone(retired_at)
        self.assertGreaterEqual(retired_at, 24.0)
        self.assertLess(retired_at, 30.0)
        self.assertFalse(self.brain.is_alive)
        self.assertNotIn(3, self.made.held)

    def test_an_unresponsive_body_keeps_its_deadline_if_its_controller_disappears(self):
        _, retired_at = self.run_blocked_kerb(refuge=False, lose_controller=True)
        self.assertIsNotNone(retired_at)
        self.assertLess(retired_at, 30.0)
        self.assertFalse(self.walker.is_alive)
        self.assertNotIn(3, self.made.held)

    def test_failed_retirement_keeps_vehicle_held_for_the_visible_body(self):
        attempts, retired_at = self.run_blocked_kerb(refuge=False, destroy_ok=False)
        self.assertEqual(attempts, [])
        self.assertIsNone(retired_at)
        self.assertTrue(self.walker.is_alive)
        self.assertIn(3, self.made.held)
        self.assertTrue(self.walker.destroy.called or self.brain.destroy.called)


class Town10Kerb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local = Path(__file__).resolve().parents[1] / ".local/maps/Town10HD_Opt.xodr"
        configured = os.environ.get("ADO_MAP_XODR")
        candidates = (Path(configured), local) if configured else (local,)
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise unittest.SkipTest("Town10HD OpenDRIVE is required (set ADO_MAP_XODR)")
        try:
            cls.carla = roam._carla()
        except ImportError as exc:
            raise unittest.SkipTest("Town10HD kerb tests require the CARLA Python module") from exc
        cls.road = cls.carla.Map("Town10HD_Opt", path.read_text(encoding="utf-8"))
        world = SimpleNamespace(get_map=lambda: cls.road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1))
        cls.city = roam.City(world, None, random.Random(10435), 10435, rules_engine="python")

    def test_walker_435_crosses_the_town10hd_seam_in_front_of_the_mustang(self):
        from tests.test_city_native import town10_kerb_wait
        town10_kerb_wait(self, self.road, "python")

    def test_audi_merges_around_the_stalled_mini_and_waits_for_room_to_return(self):
        from tests.test_city_native import seed33_vehicle_merge, seed33_vehicle_waits
        seed33_vehicle_merge(self, self.road, "python")
        seed33_vehicle_waits(self, self.road, "python")

    def test_sprinter_waits_for_a_walker_beside_its_rear_half(self):
        from tests.test_city_native import sprinter_side
        sprinter_side(self, self.road, "python")

    def test_impala_nudges_the_walker_to_a_reachable_sidewalk(self):
        from tests.test_city_native import impala_nudge
        self.assertNotEqual(impala_nudge(self, self.road, "python")[0],
                            impala_nudge(self, self.road, "python", other_vehicle=True)[0])

    def test_walker_75_can_leave_a_close_box_but_keeps_its_route_when_boxed_in(self):
        from tests.test_city_native import mini_nudge
        for boxed in (False, True):
            with self.subTest(boxed=boxed):
                mini_nudge(self, self.road, "python", boxed)

    def test_close_start_must_open_immediately_and_clear_the_box_by_one_metre(self):
        carla = self.carla
        car = SimpleNamespace(get_transform=carla.Transform, bounding_box=carla.BoundingBox(
            carla.Location(), carla.Vector3D(1, 1, 1)))
        clearance = math.nextafter(1.0, 0.0)
        # The first line approaches the front face before passing its corner, even though its
        # gap exceeds a metre by the end of step one. The second opens too slowly.
        for start, end in [((1.8, 0.99, 0), (1.75, 4, 0)), ((1.8, 0, 0), (1.85, 4, 0))]:
            self.assertTrue(roam._box_near_segment(car, np.array([start, end]), clearance, escape_m=1.0))
        # Exactly tangent at the corner, the distance grows as sqrt(0.8^2 + t^2) for all t > 0.
        self.assertFalse(roam._box_near_segment(car, np.array([(1.8, 1, 0), (1.8, 4, 0)]),
                                                clearance, escape_m=1.0))
        # Put the same box on an oblique actor with its own offset and yaw. The outward walk
        # is clear, while a line which first approaches the rotated face remains blocked.
        pose = carla.Transform(carla.Location(-3, 4, 0), carla.Rotation(yaw=20))
        box_pose = carla.Transform(carla.Location(-0.34, 0.25, 0.75), carla.Rotation(yaw=12))
        car.get_transform = lambda: pose
        car.bounding_box.location, car.bounding_box.rotation = box_pose.location, box_pose.rotation
        for end, blocked in [((4, 0.99, 0), False), ((1.75, 4, 0), True)]:
            points = [pose.transform(box_pose.transform(carla.Location(*p))) for p in [(1.8, 0.99, 0), end]]
            chord = np.array([(p.x, p.y, p.z) for p in points])
            self.assertEqual(roam._box_near_segment(car, chord, clearance, escape_m=1.0), blocked)

    def test_impala_stops_outside_town10_crosswalk_four(self):
        from tests.test_city_native import impala_approach
        impala_approach(self, self.road, "python")

    def test_mini_stays_clear_of_town10_crosswalk_eleven(self):
        from tests.test_city_native import mini_approach
        mini_approach(self, self.road, "python")

    def sidewalk_kerbs(self):
        """Farthest-point sample of Town10 driving edges with an adjacent mapped sidewalk."""
        rng = random.Random(10435)
        candidates = []
        waypoints = sorted(self.road.generate_waypoints(4.0), key=lambda w: (w.road_id, w.lane_id, w.s))
        for wp in waypoints:
            self.assertEqual(wp.lane_type, self.carla.LaneType.Driving)
            centre = wp.transform.location
            right = wp.transform.get_right_vector()
            for side, adjacent in ((-1, "get_left_lane"), (1, "get_right_lane")):
                # Town10 places a shoulder between the driving lane and sidewalk. Walk the lane
                # cross-section outward, stopping at another carriageway or at this road's edge.
                lane = getattr(wp, adjacent)()
                while lane and lane.lane_type not in (self.carla.LaneType.Sidewalk, self.carla.LaneType.Driving):
                    lane = getattr(lane, adjacent)()
                if not lane or lane.lane_type != self.carla.LaneType.Sidewalk or lane.road_id != wp.road_id:
                    continue
                offset = side * (wp.lane_width / 2 + rng.uniform(0.03, 0.29))
                at = self.carla.Location(centre.x + offset * right.x, centre.y + offset * right.y, centre.z)
                edge = centre + side * wp.lane_width / 2 * right
                self.assertLessEqual(at.distance_2d(edge), 0.3)  # a witnessed edge, even when projections overlap
                sidewalk_gap = at.distance_2d(lane.transform.location) - lane.lane_width / 2
                if sidewalk_gap > 3.0 or self.city.on_road(at):
                    continue
                nearest = self.road.get_waypoint(at, lane_type=self.carla.LaneType.Driving)
                gap = at.distance_2d(nearest.transform.location) - nearest.lane_width / 2
                if 0.0 < gap <= 0.30:
                    candidates.append((at, nearest, lane))
        self.assertGreaterEqual(len(candidates), 80)
        xy = np.array([(at.x, at.y) for at, _, _ in candidates])
        chosen = rng.randrange(len(candidates))
        separation = np.full(len(candidates), np.inf)
        sample = []
        for _ in range(80):
            sample.append(candidates[chosen])
            dx, dy = (xy - xy[chosen]).T
            separation = np.minimum(separation, dx * dx + dy * dy)
            chosen = int(np.argmax(separation))
        return sample

    def clearance(self, at):
        """Map-only oracle for first-step separation from driving lanes and marked crossings."""
        wp = self.road.get_waypoint(at, lane_type=self.carla.LaneType.Driving)
        span = wp.transform.get_right_vector() * (wp.lane_width / 2)
        left, right = wp.transform.location - span, wp.transform.location + span
        distance = roam.City._along(np.array([(left.x, left.y), (right.x, right.y)]), at.x, at.y)[1]
        for polygon in self.city.crossings:
            # Find the nearest point on every crossing boundary segment.
            for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
                dx, dy = x2 - x1, y2 - y1
                along = ((at.x - x1) * dx + (at.y - y1) * dy) / max(dx * dx + dy * dy, 1e-12)
                along = min(max(along, 0.0), 1.0)
                distance = min(distance, math.hypot(at.x - x1 - along * dx, at.y - y1 - along * dy))
        return distance

    def check_retreats(self, at, points):
        origin_gap = self.clearance(at)
        for end in points:
            distance = at.distance_2d(end)
            self.assertAlmostEqual(distance, min((3.0, 5.0), key=lambda d: abs(d - distance)), places=4)
            ux, uy = (end.x - at.x) / distance, (end.y - at.y) / distance
            previous_gap = origin_gap
            for k in range(round(distance / 0.125) + 1):
                x, y = at.x + 0.125 * k * ux, at.y + 0.125 * k * uy
                for offset in (0.0, -0.35, 0.35):
                    probe = self.carla.Location(x - uy * offset, y + ux * offset, at.z)
                    self.assertFalse(self.city.on_road(probe), (at, end, k, offset, probe))
                    if k <= 2 and offset == 0.0:
                        gap = self.clearance(probe)
                        self.assertGreaterEqual(gap, previous_gap - 2e-5, (at, end, k, previous_gap, gap))
                        previous_gap = gap

    def test_reported_town10_islands_and_drive5_sidewalk(self):
        for x, y in ((-104.97, 37.44), (-104.93, 37.47), (-104.92, 37.46),
                     (-105.07, 37.47), (-46.87, -46.37)):
            with self.subTest(x=x, y=y):
                at = self.carla.Location(x, y)
                self.assertFalse(self.city.on_road(at))
                self.assertFalse(self.city._standing_room(at))
        # The reported two-decimal position is 1 cm inside Driving. The pinned sliver above is
        # 7 cm away and is genuinely off-road with Driving one centimetre to either side.
        rounded = self.carla.Location(-46.88, -46.30)
        self.assertTrue(self.city.on_road(rounded))
        self.assertFalse(self.city._standing_room(rounded))
        for x in (-46.88, -46.86):
            self.assertTrue(self.city.on_road(self.carla.Location(x, -46.37)))
        at = self.carla.Location(111.50, 38.81)
        self.assertTrue(self.city._standing_room(at))
        points = self.city._step_back_points(at)
        self.assertTrue(points)
        self.check_retreats(at, points)

    def test_distributed_town10_sidewalk_kerbs(self):
        """Set ADO_KERB_SWEEP_REPORT=1 to print coverage, percentages, failures and sampled XY."""
        sample = self.sidewalk_kerbs()
        roads = {wp.road_id for _, wp, _ in sample}
        junctions = sum(wp.is_junction for _, wp, _ in sample)
        spread = min(a.distance_2d(b) for i, (a, _, _) in enumerate(sample) for b, _, _ in sample[i + 1:])
        self.assertGreaterEqual(len(roads), 20)
        self.assertGreaterEqual(junctions, 5)
        self.assertGreaterEqual(spread, 10.0)
        no_room, no_retreat, scatter = [], [], []
        routes = 0
        for at, wp, sidewalk in sample:
            self.assertFalse(self.city.on_road(at))
            self.assertEqual(sidewalk.lane_type, self.carla.LaneType.Sidewalk)
            self.assertLessEqual(at.distance_2d(sidewalk.transform.location) - sidewalk.lane_width / 2, 3.0)
            centre = wp.transform.location
            gap = at.distance_2d(centre) - wp.lane_width / 2
            self.assertGreater(gap, 0.0)
            self.assertLessEqual(gap, 0.30)
            xy = (round(at.x, 3), round(at.y, 3))
            scatter.append(xy)
            if not self.city._standing_room(at):
                no_room.append(xy)
            points = self.city._step_back_points(at)
            if not points:
                no_retreat.append(xy)
            routes += len(points)
            with self.subTest(xy=xy):
                self.check_retreats(at, points)
        count = len(sample)
        if os.environ.get("ADO_KERB_SWEEP_REPORT") == "1":
            from time import perf_counter_ns

            print(f"Town10 kerbs: {count} points, {len(roads)} roads, {junctions} junction points, "
                  f"min spacing {spread:.2f} m, {routes} routes checked")
            for name, missing in (("standing room", no_room), ("retreat", no_retreat)):
                print(f"{name}: {count-len(missing)}/{count} ({1-len(missing)/count:.1%}), failed XY {missing}")
            print(f"sample XY: {scatter}")
            city = roam.City(self.city.world, None, None, 0)
            for label in ("first visit", "revisit"):
                times = []
                for at, _, _ in sample:
                    start = perf_counter_ns()
                    city._standing_room(at, off_road=True)
                    times.append((perf_counter_ns() - start) / 1e3)
                print(f"standing room {label}, microseconds median/p95/max: "
                      f"{np.percentile(times, 50):.2f}/{np.percentile(times, 95):.2f}/{max(times):.2f}")
        self.assertLessEqual(len(no_room), count * 0.1, no_room)
        self.assertLessEqual(len(no_retreat), count * 0.1, no_retreat)


class Merging(unittest.TestCase):
    def test_no_lane_change_is_forced_from_close_behind_something_standing(self):
        me = SimpleNamespace(id=1)
        standing = (SimpleNamespace(id=2), 8.0, 0.0, 0.0, 0.0, 2.4, 0.9)      # 8 m ahead in the same lane
        beside = (SimpleNamespace(id=3), 8.0, 3.5, 0.0, 0.0, 2.4, 0.9)        # in the next lane
        far = (SimpleNamespace(id=4), 30.0, 0.0, 0.0, 0.0, 2.4, 0.9)
        self.assertTrue(roam.City._boxed_in([standing], me, 0.0, 0.0, 0.0, 2.4))
        self.assertFalse(roam.City._boxed_in([beside, far], me, 0.0, 0.0, 0.0, 2.4))


class DriveContacts(unittest.TestCase):
    def test_city_contacts_are_reported_and_sensors_are_released(self):
        class Location(SimpleNamespace):
            def __init__(self, x=0.0, y=0.0, z=0.0):
                super().__init__(x=x, y=y, z=z)

            def __add__(self, other):
                return Location(self.x + other.x, self.y + other.y, self.z + other.z)

        def transform(location=None, rotation=None):
            return SimpleNamespace(location=location or Location(), rotation=rotation or SimpleNamespace(yaw=0.0))

        class Actors(list):
            def filter(self, pattern):
                return [actor for actor in self if actor.type_id.startswith(pattern.removesuffix("*"))]

        carla = SimpleNamespace(Location=Location, Transform=transform, VehicleControl=SimpleNamespace,
                                LaneType=SimpleNamespace(Any=0, Driving=1, Sidewalk=2))
        frame, actors, sensors, cleanup = 0, {}, {}, []

        def add_actor(aid, type_id, velocity):
            actor = Mock(id=aid, type_id=type_id, is_alive=True, attributes={})
            actor.get_velocity.return_value = velocity
            actor.destroy.side_effect = lambda: retire(actor)
            actors[aid] = actor
            return actor

        def retire(actor):
            actor.is_alive = False
            cleanup.append(("actor", actor.id))

        def present(ids=None):
            return Actors(actor for aid, actor in actors.items() if actor.is_alive and (ids is None or aid in ids))

        def snapshot():
            velocity = {1: Location(x=2.0), 2: Location(3.0, 4.0) if frame == 16 else Location(x=1.0),
                        5: Location(y=8.0)}
            bodies = {actor.id: SimpleNamespace(get_velocity=lambda v=velocity.get(actor.id, Location()): v)
                      for actor in present()}
            return SimpleNamespace(frame=frame, timestamp=SimpleNamespace(elapsed_seconds=frame / 10), find=bodies.get)

        def spawn(blueprint, pose, attach_to=None):
            if attach_to is None:
                self.assertEqual(blueprint.attributes["role_name"], "hero")
                hero = add_actor(1, blueprint.id, Location(x=2.0))
                hero.get_transform.return_value = pose
                hero.get_speed_limit.return_value = 36.0
                hero.bounding_box.extent.x = 2.0
                return hero
            self.assertEqual(blueprint.id, "sensor.other.collision")
            self.assertGreaterEqual(frame, 15)
            self.assertNotIn(attach_to.id, sensors)
            sensor = Mock(is_alive=True)
            sensor.listen.side_effect = lambda callback: setattr(sensor, "callback", callback)
            sensor.stop.side_effect = lambda: cleanup.append(("stop", attach_to.id))

            def destroy():
                self.assertTrue(attach_to.is_alive)
                cleanup.append(("sensor", attach_to.id))
                sensor.is_alive = False

            sensor.destroy.side_effect = destroy
            sensors[attach_to.id] = sensor
            return sensor

        def contact(own, other):
            if own in sensors:
                sensors[own].callback(SimpleNamespace(frame=16, timestamp=1.6, other_actor=actors[other],
                                                       normal_impulse=Location(x=12.0)))

        def tick():
            nonlocal frame
            frame += 1
            if frame >= 16:
                actors[1].get_transform.return_value.location.x = (frame - 15) / 5
            if frame == 17:  # callbacks arrive a frame after the collision; speed and time belong to frame 16
                contact(2, 4)
                contact(2, 4)
                contact(2, 5)
                contact(5, 2)
                contact(2, 1)
                contact(1, 2)
                actors[4].is_alive = actors[6].is_alive = False
            return frame

        def populate(city, vehicles, walkers, keep_clear):
            car = add_actor(2, "vehicle.city", Location())
            body = add_actor(3, "walker.pedestrian.0001", Location())
            controller = add_actor(6, "controller.ai.walker", Location())
            city.vehicles = [car]
            city.walkers = [body]
            city.walker_of = {body.id: body}
            city.pairs = [(controller, body)]
            return [car, body, controller], dict(vehicles=1, walkers=1)

        route = [SimpleNamespace(transform=transform(Location(x=x))) for x in range(0, 103, 2)]
        road = SimpleNamespace(name="FakeTown", get_crosswalks=lambda: [], get_waypoint=lambda *args, **kwargs: None)
        world = SimpleNamespace(
            get_map=lambda: road, get_settings=lambda: SimpleNamespace(fixed_delta_seconds=0.1),
            get_snapshot=snapshot, get_actors=present, get_actor=lambda aid: actors[aid] if actors[aid].is_alive else None,
            get_blueprint_library=lambda: Library([]), spawn_actor=spawn, tick=tick)
        def staged_hazard(kind, index, aid, type_id):
            hazard = SimpleNamespace(kind=kind, wp=route[index], actors=[], missing_at=None, in_encounter=False, towed=False)
            hazard.summary = lambda *args: dict(kind=kind, reached=False, placed=True, passed=False, towed=False)

            def step(*args):
                if not hazard.actors and hazard.missing_at is None:
                    hazard.actors.append(add_actor(aid, type_id, Location()))
                elif hazard.actors and not hazard.actors[0].is_alive:
                    hazard.actors.clear()
                    hazard.missing_at = args[0]

            def destroy():
                for actor in hazard.actors:
                    if actor.is_alive:
                        actor.destroy()

            hazard.step = step
            hazard.destroy = destroy
            return hazard

        staged = [staged_hazard("jaywalker", 10, 4, "walker.pedestrian.0002"),
                  staged_hazard("slow-lead", 15, 5, "vehicle.stage")]
        sites = [(10, staged[0].kind), (15, staged[1].kind)]
        reader = Mock(route=[(wp.transform.location.x, 0.0) for wp in route])
        reader.raw.return_value = dict(actors=[], lights=[])
        reader.sample.return_value = dict(agent_mask=[], control_mask=[], lane_mask=[False], ego=[2.0])
        planner = Mock()
        planner.plan.return_value = np.array([[[1.0, 0.0], [2.0, 0.0]]]), np.array([1.0])
        red_entry = dict(t=0.1, vehicle_id=2, vehicle_type="vehicle.city", vehicle_mps=5.0, light_id=42)

        def step(city, now, **kwargs):
            if frame == 16:
                self.assertAlmostEqual(now, red_entry["t"])
                city.red_entries.append(red_entry)

        with (patch.dict("sys.modules", {"carla": carla}), patch.object(roam.sim, "watch_memory"),
              patch.object(roam.sim, "STOP_AT_JUNCTION", False), patch.object(roam, "committed_gb", return_value=0.0),
              patch.object(roam, "choose_route", return_value=route), patch.object(roam, "hazard_sites", return_value=sites),
              patch.object(roam, "Hazard", side_effect=staged), patch.object(roam.City, "populate", populate),
              patch.object(roam.City, "step", step)):
            summary, trace = roam.drive(world, Mock(), planner, 1, length=22.0, vehicles=1, walkers=1, hazards=2,
                                        tow=0.0, make_reader=lambda *args: reader)

        self.assertEqual(summary["outcome"], "complete")
        self.assertEqual(len(trace), 61)
        self.assertEqual(summary["collisions"], 1)
        self.assertEqual(summary["red_light_violations"], 0)
        contacts = summary["city_contacts"]
        self.assertEqual(contacts["red_entries"], [red_entry])
        self.assertEqual(contacts["walkers_vanished"], 1)
        self.assertEqual(len(contacts["vehicle_pedestrian"]), 1)
        self.assertEqual(len(contacts["vehicle_vehicle"]), 1)
        pedestrian = contacts["vehicle_pedestrian"][0]
        self.assertEqual((pedestrian["t"], pedestrian["vehicle_id"], pedestrian["vehicle_type"]),
                         (0.1, 2, "vehicle.city"))
        self.assertEqual((pedestrian["other_id"], pedestrian["other_type"], pedestrian["vehicle_mps"], pedestrian["staged"]),
                         (4, "walker.pedestrian.0002", 5.0, True))
        vehicles = contacts["vehicle_vehicle"][0]
        self.assertEqual({vehicles["vehicle_id"], vehicles["other_id"]}, {2, 5})
        self.assertEqual({vehicles["vehicle_type"], vehicles["other_type"]}, {"vehicle.city", "vehicle.stage"})
        self.assertEqual(vehicles["vehicle_mps"], {"vehicle.city": 5.0, "vehicle.stage": 8.0}[vehicles["vehicle_type"]])
        self.assertEqual(set(sensors), {1, 2, 5})
        for aid, sensor in sensors.items():
            sensor.listen.assert_called_once()
            sensor.stop.assert_called_once_with()
            sensor.destroy.assert_called_once_with()
            self.assertLess(cleanup.index(("stop", aid)), cleanup.index(("sensor", aid)))


class Audit(unittest.TestCase):
    def test_red_entry_rates_use_scored_ticks_and_skip_legacy_records(self):
        import json
        from tempfile import TemporaryDirectory

        from ado.brain import world_audit

        class Location(SimpleNamespace):
            def __init__(self, x=0.0, y=0.0, z=0.0):
                super().__init__(x=x, y=y, z=z)

            def __add__(self, other):
                return Location(self.x + other.x, self.y + other.y, self.z + other.z)

        def transform(location, rotation=None):
            return SimpleNamespace(location=location, rotation=rotation or SimpleNamespace(yaw=0.0))

        route = [SimpleNamespace(transform=transform(Location(x=x)), is_junction=False) for x in range(0, 201, 2)]
        hero = Mock(id=1, type_id="vehicle.lincoln.mkz", is_alive=True)
        hero.get_velocity.return_value = Location(x=2.0)
        hero.get_transform.return_value = route[0].transform
        world = Mock()
        world.spawn_actor.return_value = hero
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        world.get_map.return_value.get_crosswalks.return_value = []
        frame = 0

        def tick():
            nonlocal frame
            frame += 1

        world.tick.side_effect = tick
        world.get_snapshot.side_effect = lambda: SimpleNamespace(timestamp=SimpleNamespace(elapsed_seconds=frame / 10))
        made = Mock(pace={}, stats={}, rules={"fleet": "all"}, red_entries=[])
        made.populate.return_value = ([], {})
        made.tear_down.side_effect = lambda *args: made.red_entries.clear()
        contacts = Mock()
        contacts.take.return_value = []
        vehicle = dict(vehicle_id=2, vehicle_type="vehicle.city", vehicle_mps=5.0, light_id=42)

        def step(now, **kwargs):
            if frame in (45, 46):
                made.red_entries.append(dict(t=round(now, 2), **vehicle))

        made.step.side_effect = step
        fake_carla = SimpleNamespace(Location=Location, Transform=transform)
        with (patch.dict("sys.modules", {"carla": fake_carla}), patch.object(world_audit, "Contacts", return_value=contacts),
              patch.multiple(roam, choose_route=Mock(return_value=route), hazard_sites=Mock(return_value=[]),
                             City=Mock(return_value=made)), patch.object(roam.sim, "watch_memory")):
            record = world_audit.audit(world, Mock(), seed=1, minutes=0.1, hazards=0, rules_engine="python")

        self.assertEqual(record["red_entries"], [dict(t=3.1, **vehicle)])
        self.assertEqual(record["counts"]["red_entries"], 1)
        self.assertEqual(record["red_entries_observed_s"], 3.0)
        self.assertEqual(record["per_hour"]["red_entries"], 1200.0)
        self.assertIn("red entries 1200.0", world_audit.line(record))

        legacy = json.loads(json.dumps(record))
        legacy.update(seed=2, simulated_s=600.0)
        legacy.pop("red_entries_observed_s")
        for row in (legacy, legacy["per_hour"], legacy["counts"]):
            row.pop("red_entries")
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            folder = Path(directory)
            for row in (record, legacy):
                (folder / f"seed-{row['seed']}.json").write_text(json.dumps(row), encoding="utf8")
            table = world_audit.table(folder).splitlines()

        self.assertIn("red entries/h", table[0])
        self.assertTrue(table[2].endswith("| 1200.0 |"))
        self.assertTrue(table[3].endswith("| – |"))
        self.assertTrue(table[4].endswith("| 1200.0 |"))
        self.assertEqual(len({row.count("|") for row in table[:5]}), 1)
        self.assertIn("Red entry count was 1 over 3.0 measured simulated seconds.", table)

    def test_the_stand_in_is_told_the_route_s_own_turn_at_each_junction(self):
        from ado.brain import world_audit

        def wp(yaw, junction):
            return SimpleNamespace(is_junction=junction, transform=SimpleNamespace(rotation=SimpleNamespace(yaw=yaw)))
        route = ([wp(0.0, False)] * 3 + [wp(45.0, True)] * 2 + [wp(90.0, False)] * 3       # a right turn
                 + [wp(90.0, True)] * 2 + [wp(92.0, False)] * 2                           # straight on
                 + [wp(170.0, True)] + [wp(-2.0, False)])                                 # a left turn (wrapping)
        self.assertEqual(world_audit.route_turns(route), ["Right", "Straight", "Left"])

    def test_contacts_are_counted_once_per_pair_per_scrape(self):
        from ado.brain import world_audit
        heard = world_audit.Contacts.__new__(world_audit.Contacts)
        heard.queue, heard.last = [(1, 10, 20, "vehicle.a", 5.0), (1, 20, 10, "vehicle.b", 5.0)], {}
        self.assertEqual(len(heard.take(0.0)), 1)
        heard.queue = [(2, 10, 20, "vehicle.a", 5.0)]
        self.assertEqual(len(heard.take(1.0)), 0)          # the same scrape
        heard.queue = [(3, 10, 20, "vehicle.a", 5.0)]
        self.assertEqual(len(heard.take(5.0)), 1)          # a new contact

    def test_soak_retries_clearance_from_the_start_until_the_approach_closes(self):
        from ado.brain import world_audit

        try:
            carla = world_audit._carla()
        except ImportError:
            self.skipTest("CARLA is required for the stand-in's pose")
        hero = Mock(id=1, type_id="vehicle.lincoln.mkz", is_alive=True)
        hero.get_velocity.return_value = carla.Vector3D(x=6.0)
        pose = carla.Transform()
        hero.get_transform.return_value = pose
        wps = [SimpleNamespace(transform=carla.Transform(carla.Location(x=x)), is_junction=False)
               for x in range(0, 501, 2)]
        world = Mock()
        world.spawn_actor.return_value = hero
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        world.get_map.return_value.get_crosswalks.return_value = []
        frame = 0
        drive = [100.0, 104.0, 105.0, 210.0, 214.0, 215.0, 230.0, 330.0, 360.0]

        def tick():
            nonlocal frame
            frame += 1
            if frame > 15:
                pose.location = carla.Location(x=drive[min(frame - 16, len(drive) - 1)])

        world.tick.side_effect = tick
        world.get_snapshot.side_effect = lambda: SimpleNamespace(timestamp=SimpleNamespace(elapsed_seconds=frame / 10))

        def lane_hazard(kind, station, clear_at):
            hazard = SimpleNamespace(kind=kind, station=station, wp=wps[int(station / roam.STEP)],
                                     actors=[], ready=False, triggered=None, towed=False, passed=None, stopped_s=60.0,
                                     check_actors=Mock(), step=Mock(), destroy=Mock())
            attempts = []

            def try_place(ego):
                attempts.append((frame, ego, hazard.triggered))
                if frame < clear_at:
                    return False
                hazard.actors.append(SimpleNamespace(id=2))
                return True

            hazard._set_down = Mock(side_effect=try_place)
            return hazard, attempts

        cones, cone_attempts = lane_hazard("cones", 150.0, 16)
        parked, parked_attempts = lane_hazard("double-parked", 260.0, 21)
        make_hazard = Mock(side_effect=[cones, parked], _spots_clear=Mock())
        made = Mock(pace={}, stats={}, rules={"fleet": "all"}, red_entries=None)
        made.populate.return_value = ([], {})
        contacts = Mock()
        contacts.take.return_value = []
        with (patch.multiple(roam, choose_route=Mock(return_value=wps), Hazard=make_hazard,
                             hazard_sites=Mock(return_value=[(75, "cones"), (130, "double-parked")]),
                             City=Mock(return_value=made)),
              patch.object(world_audit, "Contacts", return_value=contacts), patch.object(roam.sim, "watch_memory")):
            record = world_audit.audit(world, Mock(), seed=1, minutes=0.02, soak=True, rules_engine="python")

        self.assertEqual(cone_attempts, [(15, hero.id, None), (16, hero.id, None)])
        self.assertEqual(parked_attempts, [(attempt, hero.id, None) for attempt in range(15, 21)])
        self.assertAlmostEqual(parked.triggered, 0.6)
        self.assertEqual([(h["placed"], h["towed"], h["actors"]) for h in record["hazards"]],
                         [(True, False, 1), (False, False, 0)])
        for hazard, call in zip((cones, parked), make_hazard.call_args_list):
            self.assertEqual(call.kwargs["ego"], hero.id)
            hazard.step.assert_not_called()
            hazard.destroy.assert_not_called()


if __name__ == "__main__":
    unittest.main()

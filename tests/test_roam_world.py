"""The free-roam city's own rules (ado.brain.roam.City): no simulator runs here."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from ado.brain import roam


class Blueprint:
    def __init__(self, name, base_type):
        self.id, self._base = name, base_type

    def has_attribute(self, key):
        return key == "base_type"

    def get_attribute(self, key):
        return SimpleNamespace(as_str=lambda: self._base)


class Library:
    def __init__(self, blueprints):
        self.blueprints = blueprints

    def filter(self, pattern):
        return list(self.blueprints)


def city(rules):
    made = roam.City.__new__(roam.City)
    made.rules = dict(rules)
    return made


class Fleet(unittest.TestCase):
    LIBRARY = Library([Blueprint("vehicle.fuso.mitsubishi", "bus"), Blueprint("vehicle.lincoln.mkz", "car"),
                       Blueprint("vehicle.sprinter.mercedes", "van"), Blueprint("vehicle.yamaha.yzf", "motorcycle"),
                       Blueprint("vehicle.carlacola.actors", "truck"), Blueprint("vehicle.ambulance.ford", "truck")])

    def test_the_city_leaves_out_vehicles_wider_than_road_legal_and_keeps_the_rest_of_the_mix(self):
        models, weights = city(roam.CITY)._fleet(self.LIBRARY)
        names = [bp.id for bp in models]
        self.assertNotIn("vehicle.fuso.mitsubishi", names)
        self.assertNotIn("vehicle.carlacola.actors", names)
        self.assertEqual(set(names), {"vehicle.lincoln.mkz", "vehicle.sprinter.mercedes", "vehicle.yamaha.yzf",
                                      "vehicle.ambulance.ford"})
        share = dict(zip(names, weights))
        self.assertGreater(share["vehicle.lincoln.mkz"], share["vehicle.yamaha.yzf"])
        self.assertTrue(all(width > roam.WIDEST_VEHICLE_M for width in roam.TOO_WIDE.values()))

    def test_the_large_preset_brings_the_oversize_models_back_at_a_small_share(self):
        models, weights = city(roam.LARGE)._fleet(self.LIBRARY)
        share = dict(zip([bp.id for bp in models], weights))
        self.assertEqual(share["vehicle.fuso.mitsubishi"], roam.LARGE["oversize"])
        self.assertLess(share["vehicle.carlacola.actors"], share["vehicle.lincoln.mkz"])

    def test_the_city_keeps_the_traffic_managers_own_lane_changes_off(self):
        self.assertIs(roam.CITY["auto_lane_change"], False)
        self.assertIsNone(roam.PRESETS["city-lane-changes"]["auto_lane_change"])
        self.assertTrue(roam.CITY["keep_clear"])
        self.assertFalse(roam.CITY["steady_bikes"])                  # see BIKE_BALLAST_M
        self.assertTrue(roam.PRESETS["city-bike-ballast"]["steady_bikes"])

    def test_the_legacy_city_draws_every_model_alike(self):
        models, weights = city(roam.LEGACY)._fleet(self.LIBRARY)
        self.assertEqual(len(models), 6)
        self.assertIsNone(weights)

    def test_the_legacy_preset_minds_nothing(self):
        for key in ("walkers_on_pavement", "keep_walking", "yield_to_walkers", "walkers_look", "merge_at_closures"):
            self.assertFalse(roam.LEGACY[key])
            self.assertTrue(roam.CITY[key])
        self.assertEqual(roam.CITY["cross_factor"], 0.0)
        self.assertEqual(roam.PRESETS[roam.DEFAULT_PRESET], roam.CITY)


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

    def test_a_vehicle_that_has_waited_long_gets_its_turn_at_the_crossing_just_ahead_of_it(self):
        waiting = [(0.0, 0.0, 0.0)]                                     # facing +x
        self.assertTrue(roam.City._their_turn(waiting, 8.0, 3.0))
        self.assertFalse(roam.City._their_turn(waiting, -5.0, 0.0))   # behind it
        self.assertFalse(roam.City._their_turn(waiting, 40.0, 0.0))   # far up the road
        self.assertFalse(roam.City._their_turn([], 8.0, 0.0))

    def test_a_vehicle_setting_off_waits_for_one_that_would_reach_its_way_within_seconds(self):
        path = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])     # standing at the origin, facing +x
        # coming from the left across its way at 8 m/s, 20 m off: there in about 2.5 s
        self.assertAlmostEqual(roam.City._reaches(path, 2.4, 0.9, 8.0, -20.0, 0.0, 8.0, 0.9), 2.25)
        self.assertIsNone(roam.City._reaches(path, 2.4, 0.9, 8.0, -60.0, 0.0, 8.0, 0.9))    # 7 s away
        self.assertIsNone(roam.City._reaches(path, 2.4, 0.9, 8.0, -20.0, 0.0, -8.0, 0.9))   # driving away
        self.assertIsNone(roam.City._reaches(path, 2.4, 0.9, -10.0, 3.5, 8.0, 0.0, 0.9))    # in the lane beside

    def test_one_coming_up_beside_is_given_way_to_but_a_leader_or_a_follower_in_lane_is_not(self):
        self.assertTrue(roam.City._following(0.0, 0.0, 0.0, 20.0, 0.0, 5.0))      # leader pulling away
        self.assertTrue(roam.City._following(0.0, 0.0, 0.0, -15.0, 0.3, 0.0))     # follower in its lane
        self.assertFalse(roam.City._following(0.0, 0.0, 20.0, -15.0, 4.0, 0.0))   # coming up in the lane it joins
        self.assertFalse(roam.City._following(0.0, 0.0, 0.0, 10.0, 10.0, -90.0))  # crossing

    def test_a_vehicle_already_out_across_a_lane_is_not_stopped_there(self):
        # coming along y = 0 towards +x at 8 m/s; the other stands 20 m on, turned 40 degrees, tail over the line
        self.assertTrue(roam.City._already_across(20.0, -2.5, -40.0, 2.4, 0.9, 0.0, 0.0, 8.0, 0.0, 0.9))
        # the same vehicle waiting clear of the lane, 6 m to the side, is not out yet
        self.assertFalse(roam.City._already_across(20.0, -6.0, -40.0, 2.4, 0.9, 0.0, 0.0, 8.0, 0.0, 0.9))
        # nor is one behind the coming vehicle
        self.assertFalse(roam.City._already_across(-20.0, 0.0, 0.0, 2.4, 0.9, 0.0, 0.0, 8.0, 0.0, 0.9))

    def test_a_long_vehicle_is_not_missed_between_its_corners(self):
        # a bus standing across the way of one coming along y = 0, with neither corner nor middle in that strip
        self.assertTrue(roam.City._already_across(20.0, 3.0, 90.0, 6.0, 0.9, 0.0, 0.0, 8.0, 0.0, 0.9))
        points = roam._outline(0.0, 0.0, 0.0, 6.0, 1.25)
        side = np.sort(points[np.isclose(points[:, 1], -1.25), 0])
        self.assertLessEqual(np.diff(side).max(), roam.GAP_OUTLINE_M + 1e-9)
        self.assertEqual(len(points), len({tuple(p) for p in np.round(points, 6)}))     # no point twice


def _lane(road, lane, yaw, centre, width=3.5, junction=None):
    return SimpleNamespace(road_id=road, lane_id=lane, is_junction=junction is not None, junction_id=junction,
                           lane_width=width, transform=SimpleNamespace(rotation=SimpleNamespace(yaw=yaw),
                                                                       location=SimpleNamespace(x=centre[0], y=centre[1])))


def crossroads():
    """A City over a made-up crossroads. The standing vehicle's road runs along +x (road 1: lane -1 at y = 0, lane
    -2 beside it at y = -3.5, the opposing lane 1 at y = 3.5) into a junction box 0 <= x <= 14, -7 <= y <= 7. Through
    the box: its own way straight on along y = 0, the opposing way along y = 3.5, and a cross street along x = 7
    heading +y."""
    made = roam.City.__new__(roam.City)

    def lane_at(x, y, project=False):
        if 0.0 <= x <= 14.0 and -7.0 <= y <= 7.0:
            return _lane(9, 0, 0.0, (x, y), junction=9)
        if x < 0.0 and -1.75 <= y <= 1.75:
            return _lane(1, -1, 0.0, (x, 0.0))
        if x < 0.0 and -5.25 <= y < -1.75:
            return _lane(1, -2, 0.0, (x, -3.5))
        if x < 0.0 and 1.75 < y <= 5.25:
            return _lane(1, 1, 180.0, (x, 3.5))
        return None

    ways = [((10, -1), {(1, -1)}, {(3, -1)}, [(float(x), 0.0) for x in range(15)], 0.0),
            ((11, 1), {(5, 1)}, {(1, 1)}, [(float(x), 3.5) for x in range(14, -1, -1)], 180.0),
            ((12, -1), {(2, -1)}, {(4, -1)}, [(7.0, float(y)) for y in range(-7, 8)], 90.0)]
    xy = [p for w in ways for p in w[3]]
    junction = dict(xy=np.array(xy), yaw=np.array([w[4] for w in ways for _ in w[3]]), half=np.full(len(xy), 1.75),
                    lane=np.array([i for i, w in enumerate(ways) for _ in w[3]]), keys=[w[0] for w in ways],
                    entries=[w[1] for w in ways], exits=[w[2] for w in ways])
    made._lane_at = lane_at
    made._junction_paths = lambda wp: junction
    made._junction_entry, made._lane_now = {}, {}
    made._paths, made.why, made.stats, made._waiting_gap, made._out_now = {}, {}, {}, {}, set()
    made.now, made._hero = 0.0, None
    return made


def place(made, vid, x, y, came_from=(1, -1)):
    made._junction_entry[vid] = came_from
    made._lane_now[vid] = made._lane_at(x, y, project=True)


def mover(vid, x, y, yaw, speed):
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    velocity = SimpleNamespace(x=speed * cos, y=speed * sin)
    actor = SimpleNamespace(id=vid, type_id=f"vehicle.{vid}", get_velocity=lambda: velocity)
    return (actor, x, y, yaw, speed, 2.4, 0.9), velocity


class GapRule(unittest.TestCase):
    """Whether a vehicle standing or setting off has entered (and so is left to clear) or can still be held."""

    def test_still_in_its_own_lane_run_it_can_be_held_however_far_it_has_rolled(self):
        made, me = crossroads(), SimpleNamespace(id=1)
        place(made, 1, -3.0, 0.0)
        self.assertEqual(made._out(me, -3.0, 0.0, 0.0, 2.4, 0.9, []), "")          # in its lane short of the box
        place(made, 1, 3.0, 0.0)
        self.assertEqual(made._out(me, 3.0, 0.0, 0.0, 2.4, 0.9, []), "")           # a few metres into the junction
        self.assertEqual(made._out(me, 2.5, 0.3, 20.0, 2.4, 0.9, []), "")          # angled for a left, in its pocket

    def test_once_part_of_it_is_in_a_lane_that_is_not_its_own_it_is_out(self):
        made, me = crossroads(), SimpleNamespace(id=1)
        place(made, 1, 4.0, 1.2)
        self.assertEqual(made._out(me, 4.0, 1.2, 40.0, 2.4, 0.9, []), "lane")      # nose in the opposing lane
        place(made, 1, 6.0, 0.0)
        self.assertEqual(made._out(me, 6.0, 0.0, 0.0, 2.4, 0.9, []), "lane")       # nose over the cross street
        place(made, 1, -6.0, 1.0)
        self.assertEqual(made._out(me, -6.0, 1.0, 46.0, 2.4, 0.9, []), "lane")     # across the opposing lane, outside
        place(made, 1, -10.0, -0.8)
        self.assertEqual(made._out(me, -10.0, -0.8, -20.0, 2.4, 0.9, []), "")      # over into a lane running its way

    def test_one_following_in_its_own_lane_is_no_sign_it_has_entered(self):
        made, me = crossroads(), SimpleNamespace(id=1)
        place(made, 1, 2.5, 0.3)
        follower = mover(2, -15.0, 0.0, 0.0, 7.0)
        self.assertTrue(roam.City._already_across(2.5, 0.3, 20.0, 2.4, 0.9, -15.0, 0.0, 7.0, 0.0, 0.9))   # its strip covers it
        self.assertFalse(roam.City._following(2.5, 0.3, 20.0, -15.0, 0.0, 0.0))     # and angled, it is not "following"
        self.assertEqual(made._out(me, 2.5, 0.3, 20.0, 2.4, 0.9, [follower]), "")

    def test_a_vehicle_wholly_in_its_own_lane_is_not_out_for_where_another_is_pointed(self):
        made, me = crossroads(), SimpleNamespace(id=1)
        place(made, 1, -10.0, 0.0)
        turning = mover(2, 5.0, 3.5, -165.0, 6.2)               # straightening out of a turn, pointed across
        self.assertTrue(roam.City._already_across(-10.0, 0.0, 0.0, 2.4, 0.9, 5.0, 3.5, *vars(turning[1]).values(), 0.9))
        self.assertEqual(made._out(me, -10.0, 0.0, 0.0, 2.4, 0.9, [turning]), "")

    def test_one_coming_up_in_the_lane_beside_with_its_body_over_the_line_is(self):
        made, me = crossroads(), SimpleNamespace(id=1)
        place(made, 1, -10.0, -0.8)
        beside = mover(2, -30.0, -3.5, 0.0, 8.0)
        self.assertEqual(made._out(me, -10.0, -0.8, -20.0, 2.4, 0.9, [beside]), "strip")

    def _round_three(self, with_follower):
        """Round 3: a van standing a few metres inside the junction in its own lane; a car 22 m off at 7.3 m/s
        coming along the cross street, across its way."""
        made = crossroads()
        van = SimpleNamespace(id=1, type_id="vehicle.van", is_at_traffic_light=lambda: False,
                              get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0))
        place(made, 1, 3.0, 0.0)
        made._path = lambda v, x, y, yaw, reach: np.array([[x + d, y] for d in np.arange(0.0, reach + 2.0, 2.0)])
        crossing, _ = mover(3, 7.0, -22.0, 90.0, 7.3)
        cars = [(van, 3.0, 0.0, 0.0, 0.0, 2.4, 0.9), crossing]
        if with_follower:
            cars.append(mover(2, -15.0, 0.0, 0.0, 7.0)[0])
        want = {}
        made._gaps(cars, {1}, want)
        return made, want

    def test_the_round_three_van_is_held_with_or_without_one_behind_it(self):
        for with_follower in (False, True):
            made, want = self._round_three(with_follower)
            self.assertEqual(want.get(1), 0.0, with_follower)
            self.assertTrue(made.why[1].startswith("waiting for a gap"))
            self.assertNotIn(1, made._out_now)

    def test_a_pedestrian_hold_keeps_its_reason(self):
        made = crossroads()
        van = SimpleNamespace(id=1, type_id="vehicle.van", is_at_traffic_light=lambda: False)
        place(made, 1, 3.0, 0.0)
        made._path = lambda v, x, y, yaw, reach: np.array([[x + d, y] for d in np.arange(0.0, reach + 2.0, 2.0)])
        want, made.why = {1: 0.0}, {1: "pedestrian 7"}
        made._gaps([(van, 3.0, 0.0, 0.0, 0.0, 2.4, 0.9), mover(3, 7.0, -22.0, 90.0, 7.3)[0]], {1}, want)
        self.assertEqual(made.why[1], "pedestrian 7")

    def test_a_gap_hold_on_a_vehicle_that_is_out_is_marked_to_lapse_at_once(self):
        made = crossroads()
        van = SimpleNamespace(id=1, type_id="vehicle.van", is_at_traffic_light=lambda: False)
        place(made, 1, 6.0, 0.0)                                 # nose over the cross street
        made._path = lambda v, x, y, yaw, reach: np.array([[x + d, y] for d in np.arange(0.0, reach + 2.0, 2.0)])
        made.why = {1: "waiting for a gap (vehicle.3)"}
        want = {}
        made._gaps([(van, 6.0, 0.0, 0.0, 0.0, 2.4, 0.9), mover(3, 7.0, -40.0, 90.0, 7.3)[0]], {1}, want)
        self.assertNotIn(1, want)
        self.assertIn(1, made._out_now)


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
        made._forget_gone(5.0)
        self.assertEqual(set(made.goal), {2})
        self.assertNotIn(1, made.sent_off)
        self.assertEqual(made.stats, {"walkers_gone_controller": 1})
        walker.is_alive = False
        made._forget_gone(9.0)
        self.assertEqual(made.gone[1]["body_gone_after_s"], 4.0)

    def test_a_pedestrian_is_danger_only_to_a_vehicle_that_could_not_stop(self):
        def car(x, speed):
            return (None, x, 0.0, 0.0, speed, 2.4, 0.9)
        self.assertTrue(roam.City._danger([car(-12.0, 8.0)], 0.0, 0.5))            # 12 m off at 8 m/s
        self.assertFalse(roam.City._danger([car(-40.0, 3.0)], 0.0, 0.5))           # far and slow
        self.assertFalse(roam.City._danger([car(10.0, 8.0)], 0.0, 0.5))            # already past
        self.assertFalse(roam.City._danger([car(-12.0, 0.0)], 0.0, 0.5))           # standing


class Merging(unittest.TestCase):
    def test_no_lane_change_is_forced_from_close_behind_something_standing(self):
        me = SimpleNamespace(id=1)
        standing = (SimpleNamespace(id=2), 8.0, 0.0, 0.0, 0.0, 2.4, 0.9)      # 8 m ahead in the same lane
        beside = (SimpleNamespace(id=3), 8.0, 3.5, 0.0, 0.0, 2.4, 0.9)        # in the next lane
        far = (SimpleNamespace(id=4), 30.0, 0.0, 0.0, 0.0, 2.4, 0.9)
        self.assertTrue(roam.City._boxed_in([standing], me, 0.0, 0.0, 0.0, 2.4))
        self.assertFalse(roam.City._boxed_in([beside, far], me, 0.0, 0.0, 0.0, 2.4))


class Audit(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

"""The eyes' tracker, training examples, light memory and scoring. No simulator and no network runs here."""
import math
import unittest

import numpy as np

from ado.brain import scene
from ado.eyes import bev, data, frames, runtime, score, track


def detection(x, y, heading, vx, vy, kind=0, sure=0.9, length=4.6, width=1.9):
    return [x, y, heading, vx, vy, length, width, kind, sure]


class Tracking(unittest.TestCase):
    def follow(self, ticks, make, ego_speed=5.0):
        """Run the tracker while the ego drives +x at `ego_speed`; make(tick, frame) gives ego-frame detections."""
        tracker, out = track.Tracker(), []
        for tick in range(ticks):
            frame = scene.Frame(ego_speed * 0.1 * tick, 0.0, 0.0)
            out.append(tracker.update(np.array(make(tick, frame)).reshape(-1, 9), frame))
        return out

    def test_one_car_keeps_one_identity_and_a_steady_velocity(self):
        random = np.random.default_rng(1)

        def make(tick, frame):                       # a car 30 m ahead in the world, going 8 m/s the same way
            x = 30.0 + 8.0 * 0.1 * tick - frame.origin[0]
            return [detection(x + random.normal(0, 0.15), 3.5 + random.normal(0, 0.15), random.normal(0, 0.05),
                              8.0 + random.normal(0, 1.0), random.normal(0, 1.0))]
        out = self.follow(40, make)
        ids = {int(i) for rows, found in out[5:] for i in found}
        self.assertEqual(len(ids), 1)
        rows = out[-1][0]
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0, 3], 8.0, delta=0.6)
        self.assertAlmostEqual(rows[0, 4], 0.0, delta=0.6)
        self.assertAlmostEqual(rows[0, 0], 30.0 + (8.0 - 5.0) * 3.9, delta=0.4)

    def test_a_reversed_box_is_turned_back(self):
        def make(tick, frame):                       # moving car whose box comes out back to front every third tick
            x = 20.0 + 6.0 * 0.1 * tick - frame.origin[0]
            return [detection(x, -3.5, math.pi if tick % 3 == 0 else 0.0, 6.0, 0.0)]
        for rows, _ in self.follow(30, make)[4:]:
            self.assertLess(abs(scene.wrap(rows[0, 2])), 0.3)

        def parked(tick, frame):                     # standing car: it keeps the way it first pointed
            return [detection(25.0 - frame.origin[0], 4.0, math.pi if tick in (7, 8, 15) else 0.0, 0.0, 0.0)]
        for rows, _ in self.follow(20, parked)[2:]:
            self.assertLess(abs(scene.wrap(rows[0, 2])), 0.3)

    def test_a_far_wrong_guess_at_a_standing_car_is_overturned_by_near_looks(self):
        def make(tick, frame):                       # a car standing 70 m ahead; the ego closes at 5 m/s
            x = 70.0 - frame.origin[0]
            wrong = x > 45.0 or tick == 80           # far away the box comes out back to front, and once more up close
            return [detection(x, 0.0, math.pi if wrong else 0.0, 0.0, 0.0, sure=0.6 if x > 45.0 else 0.9)]
        out = self.follow(110, make)
        self.assertGreater(abs(scene.wrap(out[30][0][0, 2])), 3.0)       # 55 m away: still the first guess
        self.assertLess(out[64][0][0, 0], 39.0)
        for rows, _ in out[64:]:                                         # within 39 m: put right, and it stays right
            self.assertLess(abs(scene.wrap(rows[0, 2])), 0.3)

    def test_a_walker_that_stops_keeps_facing_the_way_it_walked(self):
        random = np.random.default_rng(4)

        def make(tick, frame):                       # walks across the road to the left at 1.3 m/s, then stands in it
            y = min(-4.0 + 1.3 * 0.1 * tick, 0.0)
            speed = 1.3 if y < 0.0 else 0.0
            return [detection(20.0 - frame.origin[0], y, random.uniform(-math.pi, math.pi), 0.0, speed, kind=1,
                              length=0.8, width=0.8)]
        out = self.follow(60, make, ego_speed=2.0)
        for rows, _ in out[15:]:                     # whatever the detector says about the square box's direction
            self.assertAlmostEqual(float(rows[0, 2]), math.pi / 2, delta=0.35)
        np.testing.assert_array_equal(out[-1][0][0, 3:5], [0.0, 0.0])

    def test_a_short_gap_is_bridged_and_a_long_one_ends_the_track(self):
        def make(tick, frame):
            if 10 <= tick < 14 or tick >= 20:
                return []
            return [detection(40.0 - frame.origin[0], 0.0, 0.0, 0.0, 0.0, kind=1, length=0.8, width=0.8)]
        out = self.follow(40, make)
        self.assertEqual(len(out[12][0]), 1)                         # hidden for a moment: still reported
        self.assertAlmostEqual(out[12][0][0, 0], 40.0 - 5.0 * 1.2, delta=0.3)
        self.assertEqual(int(out[9][1][0]), int(out[16][1][0]))      # and the same road user afterwards
        self.assertEqual(len(out[35][0]), 0)                         # gone for good

    def test_one_flicker_is_not_reported_and_a_cone_does_not_creep(self):
        def make(tick, frame):
            found = [detection(15.0 - frame.origin[0] + 0.0, 1.0, 0.3, 0.4, -0.3, kind=3, length=0.4, width=0.4)]
            if tick == 6:
                found.append(detection(10.0, -8.0, 0.0, 0.0, 0.0, sure=0.5))
            return found
        out = self.follow(12, make, ego_speed=0.0)
        self.assertEqual(len(out[6][0]), 1)
        self.assertEqual(len(out[7][0]), 1)
        np.testing.assert_array_equal(out[-1][0][0, 3:5], [0.0, 0.0])
        self.assertEqual(int(out[-1][0][0, 7]), 3)


class Examples(unittest.TestCase):
    def test_a_turned_scene_keeps_points_in_their_box(self):
        box = np.array([[20.0, 5.0, 0.4, 6.0, 2.5, 4.6, 1.9, 0.0]])
        c, s = math.cos(0.4), math.sin(0.4)
        corners = np.array([[20 + dx * c * 2.3 - dy * s * 0.95, 5 + dx * s * 2.3 + dy * c * 0.95, 1.0]
                            for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))], np.float32)
        for angle, flip, shift in ((0.6, False, (1.0, -0.5)), (-0.7, True, (0.0, 0.0))):
            now, past, radar, boxes = data.turned(corners, [None, corners], np.array([[20.0, 5.0, -3.0]]), box, angle, flip, shift)
            b = boxes[0]
            along = (now[:, 0] - b[0]) * math.cos(b[2]) + (now[:, 1] - b[1]) * math.sin(b[2])
            across = -(now[:, 0] - b[0]) * math.sin(b[2]) + (now[:, 1] - b[1]) * math.cos(b[2])
            np.testing.assert_allclose(np.abs(along), 2.3, atol=1e-4)
            np.testing.assert_allclose(np.abs(across), 0.95, atol=1e-4)
            self.assertIsNone(past[0])
            np.testing.assert_allclose(past[1], now, atol=1e-6)
            np.testing.assert_allclose(radar[0, :2], b[:2], atol=1e-4)
            self.assertEqual(float(radar[0, 2]), -3.0)
            self.assertAlmostEqual(float(np.hypot(b[3], b[4])), float(np.hypot(6.0, 2.5)), places=5)
            # The box still moves nose first at the same angle to its own length.
            before = scene.wrap(math.atan2(2.5, 6.0) - 0.4) * (-1 if flip else 1)
            self.assertAlmostEqual(scene.wrap(math.atan2(b[4], b[3]) - b[2]), before, places=5)

    def test_radar_reads_zero_on_a_standing_wall_and_closing_speed_on_an_oncoming_car(self):
        mounts = {"radar": (2.0, 0.0, 0.9, 0.0), "radar_front_right": (1.85, 0.85, 0.82, 45.0)}
        ego = (8.0, 0.0)                              # along the car's own axes, CARLA convention
        # CARLA reports the speed at which a hit moves away from the sensor: a standing wall straight ahead
        # closes at the car's own speed, and to the side at the part of it along the beam.
        echoes = {"radar": np.array([[-8.0, 0.0, 0.0, 30.0], [-8.0 - 6.0, 0.0, 0.0, 50.0]]),
                  "radar_front_right": np.array([[-8.0 * math.cos(math.radians(45.0)), 0.0, 0.0, 10.0]])}
        points = data.radar_points(echoes, mounts, ego, (0.0, 0.0))
        np.testing.assert_allclose(points[0], [32.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(points[1], [52.0, 0.0, -6.0], atol=1e-5)
        self.assertAlmostEqual(float(points[2, 2]), 0.0, places=5)
        self.assertLess(float(points[2, 1]), 0.0)     # the right-hand radar's hit is to the right: -y for the planner

    def test_what_is_taught(self):
        near, trail = np.array([10, 2, 2, 1, 0, 0]), np.array([40, 9, 3, 6, 4, 0])
        care, drop = data.taught(near, trail)
        np.testing.assert_array_equal(care, [True, True, False, False, False, False])
        np.testing.assert_array_equal(drop, [False, False, False, False, False, True])

    def test_grid_points_carry_an_earlier_sweep_to_where_the_car_is_now(self):
        ego = dict(offset=[0.0, 0.0, 0.7], extent=[2.4, 0.9, 0.75])
        mount = dict(x=0.0, y=0.0, z=2.3)
        post_then = np.array([[30.0, 4.0, -1.3]], np.float32)        # seen a second ago, in the lidar's frame
        post_now = np.array([[22.0, 4.0, -1.3]], np.float32)         # the car has gone 8 m straight on
        now, past, _ = data.grid_points([post_now, post_then, None, None, None],
                                        [(8.0, 0, 0, 0, 0, 0), (0.0, 0, 0, 0, 0, 0)] + [(8.0, 0, 0, 0, 0, 0)] * 3, mount, ego)
        np.testing.assert_allclose(now[0], [22.0, -4.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(past[0][0], now[0], atol=1e-4)
        self.assertIsNone(past[1])


class FakeReader:
    def __init__(self):
        self.say = 0

    def trusted(self, facts):
        return facts["distance"] <= 80.0

    def read(self, crops):
        odds = np.full((len(crops), 4), 0.02, np.float32)
        odds[:, self.say] = 0.94
        return odds


class Lights(unittest.TestCase):
    def test_a_colour_is_remembered_for_a_while_and_then_dropped(self):
        table = [dict(id=5, stops=[[50.0, 2.0, 1.0, 0.0], [50.0, 5.5, 1.0, 0.0]], heads=[])]
        reader = FakeReader()
        watch = runtime.LightWatch(table, reader, hold=3)
        crop = (dict(light=5, facing=0.9, distance=40.0), np.zeros((30, 14, 3), np.uint8))
        far = (dict(light=5, facing=0.9, distance=95.0), np.zeros((9, 5, 3), np.uint8))
        self.assertEqual(watch.absorb([far], (10.0, 2.0, 0.0, 0.0, 0.0, 0.0), 100.0), [])       # beyond what it learnt
        pose = (10.0, 2.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(watch.absorb([crop], pose, 100.0), [["red", 50.0, 2.0], ["red", 50.0, 5.5]])
        self.assertEqual(len(watch.absorb([], pose, 100.0)), 2)                    # out of view: still believed
        reader.say = 2
        self.assertEqual(watch.absorb([crop], pose, 100.0)[0][0], "green")
        for _ in range(3):
            self.assertEqual(len(watch.absorb([], pose, 100.0)), 2)
        self.assertEqual(watch.absorb([], pose, 100.0), [])                        # not seen for too long
        reader.say = 3
        watch.absorb([crop], pose, 100.0)
        self.assertEqual(watch.absorb([crop], pose, 100.0), [])                    # a dark head says nothing
        reader.say = 0
        self.assertEqual(watch.absorb([crop], pose, 30.0), [])                     # the stop line is out of reach


class Scoring(unittest.TestCase):
    def test_pairs_are_nearest_first_of_the_same_kind_within_the_gate(self):
        truth = np.array([[10.0, 0, 0, 0, 0, 4, 2, 0], [12.5, 0, 0, 0, 0, 4, 2, 0], [30.0, 5, 0, 0, 0, 1, 1, 1]])
        seen = np.array([[12.0, 0, 0, 0, 0, 4, 2, 0, 0.9], [30.2, 5, 0, 0, 0, 1, 1, 0, 0.9], [10.3, 0, 0, 0, 0, 4, 2, 0, 0.8]])
        self.assertEqual(sorted(score.pair(truth, seen)), [(0, 2), (1, 0)])

    def test_the_tally_counts_what_was_found_and_forgives_what_was_not_to_be_judged(self):
        tally = score.Tally()
        truth = np.array([[10.0, 0, 0, 5, 0, 4, 2, 0], [30.0, 5, 0.1, 0, 0, 0.8, 0.8, 1], [50.0, -8, 0, 0, 0, 4, 2, 0],
                          [25.0, 9, 0, 0, 0, 4, 2, 0]], dtype=np.float64)
        care, drop = np.array([True, True, False, False]), np.array([False, False, True, False])
        ids = np.array([7, 8, 9, -1])                           # the last is a parked car of the map
        seen = np.array([[10.4, 0, math.pi, 5, 1, 4, 2, 0, 0.9],         # the car, box reversed
                         [25.2, 9, 0, 0, 0, 4, 2, 0, 0.8],               # the parked map car: not judged
                         [60.0, 20, 0, 0, 0, 4, 2, 0, 0.6]])             # nothing there
        tally.tick(truth, care, drop, ids, seen, np.array([1, 2, 3]))
        report = tally.report()
        near = report["vehicle 0-20 m"]
        self.assertEqual((near["recall_seen"], near["precision"]), (1.0, 1.0))
        self.assertAlmostEqual(near["position_m"], 0.4, places=3)
        self.assertEqual(near["heading_deg_median"], 180.0)
        self.assertEqual(near["heading_deg_median_ignoring_half_turn"], 0.0)
        self.assertEqual(near["velocity_mps"], 1.0)
        self.assertEqual(report["pedestrian 20-40 m"]["recall_seen"], 0.0)
        far = report["vehicle 40-70 m"]
        self.assertEqual((far["road_users_seen"], far["road_users_all"], far["recall_all"]), (0, 1, 0.0))
        self.assertEqual((far["reported"], far["precision"]), (1, 0.0))
        self.assertNotIn("vehicle 20-40 m", report)             # the parked car counts for nothing either way


class Grid(unittest.TestCase):
    def test_grid_dimensions_suit_the_network(self):
        self.assertEqual((bev.ROWS % 8, bev.COLUMNS % 8), (0, 0))
        self.assertEqual(bev.CHANNELS, 17)
        self.assertEqual(len(frames.KINDS), 4)


if __name__ == "__main__":
    unittest.main()

"""The eyes' tracker, training examples, light memory and scoring. No simulator and no network runs here."""
import math
import unittest

import numpy as np

from ado.brain import scene
from ado.eyes import bev, data, frames, lights, runtime, score, track

try:
    import torch
    from ado.eyes import model
except ImportError:
    torch = None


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

    def test_cross_class_nms_and_duplicate_track_guard_suppress_phantom_pedestrian_on_cone(self):
        # Same BEV cell fires both object (0.78) and pedestrian (0.52): decode must keep ONLY object.
        rows, cols = bev.ROWS // bev.STRIDE, bev.COLUMNS // bev.STRIDE
        heat = np.zeros((bev.KINDS, rows, cols), np.float32)
        answers = np.zeros((bev.ANSWERS, rows, cols), np.float32)
        r, c = rows // 2, cols // 2
        heat[frames.KINDS.index("object"), r, c] = 0.78
        heat[frames.KINDS.index("pedestrian"), r, c] = 0.52
        answers[0:2, r, c] = 0.5
        answers[5, r, c] = 1.0
        boxes = bev.decode(heat, answers, least=0.3)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(int(boxes[0, 7]), frames.KINDS.index("object"))

        # Even if two overlapping detections of different classes enter Tracker, only ONE track is born.
        def make(tick, frame):
            x = 12.0 - frame.origin[0]
            return [
                detection(x, -0.5, 0.0, 0.0, 0.0, kind=3, sure=0.78, length=0.8, width=0.8),
                detection(x + 0.1, -0.5, 0.0, 0.0, 0.0, kind=1, sure=0.55, length=0.8, width=0.8),
            ]
        out = self.follow(6, make, ego_speed=0.0)
        self.assertEqual(len(out[-1][0]), 1)
        self.assertEqual(int(out[-1][0][0, 7]), 3)

    def test_decode_keeps_real_pedestrian_beside_cone_or_peer_while_merging_split_vehicles(self):
        rows, cols = bev.ROWS // bev.STRIDE, bev.COLUMNS // bev.STRIDE
        r, c = rows // 2, cols // 2
        ped, obj, veh = frames.KINDS.index("pedestrian"), frames.KINDS.index("object"), frames.KINDS.index("vehicle")

        # Strong pedestrian (0.82) 0.75 m from a strong cone (0.85) -> BOTH kept.
        heat = np.zeros((bev.KINDS, rows, cols), np.float32)
        answers = np.zeros((bev.ANSWERS, rows, cols), np.float32)
        answers[5, :, :] = 1.0
        heat[obj, r, c] = 0.85
        answers[0:2, r, c] = [0.5, 0.5]
        heat[ped, r, c + 1] = 0.82
        answers[0:2, r, c + 1] = [0.5, 1.0]          # 0.75 m away laterally
        boxes = bev.decode(heat, answers, least=0.3)
        self.assertEqual(sorted(int(b[7]) for b in boxes), [ped, obj])

        # Weak phantom pedestrian (0.42) 0.75 m from a cone (0.85) -> suppressed.
        heat[ped, r, c + 1] = 0.42
        boxes = bev.decode(heat, answers, least=0.3)
        self.assertEqual([int(b[7]) for b in boxes], [obj])

        # Two distinct pedestrians 0.75 m apart (2 cells with sub-cell offset) -> BOTH kept.
        heat.fill(0.0)
        heat[ped, r, c] = 0.86
        answers[0:2, r, c] = [0.5, 0.5]
        heat[ped, r, c + 2] = 0.81
        answers[0:2, r, c + 2] = [0.5, 0.0]          # 0.75 m from (r, c+0.5)
        boxes = bev.decode(heat, answers, least=0.3)
        self.assertEqual(len(boxes), 2)

        # Split duplicate vehicle peaks 1.0 m apart -> merged into 1 vehicle box.
        heat.fill(0.0)
        heat[veh, r, c] = 0.91
        answers[0:2, r, c] = [0.5, 0.5]
        heat[veh, r + 2, c] = 0.74
        answers[0:2, r + 2, c] = [0.5, 0.5]          # 1.0 m apart
        boxes = bev.decode(heat, answers, least=0.3)
        self.assertEqual(len(boxes), 1)

    def test_jaywalker_zero_extra_latency_vs_weak_stationary_curb_flicker(self):
        # Stepping-out jaywalker (speed=1.3 m/s, moderate score 0.44) must appear immediately at tick 1 (hits=2).
        def jaywalker(tick, frame):
            y = -2.0 + 1.3 * 0.1 * tick
            return [detection(15.0 - frame.origin[0], y, math.pi / 2, 0.0, 1.3, kind=1, sure=0.44, length=0.8, width=0.8)]
        out = self.follow(4, jaywalker, ego_speed=0.0)
        self.assertEqual(len(out[0][0]), 0)
        self.assertEqual(len(out[1][0]), 1)

        # Weak stationary curb-pole ghost (sure=0.43, v=0) lasting 3 ticks is suppressed until hits >= 4.
        def curb_ghost(tick, frame):
            if tick < 3:
                return [detection(15.0 - frame.origin[0], -3.0, 0.0, 0.0, 0.0, kind=1, sure=0.43, length=0.8, width=0.8)]
            return []
        out_ghost = self.follow(5, curb_ghost, ego_speed=0.0)
        self.assertTrue(all(len(rows) == 0 for rows, _ in out_ghost))

    def test_long_occlusion_reid_preserves_id_and_duplicate_vehicle_guard(self):
        # Vehicle seen 6 ticks, occluded for 12 ticks (> patience=8, <= reid=18), then reappears:
        # stops reporting after report_patience=6 missed ticks, yet keeps exact same ID on return.
        def make(tick, frame):
            if 6 <= tick < 18:
                return []
            return [detection(25.0 - frame.origin[0], 0.0, 0.0, 0.0, 0.0, kind=0, sure=0.85, length=4.6, width=1.9)]
        out = self.follow(22, make, ego_speed=0.0)
        tid_before = int(out[5][1][0])
        self.assertEqual(len(out[11][0]), 1)           # missed=6 <= report_patience=6: still bridged
        self.assertEqual(len(out[13][0]), 0)           # missed=8 > report_patience=6: no stale ghost box
        self.assertEqual(len(out[18][0]), 1)           # reappears immediately on return
        self.assertEqual(int(out[18][1][0]), tid_before)

        # Duplicate vehicle detection 1.3 m away on same car does not spawn a second track.
        def split_car(tick, frame):
            x = 20.0 - frame.origin[0]
            return [
                detection(x, 0.0, 0.0, 0.0, 0.0, kind=0, sure=0.90, length=4.6, width=1.9),
                detection(x + 1.3, 0.0, 0.0, 0.0, 0.0, kind=0, sure=0.65, length=4.6, width=1.9),
            ]
        out_car = self.follow(5, split_car, ego_speed=0.0)
        self.assertEqual(len(out_car[-1][0]), 1)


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

    def test_near_stop_red_light_is_held_through_brief_occlusion_and_clears_past_line_or_on_green(self):
        table = [dict(id=5, stops=[[50.0, 2.0, 1.0, 0.0]], heads=[])]
        reader = FakeReader()
        watch = runtime.LightWatch(table, reader, hold=3, hold_near=8)
        crop = (dict(light=5, facing=0.9, distance=20.0), np.zeros((30, 14, 3), np.uint8))
        approaching = (45.0, 2.0, 0.0, 0.0, 0.0, 0.0)                              # 5 m before the stop line
        self.assertEqual(watch.absorb([crop], approaching, 100.0), [["red", 50.0, 2.0]])
        for _ in range(7):                                                         # past normal hold=3, still held near stop
            self.assertEqual(watch.absorb([], approaching, 100.0), [["red", 50.0, 2.0]])
        past = (54.0, 2.0, 0.0, 0.0, 0.0, 0.0)                                     # 4 m past the stop line -> immediately dropped
        self.assertEqual(watch.absorb([], past, 100.0), [])
        # Green reading immediately replaces held red even right before the stop line
        self.assertEqual(watch.absorb([crop], approaching, 100.0), [["red", 50.0, 2.0]])
        watch.absorb([], approaching, 100.0)
        reader.say = 2
        self.assertEqual(watch.absorb([crop], approaching, 100.0), [["green", 50.0, 2.0]])
        for _ in range(3):                                                         # green uses normal hold=3, not hold_near
            self.assertEqual(watch.absorb([], approaching, 100.0), [["green", 50.0, 2.0]])
        self.assertEqual(watch.absorb([], approaching, 100.0), [])

    def test_empty_crops_and_empty_light_table_rows_are_ignored(self):
        table = [dict(id=1, stops=[], heads=[]), dict(id=5, stops=[[50.0, 2.0, 1.0, 0.0]], heads=[])]
        reader = FakeReader()
        watch = runtime.LightWatch(table, reader, hold=3)
        pose = (10.0, 2.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(lights.cutouts(table, pose, {"front": np.zeros((360, 640, 3), np.uint8)},
                                        {"front": dict(x=1.3, y=0.0, z=1.65, yaw=0.0, hfov=90.0)}), [])
        empty_crop = (dict(light=5, facing=0.9, distance=20.0), np.zeros((0, 0, 3), np.uint8))
        unknown_light = (dict(light=999, facing=0.9, distance=20.0), np.zeros((30, 14, 3), np.uint8))
        self.assertEqual(watch.absorb([empty_crop, unknown_light], pose, 100.0), [])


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


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class ModelLossAndArchitecture(unittest.TestCase):
    def test_cross_class_exclusion_remains_judged_even_when_judged_mask_is_zero(self):
        target_heat = torch.zeros(1, bev.KINDS, 8, 8)
        target_heat[0, 3, 4, 4] = 1.0               # confirmed cone GT centre at (4, 4)
        target_answers = torch.zeros(1, bev.ANSWERS, 8, 8)
        centres = torch.zeros(1, 8, 8)
        centres[0, 4, 4] = 1.0
        judged = torch.ones_like(target_heat)
        judged[0, 1, 4, 4] = 0.0                    # simulated untaught ped neighbourhood masking out (4, 4)

        answers = torch.zeros_like(target_answers)
        low_logits = torch.full_like(target_heat, -4.6)
        low_logits[0, 3, 4, 4] = 4.6
        high_ped_logits = low_logits.clone()
        high_ped_logits[0, 1, 4, 4] = 2.0           # phantom pedestrian prediction on top of the cone
        high_ped_logits.requires_grad_(True)

        loss_low, _ = model.loss(low_logits, answers, target_heat, target_answers, centres, judged)
        loss_high, _ = model.loss(high_ped_logits, answers, target_heat, target_answers, centres, judged)
        self.assertGreater(float(loss_high), float(loss_low))
        loss_high.backward()
        self.assertGreater(float(high_ped_logits.grad[0, 1, 4, 4]), 0.0)

    def test_detector_wide_depth_and_lamp_reader_vertical_pooling_shapes(self):
        det = model.Detector(width=64, depth=(3, 4, 4)).eval()
        heat, answers = det(torch.zeros(1, bev.CHANNELS, 64, 64))
        self.assertEqual(tuple(heat.shape), (1, bev.KINDS, 32, 32))
        self.assertEqual(tuple(answers.shape), (1, bev.ANSWERS, 32, 32))
        lamps = model.LampReader(len(runtime.LAMPS)).eval()
        self.assertEqual(tuple(lamps(torch.zeros(2, 3, 48, 24)).shape), (2, len(runtime.LAMPS)))


if __name__ == "__main__":
    unittest.main()

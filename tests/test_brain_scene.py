import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.brain import scene, womd


def straight(start, end, spacing=0.5):
    start, end = np.asarray(start, float), np.asarray(end, float)
    count = int(np.hypot(*(end - start)) / spacing) + 1
    return np.linspace(start, end, count)


def arc_left(start, radius, spacing=0.5):
    """Quarter turn to the left from a lane that heads along +x."""
    angles = np.linspace(-math.pi / 2, 0, int(radius * math.pi / 2 / spacing) + 1)
    centre = np.asarray(start, float) + [0, radius]
    return centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def road():
    """Lane 1 runs east for 40 m, then branches: lane 2 straight on, lane 3 turning left (north)."""
    turn = arc_left((40, 0), 12)
    return {
        1: (scene.resample(straight((0, 0), (40, 0)), scene.LANE_SPACING), (2, 3)),
        2: (scene.resample(straight((40, 0), (140, 0)), scene.LANE_SPACING), ()),
        3: (scene.resample(np.vstack([turn, straight(turn[-1], turn[-1] + [0, 100])[1:]]), scene.LANE_SPACING), ()),
    }


class Geometry(unittest.TestCase):
    def test_carla_pose_is_mirrored_into_the_left_positive_frame(self):
        # In CARLA +y is to the right of a car facing +x. The planner frame has +y left.
        ego = scene.Frame(*scene.from_carla(10, 5, 0))
        right_of_ego = scene.from_carla(10, 8, 0)[:2]
        ahead = scene.from_carla(30, 5, 0)[:2]
        local = ego.points([right_of_ego, ahead])
        np.testing.assert_allclose(local, [[0, -3], [20, 0]], atol=1e-9)
        # A clockwise CARLA yaw of 90 degrees faces CARLA +y, which is right-handed -y.
        turned = scene.Frame(*scene.from_carla(0, 0, 90))
        np.testing.assert_allclose(turned.points([scene.from_carla(0, 10, 0)[:2]]), [[10, 0]], atol=1e-9)

    def test_frame_round_trip(self):
        frame = scene.Frame(3, -2, 0.7)
        points = np.array([[1.0, 2.0], [-4.0, 0.5]])
        np.testing.assert_allclose(frame.world(frame.points(points)), points, atol=1e-9)

    def test_resample_keeps_ends_and_spacing(self):
        points = scene.resample(straight((0, 0), (5, 0)), 2.0)
        np.testing.assert_allclose(points[:, 0], [0, 2, 4, 5], atol=1e-9)
        self.assertEqual(len(scene.resample([(1, 1)], 2.0)), 1)

    def test_segment_distance(self):
        d = scene.segment_distance([[5, 3], [-2, 0]], [[0, 0], [10, 0]])
        np.testing.assert_allclose(d, [3, 2], atol=1e-9)


class Route(unittest.TestCase):
    def test_route_goes_straightest_without_a_guide(self):
        path = scene.walk_route(road(), scene.Frame(10, 0.4, 0.02))
        route = scene.route_from_path(path, scene.Frame(10, 0, 0))
        self.assertEqual(route.shape, (scene.ROUTE_POINTS, 2))
        np.testing.assert_allclose(route[:, 0], 3.0 * np.arange(1, 21), atol=0.05)
        np.testing.assert_allclose(route[:, 1], 0, atol=0.05)

    def test_guide_selects_the_branch_the_car_took(self):
        lanes = road()
        guide = np.vstack([straight((10, 0), (40, 0)), lanes[3][0]])
        path = scene.walk_route(lanes, scene.Frame(10, 0, 0), guide)
        route = scene.route_from_path(path, scene.Frame(10, 0, 0))
        self.assertGreater(route[-1, 1], 15)       # ends well to the left: the turn was followed
        self.assertLess(route[-1, 0], 45)

    def test_route_does_not_depend_on_how_fast_the_car_drove(self):
        lanes = road()
        frame = scene.Frame(10, 0, 0)
        slow = scene.route_from_path(scene.walk_route(lanes, frame, straight((10, 0), (20, 0))), frame)
        fast = scene.route_from_path(scene.walk_route(lanes, frame, straight((10, 0), (110, 0))), frame)
        np.testing.assert_allclose(slow, fast, atol=1e-6)

    def test_short_path_is_extended_along_its_last_direction(self):
        route = scene.route_from_path(straight((0, 0), (10, 0)), scene.Frame(0, 0, 0))
        np.testing.assert_allclose(route[-1], [60, 0], atol=1e-6)

    def test_no_lane_near_the_car_gives_no_route(self):
        self.assertIsNone(scene.walk_route(road(), scene.Frame(10, 30, 0)))
        self.assertIsNone(scene.walk_route(road(), scene.Frame(10, 0, math.pi)))   # facing the wrong way


class Packing(unittest.TestCase):
    def test_sample_shapes_and_contents(self):
        lanes = road()
        frame = scene.Frame(10, 0, 0)
        route = scene.route_from_path(scene.walk_route(lanes, frame), frame)
        agents = [("vehicle", 30, 0, 0, 2, 0, 4.5, 2.0), ("pedestrian", 15, 4, math.pi / 2, 0, -1, 0.6, 0.6),
                  ("cyclist", 500, 0, 0, 0, 0, 1.8, 0.6)]
        controls = [("red", 40, 0), ("green", 40, 20), ("unknown", 1, 1)]
        sample = scene.make_sample(6.0, frame, agents, scene.lane_pieces(lanes), controls, route)
        for name, (shape, _) in scene.ARRAYS.items():
            self.assertEqual(sample[name].shape, shape, name)
        np.testing.assert_array_equal(sample["ego"], [6, 0, 0])
        self.assertEqual(sample["agent_mask"].sum(), 2)            # the far cyclist is out of range
        np.testing.assert_allclose(sample["agents"][0, :2], [5, 4], atol=1e-6)      # nearest first
        np.testing.assert_allclose(sample["agents"][0, 4:6], [0, -1], atol=1e-6)
        np.testing.assert_allclose(sample["agents"][0, 8:], [0, 1, 0])
        np.testing.assert_allclose(sample["agents"][1, :2], [20, 0], atol=1e-6)
        self.assertEqual(sample["control_mask"].sum(), 2)
        red = sample["controls"][sample["controls"][:, 2] == 1][0]
        green = sample["controls"][sample["controls"][:, 4] == 1][0]
        self.assertEqual(red[6], 1)                                # the red stop point lies on the route
        self.assertEqual(green[6], 0)
        self.assertTrue(sample["lane_mask"].any())
        stacked = scene.stack([sample, sample], [np.zeros((8, 2)), np.ones((8, 2))])
        self.assertEqual(stacked["agents"].dtype, np.float16)
        self.assertEqual(stacked["future"].shape, (2, 8, 2))

    def test_street_furniture_far_from_the_route_does_not_crowd_out_a_road_user(self):
        frame = scene.Frame(0.0, 0.0, 0.0)
        route = np.stack([3.0 * np.arange(1, scene.ROUTE_POINTS + 1), np.zeros(scene.ROUTE_POINTS)], axis=1)
        # forty boxes with no kind, 15 to 25 m to the right of the road, all nearer than the car 70 m ahead
        clutter = [("object", 20.0 + 0.5 * i, -15.0 - 0.25 * i, 0.0, 0.0, 0.0, 1.0, 1.0) for i in range(40)]
        cone = ("object", 30.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.4)                       # a cone in the road: still matters
        car = ("vehicle", 70.0, 3.5, np.pi, -5.0, 0.0, 4.6, 2.0)
        rows = clutter + [cone, car]
        plain, mask = scene.pack_agents(rows, frame)
        self.assertTrue(mask.all())
        self.assertFalse((plain[:, 8] > 0).any())                                    # nearest 32: the car is not listed
        sorted_, mask = scene.pack_agents(rows, frame, route)
        self.assertTrue(mask.all())
        np.testing.assert_allclose(sorted_[0, 0:2], [30.0, 1.0], atol=1e-5)          # the cone, then the car
        np.testing.assert_allclose(sorted_[1, 0:2], [70.0, 3.5], atol=1e-5)
        self.assertEqual(sorted_[1, 8], 1.0)
        self.assertFalse((sorted_[2:, 8:11] > 0).any())                              # the rest is clutter, nearest first
        self.assertTrue((np.diff(np.hypot(sorted_[2:, 0], sorted_[2:, 1])) >= -1e-5).all())

    def test_rotated_world_gives_the_same_sample(self):
        lanes = road()
        angle, shift = 1.1, np.array([200.0, -75.0])
        c, s = math.cos(angle), math.sin(angle)
        turn = np.array([[c, -s], [s, c]])
        moved = {k: (p @ turn.T + shift, e) for k, (p, e) in lanes.items()}
        a = scene.Frame(10, 0, 0)
        b = scene.Frame(*(np.array([10.0, 0.0]) @ turn.T + shift), angle)
        ra = scene.route_from_path(scene.walk_route(lanes, a), a)
        rb = scene.route_from_path(scene.walk_route(moved, b), b)
        np.testing.assert_allclose(ra, rb, atol=1e-6)
        la, _ = scene.pack_lanes(scene.lane_pieces(lanes), a)
        lb, _ = scene.pack_lanes(scene.lane_pieces(moved), b)
        np.testing.assert_allclose(la, lb, atol=1e-5)


def scenario(speed=5.0, steps=91, turn_left=False):
    """A synthetic Waymo scenario on the test road, built with the same wire projection as the parser."""
    message = womd._schema()()
    message.scenario_id = "synthetic"
    message.current_time_index = 10
    message.sdc_track_index = 1
    message.timestamps_seconds.extend(np.arange(steps) / 10)
    lanes = {1: (straight((0, 0), (40, 0)), (2, 3)), 2: (straight((40, 0), (140, 0)), ())}
    left = arc_left((40, 0), 12)
    lanes[3] = (np.vstack([left, straight(left[-1], left[-1] + [0, 100])[1:]]), ())
    for lane_id, (points, exits) in lanes.items():
        feature = message.map_features.add(id=lane_id)
        feature.lane.type = 2
        feature.lane.speed_limit_mph = 25 + 5 * lane_id
        feature.lane.exit_lanes.extend(exits)
        for x, y in points:
            feature.lane.polyline.add(x=x, y=y)
    sign = message.map_features.add(id=9)
    sign.stop_sign.position.x, sign.stop_sign.position.y = 60, 3
    route = np.vstack([lanes[1][0], lanes[3][0] if turn_left else lanes[2][0]])
    route, s = scene._stations(route)
    other = message.tracks.add(object_type=1)
    ego = message.tracks.add(object_type=1)
    for i in range(steps):
        at = 5 + speed * i / 10
        x, y = np.interp(at, s, route[:, 0]), np.interp(at, s, route[:, 1])
        ahead = np.interp(at + 0.5, s, route[:, 0]), np.interp(at + 0.5, s, route[:, 1])
        heading = math.atan2(ahead[1] - y, ahead[0] - x)
        ego.states.add(center_x=x, center_y=y, heading=heading, velocity_x=speed * math.cos(heading),
                       velocity_y=speed * math.sin(heading), length=4.8, width=2.0, valid=True)
        other.states.add(center_x=30, center_y=3.5, heading=0, velocity_x=0, velocity_y=0,
                         length=4.5, width=1.9, valid=True)
        lights = message.dynamic_map_states.add()
        light = lights.lane_states.add(lane=1, state=4)
        light.stop_point.x, light.stop_point.y = 40, 0
    return message


class WaymoMotion(unittest.TestCase):
    def test_samples_from_a_scenario(self):
        rows, skipped = womd.scenario_samples(womd.parse(scenario().SerializeToString()))
        self.assertEqual([t for _, _, t in rows], list(womd.OFFSETS))
        self.assertFalse(skipped)
        sample, future, _ = rows[0]
        np.testing.assert_allclose(sample["ego"], [5, 30 * 0.44704, 1])
        np.testing.assert_allclose(future[:, 0], 2.5 * np.arange(1, 9), atol=1e-3)   # 5 m/s for 0.5 s steps
        np.testing.assert_allclose(future[:, 1], 0, atol=1e-3)
        # Ego starts at x = 10. The parked car is 20 m ahead and 3.5 m to the left.
        np.testing.assert_allclose(sample["agents"][0, :2], [20, 3.5], atol=1e-3)
        reds = sample["controls"][sample["controls"][:, 2] == 1]
        np.testing.assert_allclose(reds[0, :2], [30, 0], atol=1e-3)
        self.assertEqual(reds[0, 6], 1)
        self.assertEqual(sample["controls"][:, 5].sum(), 1)       # the stop sign

    def test_the_route_follows_a_logged_left_turn(self):
        rows, _ = womd.scenario_samples(womd.parse(scenario(turn_left=True).SerializeToString()), offsets=(10,))
        self.assertGreater(rows[0][0]["route"][-1, 1], 15)

    def test_a_stationary_ego_still_gets_a_route_and_a_zero_target(self):
        rows, _ = womd.scenario_samples(womd.parse(scenario(speed=0.0).SerializeToString()), offsets=(10,))
        sample, future, _ = rows[0]
        np.testing.assert_allclose(future, 0, atol=1e-6)
        np.testing.assert_allclose(sample["route"][:, 0], 3.0 * np.arange(1, 21), atol=0.05)

    def test_posted_limit_selects_the_nearest_aligned_original_point(self):
        message = womd._schema()()
        for lane_id, mph, points in (
            (1, 55, [(1, 0), (0, 0), (-1, 0)]),   # opposite direction
            (2, 45, [(0, -10), (0, 0), (0, 10)]), # crossing lane
            (3, 50, [(-10, 0), (10, 0)]),        # passes through ego with neither vertex nearby
            (4, 35, [(0, 2.5), (10, 2.5)]),      # distance boundary
            (5, 40, [(0, -2), (1, -1)]),         # heading boundary, closer than lane 4
        ):
            lane = message.map_features.add(id=lane_id).lane
            lane.type, lane.speed_limit_mph = 2, mph
            for x, y in points:
                lane.polyline.add(x=x, y=y)
        limit_points = womd._limit_points(message)
        self.assertAlmostEqual(womd._posted_limit(limit_points, scene.Frame(0, 0, 0)), 40 * 0.44704)
        self.assertAlmostEqual(womd._posted_limit(limit_points, scene.Frame(0, 0, -0.01)), 35 * 0.44704)
        self.assertIsNone(womd._posted_limit(limit_points, scene.Frame(5, 0, 0)))

    def test_nearest_lane_with_missing_or_zero_limit_stays_unknown(self):
        for limit in (None, 0):
            with self.subTest(limit=limit):
                message = scenario()
                original = message.map_features[0].lane
                original.ClearField("speed_limit_mph")
                if limit is not None:
                    original.speed_limit_mph = limit
                neighbor = message.map_features.add(id=10).lane
                neighbor.type, neighbor.speed_limit_mph = 2, 55
                for point in original.polyline:
                    neighbor.polyline.add(x=point.x, y=point.y + 1)
                rows, skipped = womd.scenario_samples(womd.parse(message.SerializeToString()), offsets=(10,))
                self.assertFalse(skipped)
                np.testing.assert_array_equal(rows[0][0]["ego"], [5, 0, 0])

    def test_invalid_ego_states_are_skipped(self):
        message = scenario()
        message.tracks[1].states[25].valid = False
        rows, skipped = womd.scenario_samples(womd.parse(message.SerializeToString()))
        self.assertEqual(skipped["ego_invalid"], 2)                # t=10 and t=20 need step 25
        self.assertEqual(len(rows), 3)

    def test_tfrecord_reader_and_shard_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "training.tfrecord-00000-of-01000"
            try:
                import google_crc32c

                def crc(data):
                    value = google_crc32c.value(data)
                    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF
            except ImportError:                                    # the reader then checks framing only
                google_crc32c = None

                def crc(data):
                    return 0
            def tfrecord(message):
                payload = message.SerializeToString()
                length = struct.pack("<Q", len(payload))
                return length + struct.pack("<I", crc(length)) + payload + struct.pack("<I", crc(payload))

            record = tfrecord(scenario())
            higher_limit, unknown_limit = scenario(), scenario()
            higher_limit.map_features[0].lane.speed_limit_mph = 55
            unknown_limit.map_features[0].lane.ClearField("speed_limit_mph")
            raw.write_bytes(record + tfrecord(higher_limit) + tfrecord(unknown_limit))
            self.assertEqual(len(list(womd.records(raw))), 3)
            if google_crc32c:
                damaged = Path(folder) / "damaged"
                damaged.write_bytes(record[:40] + bytes([record[40] ^ 1]) + record[41:])
                with self.assertRaises(ValueError):
                    list(womd.records(damaged))
            target = Path(folder) / "train-00000.npz"
            job = dict(name="x", raw=str(raw), target=str(target), size=raw.stat().st_size, offsets=womd.OFFSETS)
            receipt = womd.extract_shard(job)
            self.assertEqual(receipt["samples"], 15)
            self.assertFalse(raw.exists())                         # raw Waymo records are removed after use
            self.assertEqual(womd.extract_shard(job), receipt)       # resume from the completed shard receipt
            with np.load(target, allow_pickle=False) as data:
                self.assertEqual(data["future"].shape, (15, 8, 2))
                self.assertEqual(data["lanes"].dtype, np.float16)
                self.assertEqual(data["ego"].shape, (15, 3))
                np.testing.assert_allclose(data["ego"][:, 1], np.repeat([30 * 0.44704, 55 * 0.44704, 0], 5))
                np.testing.assert_array_equal(data["ego"][:, 2], np.repeat([1, 1, 0], 5))
            legacy = dict(samples=5)
            self.assertEqual(womd._limit_summary([legacy]), dict(limit_known_share=0.0, limit_median_kmh=None))
            shard = dict(samples=8, limit_mps_counts=[[20 * 0.44704, 2], [50 * 0.44704, 4]])
            limits = womd._limit_summary([receipt, legacy, shard])
            self.assertEqual(limits["limit_known_share"], 16 / 28)
            self.assertAlmostEqual(limits["limit_median_kmh"], 50 * 0.44704 * 3.6, places=5)

    def test_parallel_downloads_do_not_share_a_partial_file(self):
        import io
        import json
        import time
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake(request, timeout=None):
            time.sleep(0.05)                                       # let the downloads overlap
            return Response(request.full_url.encode() * 2000)

        with tempfile.TemporaryDirectory() as folder:
            grant = Path(folder) / "grant.json"
            grant.write_text(json.dumps({"access_token": "t", "expires_at": time.time() + 600, "bucket": womd.BUCKET}))
            names = [womd.object_name("training", i) for i in range(6)]
            sizes = {n: len(womd._request(n, "t", True).full_url.encode()) * 2000 for n in names}
            with patch.object(womd, "urlopen", side_effect=fake), ThreadPoolExecutor(6) as pool:
                list(pool.map(lambda n: womd.download(n, sizes[n], grant, Path(folder) / Path(n).name), names))
            for n in names:
                data = (Path(folder) / Path(n).name).read_bytes()
                self.assertEqual(data, womd._request(n, "t", True).full_url.encode() * 2000)
            self.assertFalse(list(Path(folder).glob("*.part")))

    def test_shard_choice(self):
        self.assertEqual(womd.choose_shards("training", 4), [0, 250, 500, 750])
        self.assertEqual(womd.object_name("validation", 7),
                         "uncompressed/scenario/validation/validation.tfrecord-00007-of-00150")
        with self.assertRaises(ValueError):
            womd.choose_shards("validation", 151)


if __name__ == "__main__":
    unittest.main()

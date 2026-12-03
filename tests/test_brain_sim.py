"""The simulator adapter: CARLA-convention inputs must give the same planner sample as the Waymo-convention ones.

No simulator runs here. The real-map tests load Town01's OpenDRIVE file with
the `carla` Python module alone and are skipped where either is missing.
"""
import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ado.brain import scene, sim

ROOT = Path(__file__).resolve().parents[1]
TOWN01 = ROOT / ".local" / "Town01_Opt-1.0.xodr"
try:
    import carla
except ImportError:
    carla = None


def turn_left_road():
    """Right-handed world: a lane east for 40 m, then a quarter turn to the left (north)."""
    straight = np.column_stack([np.linspace(0, 40, 81), np.zeros(81)])
    angles = np.linspace(-math.pi / 2, 0, 40)
    turn = np.array([40.0, 12.0]) + 12.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    north = np.column_stack([np.full(100, 52.0), np.linspace(12.5, 62, 100)])
    return {1: (scene.resample(straight, 2.0), (2,)), 2: (scene.resample(np.vstack([turn, north]), 2.0), ())}


class Recovery(unittest.TestCase):
    """Copies of a recorded tick with the car put off the driver's line must lead back onto it."""

    def recording(self):
        lanes = turn_left_road()
        pieces = scene.lane_pieces(lanes)
        # CARLA terms: the car drives east along y = 0 at 5 m/s, origin 1.4 m behind its box centre.
        rows = [dict(ego=[2.0 + 0.5 * tick, 0.0, 0.0, 5.0, 0.0], actors=[], lights=[]) for tick in range(140)]
        header = dict(dt=0.1, offset=[1.4, 0.0], route=[(float(x), 0.0) for x in np.arange(0.0, 120.0, 1.0)], seed=7)
        return header, rows, pieces

    def test_no_nudge_changes_nothing(self):
        header, rows, pieces = self.recording()
        path = sim.mirror(header["route"])
        plain = sim.pack(rows[10], header["offset"], pieces, path)
        same = sim.pack(sim.nudged(rows[10], 0.0, 0.0, 0.0), header["offset"], pieces, path)
        for name in scene.ARRAYS:
            np.testing.assert_allclose(same[name], plain[name], atol=1e-6, err_msg=name)

    def test_recorded_limits_follow_the_tick_and_its_copies(self):
        header, rows, pieces = self.recording()
        rows[1]["posted_limit_kmh"] = 36
        rows[2]["posted_limit_kmh"] = 72
        samples, _, indices = sim.training_samples(header, rows, pieces, nudges=1, stalled=1, seed=3)
        for sample, index in zip(samples, indices):
            np.testing.assert_array_equal(sample["ego"][1:], {1: [10, 1], 2: [20, 1]}.get(index, [0, 0]))
        self.assertEqual(indices.count(1), 3)

    def test_city_pack_recovers_limits_from_aligned_trace(self):
        from ado.brain import city

        header, rows, _ = self.recording()
        lanes = turn_left_road()
        rows[1]["posted_limit_kmh"] = 54
        trace = [dict(progress_m=i * 0.5) for i in range(len(rows))]
        trace[0]["posted_limit_kmh"] = 36
        trace[1]["posted_limit_kmh"] = 99
        trace[2]["planner"] = {"posted_limit_kmh": 72}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "runs" / "one"
            run.mkdir(parents=True)
            (run / "grade.json").write_text('{"passed": true}', encoding="utf8")
            for name, items in (("scenes", [header, *rows]), ("trace", trace)):
                with gzip.open(run / f"{name}.jsonl.gz", "wt", encoding="utf8") as stream:
                    stream.writelines(json.dumps(item) + "\n" for item in items)
            road_map = root / "map.xodr"
            road_map.touch()
            out = root / "packed"
            fake_carla = SimpleNamespace(Map=Mock())
            with patch.dict(sys.modules, carla=fake_carla), patch.object(sim, "lanes_from_map", return_value=lanes):
                city.pack(["--runs", str(run.parent), "--out", str(out), "--map", str(road_map)])
            with np.load(out / "train-carla-one.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ego"][:4], [[5, 10, 1], [5, 15, 1], [5, 20, 1], [5, 0, 0]])

    def test_a_nudged_car_is_shown_the_way_back(self):
        header, rows, pieces = self.recording()
        left = sim.nudged(rows[10], 0.5, 0.0, 0.0)
        self.assertAlmostEqual(left["ego"][1], -0.5)                 # CARLA's smaller y is the car's left
        plain, _, _ = sim.training_samples(header, rows, pieces)
        samples, futures, indices = sim.training_samples(header, rows, pieces, nudges=2, seed=3)
        self.assertEqual(len(samples), 3 * len(plain))
        for sample, future in zip(samples, futures):
            np.testing.assert_allclose(sample["frame"].world(future)[-3:, 1], 0.0, atol=1e-3)   # ends on the line
            self.assertLess(abs(float(future[0, 1])), 0.4)                                      # no jump sideways
        sideways = [abs(float(sample["frame"].origin[1])) for sample in samples]
        self.assertGreater(max(sideways), 0.3)
        self.assertLess(max(sideways), 0.9)        # 0.7 m, plus the box centre swinging with the turn
        both, answers, _ = sim.training_samples(header, rows, pieces, stalled=1.0)
        self.assertEqual(len(both), 2 * len(plain))
        at_rest = [(sample, answer) for sample, answer in zip(both, answers) if float(sample["ego"][0]) == 0.0]
        self.assertEqual(len(at_rest), len(plain))
        for sample, answer in at_rest:
            np.testing.assert_allclose(answer[:, 1], 0.0, atol=1e-3)                 # stays on the driver's path
            np.testing.assert_allclose(answer[0, 0], 0.5 * sim.PULL_AWAY * 0.25, atol=1e-3)   # starts gently
            self.assertLessEqual(float(answer[-1, 0]), 20.0 + 1e-3)                  # never ahead of the driver
            self.assertGreater(float(answer[-1, 0]), 10.0)
        standing = [dict(row, ego=[2.0, 0.0, 0.0, 0.0, 0.0]) for row in rows]
        self.assertEqual(len(sim.training_samples(header, standing, pieces, nudges=2)[0]),
                         len(sim.training_samples(header, standing, pieces)[0]))


class SetBack(unittest.TestCase):
    """A car at rest short of where the driver stood closes up, and leaves when the driver leaves."""

    def setUp(self):
        self.pieces = scene.lane_pieces(turn_left_road())
        # CARLA terms, heading east along y = 0: the driver stands at x = 30 for 6 s, then pulls away at 2 m/s2.
        xs = [30.0] * 60 + [30.0 + 0.5 * 2.0 * (0.1 * k) ** 2 for k in range(1, 80)]
        speeds = [0.0] * 60 + [2.0 * 0.1 * k for k in range(1, 80)]
        self.rows = [dict(ego=[x, 0.0, 0.0, v, 0.0], actors=[], lights=[]) for x, v in zip(xs, speeds)]
        self.header = dict(dt=0.1, offset=[1.4, 0.0], route=[(float(x), 0.0) for x in np.arange(0.0, 120.0, 1.0)], seed=1)

    def test_route_lookup(self):
        line = sim.Route(self.header["route"])
        self.assertAlmostEqual(line.station(30.3, 0.4), 30.3, places=6)
        np.testing.assert_allclose(line.at(17.25), (17.25, 0.0, 0.0), atol=1e-6)
        self.assertTrue(line.clear(10.0, 25.0, [["vehicle", 40.0, 0.0], ["vehicle", 18.0, 4.0]]))
        self.assertFalse(line.clear(10.0, 25.0, [["vehicle", 18.0, 1.0]]))

    def test_closes_up_then_leaves_with_the_driver(self):
        plain = sim.training_samples(self.header, self.rows, self.pieces)[0]
        samples, answers, indices = sim.training_samples(self.header, self.rows, self.pieces, set_back=1.0, seed=4)
        copies = [(s, a, i) for s, a, i in zip(samples, answers, indices) if s["frame"].origin[0] < 31.3]
        self.assertEqual(len(samples) - len(plain), len(copies))
        self.assertGreater(len(copies), 40)
        for sample, answer, index in copies:
            self.assertEqual(float(sample["ego"][0]), 0.0)
            behind = 31.4 - float(sample["frame"].origin[0])               # the driver's box centre stood at 31.4
            self.assertTrue(3.0 - 1e-6 <= behind <= 16.0 + 1e-6)
            world = sample["frame"].world(answer)
            driver = np.array([self.rows[index + 5 * k]["ego"][0] + 1.4 for k in range(1, 9)])
            self.assertTrue((world[:, 0] <= driver + 1e-3).all())           # never ahead of the driver
            self.assertTrue((np.diff(world[:, 0]) >= -1e-4).all())
            np.testing.assert_allclose(world[:, 1], 0.0, atol=1e-3)
            np.testing.assert_allclose(answer[0, 0], 0.5 * sim.PULL_AWAY * 0.25, atol=1e-3)   # starts gently
            if index < 10 and behind < 12.0:                                # the driver stays: stop where it stood
                self.assertAlmostEqual(float(world[-1, 0]), 31.4, places=2)

    def test_not_into_a_car_waiting_behind(self):
        rows = [dict(row, actors=[["vehicle", 22.0, 0.0, 0.0, 0.0, 0.0, 2.3, 1.0, 0.0, 0.0]]) for row in self.rows]
        got = sim.training_samples(self.header, rows, self.pieces, set_back=1.0, seed=4)[0]
        self.assertTrue(all(float(s["frame"].origin[0]) > 31.3 for s in got))


class Conversion(unittest.TestCase):
    def test_live_reader_packs_the_simulator_limit_in_metres_per_second(self):
        lanes = turn_left_road()
        reader = sim.SceneReader.__new__(sim.SceneReader)
        reader.ego = Mock(id=1)
        reader.ego.get_transform.return_value = SimpleNamespace(location=SimpleNamespace(x=10, y=0),
                                                                 rotation=SimpleNamespace(yaw=0))
        reader.ego.get_velocity.return_value = SimpleNamespace(x=5, y=0)
        reader.ego.get_speed_limit.return_value = 54
        reader.world = SimpleNamespace(get_actors=lambda: [])
        reader.lights, reader.eyes_reach, reader.table = [], False, None
        reader.offset, reader.pieces, reader.path = (0, 0), scene.lane_pieces(lanes), lanes[1][0]
        np.testing.assert_array_equal(reader.sample()["ego"], [5, 15, 1])

    def test_a_recording_can_keep_the_whole_world_near_the_car(self):
        def body(number, kind, x, y):
            at = SimpleNamespace(location=SimpleNamespace(x=x, y=y), rotation=SimpleNamespace(yaw=0.0))
            box = SimpleNamespace(extent=SimpleNamespace(x=2.3, y=1.0), location=SimpleNamespace(x=0.0, y=0.0))
            return SimpleNamespace(id=number, type_id=kind, attributes={"number_of_wheels": 4}, bounding_box=box,
                                   parent=None, get_transform=lambda: at,
                                   get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0))

        reader = sim.SceneReader.__new__(sim.SceneReader)
        reader.ego = Mock(id=1)
        reader.ego.get_transform.return_value = SimpleNamespace(location=SimpleNamespace(x=10, y=0),
                                                                 rotation=SimpleNamespace(yaw=0))
        reader.ego.get_velocity.return_value = SimpleNamespace(x=5, y=0)
        reader.ego.get_speed_limit.return_value = 54
        ahead, aside = body(7, "vehicle.a.b", 30.0, 0.0), body(9, "vehicle.a.b", 10.0, 80.0)
        light = Mock(id=3)
        light.get_state.return_value = "TrafficLightState.Red"
        reader.world = SimpleNamespace(get_actors=lambda: [ahead, aside])
        reader.lights, reader.eyes_reach, reader.table = [(light, [(40.0, 0.0)])], True, None
        plain = reader.raw()
        self.assertEqual(sorted(plain), ["actors", "ego", "lights", "posted_limit_kmh"])
        self.assertEqual(len(plain["actors"]), 1)                   # the detector's box leaves the one 80 m aside out
        reader.record_world = True
        kept = reader.raw()
        self.assertEqual(kept["actors"], plain["actors"])
        self.assertEqual(kept["lights"], plain["lights"])
        self.assertEqual([row[0] for row in kept["world_actors"]], [7, 9])      # ids, and nobody left out
        self.assertEqual(kept["world_actors"][0][1:], plain["actors"][0])
        self.assertEqual(kept["world_lights"], [[3, "red", 40.0, 0.0]])

    def test_same_scene_described_both_ways_gives_the_same_sample(self):
        lanes = turn_left_road()
        pieces = scene.lane_pieces(lanes)
        path = np.vstack([lanes[1][0], lanes[2][0][1:]])
        # Right-handed description: ego at (30, 0.3) heading 0.05 rad, 6 m/s.
        frame = scene.Frame(30.0, 0.3, 0.05)
        agents = [("vehicle", 44.0, 6.0, 1.2, 1.0, 3.0, 4.6, 2.0),          # ahead and to the LEFT, turning north
                  ("pedestrian", 36.0, -4.0, math.pi / 2, 0.0, 1.4, 0.9, 0.9)]   # on the right, walking left
        controls = [("red", 40.0, 0.0), ("green", 52.0, 30.0)]
        expected = scene.make_sample(6.0, frame, agents, pieces, controls, scene.route_from_path(path, frame))

        # The same scene in CARLA terms: y and yaw mirrored, ego origin 1.4 m behind its box centre.
        yaw = -math.degrees(0.05)
        origin = sim.box_centre(30.0, -0.3, yaw, -1.4, 0.0)
        got_frame = sim.ego_frame(*origin, yaw, 1.4, 0.0)
        rows = [sim.agent_row("vehicle", 44.0, -6.0, -math.degrees(1.2), 1.0, -3.0, 2.3, 1.0),
                sim.agent_row("pedestrian", 36.0, 4.0, -90.0, 0.0, -1.4, 0.45, 0.45)]
        lights = [("red", 40.0, -0.0), ("green", 52.0, -30.0)]
        got = sim.build_sample(got_frame, 6.0, rows, lights, pieces, path)
        for name in scene.ARRAYS:
            np.testing.assert_allclose(got[name], expected[name], atol=1e-4, err_msg=name)
        # And the handedness itself: the car that CARLA puts at smaller y is on the planner's left.
        car = got["agents"][np.argmax(got["agents"][:, 8])]
        self.assertGreater(car[1], 0.0)
        self.assertGreater(got["route"][-1, 1], 5.0)                # the route turns left

    def test_box_centre_and_small_walkers(self):
        # Actor origin at (10, 5) facing CARLA yaw 90 (towards +y); box centre 1.5 m ahead of the origin.
        self.assertTrue(np.allclose(sim.box_centre(10.0, 5.0, 90.0, 1.5, 0.0), (10.0, 6.5)))
        self.assertTrue(np.allclose(sim.box_centre(10.0, 5.0, 0.0, 0.0, 1.0), (10.0, 6.0)))     # 1 m to its right
        row = sim.agent_row("pedestrian", 0.0, 0.0, 0.0, 0.0, 0.0, 0.18, 0.18)
        self.assertEqual(row[6:], (sim.PEDESTRIAN_BOX, sim.PEDESTRIAN_BOX))
        self.assertEqual(sim.actor_kind("walker.pedestrian.0012"), "pedestrian")
        self.assertEqual(sim.actor_kind("vehicle.bh.crossbike", 2), "cyclist")
        self.assertEqual(sim.actor_kind("vehicle.yamaha.yzf", 2), "vehicle")
        self.assertIsNone(sim.actor_kind("traffic.traffic_light"))


class Runtime(unittest.TestCase):
    def test_planner_feeds_the_onnx_width(self):
        from ado.brain.runtime import Planner

        sample = {name: np.zeros(shape, dtype) for name, (shape, dtype) in scene.ARRAYS.items()}
        sample["ego"] = scene.ego_features(7, 15)
        for width, version in ((1, scene.LEGACY_VERSION), (3, scene.VERSION)):
            with self.subTest(width=width):
                session = Mock()
                session.get_inputs.return_value = [SimpleNamespace(name="ego", shape=["batch", width])]
                session.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map={"scene": version})
                session.run.return_value = np.zeros((1, 6, scene.FUTURE_STEPS, 2)), np.zeros((1, 6))
                ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=session))
                with patch.dict(sys.modules, onnxruntime=ort):
                    planner = Planner("brain.onnx")
                _, weights = planner.plan(sample)
                feed = session.run.call_args.args[1]
                np.testing.assert_array_equal(feed["ego"], sample["ego"][None, :width])
                self.assertEqual(feed["ego"].dtype, np.float32)
                self.assertEqual(feed["agent_mask"].dtype, np.bool_)
                self.assertAlmostEqual(weights.sum(), 1)
                planner.plan(dict(sample, ego=sample["ego"][:1]))
                np.testing.assert_array_equal(session.run.call_args.args[1]["ego"], [[7, 0, 0][:width]])


class Following(unittest.TestCase):
    @staticmethod
    def plan(speed, curve=0.0, steps=scene.FUTURE_STEPS):
        along = speed * scene.FUTURE_DT * np.arange(1, steps + 1)
        return np.column_stack([along, curve * along ** 2])

    def test_steers_towards_the_path_and_matches_its_speed(self):
        steer, throttle, brake = sim.Follower().control(self.plan(8.0, curve=0.01), 8.0)       # bends left
        self.assertLess(steer, -0.005)                              # CARLA: negative steer is left
        self.assertTrue(0.10 < throttle < 0.17)                     # about what holds this car's speed
        self.assertEqual(brake, 0.0)
        self.assertGreater(sim.Follower().control(self.plan(8.0, curve=-0.01), 8.0)[0], 0.005)
        self.assertAlmostEqual(sim.Follower().control(self.plan(8.0), 8.0)[0], 0.0, places=6)
        _, throttle, brake = sim.Follower().control(self.plan(8.0), 5.0)                         # plan is faster
        self.assertGreater(throttle, 0.5)
        self.assertEqual(brake, 0.0)
        _, throttle, brake = sim.Follower().control(self.plan(3.0), 8.0)                         # plan is slower
        self.assertEqual(throttle, 0.0)
        self.assertGreater(brake, 0.5)

    def test_holds_the_brake_when_the_plan_is_to_stay(self):
        follower = sim.Follower()
        follower.control(self.plan(6.0, curve=0.01), 6.0)
        held = follower.steer
        steer, throttle, brake = follower.control(np.zeros((scene.FUTURE_STEPS, 2)), 0.1)
        self.assertEqual((throttle, brake), (0.0, 1.0))
        self.assertEqual(steer, held)                               # a plan with no length gives no direction


@unittest.skipIf(carla is None or not TOWN01.is_file(), "needs the carla module and the local Town01 OpenDRIVE file")
class TightBends(unittest.TestCase):
    def test_the_aim_point_comes_nearer_where_the_plan_turns(self):
        seconds = 0.5 * np.arange(1, 9)

        def right_turn(distance, radius=5.0, start=3.0):            # straight for 3 m, then a 5 m radius to the right
            if distance <= start:
                return [distance, 0.0]
            angle = (distance - start) / radius
            return [start + radius * np.sin(angle), -(radius - radius * np.cos(angle))]

        bend = np.array([right_turn(d) for d in 6.0 * seconds])    # taken at 6 m/s: the usual aim is 6 m ahead
        far, _, _ = sim.Follower().control(bend, 6.0)
        near, _, _ = sim.Follower(near_in_bends=True).control(bend, 6.0)
        self.assertGreater(far, near)                               # both steer right; the nearer aim turns in later
        self.assertGreater(near, 0.0)
        straight = np.column_stack([6.0 * seconds, np.zeros(8)])
        self.assertEqual(sim.Follower().control(straight, 6.0), sim.Follower(near_in_bends=True).control(straight, 6.0))
        gentle = np.column_stack([6.0 * seconds, -0.002 * (6.0 * seconds) ** 2])   # a wide curve: left as it was
        self.assertEqual(sim.Follower().control(gentle, 6.0), sim.Follower(near_in_bends=True).control(gentle, 6.0))


class SensorReach(unittest.TestCase):
    def test_only_road_users_inside_the_detectors_box_are_listed(self):
        ego = [100.0, 50.0, 90.0, 0.0, 5.0]                           # facing +y in the simulator's frame
        rows = [["vehicle", 100.0, 120.0], ["vehicle", 100.0, 135.0],                 # 70 m and 85 m ahead
                ["vehicle", 103.5, 5.0], ["vehicle", 103.5, -20.0],                   # 45 m and 70 m behind, next lane
                ["pedestrian", 150.0, 50.0], ["pedestrian", 155.0, 50.0]]             # 50 m and 55 m to the side
        kept = sim.within_reach(rows, ego, sim.EYES_REACH_E7)
        self.assertEqual(kept, [rows[0], rows[2], rows[4]])
        self.assertEqual(sim.within_reach(rows, ego, (100.0, 100.0, 100.0)), rows)
        self.assertEqual(sim.within_reach(rows, ego), rows[:5])           # the long grid: all but the one 55 m aside


class StoppingWherePlanned(unittest.TestCase):
    def test_a_plan_that_ends_at_rest_is_braked_for_by_distance(self):
        # Rolling at 1 m/s with a plan that goes 0.6 m more and stops, most of it in the second half second:
        # matching the plan's speed there (0.6 m/s) asks for little, and the car would roll on past.
        creep = np.column_stack([[0.25, 0.55, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6], np.zeros(8)])
        _, _, soft = sim.Follower(drag_by_speed=True).control(creep, 1.0)
        _, throttle, firm = sim.Follower(drag_by_speed=True, stop_where_planned=True).control(creep, 1.0)
        self.assertGreater(firm, soft + 0.02)
        self.assertEqual(throttle, 0.0)
        needed = 1.0 ** 2 / (2 * 0.6)                                # 0.83 m/s2 stops it in 0.6 m
        self.assertAlmostEqual(firm * sim.Follower.BRAKING_PER_UNIT + 0.15, needed, delta=0.25)
        cruise = np.column_stack([6.0 * 0.5 * np.arange(1, 9), np.zeros(8)])       # a plan that keeps going: unchanged
        self.assertEqual(sim.Follower(drag_by_speed=True).control(cruise, 6.0),
                         sim.Follower(drag_by_speed=True, stop_where_planned=True).control(cruise, 6.0))


class LightMemory(unittest.TestCase):
    def test_a_light_last_read_red_stays_listed_for_the_hold_and_no_longer(self):
        reader = sim.SceneReader.__new__(sim.SceneReader)            # the memory needs no simulator
        reader.hold, reader._read = 2.0, {}
        red, green = ["red", 10.0, 0.0], ["green", 40.0, 5.0]
        self.assertEqual(reader._held([red, green], 0.0), [red, green])
        self.assertEqual(reader._held([green], 1.0), [green, red])   # the red head has left view: still listed
        self.assertEqual(reader._held([], 2.0), [red, green])
        self.assertEqual(reader._held([], 2.5), [green])             # red last read at 0 s: gone after 2 s
        self.assertEqual(reader._held([["green", 10.0, 0.0]], 2.6), [["green", 10.0, 0.0], green])   # a new read wins
        self.assertEqual(reader._held([], 5.0), [])


class Town01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = carla.Map("Town01_Opt", TOWN01.read_text(encoding="utf8"))
        cls.lanes = sim.lanes_from_map(cls.map)

    def test_lanes_are_connected_centre_lines(self):
        self.assertGreater(len(self.lanes), 100)
        dead_ends = 0
        for line, exits in self.lanes.values():
            steps = np.hypot(*np.diff(line, axis=0).T)
            self.assertLess(steps.max(), scene.LANE_SPACING + 0.05)   # no gap where a lane was cut short
            dead_ends += not exits
            for other in exits:
                self.assertLess(np.hypot(*(self.lanes[other][0][0] - line[-1])), 0.5)
        self.assertLess(dead_ends, 0.1 * len(self.lanes))

    def test_a_car_on_a_town01_lane_gets_a_full_sample(self):
        pieces = scene.lane_pieces(self.lanes)
        def straight(w):
            onward = w.next(30.0)
            return (not w.is_junction and len(onward) == 1 and onward[0].road_id == w.road_id
                    and abs(onward[0].transform.rotation.yaw - w.transform.rotation.yaw) < 0.5)
        start = next(w for w in self.map.generate_waypoints(5.0) if straight(w))
        route, at = [start], start
        for _ in range(70):
            at = at.next(1.0)[0]
            route.append(at)
        path = sim.mirror([(w.transform.location.x, w.transform.location.y) for w in route])
        pose = start.transform
        frame = sim.ego_frame(pose.location.x, pose.location.y, pose.rotation.yaw)
        ahead = route[20].transform
        lead = sim.agent_row("vehicle", ahead.location.x, ahead.location.y, ahead.rotation.yaw, 0.0, 0.0, 2.3, 1.0)
        sample = sim.build_sample(frame, 7.0, [lead], [("red", ahead.location.x, ahead.location.y)], pieces, path)
        self.assertGreater(int(sample["lane_mask"].sum()), 4)
        np.testing.assert_allclose(sample["route"][0], (scene.ROUTE_SPACING, 0.0), atol=0.3)    # straight ahead
        np.testing.assert_allclose(sample["agents"][0, :4], (20.0, 0.0, 1.0, 0.0), atol=0.3)    # the lead, facing our way
        self.assertEqual(sample["controls"][0, 6], 1.0)                                          # the light is on the route
        # The ego's own lane must be among the lane pieces, running forward under the car.
        own = np.abs(sample["lanes"][sample["lane_mask"]][..., 1]).min(axis=1) < 0.3
        self.assertTrue(own.any())


if __name__ == "__main__":
    unittest.main()

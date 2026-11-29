"""The learned driver on the in-car display: a drive's rows become frames the display can play. No simulator runs here."""
import gzip
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.brain import sim
from ado.show import build, capture, screen, serve

ROOT = Path(__file__).resolve().parents[1]
OFFSET = (0.35, 0.0)
# One light with two heads over a road that runs east, and its stop line 30 m before them.
TABLE = [dict(id=7, stops=[[130.0, 50.0, 1.0, 0.0]],
              heads=[[[160.0, 49.0, 5.0], [160.0, 49.0, 6.0], [160.4, 49.0, 5.0], [160.4, 49.0, 6.0],
                      [160.0, 49.4, 5.0], [160.0, 49.4, 6.0], [160.4, 49.4, 5.0], [160.4, 49.4, 6.0]],
                     [[160.0, 52.0, 5.0], [160.0, 52.0, 6.0], [160.4, 52.0, 5.0], [160.4, 52.0, 6.0],
                      [160.0, 52.4, 5.0], [160.0, 52.4, 6.0], [160.4, 52.4, 5.0], [160.4, 52.4, 6.0]]]),
         dict(id=9, stops=[[400.0, 50.0, 1.0, 0.0]], heads=[[[430.0, 50.0, 5.0]] * 8])]


def seen_row(x=100.0):
    """CARLA terms: the car heads east at 5 m/s. A car 20 m ahead, a walker 4 m to its right, a long vehicle behind."""
    return dict(ego=[x, 50.0, 0.0, 5.0, 0.0],
                actors=[["vehicle", x + 20.0, 50.0, 0.0, 5.0, 0.0, 2.3, 0.95, 0.0, 0.0],
                        ["pedestrian", x + 6.0, 54.0, -90.0, 0.0, -1.2, 0.4, 0.4, 0.0, 0.0],
                        ["vehicle", x - 30.0, 50.0, 0.0, 5.0, 0.0, 5.5, 1.3, 0.0, 0.0]],
                lights=[["red", 130.0, 50.0]], detections=[])


def trace_row(index):
    return dict(frame=200 + index, sim_time=round(index * 0.1, 1), scenario="journey", seed=1, policy="ado-brain-eyes",
                map="Town03_Opt", speed_mps=5.0, steer=0.0, throttle=0.3, brake=0.0, progress_m=0.5 * index,
                route_length_m=300.0, collision_count=0,
                planner=dict(chosen=1, confidence=0.6, planned_travel_m=20.0, posted_limit_kmh=30.0))


HEADER = dict(seed=1, map="Town03_Opt", dt=0.1, offset=list(OFFSET), route=[[90.0 + 2 * i, 50.0] for i in range(60)])


class Tracks(unittest.TestCase):
    def test_listed_road_users_keep_their_place_heading_and_size(self):
        row = seen_row()
        rows = screen.tracks(row["actors"], [4, 5, 6], row["ego"])
        self.assertEqual([t["id"] for t in rows], [4, 5, 6])
        self.assertEqual([t["label"] for t in rows], ["car", "person", "bus"])
        self.assertEqual(rows[0]["world"], [120.0, 50.0, 0.0])
        self.assertEqual((rows[0]["x"], rows[0]["y"]), (20.0, 0.0))
        self.assertEqual((rows[1]["x"], rows[1]["y"]), (6.0, 4.0))         # y is to the car's right
        self.assertEqual(rows[0]["length"], 4.6)
        self.assertEqual(rows[1]["speed_mps"], 1.2)
        self.assertEqual(rows[0]["sources"], ["eyes"])

    def test_relative_place_follows_the_cars_heading(self):
        row = seen_row()
        row["ego"][2] = 90.0                                               # now heading south (CARLA +y)
        ahead = screen.tracks([["vehicle", 100.0, 60.0, 90.0, 0, 0, 2.0, 1.0, 0, 0]], [1], row["ego"])[0]
        self.assertAlmostEqual(ahead["x"], 10.0, places=3)
        self.assertAlmostEqual(ahead["y"], 0.0, places=3)

    def test_numbers_follow_a_road_user_from_tick_to_tick(self):
        numbering = screen.Numbering()
        first = numbering.update(seen_row(100.0)["actors"])
        second = numbering.update(seen_row(100.5)["actors"])               # everything half a metre on
        self.assertEqual(first, second)
        gone = seen_row(101.0)["actors"][1:]                               # the lead car is no longer listed
        self.assertEqual(numbering.update(gone), first[1:])
        back = numbering.update(seen_row(101.5)["actors"])                 # listed again: a new number
        self.assertNotIn(back[0], first)


class LightHeads(unittest.TestCase):
    def test_only_heads_of_a_light_the_eyes_read_are_lit(self):
        lights = screen.Lights(TABLE)
        heads = lights.signals([["red", 130.0, 50.0]], [100.0, 50.0, 0.0])
        self.assertEqual(len(heads), 2)                                    # the light 300 m off is not on screen
        self.assertEqual({h["state"] for h in heads}, {"red"})
        self.assertEqual({h["source"] for h in heads}, {"camera"})
        self.assertAlmostEqual(heads[0]["z"], 5.5)
        unread = lights.signals([], [100.0, 50.0, 0.0])
        self.assertEqual({(h["state"], h["source"]) for h in unread}, {("unknown", "map")})

    def test_a_head_is_joined_to_the_maps_post_near_it(self):
        lights = screen.Lights(TABLE, [dict(id=2000, post=[158.0, 47.0]), dict(id=2001, post=[900.0, 0.0])])
        self.assertEqual({h["map_id"] for h in lights.signals([], [100.0, 50.0, 0.0])}, {"2000"})

    def test_the_cut_out_a_lamp_reading_came_from_goes_along(self):
        lights = screen.Lights(TABLE)
        read = {(7, 1): dict(view="front", pixel_box=[600, 100, 620, 150], pixel_size=[1280, 720])}
        heads = lights.signals([["green", 130.0, 50.0]], [100.0, 50.0, 0.0], read)
        self.assertNotIn("view", heads[0])
        self.assertEqual(heads[1]["pixel_box"], [600, 100, 620, 150])


class Plans(unittest.TestCase):
    def test_a_path_to_the_planners_left_lands_on_the_cars_left_in_the_world(self):
        # Heading east in CARLA, the car's left is -y. The planner's frame has +y left.
        paths = np.array([[[5.0, 0.0], [10.0, 2.0]]])
        world = screen.plan_world(paths, [100.0, 50.0, 0.0], OFFSET)[0]
        self.assertEqual(world[0], [100.0, 50.0])
        self.assertEqual(world[2], [110.35, 48.0])

    def test_it_agrees_with_the_planners_own_frame(self):
        ego = [100.0, 50.0, 35.0]
        frame = sim.ego_frame(*ego, *OFFSET)
        paths = np.array([[[4.0, 0.5], [9.0, 1.5], [15.0, -3.0]]])
        mine = screen.plan_world(paths, ego, OFFSET)[0][1:]
        for point, (x, y) in zip(paths[0], mine):
            wx, wy = frame.world(point)
            self.assertAlmostEqual(x, wx, places=2)
            self.assertAlmostEqual(y, -wy, places=2)


class Frames(unittest.TestCase):
    def rows(self, ticks=None, plans=None):
        seen = [seen_row(100.0 + 0.5 * i) for i in range(3)]
        trace = [trace_row(i) for i in range(3)]
        return build.frames(trace, seen, HEADER, TABLE, ticks=ticks, plans=plans, run_id="a-drive",
                            map_name="NoSuchTown")

    def test_a_frame_holds_what_the_display_reads(self):
        plan = dict(paths=np.array([[[5.0, 1.0]] * 8, [[5.0, 0.0]] * 8]), confidence=np.array([0.4, 0.6]), chosen=1)
        frames = self.rows(plans=[plan] * 3)
        frame = frames[1]
        self.assertEqual(frame["perception_version"], "learned-v1")
        self.assertEqual((frame["frame"], frame["video_time"]), (201, 0.1))
        self.assertEqual(frame["observer_map"]["ego"], [100.5, 50.0, 0.0])
        self.assertEqual(frame["observer_map"]["others"], [])              # no simulator ground truth on the screen
        self.assertEqual(len(frame["tracks"]), 3)
        self.assertEqual(frame["plan_xy"][1], [105.85, 50.0])
        self.assertEqual(len(frame["learned"]["planner"]["candidates"]), 1)
        self.assertEqual(frame["learned"]["planner"]["candidates"][0]["confidence"], 0.4)
        self.assertEqual(frame["posted_limit_kmh"], 30.0)
        self.assertEqual([t["id"] for t in frame["tracks"]], [t["id"] for t in frames[0]["tracks"]])
        json.dumps(frames, allow_nan=False)

    def test_a_captured_drive_brings_its_own_numbers_plans_and_returns(self):
        tick = lambda i: dict(frame=200 + i, pose=[100.0 + 0.5 * i, 50.0, 0.4, 0, 0, 0], ids=[11, 12, 13],
                              plan=dict(paths=[[[5.0, 0.0]] * 8], confidence=[1.0], chosen=0),
                              lamps=[[7, 0, "front_optical", 600, 100, 620, 150, 1280, 720]],
                              sensors=dict(lidar_xyz=[[3.0, 1.0, 0.5]], lidar=[[3.0, 1.0]], radar=[], corner_radar={}))
        frame = self.rows(ticks=[tick(i) for i in range(3)])[2]
        self.assertEqual([t["id"] for t in frame["tracks"]], [11, 12, 13])
        self.assertEqual(frame["observer_map"]["ego_z"], 0.4)
        self.assertEqual(frame["lidar_xyz"], [[3.0, 1.0, 0.5]])
        lit = [head for head in frame["signals"] if head.get("view")]
        self.assertEqual([(head["view"], head["pixel_size"]) for head in lit], [("front", [1280, 720])])

    def test_ticks_of_another_drive_are_refused(self):
        tick = dict(frame=999, pose=[0] * 6, ids=[1, 2, 3], plan=None, lamps=[], sensors={})
        with self.assertRaises(ValueError):
            self.rows(ticks=[tick] * 3)


class Returns(unittest.TestCase):
    def test_road_surface_and_overhead_returns_are_left_out(self):
        sweep = np.array([[5.0, 0.0, -2.3, 1.0], [5.0, 1.0, -1.3, 1.0], [8.0, 0.0, 4.0, 1.0]], np.float32)
        self.assertEqual(capture.lidar_for_screen(sweep), [[5.0, 1.0, 1.0]])
        many = np.column_stack([np.linspace(1, 50, 5000), np.zeros(5000), np.full(5000, -1.0)])
        self.assertLessEqual(len(capture.lidar_for_screen(many)), capture.RETURNS)


class Server(unittest.TestCase):
    def test_requests_stay_inside_the_display_and_the_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / "a-drive"
            recording.mkdir()
            (recording / "replay.json.gz").write_bytes(gzip.compress(b"[]"))
            (recording / "entry.json").write_text(json.dumps(dict(label="A drive", path="a-drive", trial_id="a-drive")))
            (Path(folder) / "secret.txt").write_text("no")
            found = serve.recordings([folder])
            self.assertEqual(list(found), ["a-drive"])
            self.assertEqual(serve.resolve("/media/a-drive/replay.json.gz", found), recording / "replay.json.gz")
            self.assertIsNone(serve.resolve("/media/a-drive/../secret.txt", found))
            self.assertIsNone(serve.resolve("/media/a-drive/%2e%2e/secret.txt", found))
            self.assertIsNone(serve.resolve("/../README.md", found))
            self.assertEqual(serve.resolve("/", found), ROOT / "web/index.html")
            self.assertEqual(serve.catalogue(found)[0]["trial_id"], "a-drive")

    def test_recordings_are_not_written_into_the_repository(self):
        with self.assertRaises(ValueError):
            build.build(ROOT / "nowhere", ROOT / "web/media/learned")


@unittest.skipUnless(shutil.which("node"), "needs Node")
class Page(unittest.TestCase):
    def test_the_display_draws_the_eyes_list_as_listed(self):
        run = subprocess.run(["node", "--test", "tests/test_learned_drive.mjs"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()

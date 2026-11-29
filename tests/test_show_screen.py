"""The learned driver on the in-car display: a drive's rows become frames the display can play. No simulator runs here."""
import gzip
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import types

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


class FakeDriver:
    """Stands in for ado.brain.sim.Driver: the planner and the lamp reader report through the capture's hooks."""

    def observe_and_predict(self, *_, **__):
        capture.Kept.plan = dict(paths=[[[1.0, 0.0]] * 8, [[2.0, 0.0]] * 8], confidence=[0.3, 0.7], chosen=1)
        capture.Kept.lamps.append([7, 0, 5, 600, 100, 620, 150])           # camera 5 is the sharp front picture
        return 0.0, 0.3, 0.0


class Capture(unittest.TestCase):
    """The recorder that rides along on a paired drive, fed stand-in sensor readings instead of a simulator."""

    def setUp(self):
        import ado.brain.runtime as brain_runtime
        import ado.eyes.drive as drive
        import ado.eyes.runtime as eyes_runtime
        from ado.eyes import record
        self.record, self.drive = record, drive
        self.swapped = [(brain_runtime, "Planner", brain_runtime.Planner),
                        (eyes_runtime, "LampReader", eyes_runtime.LampReader), (drive, "Witness", drive.Witness)]
        self.tap = (record.Tap.latest, record.Tap.frame)

    def tearDown(self):
        for module, name, original in self.swapped:
            setattr(module, name, original)
        self.record.Tap.latest, self.record.Tap.frame = self.tap
        capture.Kept.folder = None

    def reader(self, layout):
        at = types.SimpleNamespace(location=types.SimpleNamespace(x=100.0, y=50.0, z=0.5),
                                   rotation=types.SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0))
        eyes = types.SimpleNamespace(ids=np.array([11, 12, 13]), layout=layout, mount=layout["lidars"]["top"],
                                     detector=types.SimpleNamespace(lidar="top"), detections=np.zeros((0, 9)))
        return types.SimpleNamespace(eyes=eyes, last=seen_row(), truth=dict(ego=[0] * 5, actors=[], lights=[]),
                                     ego=types.SimpleNamespace(get_transform=lambda: at), map_name="Town03_Opt",
                                     offset=OFFSET, route=HEADER["route"])

    def readings(self, layout, rng):
        got = {name: rng.integers(0, 255, (180, 320, 3), dtype=np.uint8) for name in layout["cameras"]}
        got["front"] = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        got["front_optical"] = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        got["top"] = rng.normal(0.0, 10.0, (4000, 4)).astype(np.float32)
        for name in layout["radars"]:                                       # velocity, azimuth, altitude, depth
            got[name] = np.column_stack([rng.normal(0, 1, 30), rng.normal(0, 0.3, 30), rng.normal(0, 0.05, 30),
                                         rng.uniform(2, 40, 30)]).astype(np.float32)
        return got

    def test_every_tick_keeps_pictures_returns_numbers_plan_and_lamp_cut_outs(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            capture.Kept.folder = folder / "show"
            capture.install()
            layout = dict(self.record.rig_layout(), lights=TABLE, ego=dict(offset=[0.35, 0.0, 0.7], extent=[2.4, 0.9, 0.7]))
            witness = self.drive.Witness(FakeDriver(), self.reader(layout))
            witness.seen = []
            rng = np.random.default_rng(0)
            for index in range(3):
                self.record.Tap.latest, self.record.Tap.frame = self.readings(layout, rng), 200 + index
                self.assertEqual(witness.observe_and_predict(), (0.0, 0.3, 0.0))      # the drive itself is untouched
            witness.save(folder / "scenes.jsonl.gz", seed=1)
            ticks = build.read_lines(folder / "show/ticks.jsonl.gz")
            self.assertEqual(len(ticks), 3)
            self.assertEqual(len(witness.seen), 3)                             # the eyes' own notes are still made
            tick = ticks[1]
            self.assertEqual((tick["frame"], tick["ids"], tick["plan"]["chosen"]), (201, [11, 12, 13], 1))
            self.assertEqual(tick["pose"][:3], [100.0, 50.0, 0.5])
            self.assertEqual(tick["lamps"], [[7, 0, "front_optical", 600, 100, 620, 150, 1280, 720]])
            self.assertTrue(0 < len(tick["sensors"]["lidar_xyz"]) <= capture.RETURNS)
            self.assertEqual(set(tick["sensors"]["corner_radar"]), set(layout["radars"]) - {"radar"})
            for name in capture.CAMERAS:                                       # three JPEG pictures per camera
                self.assertEqual((folder / f"show/{name}.mjpeg").read_bytes().count(b"\xff\xd8\xff"), 3, name)
            self.assertEqual(json.loads((folder / "show/layout.json").read_text())["lights"], TABLE)
            # And the build reads them back into frames.
            frames = build.frames([trace_row(i) for i in range(3)], [seen_row()] * 3, HEADER, TABLE, ticks=ticks,
                                  run_id="a-drive", map_name="NoSuchTown")
            self.assertEqual(len(frames[1]["learned"]["planner"]["candidates"]), 1)
            self.assertEqual(frames[1]["lidar_xyz"], tick["sensors"]["lidar_xyz"])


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

    def test_a_recording_built_while_it_runs_is_listed_and_a_taken_port_is_refused(self):
        import threading
        import urllib.request

        def drive(folder, name):
            (folder / name).mkdir()
            (folder / name / "replay.json.gz").write_bytes(gzip.compress(b"[]"))
            (folder / name / "entry.json").write_text(json.dumps(dict(label=name, path=name, trial_id=name)))

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            drive(folder, "first")
            server, _ = serve.start([folder], 0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                drive(folder, "second")
                with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/{serve.CATALOGUE}") as answer:
                    listed = [row["trial_id"] for row in json.load(answer)]
                self.assertIn("second", listed)
                with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/media/second/entry.json") as answer:
                    self.assertEqual(json.load(answer)["trial_id"], "second")
                with self.assertRaises(OSError):
                    serve.start([folder], server.server_port)
            finally:
                server.shutdown()
                server.server_close()

    def test_a_recording_that_is_also_published_is_listed_once(self):
        published = json.loads((ROOT / "web" / serve.CATALOGUE).read_text(encoding="utf8"))
        row = next((row for row in published if row.get("cohort") == "learned"), None)
        if row is None:
            self.skipTest("no learned drive is published in web/media")
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / row["path"]
            recording.mkdir()
            (recording / "replay.json.gz").write_bytes(gzip.compress(b"[]"))
            (recording / "entry.json").write_text(json.dumps(row))
            found = serve.recordings([folder])
            listed = [entry["path"] for entry in serve.catalogue(found)]
            self.assertEqual(listed.count(row["path"]), 1)
            self.assertEqual(serve.resolve(f"/media/{row['path']}/replay.json.gz", found), recording / "replay.json.gz")
            # Its notice exists only beside the published copy and is still answered.
            self.assertEqual(serve.resolve(f"/media/{row['path']}/NOTICE.md", found),
                             ROOT / "web/media" / row["path"] / "NOTICE.md")
            self.assertIsNone(serve.resolve(f"/media/{row['path']}/../../index.html", found))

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

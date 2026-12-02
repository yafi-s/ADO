"""The recorder a free-drive harness calls each tick, and the recording built from what it kept."""
import gzip
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ado.show import build, screen, towns
from ado.show.recorder import Recorder


def made_up_drive(folder, map_name="Town10HD_Opt", ticks=40, pictures=False):
    """Drive a made-up car along the town's longest lane, with one car ahead and a hazard half-way."""
    town = json.loads(towns.town_file(map_name).read_text(encoding="utf8"))
    lane = max(town["roads"], key=len)
    route = [[x, y] for x, y, _ in lane]
    layout = dict(lidars=dict(top=dict(x=0, y=0, z=2.3, yaw=0)), cameras={}, radars={}, lights=[],
                  ego=dict(offset=[0, 0, .76], extent=[2.4, .9, .76]))
    recorder = Recorder(folder, map_name=map_name, route=route, offset=[0.0, 0.0], layout=layout, seed=7,
                        destination="town loop", models=dict(brain="x/brain-a/brain.onnx"))
    steps = np.linspace(0, len(route) - 1.001, ticks)
    for tick, at in enumerate(steps):
        a, b = route[int(at)], route[int(at) + 1]
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        x, y = a[0] + (b[0] - a[0]) * (at % 1), a[1] + (b[1] - a[1]) * (at % 1)
        ahead = [x + 12 * math.cos(math.radians(yaw)), y + 12 * math.sin(math.radians(yaw))]
        paths = np.stack([np.column_stack([np.linspace(1, 4 + 3 * mode, 8), np.zeros(8)]) for mode in range(6)])
        recorder.tick(frame=100 + tick, sim_time=tick * .1, pose=(x, y, lane[int(at)][2] + 0.02, 0, yaw, 0), speed_mps=6.0, steer=0.0,
                      throttle=.3, brake=0.0, progress_m=float(at) * 2, limit_kmh=30,
                      actors=[["vehicle", *ahead, yaw, 5.0, 0.0, 2.3, 1.0, 0.0, 0.0]], ids=[4],
                      plan=dict(paths=paths, confidence=[.5, .2, .1, .1, .05, .05], chosen=0),
                      hazard="stalled car in lane" if ticks // 2 <= tick < ticks // 2 + 5 else None,
                      lidar=np.array([[5.0, 1.0, -1.0, 0.5], [6.0, 0.0, -2.25, 0.5]]),
                      pictures=dict(front=np.full((36, 64, 3), tick * 5 % 255, np.uint8)) if pictures else None)
    return recorder.close(outcome="complete", score=dict(distance_m=float(steps[-1]) * 2, collisions=0, red_lights=1))


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="ado-roam-"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_a_free_drive_in_another_town_builds_into_a_recording(self):
        drive, out = self.folder / "roam-check", self.folder / "built"
        summary = made_up_drive(drive)
        self.assertEqual((summary["frames"], summary["scenario"]), (40, "roam"))
        self.assertEqual([row["label"] for row in summary["hazards"]], ["stalled car in lane"])
        # Give the synthetic checkout and the recording separate locations even
        # when the test runner keeps its temporary files inside the source tree.
        project = self.folder / "source"
        features = Path("web/media/map-features/Town10HD_Opt.json")
        (project / features.parent).mkdir(parents=True)
        shutil.copyfile(build.ROOT / features, project / features)
        with patch.object(build, "ROOT", project):
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                build.build(drive, project / "recording")
            manifest = build.build(drive, out)
        self.assertTrue(manifest["roam"])
        self.assertEqual(manifest["score"]["red_lights"], 1)
        self.assertIn("Hazard", manifest["given"][-1])
        self.assertEqual([(event["id"], event["label"], event["exposed_s"]) for event in manifest["events"]],
                         [("hazard-0", "Stalled car in lane", 2.0)])
        with gzip.open(out / "replay.json.gz", "rt", encoding="utf8") as stream:
            frames = json.load(stream)
        frame = frames[20]
        self.assertEqual((frame["perception_version"], frame["phase"], frame["phase_title"], frame["posted_limit_kmh"]),
                         (screen.VERSION, "stalled car in lane", "Hazard", 30))
        self.assertEqual((frame["destination"], frame["map"], len(frame["tracks"]), frame["tracks"][0]["id"]),
                         ("town loop", "Town10HD_Opt", 1, 4))
        self.assertAlmostEqual(frame["tracks"][0]["x"], 12, places=2)
        self.assertEqual(len(frame["learned"]["planner"]["candidates"]), 5)
        self.assertEqual(frame["lidar_xyz"], [[5.0, 1.0, 1.3]])            # the road-surface return is left out
        self.assertNotIn("phase", frames[0])
        town = json.loads((out / "town.json").read_text(encoding="utf8"))
        self.assertEqual(town["producer"]["map"], "Town10HD_Opt")
        self.assertEqual(json.loads((out / "entry.json").read_text(encoding="utf8"))["map"], "Town10HD_Opt")

    def test_the_towns_the_display_can_draw(self):
        for name in ("Town03_Opt", "Town10HD_Opt", "Eixample"):
            town = json.loads(towns.town_file(name).read_text(encoding="utf8"))
            described = json.loads((towns.FEATURES / f"{name}.json").read_text(encoding="utf8"))
            self.assertEqual((town["producer"]["map"], described["map"]), (name, name))
            self.assertGreater(len(town["roads"]), 100)
            self.assertGreater(len(described["signals"]), 5)
        with self.assertRaises(FileNotFoundError):
            towns.town_file("Town99")

    def test_rows_that_do_not_line_up_are_refused(self):
        recorder = Recorder(self.folder / "bad", map_name="Town10HD_Opt", route=[[0, 0], [1, 0]], offset=[0, 0], layout={})
        with self.assertRaises(ValueError):
            recorder.tick(frame=1, sim_time=0, pose=(0, 0, 0, 0, 0, 0), speed_mps=0, steer=0, throttle=0, brake=0,
                          progress_m=0, actors=[["vehicle", 1, 1, 0, 0, 0, 2, 1]], ids=[])
        for stream in recorder.streams.values():
            stream.close()


if __name__ == "__main__":
    unittest.main()

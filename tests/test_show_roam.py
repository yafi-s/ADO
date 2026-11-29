"""The hooks that hand a free drive to the recorder, tried with a stand-in reader, world and car."""
import json
import math
import shutil
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from ado.show import build, chase, roam, towns


class Transform:
    def __init__(self, x, y, z, yaw):
        self.location = types.SimpleNamespace(x=x, y=y, z=z)
        self.rotation = types.SimpleNamespace(pitch=0, yaw=yaw, roll=0)


class World:
    frame = 10

    def get_snapshot(self):
        return types.SimpleNamespace(frame=self.frame)

    def get_settings(self):
        return types.SimpleNamespace(fixed_delta_seconds=0.1)


class StandInChase:
    missed = 0

    def picture(self, frame):
        return np.full((roam.CHASE["height"], roam.CHASE["width"], 3), 90, np.uint8)

    def close(self):
        pass


class RoamHooksTest(unittest.TestCase):
    def test_the_band_is_drawn_ahead_of_the_car_and_bends_with_the_path(self):
        straight = np.column_stack([np.linspace(2, 30, 8), np.zeros(8)])
        outline = chase.band(straight, (0.0, 0.0), roam.CHASE)
        self.assertEqual(len(outline), 2 * 8)          # the car's nose and the seven points beyond it, both edges
        self.assertTrue((outline[:, 1] > 200).all() and (outline[:, 1] < roam.CHASE["height"]).all())
        self.assertAlmostEqual(outline[:, 0].mean(), roam.CHASE["width"] / 2, delta=3)
        left = np.column_stack([np.linspace(2, 30, 8), np.linspace(0, 6, 8)])      # +y is LEFT in the planner's frame
        self.assertLess(chase.band(left, (0.0, 0.0), roam.CHASE)[:, 0].mean(), roam.CHASE["width"] / 2 - 20)
        self.assertIsNone(chase.band(np.zeros((8, 2)), (0.0, 0.0), roam.CHASE))    # standing still: nothing to draw

    def test_hazards_are_worded_plainly(self):
        rows = roam.hazard_rows([dict(kind="stalled", reached=True, passed=False, towed=True, entered_s=12.5),
                                 dict(kind="jaywalker", reached=True, passed=True, entered_s=40.0, passed_s=46.0),
                                 dict(kind="cones", reached=False, passed=False)], 60.0)
        self.assertEqual(rows[0]["label"], "stalled car in the lane (did not pass: obstacle removed after 60 s)")
        self.assertEqual((rows[1]["label"], rows[1]["result"], rows[1]["start_s"], rows[1]["end_s"]),
                         ("pedestrian steps out", "passed", 40.0, 46.0))
        self.assertEqual(rows[2]["result"], "not reached")
        self.assertNotIn("start_s", rows[2])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg makes the films")
    def test_a_drive_handed_over_tick_by_tick_builds_with_its_films(self):
        folder = Path(tempfile.mkdtemp(prefix="ado-roam-hooks-"))
        self.addCleanup(shutil.rmtree, folder, True)
        lane = max(json.loads(towns.town_file("Town10HD_Opt").read_text(encoding="utf8"))["roads"], key=len)
        layout = dict(lidars=dict(top=dict(x=0, y=0, z=2.3, yaw=0)), cameras={name: {} for name in build.CAMERAS},
                      radars={}, lights=[], ego=dict(offset=[0, 0, .7], extent=[2.4, .9, .7]))
        eyes = types.SimpleNamespace(layout=layout, mount=dict(z=2.3), ids=np.array([4]),
                                     detector=types.SimpleNamespace(lidar="top"))
        reader = types.SimpleNamespace(eyes=eyes, offset=(0.0, 0.0), readings=None)
        world, ego = World(), types.SimpleNamespace()
        ego.get_transform = lambda: ego.pose
        keeper = roam.Keeper(folder / "roam-check", dict(brain="a/brain-x/brain.onnx"), chase=False)
        keeper.on_start(dict(world=world, ego=ego, reader=reader, route=[tuple(p) for p in lane], seed=3,
                             staged=[types.SimpleNamespace(kind="stalled")], town="Town10HD_Opt"))
        keeper.chase = StandInChase()
        paths = np.stack([np.column_stack([np.linspace(1.5, 6 + 4 * mode, 8), np.zeros(8)]) for mode in range(6)])
        for tick in range(12):
            a, b = lane[tick], lane[tick + 1]
            yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            ego.pose, world.frame = Transform(a[0], a[1], a[2], yaw), 10 + tick
            reader.readings = {name: np.full((36, 64, 3), tick * 8, np.uint8) for name in build.CAMERAS}
            reader.readings["top"] = np.array([[5.0, 1.0, -1.0, 0.5]])
            keeper.on_tick(dict(tick=tick, t=tick * .1, station=tick * 2.0, paths=paths, chosen=5,
                                raw=dict(actors=[["vehicle", b[0], b[1], yaw, 0, 0, 2.3, 1.0, 0, 0]], lights=[]),
                                confidence=np.array([.1, .1, .1, .1, .1, .5]), control=(0.0, .3, 0.0), speed=5.0,
                                limit_kmh=30.0, hazard="stalled" if tick > 7 else None, collisions=0, red_lights=0,
                                world=world, ego=ego, reader=reader))
        keeper.close(dict(outcome="complete", duration_s=1.2, progress_m=22.0, collisions=0, red_light_violations=0,
                          mean_speed_kmh=18.0, traffic=dict(vehicles=45, walkers=50),
                          hazards=[dict(kind="stalled", reached=True, passed=False, towed=True, entered_s=0.8)]), 60.0)
        manifest = build.build(folder / "roam-check", folder / "built")
        self.assertEqual((manifest["ticks"], manifest["chase_film"], manifest["roam"]), (12, 12, True))
        self.assertEqual(manifest["cameras"], list(build.CAMERAS))
        self.assertEqual(manifest["score"]["distance_m"], 22.0)
        self.assertEqual([(event["label"], event["exposed_s"]) for event in manifest["events"]],
                         [("Stalled car in the lane (did not pass: obstacle removed after 60 s)", 0.8)])
        self.assertTrue((folder / "built/chase.mp4").stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()

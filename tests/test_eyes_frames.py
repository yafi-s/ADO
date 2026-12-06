"""The eyes' frames, grid and tape: what goes in must come back out the same. No simulator runs here."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.brain import scene, sim
from ado.eyes import bev, frames, label, lights, tape

try:
    import carla
except ImportError:
    carla = None

OFFSET = (0.35, 0.0)


def a_tick():
    """CARLA terms: the car heads south-east; a van ahead, a walker to the left, a cyclist behind, a cone."""
    return dict(ego=[100.0, 50.0, 35.0, 4.0, 2.8],
                actors=[["vehicle", 118.0, 64.0, 40.0, 3.0, 2.5, 2.6, 1.0, 0.1, 0.0],
                        ["pedestrian", 106.0, 45.0, -80.0, 0.2, -1.3, 0.2, 0.2, 0.0, 0.0],
                        ["cyclist", 90.0, 43.5, 30.0, 4.5, 2.6, 0.9, 0.3, 0.0, 0.0],
                        ["object", 111.0, 58.5, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.0]],
                lights=[["Red", 130.0, 70.0]])


def straight_road():
    line = np.column_stack([np.linspace(60, 160, 51), np.linspace(-22, -92, 51)])      # right-handed world
    return scene.lane_pieces({1: (scene.resample(line, 2.0), ())}), line


class Frames(unittest.TestCase):
    def test_boxes_written_back_give_the_planner_the_same_sample(self):
        raw = a_tick()
        pieces, path = straight_road()
        rows = frames.boxes(raw, OFFSET)
        again = dict(raw, actors=frames.to_actors(rows, raw["ego"], OFFSET))
        first, second = sim.pack(raw, OFFSET, pieces, path), sim.pack(again, OFFSET, pieces, path)
        self.assertEqual(int(first["agent_mask"].sum()), 4)
        np.testing.assert_allclose(second["agents"], first["agents"], atol=2e-3)
        np.testing.assert_array_equal(second["agent_mask"], first["agent_mask"])

    def test_a_box_row_reads_as_the_planner_reads_it(self):
        raw = a_tick()
        pieces, path = straight_road()
        rows, sample = frames.boxes(raw, OFFSET), sim.pack(raw, OFFSET, pieces, path)
        order = np.argsort(np.hypot(rows[:, 0], rows[:, 1]))
        agents = sample["agents"][:4]
        np.testing.assert_allclose(agents[:, 0:2], rows[order, 0:2], atol=1e-4)
        np.testing.assert_allclose(agents[:, 2], np.cos(rows[order, 2]), atol=1e-5)
        np.testing.assert_allclose(agents[:, 3], np.sin(rows[order, 2]), atol=1e-5)
        np.testing.assert_allclose(agents[:, 4:8], rows[order, 3:7], atol=1e-4)
        self.assertGreater(rows[0, 0], 15.0)                # the van is ahead
        self.assertGreater(rows[1, 1], 2.0)                 # the walker is to the LEFT: +y in the planner's frame

    def test_lidar_points_land_on_the_box_they_came_from(self):
        raw = a_tick()
        rows = frames.boxes(raw, OFFSET)
        # A return from the van's centre, as the lidar reports it: lidar at the car's origin, 2.3 m up, +y right.
        centre = sim.box_centre(*raw["actors"][0][1:4], *raw["actors"][0][8:10])
        yaw = math.radians(raw["ego"][2])
        dx, dy = centre[0] - raw["ego"][0], centre[1] - raw["ego"][1]
        seen = np.array([[dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw), -1.3, 0.5]])
        point = frames.to_ego(seen, dict(x=0.0, y=0.0, z=2.3), OFFSET)
        np.testing.assert_allclose(point[0, :2], rows[0, :2], atol=1e-4)
        self.assertAlmostEqual(float(point[0, 2]), 1.0, places=5)
        self.assertEqual(int(label.inside(point, rows, np.array([[0.0, 2.0]] * 4))[0]), 1)

    @unittest.skipIf(carla is None, "the carla module is not installed")
    def test_pose_matrix_is_the_simulators(self):
        pose = (12.0, -7.0, 0.4, 3.0, 128.0, -2.0)
        mine = frames.matrix(*pose)
        theirs = carla.Transform(carla.Location(*pose[:3]), carla.Rotation(pitch=pose[3], yaw=pose[4], roll=pose[5]))
        np.testing.assert_allclose(mine, np.asarray(theirs.get_matrix()), atol=1e-5)

    def test_a_standing_post_stays_put_when_carried_forward(self):
        post = np.array([40.0, 3.0, 1.0])                   # world
        then, now = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0), (14.0, 1.0, 0.0, 0.0, 20.0, 0.0)
        seen_then = (np.linalg.inv(frames.matrix(*then)) @ np.append(post, 1.0))[None, :3]
        seen_now = (np.linalg.inv(frames.matrix(*now)) @ np.append(post, 1.0))[None, :3]
        np.testing.assert_allclose(frames.carried(seen_then, then, now), seen_now, atol=1e-4)


class Grid(unittest.TestCase):
    def test_boxes_survive_the_grid(self):
        rows = frames.boxes(a_tick(), OFFSET)
        heat, answers, centres, judged = bev.targets(rows)
        self.assertEqual(int(centres.sum()), 4)
        back = bev.decode(heat, answers, least=0.99)
        self.assertEqual(len(back), 4)
        for row in rows:
            match = back[np.hypot(*(back[:, :2] - row[:2]).T).argmin()]
            np.testing.assert_allclose(match[:2], row[:2], atol=1e-4)
            self.assertAlmostEqual(float(scene.wrap(match[2] - row[2])), 0.0, places=4)
            np.testing.assert_allclose(match[3:8], row[3:8], atol=1e-4)

    def test_a_barely_touched_box_is_left_unjudged(self):
        rows = frames.boxes(a_tick(), OFFSET)
        heat, _, centres, judged = bev.targets(rows, care=[True, False, True, True])
        self.assertEqual(int(centres.sum()), 3)
        row, column, _, _ = bev.cell_of(rows[1, 0], rows[1, 1])
        self.assertEqual(float(judged[1, row, column]), 0.0)
        self.assertEqual(float(heat[1].max()), 0.0)
        self.assertEqual(float(judged[0].min()), 1.0)

    def test_points_fill_the_cell_they_fall_in(self):
        points = np.array([[10.1, -3.9, 0.7], [10.1, -3.9, 0.75], [10.1, -3.9, 3.0], [500.0, 0.0, 1.0]], np.float32)
        grid = bev.raster(points, past=[None, points[:1], None, None], radar=np.array([[20.0, 5.0, -4.0]]))
        self.assertEqual(grid.shape, (bev.CHANNELS, bev.ROWS, bev.COLUMNS))
        row, column = round((10.1 - bev.X_RANGE[0]) // bev.CELL), round((-3.9 - bev.Y_RANGE[0]) // bev.CELL)
        self.assertAlmostEqual(float(grid[2, row, column]), 2 / bev.FULL)          # the 0.5-0.9 m slice
        self.assertAlmostEqual(float(grid[6, row, column]), 1 / bev.FULL)          # the 2.5-4 m slice
        self.assertAlmostEqual(float(grid[7 + 2, row, column]), 1 / bev.FULL)      # two ticks back, lower slice
        self.assertAlmostEqual(float(grid[:-2].sum()), 4 / bev.FULL)
        self.assertAlmostEqual(float(grid[-1].sum()), -4.0 / bev.SPEED_UNIT)

    def test_own_body_is_dropped(self):
        points = np.array([[0.5, 0.2, 1.5], [3.5, 0.0, 0.5], [0.0, 1.6, 0.5]], np.float32)
        self.assertEqual(len(bev.off_ego(points, 2.45, 1.0)), 2)


class Lights(unittest.TestCase):
    def head(self, x, y, z):
        return np.array([[x + dx, y + dy, z + dz] for dx in (-0.15, 0.15) for dy in (-0.2, 0.2) for dz in (-0.5, 0.5)])

    def test_a_head_ahead_is_centred_and_one_to_the_right_is_right_of_centre(self):
        camera = lights.mount_matrix(1.3, 0.0, 1.65, 0.0)
        left, top, right, bottom = lights.project(self.head(31.3, 0.0, 1.65), camera, 1280, 720)
        self.assertAlmostEqual((left + right) / 2, 640, delta=1.5)
        self.assertAlmostEqual((top + bottom) / 2, 360, delta=1.5)
        self.assertAlmostEqual(bottom - top, 640 / 30 * 1.6 + 3, delta=3)
        to_the_right = lights.project(self.head(31.3, 6.0, 5.0), camera, 1280, 720)
        self.assertGreater(to_the_right[0], 640)
        self.assertLess(to_the_right[3], 360)                # and above the horizon

    def test_a_head_behind_or_cut_by_the_edge_or_tiny_is_not_used(self):
        camera = lights.mount_matrix(1.3, 0.0, 1.65, 0.0)
        self.assertIsNone(lights.project(self.head(-20.0, 0.0, 3.0), camera, 1280, 720))
        self.assertIsNone(lights.project(self.head(11.3, 10.0, 3.0), camera, 1280, 720))
        self.assertIsNone(lights.project(self.head(400.0, 0.0, 3.0), camera, 1280, 720))
        # Overhead head slightly grazing the top edge (~95% visible) stays readable; mostly clipped (<85%) is dropped.
        mild_top = lights.project(self.head(11.3, 0.0, 6.72), camera, 1280, 720)
        self.assertIsNotNone(mild_top)
        self.assertEqual(mild_top[1], 0)
        self.assertIsNone(lights.project(self.head(11.3, 0.0, 7.10), camera, 1280, 720))

    def test_a_side_camera_sees_what_is_beside_the_car(self):
        camera = lights.mount_matrix(1.3, 0.75, 1.65, 70.0)
        ahead = math.radians(70.0)
        spot = (1.3 + 20 * math.cos(ahead), 0.75 + 20 * math.sin(ahead), 1.65)
        left, top, right, bottom = lights.project(self.head(*spot), camera, 320, 180)
        self.assertAlmostEqual((left + right) / 2, 160, delta=2)

    def test_which_lights_a_camera_can_read_from_place_and_heading_alone(self):
        cameras = {"front": dict(x=1.3, y=0.0, z=1.65, yaw=0.0, width=640, height=360, hfov=90.0),
                   "left": dict(x=1.3, y=-0.75, z=1.65, yaw=-70.0, width=320, height=180, hfov=90.0)}
        ahead = dict(id=1, stops=[[20.0, 0.0, 1.0, 0.0]], heads=[self.head(55.0, 2.0, 6.1).tolist()])
        crossing = dict(id=2, stops=[[40.0, -20.0, 0.0, 1.0]], heads=[self.head(45.0, 14.0, 6.1).tolist()])
        behind = dict(id=3, stops=[[-30.0, 0.0, 1.0, 0.0]], heads=[self.head(-10.0, 2.0, 6.1).tolist()])
        table = [ahead, crossing, behind]
        seen = lights.in_view(table, 0.0, 0.0, 0.0, cameras)
        self.assertEqual(set(seen), {1})                     # the crossing street's light shows us its side
        self.assertEqual(seen[1], [(20.0, 0.0)])
        self.assertEqual(set(lights.in_view(table, 51.0, 2.0, 0.0, cameras)), set())       # right under it: above the picture
        self.assertEqual(set(lights.in_view(table, 45.0, -30.0, 90.0, cameras)), {2})      # coming up the crossing street
        self.assertEqual(set(lights.in_view(table, -130.0, 0.0, 0.0, cameras)), set())     # too far

    def test_facing(self):
        arrows = [[1.0, 0.0]]                                 # the light controls traffic heading +x
        self.assertGreater(lights.facing((50, 0, 5), (10, 0), arrows), 0.99)       # we come along +x: we see its lamps
        self.assertLess(lights.facing((50, 0, 5), (90, 0), arrows), -0.99)         # from beyond it: its back


class Tapes(unittest.TestCase):
    def test_what_is_written_is_read_back(self):
        random = np.random.default_rng(3)
        header = dict(cameras={"front": {}, "left": {}}, radars={"radar": [2, 0, 0.9, 0], "radar_front_left": [1, -1, 0.8, -45]},
                      lidars=dict(lidar=dict(x=0, y=0, z=2.3), top=dict(x=0, y=0, z=2.3)))
        with tempfile.TemporaryDirectory() as folder:
            writer = tape.Writer(folder, header)
            sweeps, echoes = [], []
            for tick in range(tape.CHUNK + 3):
                sweeps.append(dict(lidar=np.column_stack([random.uniform(-99, 99, (50 + tick, 3)), np.ones(50 + tick)]),
                                   top=random.uniform(-99, 99, (2 * tick, 3))))
                echoes.append({"radar": random.uniform(-3, 3, (tick % 4, 4)), "radar_front_left": random.uniform(-3, 3, (2, 4))})
                views = [("left", bytes([tick % 256] * 5))] if tick % 5 == 0 else []
                lamps = [(dict(light=7, head=0, camera=1, left=1, top=2, right=9, bottom=20, state=2, distance=31.5,
                               facing=0.9), b"png" + bytes([tick % 256]))] * (tick % 3)
                writer.add(dict(frame=tick, ego=[0] * 6, actors=[], lights=[]), sweeps[-1], echoes[-1], views, lamps)
            writer.close()
            self.assertEqual(sorted(p.name for p in Path(folder).glob("sweeps-*")), ["sweeps-0000.npz", "sweeps-0001.npz"])
            read = tape.Tape(folder)
            self.assertEqual(len(read), tape.CHUNK + 3)
            self.assertTrue(read.header["complete"])
            for tick in (0, 1, tape.CHUNK - 1, tape.CHUNK, tape.CHUNK + 2, 17):
                for name in ("lidar", "top"):
                    # Points come back ordered beam by beam, each within a centimetre of where it was.
                    wrote, got = sweeps[tick][name][:, :3], read.lidar(tick, name)
                    self.assertEqual(len(got), len(wrote))
                    if len(wrote):
                        gaps = np.abs(got[:, None, :] - wrote[None, :, :]).max(axis=2)
                        self.assertLess(float(gaps.min(axis=1).max()), 0.012)
                        self.assertLess(float(gaps.min(axis=0).max()), 0.012)
                for name, rows in echoes[tick].items():
                    np.testing.assert_allclose(read.radar(tick)[name], rows, atol=2e-3)
                self.assertEqual(read.views(tick), {"left": bytes([tick % 256] * 5)} if tick % 5 == 0 else {})
                found = read.lamps(tick)
                self.assertEqual(len(found), tick % 3)
                if found:
                    self.assertEqual(found[0][1], b"png" + bytes([tick % 256]))
                    self.assertEqual(found[0][0]["light"], 7)
                    self.assertAlmostEqual(found[0][0]["distance"], 31.5)
            self.assertEqual(read.truth()[5]["frame"], 5)




class GridStretchTest(unittest.TestCase):
    """The stretch of road the grid covers is a setting of the detector file, not of the code."""

    def tearDown(self):
        from ado.eyes import bev
        bev.use()

    def test_a_box_far_behind_survives_targets_and_decode_on_the_long_grid(self):
        import numpy as np
        from ado.eyes import bev
        bev.use((-100.0, 100.0), (-52.0, 52.0))
        self.assertEqual((bev.ROWS, bev.COLUMNS), (800, 416))
        box = np.array([[-69.4, 3.8, 0.02, 11.1, 0.0, 4.7, 2.0, 0.0]])
        heat, answers, _, _ = bev.targets(box)
        got = bev.decode(heat, answers)
        self.assertEqual(len(got), 1)
        np.testing.assert_allclose(got[0, :7], box[0, :7], atol=1e-3)

    def test_the_default_grid_cannot_hold_that_box_and_is_restored(self):
        import numpy as np
        from ado.eyes import bev
        bev.use((-100.0, 100.0), (-52.0, 52.0))
        bev.use()
        self.assertEqual((bev.X_RANGE, bev.ROWS, bev.COLUMNS), ((-48.0, 80.0), 512, 416))
        heat, _, _, _ = bev.targets(np.array([[-69.4, 3.8, 0.02, 11.1, 0.0, 4.7, 2.0, 0.0]]))
        self.assertEqual(float(heat.max()), 0.0)

    def test_a_grid_the_network_cannot_halve_evenly_is_refused(self):
        from ado.eyes import bev
        with self.assertRaises(ValueError):
            bev.use((-100.0, 99.0), (-52.0, 52.0))

    def test_points_far_behind_are_counted_only_on_the_long_grid(self):
        import numpy as np
        from ado.eyes import bev
        points = np.array([[-80.0, 2.0, 1.0]] * 4, np.float32)
        self.assertEqual(float(bev.raster(points).sum()), 0.0)
        bev.use((-100.0, 100.0), (-52.0, 52.0))
        self.assertGreater(float(bev.raster(points).sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

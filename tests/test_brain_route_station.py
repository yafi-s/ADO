"""Route tracking and planner input through a repeated intersection, without CARLA."""

import json
import unittest

import numpy as np

from ado.brain import sim
from ado.brain.roam import _RouteProgress


# The first leg heads east. Over 25 m later the route crosses it going north to south.
# The points are deliberately unevenly spaced to distinguish metres from waypoint counts.
CROSSING = [(-8.0, 0.0), (5.0, 0.0), (5.0, 7.0), (0.0, 7.0), (0.0, -6.0), (0.0, -100.0)]


class RouteStation(unittest.TestCase):
    def test_forward_motion_and_stops_stay_on_the_current_branch(self):
        progress = _RouteProgress(CROSSING)
        for x in np.linspace(-8.0, 0.0, 41):
            station = progress.step(x, 0.4, speed=2.0, dt=0.1)
            self.assertAlmostEqual(station, x + 8.0)
        # At this position, an unconstrained projection picks the crossing leg.
        self.assertAlmostEqual(progress.route.station(0.0, 0.4), 31.6)
        for _ in range(60):
            self.assertAlmostEqual(progress.step(0.0, 0.4, speed=0.0, dt=0.1), 8.0)
        for y in (0.39, 0.41) * 30:
            self.assertAlmostEqual(progress.step(0.0, y, speed=0.0, dt=0.1), 8.0)

    def test_route_can_reach_its_second_visit_to_the_intersection(self):
        progress = _RouteProgress(CROSSING)
        for wanted in np.arange(0.0, 34.1, 0.2):
            x, y, _ = progress.route.at(wanted)
            self.assertAlmostEqual(progress.step(x, y, speed=2.0, dt=0.1), wanted)

    def test_short_reversal_and_large_pose_jump(self):
        progress = _RouteProgress(CROSSING)
        for x in np.linspace(-8.0, 0.0, 41):
            progress.step(x, 0.0, speed=2.0, dt=0.1)
        for x in np.linspace(0.0, -1.0, 6):
            self.assertAlmostEqual(progress.step(x, 0.0, speed=2.0, dt=0.1), x + 8.0)
        progress.step(-1.0, 0.0, speed=0.0, dt=0.1)
        self.assertLess(abs(progress.step(4.0, 6.0, speed=0.0, dt=0.1) - 7.0), 0.1)

    def test_scene_reader_starts_from_the_tracked_branch_with_the_box_offset(self):
        progress = _RouteProgress(CROSSING)
        x, y, yaw = -0.55, 0.5, 0.0
        for px in np.linspace(-8.0, x, 41):
            progress.step(px, y, speed=2.0, dt=0.1)
        reader = sim.SceneReader.__new__(sim.SceneReader)
        reader.offset, reader.pieces = (0.7, 0.2), []
        reader.raw = lambda: dict(ego=(x, y, yaw, 2.0, 0.0), actors=[], lights=[])
        reader.path, origin, station = progress.planner_path(sim.mirror(CROSSING), x, y, yaw, reader.offset)
        reader.route_station = station - origin
        np.testing.assert_allclose(reader.sample()["route"][0], (3.0, 0.7), atol=1e-6)
        # Callers without a tracked station still use the box centre's nearest projection.
        reader.route_station = None
        np.testing.assert_allclose(reader.sample()["route"][0], (-0.15, 3.0), atol=1e-6)

    def test_recorded_and_live_samples_agree_with_a_nonzero_window_origin(self):
        points = [(-30.0, 1.0), (-25.0, 2.0), (-20.0, 0.0), *CROSSING]
        progress = _RouteProgress(points)
        x, y, yaw, offset = -0.55, 0.5, 0.0, (0.7, 0.2)
        wanted = progress.route.along[3] + 7.45
        for s in np.linspace(0.0, wanted, 180):
            px, py, _ = progress.route.at(s)
            progress.step(px, py, speed=2.0, dt=0.1)
        full_path = sim.mirror(points)
        local_path, origin, station = progress.planner_path(full_path, x, y, yaw, offset)
        self.assertGreater(origin, 0.0)
        raw = dict(ego=(x, y, yaw, 2.0, 0.0), actors=[], lights=[], route_station_m=station)
        live = sim.pack(raw, offset, [], local_path, route_station=station - origin)
        row = json.loads(json.dumps(raw))
        replay = sim.pack(row, offset, [], full_path)
        for key in ("ego", "route", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask"):
            np.testing.assert_array_equal(live[key], replay[key])
        np.testing.assert_allclose(replay["route"][0], (3.0, 0.7), atol=1e-6)

    def test_set_back_copy_projects_from_the_recorded_second_branch(self):
        header = dict(route=CROSSING, offset=(0.7, 0.2), dt=0.1)
        # The box is closer to the eastbound line, but the recorded car is headed south on the second leg.
        row = dict(ego=(0.4, 0.75, -90.0, 0.0, 0.0), actors=[], lights=[], route_station_m=31.95)
        rows = [row] * 41
        plain, shifted = sim.training_samples(header, rows, [], seed=3, set_back=1.0)[0]
        np.testing.assert_allclose(plain["route"][0], (3.0, 0.6), atol=1e-6)
        np.testing.assert_allclose(shifted["route"][0], (3.0, 0.2), atol=1e-6)
        self.assertGreater(-shifted["frame"].origin[1], 5.0)

    def test_shifted_copy_gets_a_new_anchor_but_speed_only_copy_keeps_it(self):
        header = dict(route=CROSSING, offset=(0.7, 0.2), dt=0.1)
        station = 31.95
        raw = dict(ego=(0.4, 0.75, -90.0, 0.0, -2.0), actors=[], lights=[], route_station_m=station)
        rows = [dict(raw, ego=(0.4, 0.75 - 0.2 * tick, -90.0, 0.0, -2.0), route_station_m=station + 0.2 * tick)
                for tick in range(41)]
        plain, stopped, shifted = sim.training_samples(header, rows, [], nudges=1, stalled=1.0)[0]
        np.testing.assert_array_equal(stopped["route"], plain["route"])
        # Transform the first resampled point back to world coordinates. It stays on the second leg and moves.
        original_at = plain["frame"].world(plain["route"][:1])[0]
        shifted_at = shifted["frame"].world(shifted["route"][:1])[0]
        self.assertAlmostEqual(shifted_at[0], 0.0, places=6)
        self.assertNotAlmostEqual(shifted_at[1], original_at[1], places=6)


if __name__ == "__main__":
    unittest.main()

"""Synthetic route parity against the scalar driving and planner geometry."""

import unittest

import numpy as np

from ado.brain import roam, scene, sim
from ado.brain.replay.routes import RouteGeometry


def crossing_route():
    # The eastbound branch crosses the later southbound branch at the origin.
    return np.array([[-20, 0], [-20, 0], [0, 0], [13, 0], [13, 0], [18, 9],
                     [0, 12], [0, 0], [0, -16], [2, -22], [2, -22]], dtype=np.float32)


class RouteGeometryTests(unittest.TestCase):
    def test_position_and_yaw_match_at_vertices_outside_and_between(self):
        points = crossing_route()
        route, scalar = RouteGeometry(points), sim.Route(points)
        np.testing.assert_array_equal(route.along, scalar.along)
        s = np.r_[scalar.along, [-8, 7, 29.4, 52, 150]].reshape(4, 4)
        xy, yaw = route.at(s)
        expected = np.array([scalar.at(value) for value in s.ravel()]).reshape(4, 4, 3)
        np.testing.assert_allclose(xy, expected[..., :2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(yaw, expected[..., 2], rtol=0, atol=1e-12)

    def test_local_projection_matches_scalar_and_keeps_crossing_branch(self):
        points = crossing_route()
        route, scalar = RouteGeometry(points), sim.Route(points)
        rng = np.random.default_rng(83)
        s = np.r_[route.along[2], route.along[7], route.along, rng.uniform(0, route.along[-1], 120)]
        xy, _ = route.at(s)
        xy[2:] += rng.uniform(-4, 4, (len(s) - 2, 2))
        reach = np.r_[200., 200., np.zeros(len(route.along)), rng.uniform(0, 37, 120)]
        expected = [scalar.station_near(*point, station, r) for point, station, r in zip(xy, s, reach)]
        actual = route.station_near(xy, s, reach)
        np.testing.assert_array_equal(actual[:2], s[:2])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        # Both projections have the same distance and station displacement.
        doubled = RouteGeometry([[0, 0], [10, 0], [0, 0]])
        np.testing.assert_array_equal(doubled.station_near([[3, 1]], [10.], [10.]), [3.])

    def test_advance_station_stopping_reversing_and_teleport(self):
        points = crossing_route()
        route = RouteGeometry(points)
        s = np.array([20., 22., float(route.along[7]), route.along[-1] - 3.0])
        before = np.zeros((4, 5))
        before[:, :2], _ = route.at(s)
        before[:, 3:5] = [[3, 0], [-3, 0], [0, -6], [0, 0]]
        after = before.copy()
        after[:, :2] += [[0., 0.], [-0.3, 0.], [0., -0.6], [125., 8.]]
        after[:, 3:5] = [[0, 0], [-2, 0], [0, -5], [0., -1.]]
        expected = []
        for old, new, station in zip(before, after, s):
            progress = roam._RouteProgress(points)
            progress.station = station
            progress._position = old[:2]
            progress._speed = np.hypot(*old[3:5])
            expected.append(progress.step(*new[:2], np.hypot(*new[3:5]), 0.1))
        np.testing.assert_allclose(route.advance_station(before, after, s), expected, rtol=0, atol=1e-12)

    def check_planner(self, points, s, yaw, offset):
        route = RouteGeometry(points)
        ego = np.zeros((len(s), 5))
        ego[:, :2], _ = route.at(s)
        ego[:, :2] += [-0.2, 0.3]
        ego[:, 2] = yaw
        result, valid = route.planner_route(ego, s, offset)
        self.assertEqual(result.dtype, np.float32)
        progress = roam._RouteProgress(points)
        mirrored = sim.mirror(points)
        for i, (pose, station, off) in enumerate(zip(ego, s, offset)):
            progress.station = station
            path, origin, centre = progress.planner_path(mirrored, *pose[:3], off)
            expected = scene.route_from_path(path, sim.ego_frame(*pose[:3], *off),
                                             route_station=max(0., centre - origin))
            self.assertEqual(valid[i], expected is not None)
            if valid[i]:
                np.testing.assert_allclose(result[i], expected.astype(np.float32), rtol=0, atol=1e-6)
            else:
                np.testing.assert_array_equal(result[i], 0)

    def test_planner_anchor_window_ends_and_duplicate_vertices(self):
        points = crossing_route()
        along = sim.Route(points).along
        self.check_planner(points, along, np.linspace(-160., 140., len(along)),
                           np.tile([1.3, -0.75], (len(along), 1)))
        # Centre lies 66 m ahead of the actor origin. Horizon samples reach past
        # the window end, at a corner on the full route. Extend the window tangent.
        points = [[0., 0.], [8., 0.], [18., 0.], [29., 0.], [75., 0.], [100., 0.], [100., 75.]]
        self.check_planner(points, [12., 17., 142.], [0., 180., 72.], [[66., 0.], [9., 0.], [2., 3.]])
        self.check_planner([[1., 1.], [1., 1.]], [0.], [27.], [[1.4, -1.7]])
        self.check_planner([[0., 0.], [0.0001, 0.]], [0.], [-5.], [[0., 0.]])


if __name__ == "__main__":
    unittest.main()

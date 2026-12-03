"""Batched replay observations against the scalar driving path, using synthetic captures."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from ado.brain import roam, scene, sim
from ado.brain.replay.data import MapPack, Scenario, ScenarioBank
from ado.brain.replay.observation import ObservationBuilder


def scenario(points, offset, scope, actors, lights, ticks=3):
    """Make one sparse file-shaped scenario with row-stable slot IDs."""
    actors = np.asarray(actors, np.float32).reshape(-1, 10)
    lights = np.asarray(lights, np.float32).reshape(-1, 3)

    def repeat(values, dtype):
        return np.repeat(values.astype(dtype)[None], ticks, axis=0)

    return Scenario(
        path=Path("synthetic.npz"), meta={"scope_actors": scope, "scope_lights": "world" if scope == "world" else "readable"},
        hazards=[], recorded={}, route_xy=np.asarray(points, np.float32), ego_offset=np.array(offset, np.float32),
        ego_half=np.array([2.4, 1.0], np.float32), ego=np.zeros((ticks, 5), np.float32),
        station=np.zeros(ticks, np.float32), limit_kmh=np.resize(np.array([35, np.nan, 0], np.float32), ticks),
        controls=np.zeros((ticks, 3), np.float32), chosen=np.zeros(ticks, np.int16), tick_ok=np.ones(ticks, bool),
        actors=repeat(actors[:, 1:], np.float32), actor_kind=repeat(actors[:, 0], np.int8),
        actor_id=repeat(np.arange(len(actors)), np.int32), lights=repeat(lights[:, 1:], np.float32),
        light_state=repeat(lights[:, 0], np.int8), light_id=repeat(np.arange(len(lights)), np.int32),
        route_signals=np.empty((0, 3), np.float32),
    )


def map_pack(pieces):
    # V2 has distinct directed pieces, so selecting the wrong version is visible.
    return MapPack(pieces, pieces[::-1, ::-1].copy(), np.zeros(2), .25, np.ones((2, 2), np.uint8),
                   np.zeros((2, 2), np.float32), np.zeros((2, 2), bool))


def reference(s, tick, ego, station, pieces):
    ego = ego.tolist()
    offset = s.ego_offset.tolist()
    progress = roam._RouteProgress(s.route_xy)
    progress.station = station
    path, origin, centre_station = progress.planner_path(sim.mirror(s.route_xy), *ego[:3], offset)
    kinds = [None, "vehicle", "pedestrian", "cyclist", "object"]
    signals = [None, "red", "yellow", "green"]
    actors = [[kinds[k], *a.tolist()] for k, a in zip(s.actor_kind[tick], s.actors[tick]) if k]
    if s.actor_scope == "world":
        actors = sim.within_reach(actors, ego)
    lights = [[signals[k], *xy.tolist()] for k, xy in zip(s.light_state[tick], s.lights[tick]) if k]
    raw = dict(ego=ego, actors=actors, lights=lights, posted_limit_kmh=float(s.limit_kmh[tick]))
    return sim.pack(raw, offset, pieces, path, route_station=max(0., centre_station - origin))


class ReplayObservation(unittest.TestCase):
    def compare(self, builder, ids, ticks, egos, stations, pieces, frames=None):
        actual = builder.pack(ids, ticks, egos, stations, frames=frames)
        self.assertEqual(set(actual), set(scene.ARRAYS))
        for i, (sid, tick) in enumerate(zip(ids, ticks)):
            expected = reference(builder.bank.scenarios[sid], tick, egos[i], stations[i], pieces)
            for name, (shape, _) in scene.ARRAYS.items():
                self.assertEqual(actual[name].dtype, expected[name].dtype)
                self.assertEqual(actual[name].shape, (len(ids), *shape))
                np.testing.assert_allclose(actual[name][i], expected[name], rtol=0., atol=1.e-4,
                                           err_msg=f"row={i}, scenario={sid}, tick={tick}, field={name}")
        return actual

    def test_mixed_routes_offsets_capacity_stable_order_and_indexed_map(self):
        rng = np.random.default_rng(731)
        x = np.arange(0., 101., 2.)
        line = np.column_stack((x, .2 * x + np.sin(x / 10)))
        # A crossing, including a duplicate point: progress identifies the return branch.
        crossing = [[-8, 0], [0, 0], [0, 0], [8, 0], [8, 8], [0, 8], [0, 0], [0, -8]]
        actors = []
        for i in range(58):
            xy = rng.uniform([-10, -4], [58, 34])
            actors.append([1 + i % 4, *xy, rng.uniform(-180, 180), *rng.normal(size=2), .25, .12, 1.1, -.33])
        actors[:4] = [[2, 2, -2, 52, 3, -.25, .1, .11, .1, 0],
                      [1, 2, -2, 52, -2, 1., 1.4, .7, .1, 0],
                      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                      [4, 1, 9, 65, 0, 0, .5, .5, 0, 0]]
        lights = [[1 + i % 3, i, i % 4] for i in range(15)] + [[0, 0, 0]]
        lights[1][1:] = lights[0][1:]
        empty = scenario(line, [.05, .9], "perceived", [], [], ticks=2)
        crowded = scenario(line, [1.3, -.42], "world", actors, lights)
        loop = scenario(crossing, [.7, .45], "perceived", actors[:7], lights[:4], ticks=6)
        bank = ScenarioBank([empty, crowded, loop])
        origins = rng.uniform(-30., 30., (170, 1, 2))
        origins[100:] += 2000
        pieces = (origins + np.arange(10)[None, :, None] * rng.normal(size=(170, 1, 2))).astype(np.float32)
        pieces[1, 0] = pieces[0, 0]    # shared and exactly tied vertices
        pack = map_pack(pieces)
        ids = np.array([1, 0, 2, 1, 2, 1, 1])
        ticks = np.array([0, 1, 5, 1, 0, 0, 2])
        egos = np.array([[0, 0, 0, 4, -1], [19, 2, 93, 2, 4], [.3, .6, -90, 0, -4],
                         [25, 7, 24, 1, -.5], [0, 0, 4, 0, 0], [0, 0, 0, 4, -1], [99, 18, 177, -3, 1]])
        stations = np.array([0., 20., 40., 26., 8., 0., 100.])
        for v2 in (False, True):
            builder = ObservationBuilder(bank, pack, pass_v2=v2)
            selected = pack.pieces_v2 if v2 else pack.pieces_v1
            actual = self.compare(builder, ids, ticks, egos, stations, selected, bank.gather(ids, ticks))
            self.assertEqual(actual["agent_mask"][0].sum(), scene.AGENTS)
            self.assertEqual(actual["control_mask"][0].sum(), scene.CONTROLS)
            self.assertEqual(actual["lane_mask"][0].sum(), scene.LANES)
            self.assertFalse(actual["agent_mask"][1].any())
            for values in actual.values():
                np.testing.assert_array_equal(values[0], values[5])

    def test_sparse_index_includes_rotated_corners_and_rejects_crossings_without_vertices(self):
        # The long piece crosses the visible window, but all its vertices lie outside.
        cross = np.repeat([[-150., 0.], [150., 0.]], scene.LANE_POINTS // 2, axis=0)
        edge = np.repeat([[80., 40.]], scene.LANE_POINTS, axis=0)
        behind = np.repeat([[-20., -40.]], scene.LANE_POINTS, axis=0)
        remote = np.broadcast_to([1800., 500.], (140, scene.LANE_POINTS, 2))
        pieces = np.concatenate(([cross, edge, behind], remote))
        pack = map_pack(pieces)
        route = [[-500., 0.], [2500., 0.]]
        s = scenario(route, [0., 0.], "world", [], [])
        bank = ScenarioBank([s])
        egos = np.array([[0., 0., 0., 0., 0.], [0., 0., 135., 0., 0.],
                         [1800., -500., 45., 0., 0.], [900., 900., -93., 0., 0.]])
        for v2 in (False, True):
            builder = ObservationBuilder(bank, pack, pass_v2=v2)
            result = self.compare(builder, np.zeros(4, int), np.zeros(4, int), egos,
                                  egos[:, 0] + 500., pack.pieces_v2 if v2 else pack.pieces_v1)
            self.assertEqual(result["lane_mask"][0].sum(), 2)
            self.assertEqual(result["lane_mask"][-1].sum(), 0)

    def test_world_reach_at_simulated_origin_perceived_scope_and_exact_boundaries(self):
        line = [[0, 0], [100, 0]]
        actors = [[1, 0, 52, 0, 0, 0, 2, 1, 0, 0],
                  [2, 0, 53, 0, 0, 0, .1, .1, 0, -3],
                  [3, 0, -54, 0, 0, 0, 1, .5, 0, 0],
                  [4, 80, 0, 90, 0, 0, 1, .5, 0, 0],
                  [4, 80.1, 0, 90, 0, 0, 1, .5, 0, 0]]
        lights = [[1, 80, 0], [2, 80.1, 0], [3, 17, 3], [1, 17, 3.01], [1, -10, 0]]
        bank = ScenarioBank([scenario(line, [0, 0], scope, actors, lights) for scope in ("world", "perceived")])
        pieces = np.zeros((0, scene.LANE_POINTS, 2))
        builder = ObservationBuilder(bank, map_pack(pieces))
        ids = np.array([0, 1, 0])
        egos = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 3, 5, 2, .5]])
        result = self.compare(builder, ids, np.array([0, 0, 1]), egos, np.zeros(3), pieces)
        np.testing.assert_array_equal(result["agent_mask"].sum(axis=1)[:2], [2, 4])
        np.testing.assert_array_equal(result["controls"][0, :4, 6], [0, 1, 0, 0])
        np.testing.assert_array_equal(result["agents"][1, 0, 6:8], np.full(2, .8, np.float32))

    def test_world_lights_list_only_the_held_colours_and_legacy_frames_use_recorded_state(self):
        lights = [[1, 5, 0], [3, 10, 0], [2, 20, 0]]
        row = scenario([[0, 0], [100, 0]], [0, 0], "world", [], lights)
        seen = np.array([[0, 1, 3], [2, 0, 0], [0, 0, 0]], np.int8)
        bank = ScenarioBank([replace(row, light_seen=seen)])
        builder = ObservationBuilder(bank, map_pack(np.empty((0, 10, 2))))
        ids, ticks = np.zeros(3, int), np.arange(3)
        frame = bank.gather(ids, ticks)
        result = builder.pack(ids, ticks, row.ego, row.station, frame)
        np.testing.assert_array_equal(result["control_mask"].sum(axis=1), [2, 1, 0])
        np.testing.assert_array_equal(result["controls"][0, :2, 0], [10., 20.])
        np.testing.assert_array_equal(result["controls"][0, :2, 2:5], [[1, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(result["controls"][1, 0, 2:5], [0, 1, 0])
        legacy = builder.pack(ids, ticks, row.ego, row.station, replace(frame, light_seen=None))
        np.testing.assert_array_equal(legacy["control_mask"].sum(axis=1), [3, 3, 3])
        np.testing.assert_array_equal(legacy["controls"][0, :3, 2:5], [[1, 0, 0], [0, 0, 1], [0, 1, 0]])

    def test_empty_input_slots_and_extend_short_route(self):
        s = scenario([[4, -3], [5, -4], [7, -6]], [-.4, 1.], "world", [], [])
        line = np.arange(20).reshape(1, 10, 2)
        builder = ObservationBuilder(ScenarioBank([s]), map_pack(line))
        self.compare(builder, [0], [2], np.array([[8., -7., 15., 1., 1.]]), [4.], line)

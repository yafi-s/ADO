"""Pack recorded actors and map geometry around each simulated vehicle pose."""

from functools import lru_cache

import numpy as np

from .. import scene, sim
from .routes import RouteGeometry


_MIRROR = np.array([1.0, -1.0])


def _box_centres(xy, cos, sin, offsets):
    result = np.empty_like(xy, dtype=np.float64)
    result[..., 0] = xy[..., 0] + offsets[..., 0] * cos - offsets[..., 1] * sin
    result[..., 1] = xy[..., 1] + offsets[..., 0] * sin + offsets[..., 1] * cos
    return result


def _route_distance(xy, route, rows):
    """Point-to-polyline distance for selected (row, slot) pairs."""
    end = route[rows].astype(np.float64)
    start = np.empty_like(end)
    start[:, 0] = 0.0
    start[:, 1:] = end[:, :-1]
    segment = end - start
    rel = xy[:, None] - start
    t = np.clip((rel * segment).sum(-1) / np.maximum((segment * segment).sum(-1), 1.e-12), 0., 1.)
    delta = xy[:, None] - (start + t[..., None] * segment)
    return np.hypot(delta[..., 0], delta[..., 1]).min(axis=1)


def _slots(order, valid, capacity):
    """Source and destination slots for selected valid entries in a padded batch."""
    order = order[:, :capacity]
    rows, dest = np.nonzero(np.take_along_axis(valid, order, axis=1))
    return rows, dest, order[rows, dest]


class _LaneIndex:
    """Index the vertices checked by pack_lanes. Candidate IDs keep map order."""

    cell_m = 48.0
    small_map = 128
    pairs_per_chunk = 4096

    def __init__(self, pieces):
        self.pieces = np.asarray(pieces, dtype=np.float64)
        self.cells = {}
        if len(pieces) > self.small_map:
            keys = np.floor(self.pieces / self.cell_m).astype(np.int64).reshape(-1, 2)
            ids = np.repeat(np.arange(len(pieces)), scene.LANE_POINTS)
            triples = np.unique(np.column_stack((keys, ids)), axis=0)
            starts = np.flatnonzero(np.any(np.diff(triples[:, :2], axis=0), axis=1)) + 1
            for group in np.split(triples, starts):
                self.cells[tuple(group[0, :2])] = group[:, 2]
        self.candidates = lru_cache(maxsize=256)(self._candidates)

    def _candidates(self, cell_x, cell_y):
        behind, ahead, side = scene.LANE_WINDOW
        radius = int(np.ceil(np.hypot(max(abs(behind), ahead), side) / self.cell_m))
        found = []
        for x in range(cell_x - radius, cell_x + radius + 1):
            for y in range(cell_y - radius, cell_y + radius + 1):
                if (x, y) in self.cells:
                    found.append(self.cells[x, y])
        return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.intp)

    def _pack_group(self, batch_rows, pieces, centre, rotation, out, mask):
        if not len(pieces):
            return
        behind, ahead, side = scene.LANE_WINDOW
        chunk = max(1, self.pairs_per_chunk // len(pieces))
        points = pieces.reshape(-1, 2)
        for first in range(0, len(batch_rows), chunk):
            group = batch_rows[first:first + chunk]
            local = ((points - centre[group, None]) @ rotation[group]).reshape(
                len(group), -1, scene.LANE_POINTS, 2)
            x, y = local[..., 0], local[..., 1]
            inside = ((x >= behind) & (x <= ahead) & (np.abs(y) <= side)).any(axis=-1)
            # Only surviving pieces need a full distance reduction.
            rows, cols = np.nonzero(inside)
            distances = np.full(inside.shape, np.inf)
            distances[rows, cols] = np.hypot(x[rows, cols], y[rows, cols]).min(axis=-1)
            rows, dst, src = _slots(np.argsort(distances, axis=1, kind="stable"), inside, scene.LANES)
            out[group[rows], dst] = local[rows, src]
            mask[group[rows], dst] = True

    def pack(self, centre, rotation, out, mask):
        if len(self.pieces) <= self.small_map:
            self._pack_group(np.arange(len(centre)), self.pieces, centre, rotation, out, mask)
            return
        tiles = np.floor(centre / self.cell_m).astype(np.int64)
        cells, inverse = np.unique(tiles, axis=0, return_inverse=True)
        for i, (x, y) in enumerate(cells):
            idx = self.candidates(x, y)
            self._pack_group(np.flatnonzero(inverse == i), self.pieces[idx], centre, rotation, out, mask)


def _pack_actors(frames, ego, centre, rotation, yaw, world, out):
    a = np.asarray(frames.actors, dtype=np.float64)
    kind = frames.actor_kind
    if not a.shape[1]:
        return
    ok = (kind != 0) & np.isfinite(a).all(axis=-1)
    if world.any():
        # sim.within_reach uses actor origins, before box offsets.
        dx = a[..., 0] - ego[:, None, 0]
        dy = a[..., 1] - ego[:, None, 1]
        cos, sin = rotation[:, 0, 0, None], rotation[:, 0, 1, None]
        along, across = dx * cos + dy * sin, -dx * sin + dy * cos
        behind, ahead, side = sim.EYES_REACH
        ok &= ~world[:, None] | ((along >= -behind) & (along <= ahead) & (np.abs(across) <= side))
    heading = np.deg2rad(a[..., 2])
    centres = _box_centres(a[..., :2], np.cos(heading), np.sin(heading), a[..., 7:9])
    xy = (centres * _MIRROR - centre[:, None]) @ rotation
    distance = np.hypot(xy[..., 0], xy[..., 1])
    ok &= distance <= scene.AGENT_RANGE
    prop_rows, prop_slots = np.nonzero(ok & (kind == 4))
    last = np.zeros_like(ok)
    if len(prop_rows):
        last[prop_rows, prop_slots] = (_route_distance(xy[prop_rows, prop_slots], out["route"], prop_rows)
                                      > scene.PROP_SIDE)
    order = np.lexsort((distance, last, ~ok), axis=1)
    rows, dst, src = _slots(order, ok, scene.AGENTS)
    packed = out["agents"]
    packed[rows, dst, :2] = xy[rows, src]
    relative_heading = yaw[rows] - heading[rows, src]
    packed[rows, dst, 2] = np.cos(relative_heading)
    packed[rows, dst, 3] = np.sin(relative_heading)
    packed[rows, dst, 4:6] = ((a[..., 3:5] * _MIRROR) @ rotation)[rows, src]
    sizes = a[rows, src, 5:7] * 2.
    selected = kind[rows, src]
    pedestrian = selected == 2
    sizes[pedestrian] = np.maximum(sizes[pedestrian], sim.PEDESTRIAN_BOX)
    packed[rows, dst, 6:8] = sizes
    known = (selected >= 1) & (selected <= 3)
    packed[rows[known], dst[known], 7 + selected[known]] = 1.
    out["agent_mask"][rows, dst] = True


def _pack_lights(frames, centre, rotation, out):
    # World captures have state and stop positions but lack camera/head geometry.
    # Both scopes pack the listed states under the planner's own range and cap.
    state = frames.light_state
    if not state.shape[1]:
        return
    xy = (frames.lights * _MIRROR - centre[:, None]) @ rotation
    distance = np.hypot(xy[..., 0], xy[..., 1])
    ok = (state >= 1) & (state <= 3) & (distance <= scene.CONTROL_RANGE)
    order = np.argsort(np.where(ok, distance, np.inf), axis=1, kind="stable")
    rows, dst, src = _slots(order, ok, scene.CONTROLS)
    points = xy[rows, src]
    packed = out["controls"]
    packed[rows, dst, :2] = points
    packed[rows, dst, 1 + state[rows, src]] = 1.
    packed[rows, dst, 6] = _route_distance(points, out["route"], rows) <= scene.ON_ROUTE_M
    out["control_mask"][rows, dst] = True


class ObservationBuilder:
    """Build the eight float32/bool planner inputs at current CARLA vehicle origins."""

    def __init__(self, bank, map_pack, *, pass_v2=False, routes=None):
        self.bank = bank
        self.lanes = _LaneIndex(map_pack.pieces_v2 if pass_v2 else map_pack.pieces_v1)
        self.offsets = np.array([s.ego_offset for s in bank.scenarios], dtype=np.float64)
        self.world = np.array([s.actor_scope == "world" for s in bank.scenarios])
        self.routes = {} if routes is None else dict(enumerate(routes))

    def pack(self, scenario_ids, ticks, ego, station, frames=None):
        scenario_ids = np.asarray(scenario_ids)
        ticks = np.asarray(ticks)
        ego = np.asarray(ego, dtype=np.float64)
        station = np.asarray(station, dtype=np.float64)
        b = len(scenario_ids)
        if scenario_ids.shape != (b,) or ticks.shape != (b,) or ego.shape != (b, 5) or station.shape != (b,):
            raise ValueError("expected row-aligned ids/ticks/station [B] and CARLA ego [B,5]")
        if frames is None:
            frames = self.bank.gather(scenario_ids, ticks)
        out = {name: np.zeros((b, *shape), bool if dtype == np.bool_ else np.float32)
               for name, (shape, dtype) in scene.ARRAYS.items()}
        if not b:
            return out
        yaw = np.deg2rad(ego[:, 2])
        cos, sin = np.cos(yaw), np.sin(yaw)
        centre = _box_centres(ego[:, :2], cos, sin, self.offsets[scenario_ids]) * _MIRROR
        rotation = np.stack((cos, sin, -sin, cos), axis=-1).reshape(b, 2, 2)
        for sid in np.unique(scenario_ids):
            if sid not in self.routes:
                self.routes[sid] = RouteGeometry(self.bank.scenarios[sid].route_xy)
            rows = np.flatnonzero(scenario_ids == sid)
            route, valid = self.routes[sid].planner_route(ego[rows], station[rows], self.offsets[sid])
            if not np.all(valid):
                raise ValueError(f"scenario {sid} has a degenerate planner path at ticks {ticks[rows[~valid]]}")
            out["route"][rows] = route
        limit = np.asarray(frames.limit_kmh, dtype=np.float64) / 3.6
        known = np.isfinite(limit) & (limit > 0.)
        out["ego"][:, 0] = np.hypot(ego[:, 3], ego[:, 4])
        out["ego"][:, 1] = np.where(known, limit, 0.)
        out["ego"][:, 2] = known
        _pack_actors(frames, ego, centre, rotation, yaw, self.world[scenario_ids], out)
        _pack_lights(frames, centre, rotation, out)
        self.lanes.pack(centre, rotation, out["lanes"], out["lane_mask"])
        return out

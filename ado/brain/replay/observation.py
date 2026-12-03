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
    end = route.astype(np.float64)
    start = np.empty_like(end)
    start[:, 0] = 0.0
    start[:, 1:] = end[:, :-1]
    sx, sy = (end - start).transpose(2, 0, 1)
    length2 = np.maximum(sx * sx + sy * sy, 1.e-12)
    sx, sy = sx[rows], sy[rows]
    x, y = start[rows, :, 0], start[rows, :, 1]
    px, py = xy[:, 0, None], xy[:, 1, None]
    t = np.clip(((px - x) * sx + (py - y) * sy) / length2[rows], 0., 1.)
    return np.hypot(px - (x + t * sx), py - (y + t * sy)).min(axis=1)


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
        self.low = self.pieces.min(axis=1)
        self.high = self.pieces.max(axis=1)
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

    def _pack_small_map(self, centre, rotation, out, mask):
        pieces = self.pieces
        behind, ahead, side = scene.LANE_WINDOW
        chunk = max(1, self.pairs_per_chunk // len(pieces))
        points = pieces.reshape(-1, 2)
        for first in range(0, len(centre), chunk):
            group = slice(first, first + chunk)
            local = ((points - centre[group, None]) @ rotation[group]).reshape(
                len(centre[group]), -1, scene.LANE_POINTS, 2)
            x, y = local[..., 0], local[..., 1]
            inside = ((x >= behind) & (x <= ahead) & (np.abs(y) <= side)).any(axis=-1)
            # Only surviving pieces need a full distance reduction.
            rows, cols = np.nonzero(inside)
            distances = np.full(inside.shape, np.inf)
            distances[rows, cols] = np.hypot(x[rows, cols], y[rows, cols]).min(axis=-1)
            rows, dst, src = _slots(np.argsort(distances, axis=1, kind="stable"), inside, scene.LANES)
            out[first + rows, dst] = local[rows, src]
            mask[first + rows, dst] = True

    def _pack_pairs(self, group, ids, centre, rotation, out, mask):
        """Cull against the window's world bounds before transforming ten vertices."""
        behind, ahead, side = scene.LANE_WINDOW
        axes = rotation[group]
        middle = centre[group] + ((ahead + behind) / 2) * axes[:, :, 0]
        # One metre of broad-phase slack preserves inclusive boundary points.
        extent = ((ahead - behind) / 2) * np.abs(axes[:, :, 0]) + side * np.abs(axes[:, :, 1]) + 1.
        low, high = middle - extent, middle + extent
        nearby = ((ids >= 0) & (self.low[:, 0][ids] <= high[:, 0, None])
                  & (self.high[:, 0][ids] >= low[:, 0, None])
                  & (self.low[:, 1][ids] <= high[:, 1, None])
                  & (self.high[:, 1][ids] >= low[:, 1, None]))
        rows, cols = np.nonzero(nearby)
        pieces = self.pieces[ids[rows, cols]]
        pieces[..., 0] -= centre[group[rows], 0, None]
        pieces[..., 1] -= centre[group[rows], 1, None]
        local = pieces @ axes[rows]
        x, y = local[..., 0], local[..., 1]
        inside = ((x >= behind) & (x <= ahead) & (np.abs(y) <= side)).any(axis=1)
        # Every piece passing the broad phase already has local coordinates.
        # Evaluate vertex distances before selection to avoid copying them twice.
        dist = np.hypot(x, y).min(axis=1)
        distances = np.full(ids.shape, np.inf)
        distances[rows, cols] = np.where(inside, dist, np.inf)
        order = np.argsort(distances, axis=1, kind="stable")[:, :scene.LANES]
        selected, dest = np.nonzero(np.isfinite(np.take_along_axis(distances, order, axis=1)))
        lookup = np.empty(ids.shape, np.intp)
        lookup[rows, cols] = np.arange(len(rows))
        out[group[selected], dest] = local[lookup[selected, order[selected, dest]]]
        mask[group[selected], dest] = True

    def pack(self, centre, rotation, out, mask):
        if not len(self.pieces):
            return
        if len(self.pieces) <= self.small_map:
            self._pack_small_map(centre, rotation, out, mask)
            return
        tiles = np.floor(centre / self.cell_m).astype(np.int64)
        cells, inverse = np.unique(tiles, axis=0, return_inverse=True)
        candidates = [self.candidates(x, y) for x, y in cells]
        # Keep the padded coarse candidates bounded even if one map cell is
        # much denser than every other cell in the same batch.
        width = max(map(len, candidates))
        if not width:
            return
        cell_chunk = max(1, self.pairs_per_chunk // width)
        for first in range(0, len(cells), cell_chunk):
            selected = candidates[first:first + cell_chunk]
            local_width = max(map(len, selected))
            if not local_width:
                continue
            pools = np.full((len(selected), local_width), -1, dtype=np.intp)
            for i, ids in enumerate(selected):
                pools[i, :len(ids)] = ids
            rows = np.flatnonzero((inverse >= first) & (inverse < first + len(selected)))
            chunk = max(1, self.pairs_per_chunk // local_width)
            for offset in range(0, len(rows), chunk):
                group = rows[offset:offset + chunk]
                self._pack_pairs(group, pools[inverse[group] - first], centre, rotation, out, mask)


def _pack_actors(frames, ego, centre, rotation, yaw, world, out):
    a = frames.actors
    kind = frames.actor_kind
    if not a.shape[1]:
        return
    # Contiguous coordinate planes keep the repeated slotwise operations short.
    ax, ay, heading_deg, vx, vy, half_length, half_width, ox, oy = np.ascontiguousarray(a.transpose(2, 0, 1), dtype=np.float64)
    ok = (kind != 0) & np.isfinite(a).all(axis=-1)
    if world.any():
        # sim.within_reach uses actor origins, before box offsets.
        dx = ax - ego[:, None, 0]
        dy = ay - ego[:, None, 1]
        cos, sin = rotation[:, 0, 0, None], rotation[:, 0, 1, None]
        along, across = dx * cos + dy * sin, -dx * sin + dy * cos
        behind, ahead, side = sim.EYES_REACH
        ok &= ~world[:, None] | ((along >= -behind) & (along <= ahead) & (np.abs(across) <= side))
    heading = np.deg2rad(heading_deg)
    c, s = np.cos(heading), np.sin(heading)
    points = np.empty((*kind.shape, 2), dtype=np.float64)
    points[..., 0] = (ax + ox * c - oy * s) - centre[:, 0, None]
    points[..., 1] = -(ay + ox * s + oy * c) - centre[:, 1, None]
    xy = points @ rotation
    distance = np.hypot(xy[..., 0], xy[..., 1])
    ok &= distance <= scene.AGENT_RANGE
    prop_rows, prop_slots = np.nonzero(ok & (kind == 4))
    if len(prop_rows):
        last = np.zeros_like(ok)
        last[prop_rows, prop_slots] = (_route_distance(xy[prop_rows, prop_slots], out["route"], prop_rows)
                                      > scene.PROP_SIDE)
        order = np.lexsort((distance, last, ~ok), axis=1)
    else:
        order = np.argsort(np.where(ok, distance, np.inf), axis=1, kind="stable")
    rows, dst, src = _slots(order, ok, scene.AGENTS)
    packed = out["agents"]
    packed[rows, dst, :2] = xy[rows, src]
    relative_heading = yaw[rows] - heading[rows, src]
    packed[rows, dst, 2] = np.cos(relative_heading)
    packed[rows, dst, 3] = np.sin(relative_heading)
    points[..., 0], points[..., 1] = vx, -vy
    packed[rows, dst, 4:6] = (points @ rotation)[rows, src]
    sizes = np.column_stack((half_length[rows, src], half_width[rows, src])) * 2.
    selected = kind[rows, src]
    pedestrian = selected == 2
    sizes[pedestrian] = np.maximum(sizes[pedestrian], sim.PEDESTRIAN_BOX)
    packed[rows, dst, 6:8] = sizes
    known = (selected >= 1) & (selected <= 3)
    packed[rows[known], dst[known], 7 + selected[known]] = 1.
    out["agent_mask"][rows, dst] = True


def _pack_lights(frames, centre, rotation, out):
    # A held colour can differ from the phase used to score a crossing.
    state = frames.light_seen if frames.light_seen is not None else frames.light_state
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

"""Batched geometry on one recorded route, measured in metres from its first vertex."""

import numpy as np

from .. import scene


class RouteGeometry:
    """CARLA world coordinates and yaw in degrees, with ground-distance stations."""

    def __init__(self, route_xy):
        self.points = np.asarray(route_xy, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) < 2:
            raise ValueError("route_xy must be an (N, 2) array with at least two vertices")
        if not np.isfinite(self.points).all():
            raise ValueError("route_xy must be finite")
        self._steps = np.diff(self.points, axis=0)
        lengths = np.hypot(*self._steps.T)
        self.along = np.concatenate(([0.0], np.cumsum(lengths)))
        self._lengths = np.diff(self.along)
        self._length_squared = (self._steps * self._steps).sum(axis=1)
        self._yaw = np.rad2deg(np.arctan2(self._steps[:, 1], self._steps[:, 0]))
        # route_from_path keeps its first vertex and drops zero-length steps.
        self._kept = np.flatnonzero(np.r_[True, self._lengths > 1e-9])
        self._kept_along = self.along[self._kept]

    def at(self, stations):
        """Return world xy and segment yaw, with the same shape prefix as stations."""
        s = np.clip(stations, 0.0, self.along[-1])
        segment = np.clip(np.searchsorted(self.along, s, side="right") - 1, 0, len(self._steps) - 1)
        xy = np.stack([np.interp(s, self.along, axis) for axis in self.points.T], axis=-1)
        return xy, self._yaw[segment]

    def station_near(self, xy, station, reach):
        """Project each world point onto its own bounded interval of the route."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        station = np.broadcast_to(np.asarray(station, dtype=np.float64), (len(xy),))
        reach = np.broadcast_to(np.asarray(reach, dtype=np.float64), (len(xy),))
        lo = np.maximum(0.0, station - reach)
        hi = np.minimum(self.along[-1], station + reach)
        if np.any(lo > hi):
            raise ValueError("station and reach must intersect the route")
        first = np.maximum(np.searchsorted(self.along, lo, side="left") - 1, 0)
        last = np.minimum(np.searchsorted(self.along, hi, side="right"), len(self._steps))
        width = (last - first).max(initial=0)
        if not width:
            return np.empty(0, dtype=np.float64)
        index = np.minimum(first[:, None] + np.arange(width), last[:, None] - 1)
        start, length = self.along[index], self._lengths[index]
        step = self._steps[index]
        relative = xy[:, None, :] - self.points[index]
        fraction = (relative * step).sum(axis=2) / np.maximum(self._length_squared[index], 1e-12)
        safe_length = np.maximum(length, 1e-9)
        fraction = np.clip(fraction, np.maximum(lo[:, None] - start, 0.0) / safe_length,
                           np.minimum(hi[:, None] - start, length) / safe_length)
        projected = start + fraction * length
        delta = fraction[..., None] * step - relative
        gap_squared = (delta * delta).sum(axis=2)
        # For equal squared distances, choose the station nearest the previous
        # station. argmin keeps the first segment when both quantities tie.
        nearest = gap_squared == gap_squared.min(axis=1, keepdims=True)
        station_gap = np.where(nearest, np.abs(projected - station[:, None]), np.inf)
        best = station_gap.argmin(axis=1)
        return projected[np.arange(len(xy)), best]

    def advance_station(self, previous_ego, new_ego, previous_station, dt=0.1):
        """Advance the actor-origin station using two [x,y,yaw_deg,vx,vy] poses."""
        before, after = (np.asarray(pose, dtype=np.float64) for pose in (previous_ego, new_ego))
        station = np.broadcast_to(np.asarray(previous_station, dtype=np.float64), (len(before),)).copy()
        moved = np.linalg.norm(after[:, :2] - before[:, :2], axis=1)
        speed = np.maximum(np.hypot(*after[:, 3:5].T), np.hypot(*before[:, 3:5].T))
        travel = np.minimum(moved, (speed + 5.0 * dt) * dt)
        active = travel > 0
        station[active] = self.station_near(after[active, :2], station[active], 1.5 * travel[active])
        return station

    def planner_route(self, ego, origin_station, ego_offset):
        """Return float32 ego-frame route points and a validity bit per row.

        The actor origin selects the local route window. The box centre supplies
        the planner frame and the distance from which to sample within the window.
        A degenerate window has zero output points and a false validity bit.
        """
        ego = np.asarray(ego, dtype=np.float64)
        station = np.broadcast_to(np.asarray(origin_station, dtype=np.float64), (len(ego),))
        offset = np.broadcast_to(np.asarray(ego_offset, dtype=np.float64), (len(ego), 2))
        yaw = np.deg2rad(ego[:, 2])
        c, s = np.cos(yaw), np.sin(yaw)
        centre = ego[:, :2] + np.stack((offset[:, 0] * c - offset[:, 1] * s,
                                        offset[:, 0] * s + offset[:, 1] * c), axis=-1)
        anchor = self.station_near(centre, station, np.maximum(1.0, 1.5 * np.hypot(*offset.T)))
        first = np.maximum(np.searchsorted(self.along, station - 4.0) - 1, 0)
        last = np.minimum(np.searchsorted(self.along, station + 80.0), len(self.points) - 1)
        valid = self.along[last] - self.along[first] >= 1e-3
        # Interpolate in absolute stations, clipped to each row's retained vertices.
        # Its first vertex is kept even when it duplicates a point before the window.
        end_index = np.searchsorted(self._kept, last, side="right") - 1
        end = np.maximum(first, self._kept[end_index])
        previous = np.maximum(first, self._kept[np.maximum(end_index - 1, 0)])
        start = np.clip(anchor, self.along[first], self.along[end])
        query = start[:, None] + scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1)
        inside = np.minimum(query, self.along[end, None])
        right = np.minimum(np.searchsorted(self._kept_along, inside), len(self._kept) - 1)
        low = np.maximum(first[:, None], self._kept[np.maximum(0, right - 1)])
        high = np.maximum(first[:, None], np.minimum(self._kept[right], end[:, None]))
        fraction = (inside - self.along[low]) / np.maximum(self.along[high] - self.along[low], 1e-9)
        world = self.points[low] + fraction[..., None] * (self.points[high] - self.points[low])
        tangent = (self.points[end] - self.points[previous]) / np.maximum(
            self.along[end] - self.along[previous], 1e-9)[:, None]
        world += (query - inside)[..., None] * tangent[:, None, :]
        dx, dy = (world - centre[:, None, :]).transpose(2, 0, 1)
        local = np.stack((dx * c[:, None] + dy * s[:, None],
                          dx * s[:, None] - dy * c[:, None]), axis=-1).astype(np.float32)
        local[~valid] = 0
        return local, valid

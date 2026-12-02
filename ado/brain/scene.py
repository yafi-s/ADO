"""Shared scene format for ADO's learned planner (the "brain").

One sample describes the world at one instant in the ego frame: metres and
radians, +x forward and +y LEFT (Waymo's convention). CARLA is left-handed
(+y right, yaw in degrees, clockwise positive seen from above), so simulator
poses go through from_carla() first. The same arrays are built from Waymo Open
Motion Dataset scenarios for training and from the simulator for driving.

Positions are the centres of object bounding boxes, as in Waymo's records
(the ego included). Anything built from the simulator must use the same point.

The ego features are current speed, posted speed limit (both in m/s), and a
flag indicating whether the posted limit is known.

NumPy only: this module runs in the simulator environment and in Colab.
"""
import math

import numpy as np

VERSION = "ado-brain-scene-v2"
LEGACY_VERSION = "ado-brain-scene-v1"

AGENTS, AGENT_FEATURES = 32, 11        # x y cos sin vx vy length width vehicle pedestrian cyclist
LANES, LANE_POINTS = 48, 10            # centreline pieces of ten points
CONTROLS, CONTROL_FEATURES = 8, 7      # x y red yellow green stop_sign on_route
ROUTE_POINTS = 20
FUTURE_STEPS, FUTURE_DT = 8, 0.5       # targets at 0.5 ... 4.0 s
EGO_HALF_LENGTH, EGO_HALF_WIDTH = 2.4, 1.0  # nominal training footprint, measured from the box centre

LANE_SPACING = 2.0                     # metres between lane points
ROUTE_SPACING = 3.0                    # route stations at 3 ... 60 m along the route
AGENT_RANGE = 80.0
LANE_WINDOW = (-20.0, 80.0, 40.0)      # behind, ahead, to either side
CONTROL_RANGE = 80.0
ON_ROUTE_M = 3.0

KINDS = ("vehicle", "pedestrian", "cyclist")
SIGNALS = ("red", "yellow", "green", "stop_sign")

ARRAYS = {  # name -> (shape per sample, storage dtype)
    "ego": ((3,), np.float32),
    "agents": ((AGENTS, AGENT_FEATURES), np.float16),
    "agent_mask": ((AGENTS,), np.bool_),
    "lanes": ((LANES, LANE_POINTS, 2), np.float16),
    "lane_mask": ((LANES,), np.bool_),
    "controls": ((CONTROLS, CONTROL_FEATURES), np.float16),
    "control_mask": ((CONTROLS,), np.bool_),
    "route": ((ROUTE_POINTS, 2), np.float16),
}
FUTURE = ((FUTURE_STEPS, 2), np.float32)


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def from_carla(x, y, yaw_deg):
    """CARLA world pose (left-handed, degrees) -> right-handed x, y, heading in radians."""
    return float(x), -float(y), -math.radians(float(yaw_deg))


class Frame:
    """Ego pose in a right-handed world frame."""

    def __init__(self, x, y, heading):
        self.origin = np.array([x, y], dtype=np.float64)
        self.heading = float(heading)
        c, s = math.cos(heading), math.sin(heading)
        self._rows = np.array([[c, s], [-s, c]])    # world vector -> ego vector

    def points(self, world):
        world = np.asarray(world, dtype=np.float64)
        return (world - self.origin) @ self._rows.T

    def vectors(self, world):
        return np.asarray(world, dtype=np.float64) @ self._rows.T

    def world(self, local):
        return np.asarray(local, dtype=np.float64) @ self._rows + self.origin


def _stations(polyline):
    polyline = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    steps = np.hypot(*np.diff(polyline, axis=0).T) if len(polyline) > 1 else np.zeros(0)
    return polyline, np.concatenate([[0.0], np.cumsum(steps)])


def resample(polyline, spacing):
    """Points every `spacing` metres along a polyline, keeping its first and last point."""
    polyline, s = _stations(polyline)
    if len(polyline) < 2 or s[-1] < 1e-6:
        return polyline[:1].copy()
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    polyline, s = polyline[keep], s[keep]
    at = np.arange(int(math.floor(s[-1] / spacing + 1e-9)) + 1) * spacing
    if s[-1] - at[-1] > 0.25 * spacing:
        at = np.append(at, s[-1])
    return np.column_stack([np.interp(at, s, polyline[:, 0]), np.interp(at, s, polyline[:, 1])])


def _nearest_vertex_distance(points, polyline):
    """For each point, distance to the closest polyline vertex."""
    delta = points[:, None, :] - polyline[None, :, :]
    return np.hypot(delta[..., 0], delta[..., 1]).min(axis=1)


def segment_distance(points, polyline):
    """For each point, distance to the closest point on the polyline's segments."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polyline = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    if len(polyline) < 2:
        return np.hypot(*(points - polyline[0]).T)
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    length2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(axis=2) / length2[None], 0.0, 1.0)
    nearest = a[None] + t[..., None] * ab[None]
    delta = points[:, None, :] - nearest
    return np.hypot(delta[..., 0], delta[..., 1]).min(axis=1)


def route_from_path(path, frame, *, route_station=None):
    """Route stations at 3 ... 60 m along `path`, measured from the ego's projection, in the ego frame.

    `path` is a world polyline that passes near the ego. Stations are by
    distance, never by time, so they say where to go and nothing about speed.
    A tracked `route_station` can supply the box centre's projection in metres
    from the first point, keeping the current branch where the route crosses itself.
    A path that ends early is extended along its last direction.
    """
    path, s = _stations(path)
    if len(path) < 2 or s[-1] < 1e-3:
        return None
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    path, s = path[keep], s[keep]
    if route_station is None:
        a, b = path[:-1], path[1:]
        ab = b - a
        t = np.clip(((frame.origin - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
        foot = a + t[:, None] * ab
        i = int(np.hypot(*(frame.origin - foot).T).argmin())
        start = s[i] + t[i] * (s[i + 1] - s[i])
    else:
        start = float(np.clip(route_station, 0.0, s[-1]))
    at = start + ROUTE_SPACING * np.arange(1, ROUTE_POINTS + 1)
    inside = np.minimum(at, s[-1])
    xy = np.column_stack([np.interp(inside, s, path[:, 0]), np.interp(inside, s, path[:, 1])])
    tangent = (path[-1] - path[-2]) / max(s[-1] - s[-2], 1e-9)
    xy += np.maximum(at - s[-1], 0.0)[:, None] * tangent
    return frame.points(xy)


def _tangent(points, index, forward=True):
    j = min(index + 1, len(points) - 1) if forward else index
    k = max(j - 1, 0)
    return math.atan2(points[j, 1] - points[k, 1], points[j, 0] - points[k, 0])


def _follow(lanes, lane_id, index, guide, guide_s, length):
    """Walk the lane graph from one lane point. At a branch follow the guide, or else go straightest."""
    points = [lanes[lane_id][0][index:]]
    walked = _stations(points[0])[1][-1]
    hops = 0
    while walked < length and hops < 40:
        current = lanes[lane_id][0]
        exits = [e for e in lanes[lane_id][1] if e in lanes and len(lanes[e][0]) > 1]
        if not exits:
            break
        chosen = None
        if guide is not None and guide_s[-1] > walked + 2.0:
            window = guide[(guide_s >= walked) & (guide_s <= walked + 15.0)]
            if len(window):
                chosen = min(exits, key=lambda e: float(_nearest_vertex_distance(window, lanes[e][0][:9]).mean()))
        if chosen is None:
            out = _tangent(current, len(current) - 1)
            chosen = min(exits, key=lambda e: abs(wrap(_tangent(lanes[e][0], 0) - out)))
        lane_id = chosen
        nxt = lanes[lane_id][0]
        if np.hypot(*(nxt[0] - points[-1][-1])) < 0.2:
            nxt = nxt[1:]
        points.append(nxt)
        walked += _stations(np.vstack([points[-2][-1:], nxt]))[1][-1]
        hops += 1
    path = np.vstack(points)
    return path if len(path) > 1 else None


def walk_route(lanes, frame, guide=None, length=66.0):
    """A world polyline along lane centres from the ego for about `length` metres, or None.

    lanes: {id: (points every ~2 m as an (N, 2) array, ids of exit lanes)}.
    guide: optional world polyline of where the car actually went (the logged
    future path). It picks the lane and the branch at junctions, standing in
    for a navigation route. It is only ever used by distance.
    """
    guide_s = None
    if guide is not None:
        guide = resample(guide, ROUTE_SPACING)
        guide, guide_s = _stations(guide)
        if guide_s[-1] < 8.0:
            guide = guide_s = None
    candidates = []
    for lane_id, (points, _) in lanes.items():
        if len(points) < 2:
            continue
        distance = np.hypot(*(points - frame.origin).T)
        i = int(distance.argmin())
        if distance[i] > 6.0:
            continue
        turn = abs(wrap(_tangent(points, i) - frame.heading))
        if turn > 0.9:
            continue
        candidates.append((float(distance[i]) + 2.0 * turn, lane_id, min(i, len(points) - 2)))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    best, best_score = None, float("inf")
    for prior, lane_id, i in candidates[:6]:
        path = _follow(lanes, lane_id, i, guide, guide_s, length)
        if path is None:
            continue
        score = prior
        if guide is not None:
            score = float(_nearest_vertex_distance(guide[guide_s <= 60.0], path).mean()) + 0.05 * prior
        if score < best_score:
            best, best_score = path, score
    return best


def _overlay_lane(first, second):
    """Union two directed centrelines if the second starts on the first and their overlap agrees."""
    delta = np.diff(first, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(lengths[:, None], 1e-9)
    along = np.clip(((second[0] - first[:-1]) * direction).sum(1), 0, lengths)
    error = np.linalg.norm(first[:-1] + along[:, None] * direction - second[0], axis=1)
    nearest = error.argmin()
    tolerance = 0.16   # m, tolerates staggered sampling of a bend while keeping separate lane centres
    if error[nearest] > tolerance:
        return None
    s = np.r_[0., lengths.cumsum()]
    _, t = _stations(second)
    start = s[nearest] + along[nearest]
    overlap = min(s[-1] - start, t[-1])
    if overlap < 1.0:
        return None
    # Compare both lines at every vertex from either sampling. Endpoints alone
    # also match some true forks that later return to the same centreline.
    knots = np.unique(np.r_[0., (s - start)[(s > start) & (s < start + overlap)],
                             t[(t > 0.) & (t < overlap)], overlap])
    a = np.column_stack([np.interp(start + knots, s, axis) for axis in first.T])
    b = np.column_stack([np.interp(knots, t, axis) for axis in second.T])
    if np.linalg.norm(a - b, axis=1).max() > tolerance:
        return None
    # Opposite or sharply departing tangents can be spatially close where the
    # common interval is short. Never transfer their suffix onto this lane.
    da, db = np.diff(a, axis=0), np.diff(b, axis=0)
    aligned = (da * db).sum(1) >= math.cos(math.radians(8)) * np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)
    if not aligned[np.diff(knots) > 0.01].all():
        return None
    return np.concatenate((first, second[t > overlap + 1e-6]))


def _union_lanes(lines):
    """Coalesce overlapping directed fragments before the local 48-token limit."""
    merged, boxes = [], []
    for line in lines:
        line = np.asarray(line, dtype=np.float64)
        if len(line) < 2:
            continue
        line_low, line_high = line.min(0) - .16, line.max(0) + .16
        index = 0
        while index < len(merged):
            other = merged[index]
            low, high = boxes[index]
            # At least one directed start must be inside the other line's bounds.
            if ((line[0] >= low).all() and (line[0] <= high).all()):
                union = _overlay_lane(other, line)
            else:
                union = None
            if union is None and (other[0] >= line_low).all() and (other[0] <= line_high).all():
                union = _overlay_lane(line, other)
            if union is None:
                index += 1
                continue
            line = union
            line_low, line_high = line.min(0) - .16, line.max(0) + .16
            merged.pop(index)
            boxes.pop(index)
            index = 0    # the newly extended line can now cover an earlier fragment
        merged.append(line)
        boxes.append((line_low, line_high))
    return merged


def lane_pieces(lanes, *, pass_v2=False):
    """Cut lanes into ten-point pieces, optionally coalescing directed overlaps before packing."""
    def chunks(lines):
        for line in lines:
            for start in range(0, len(line) - 1, LANE_POINTS - 1):
                yield line[start:start + LANE_POINTS]

    fragments = chunks(points for points, _ in lanes.values())
    if pass_v2:
        # Work on pieces: two topology paths can agree for many tokens and
        # diverge at a genuine fork. Keep the divergent tails independently.
        fragments = chunks(_union_lanes(fragments))
    pieces = []
    for piece in fragments:
        if len(piece) < LANE_POINTS:
            piece = np.vstack([piece, np.repeat(piece[-1:], LANE_POINTS - len(piece), axis=0)])
        pieces.append(piece)
    return np.stack(pieces) if pieces else np.zeros((0, LANE_POINTS, 2))


def pack_lanes(pieces, frame):
    out = np.zeros(ARRAYS["lanes"][0], np.float32)
    mask = np.zeros(LANES, bool)
    if len(pieces):
        local = frame.points(pieces.reshape(-1, 2)).reshape(-1, LANE_POINTS, 2)
        behind, ahead, side = LANE_WINDOW
        inside = ((local[..., 0] >= behind) & (local[..., 0] <= ahead) & (np.abs(local[..., 1]) <= side)).any(axis=1)
        local = local[inside]
        order = np.hypot(local[..., 0], local[..., 1]).min(axis=1).argsort(kind="stable")[:LANES]
        out[:len(order)] = local[order]
        mask[:len(order)] = True
    return out, mask


PROP_SIDE = 8.0        # m from the route beyond which a box with no kind gives up its place to anything else


def pack_agents(rows, frame, route=None):
    """rows: world (kind, x, y, heading, vx, vy, length, width). Nearest AGENTS within range.

    A kind outside KINDS (a cone, a barrier board) is kept as a box with none of the three kind flags set. Given
    the route (ego frame), such boxes further than PROP_SIDE from it are listed only after everything else: a
    cluster of street furniture beside the road once filled all the places and hid an oncoming car 70 m off.
    """
    out = np.zeros(ARRAYS["agents"][0], np.float32)
    mask = np.zeros(AGENTS, bool)
    rows = list(rows)
    if not rows:
        return out, mask
    numeric = np.array([r[1:] for r in rows], dtype=np.float64)
    kinds = np.array([KINDS.index(r[0]) if r[0] in KINDS else -1 for r in rows])
    ok = np.isfinite(numeric).all(axis=1)
    numeric, kinds = numeric[ok], kinds[ok]
    xy = frame.points(numeric[:, :2])
    distance = np.hypot(xy[:, 0], xy[:, 1])
    last = np.zeros(len(xy), bool)
    if route is not None and (kinds < 0).any():
        last = (kinds < 0) & (segment_distance(xy, np.vstack([[0.0, 0.0], np.asarray(route, dtype=np.float64)])) > PROP_SIDE)
    order = np.lexsort((distance, last))
    order = order[distance[order] <= AGENT_RANGE][:AGENTS]
    n = len(order)
    heading = numeric[order, 2] - frame.heading
    out[:n, 0:2] = xy[order]
    out[:n, 2], out[:n, 3] = np.cos(heading), np.sin(heading)
    out[:n, 4:6] = frame.vectors(numeric[order, 3:5])
    out[:n, 6:8] = numeric[order, 5:7]
    known = kinds[order] >= 0
    out[np.arange(n)[known], 8 + kinds[order][known]] = 1.0
    mask[:n] = True
    return out, mask


def pack_controls(items, frame, route):
    """items: world (signal name, x, y). route: (ROUTE_POINTS, 2) in the ego frame."""
    out = np.zeros(ARRAYS["controls"][0], np.float32)
    mask = np.zeros(CONTROLS, bool)
    items = [i for i in items if i[0] in SIGNALS and math.isfinite(i[1]) and math.isfinite(i[2])]
    if not items:
        return out, mask
    xy = frame.points(np.array([i[1:3] for i in items], dtype=np.float64))
    kinds = np.array([SIGNALS.index(i[0]) for i in items])
    distance = np.hypot(xy[:, 0], xy[:, 1])
    order = distance.argsort(kind="stable")
    order = order[distance[order] <= CONTROL_RANGE][:CONTROLS]
    n = len(order)
    out[:n, 0:2] = xy[order]
    out[np.arange(n), 2 + kinds[order]] = 1.0
    out[:n, 6] = segment_distance(xy[order], np.vstack([[0.0, 0.0], route])) <= ON_ROUTE_M
    mask[:n] = True
    return out, mask


def ego_features(speed, limit_mps=None):
    """Pack current speed, posted limit and its availability flag as float32."""
    known = limit_mps is not None and math.isfinite(limit_mps) and limit_mps > 0
    return np.array([speed, limit_mps if known else 0.0, float(known)], np.float32)


def upgrade_ego(values):
    """Expand v1 ego arrays with an unknown limit."""
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] == 1:
        return np.concatenate([values, np.zeros((*values.shape[:-1], 2), np.float32)], axis=-1)
    return values


def make_sample(speed, frame, agents, pieces, controls, route, limit_mps=None):
    """Assemble one model input. `route` is already in the ego frame."""
    route = np.asarray(route, dtype=np.float32).reshape(ROUTE_POINTS, 2)
    sample = {"ego": ego_features(speed, limit_mps), "route": route}
    sample["agents"], sample["agent_mask"] = pack_agents(agents, frame, route)
    sample["lanes"], sample["lane_mask"] = pack_lanes(pieces, frame)
    sample["controls"], sample["control_mask"] = pack_controls(controls, frame, route)
    return sample


def stack(samples, futures=None):
    """Stack samples into storage arrays (float16 for the large inputs)."""
    out = {name: np.stack([s[name] for s in samples]).astype(dtype) for name, (_, dtype) in ARRAYS.items()}
    if futures is not None:
        out["future"] = np.stack(futures).astype(FUTURE[1])
    return out

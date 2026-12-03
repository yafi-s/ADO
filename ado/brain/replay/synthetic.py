"""Deterministic, simulator-free fixtures for exercising the replay format.

These are scripted drives on two invented roads. The scalar simulator follower
and the fitted replay response produce the logged ego motion. Traffic is
scripted independently of ego. Perceived actors use the recorder's detector
reach. A camera with a scripted aperture can briefly hold a previous color.
"""

from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from .. import scene, sim
from .data import DT, seed_split
from .dynamics import load_response


IDLE_TICKS = 20
EGO_OFFSET = (0.32, -0.14)
EGO_HALF = (2.446, 0.918)
CELL = 0.25
LANE_WIDTH = 3.6
JUNCTION_X = 54.0
FIRST_STOP_X = 11.0
ROAD_START, ROAD_END = -40.0, 250.0
SECONDS = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)


@dataclass(frozen=True)
class _Road:
    y: float
    amplitude: float

    def centre(self, x):
        return self.y + self.amplitude * np.sin((x + 9.0) / 21.0)

    def heading(self, x):
        return np.arctan(self.amplitude / 21.0 * np.cos((x + 9.0) / 21.0))

    def point(self, x, lateral=0.0):
        yaw = self.heading(x)
        return np.stack((x - lateral * np.sin(yaw), self.centre(x) + lateral * np.cos(yaw)), axis=-1)

    def cross(self, along, lateral=0.0):
        """Cross street coordinates relative to the junction, heading to CARLA +y."""
        yaw = self.heading(JUNCTION_X)
        tangent = np.array([np.cos(yaw), np.sin(yaw)])
        normal = np.array([-tangent[1], tangent[0]])
        return self.point(JUNCTION_X) + np.asarray(along)[..., None] * normal + lateral * tangent


ROADS = (_Road(-38.0, 0.0), _Road(34.0, 10.0))


def _route_line(road, lateral=0.0):
    x = np.arange(ROAD_START, ROAD_END + CELL / 2.0, CELL)
    return scene.resample(road.point(x, lateral), scene.LANE_SPACING)


def _lane_graph():
    lanes = {}
    for number, road in enumerate(ROADS):
        for side in (-1, 0, 1):
            line = _route_line(road, side * LANE_WIDTH)
            if side < 0:
                line = line[::-1]
            for start in range(0, len(line) - 1, 27):
                # 18 m of shared centreline between adjacent topology pieces.
                exits = ((number, side, start + 27),) if start + 28 < len(line) else ()
                lanes[number, side, start] = (sim.mirror(line[start:start + 37]), exits)

        for side in (-1, 1):
            across = road.cross(np.linspace(-18.0, 18.0, 145), side * LANE_WIDTH * 0.5)
            if side > 0:
                across = across[::-1]
            lanes[number, "cross", side] = (sim.mirror(scene.resample(across, scene.LANE_SPACING)), ())

        # A right turn from the adjacent travel lane to the perpendicular road.
        right = _route_line(road, LANE_WIDTH)
        index = int(np.argmin(np.hypot(*(right - road.point(JUNCTION_X - 6.0, LANE_WIDTH)).T)))
        start = right[index]
        end = road.cross(11.0, -LANE_WIDTH * 0.5)
        corner = road.cross(LANE_WIDTH, -LANE_WIDTH * 0.5)
        u = np.linspace(0.0, 1.0, 49)[:, None]
        curve = (1.0 - u)**2 * start + 2.0 * (1.0 - u) * u * corner + u**2 * end
        connector = scene.resample(curve, scene.LANE_SPACING)
        approach = (number, "turn-in")
        turn = (number, "turn")
        lanes[approach] = (sim.mirror(right[max(index - 18, 0):index + 1]), (turn,))
        lanes[turn] = (sim.mirror(connector), ((number, "cross", -1),))
    return lanes


def _write_map(path):
    lanes = _lane_graph()
    origin = np.array([-48.0, -66.0], np.float32)
    x = origin[0] + (np.arange(1224) + 0.5) * CELL
    y = origin[1] + (np.arange(552) + 0.5) * CELL
    x, y = np.meshgrid(x, y, sparse=True)
    lane_type = np.zeros((y.size, x.size), np.uint8)
    lane_yaw = np.full(lane_type.shape, np.nan, np.float32)
    junction = np.zeros_like(lane_type, dtype=bool)
    half_road = 1.5 * LANE_WIDTH
    road_length = (x >= ROAD_START) & (x <= ROAD_END)

    for road in ROADS:
        yaw = road.heading(x)
        side = (y - road.centre(x)) * np.cos(yaw)
        distance = np.abs(side)
        driving = road_length & (distance < half_road)
        sidewalk = road_length & (distance >= half_road) & (distance < half_road + 2.0)
        verge = road_length & (distance >= half_road + 2.0) & (distance < half_road + 3.25)
        lane_type[verge], lane_type[sidewalk], lane_type[driving] = 3, 2, 1
        direction = np.rad2deg(yaw) + np.where(side < -0.5 * LANE_WIDTH, 180.0, 0.0)
        lane_yaw[driving] = direction[driving]

        jx, jy = road.point(JUNCTION_X)
        heading = road.heading(JUNCTION_X)
        across = -(x - jx) * np.sin(heading) + (y - jy) * np.cos(heading)
        along = (x - jx) * np.cos(heading) + (y - jy) * np.sin(heading)
        # Keep the main-road tangent in overlap cells; mark junctions separately.
        intersection = (np.abs(across) < half_road + 1.0) & (np.abs(along) < LANE_WIDTH + 1.0)
        junction |= intersection
        cross_range = np.abs(across) < 18.0
        cross_driving = cross_range & (np.abs(along) < LANE_WIDTH) & ~driving
        cross_sidewalk = cross_range & (np.abs(along) >= LANE_WIDTH) & (np.abs(along) < LANE_WIDTH + 2.0)
        lane_type[cross_sidewalk & ~driving] = 2
        lane_type[cross_driving] = 1
        cross_yaw = np.rad2deg(heading) + np.where(along <= 0.0, 90.0, -90.0)
        lane_yaw[cross_driving] = cross_yaw[cross_driving]

    np.savez_compressed(path, pieces_v1=scene.lane_pieces(lanes).astype(np.float32),
                        pieces_v2=scene.lane_pieces(lanes, pass_v2=True).astype(np.float32),
                        origin=origin, cell=np.float32(CELL), lane_type=lane_type,
                        lane_yaw_deg=lane_yaw, junction=junction)


def _settings(seed, ticks):
    seed_split(seed)
    if isinstance(ticks, (bool, np.bool_)) or not isinstance(ticks, Integral) or ticks < 1:
        raise ValueError("ticks must be a positive integer")
    return ROADS[(seed - 1) % len(ROADS)], np.random.default_rng(seed).uniform(-0.8, 0.8)


def _primary_signal(tick):
    if tick < 35 or tick >= 60:
        return 3
    return 2 if tick < 39 else 1


def _make_trajectory(road, speed, ticks, response):
    route_xy = _route_line(road).astype(np.float32)
    route = sim.Route(route_xy)
    stop = route.station(*road.point(FIRST_STOP_X))
    signal_stop = np.array(route.at(stop)[:2])
    second = route.station(*road.point(JUNCTION_X - 6.0))
    route_signals = np.array([[stop, *signal_stop], [second, *route.at(second)[:2]]], np.float32)
    right_handed = sim.mirror(route_xy)
    offset = np.array(EGO_OFFSET, np.float32)
    start = route.station(*road.point(0.0))
    x, y, yaw = route.at(start)
    x, y = sim.box_centre(x, y, yaw, *-offset)
    # Start at the exact stored coordinate so a replay seeded from disk uses it too.
    ego = np.empty((ticks + 1, 5))
    ego[0] = np.array([x, y, yaw, 0.0, 0.0], np.float32)
    controls = np.empty((ticks, 3))
    station = np.empty(ticks)
    paths = np.zeros((ticks, scene.FUTURE_STEPS, 2))
    follower = sim.Follower(dt=DT, drag_by_speed=True, near_in_bends=True, stop_where_planned=True)
    state = response.initial_state(1)
    for tick in range(ticks):
        x, y, yaw, vx, vy = ego[tick]
        station[tick] = route.station(x, y)
        if tick >= IDLE_TICKS:
            centre = sim.box_centre(x, y, yaw, *offset)
            centre_station = route.station(*centre)
            end = route.along[-1] - 4.0
            if _primary_signal(tick) != 3:
                end = stop - EGO_HALF[0] - 1.0
            if end > centre_station + 0.1:
                reached = np.minimum(centre_station + SECONDS * speed, end)
                path = np.column_stack([np.interp(reached, route.along, axis) for axis in right_handed.T])
                paths[tick] = sim.ego_frame(x, y, yaw, *offset).points(path)

        controls[tick] = follower.control(paths[tick], float(np.hypot(vx, vy)))
        advanced, state = response.step(ego[tick:tick + 1], controls[tick:tick + 1], state, dt=DT)
        ego[tick + 1] = advanced[0]

    return route_xy, route_signals, ego[:-1], station, controls, paths


def recorded_paths(seed, ticks=96, *, response=None):
    """Return (T, 8, 2) scripted, right-handed body-centre paths for fixture checks.

    The driver begins moving from a fresh follower at tick 20. The next 20
    recorded frames can warm up a fresh follower before release at tick 40.
    A finite window begun later may lose the integral carry from earlier ticks.
    """
    road, variation = _settings(seed, ticks)
    return _make_trajectory(road, 6.8 + variation, ticks, load_response(response))[-1]


def _traffic(road, tick, variation, hazard_x, tow_tick):
    t = tick * DT
    rows, kinds, ids = [], [], []

    def add(kind, actor_id, position, yaw, velocity, half, offset):
        rows.append([*position, np.rad2deg(yaw), *velocity, *half, *offset])
        kinds.append(kind)
        ids.append(actor_id)

    def along(kind, actor_id, x, lateral, speed, half, offset=(0.0, 0.0), turn=0.0):
        yaw = road.heading(x)
        velocity = speed * np.array([np.cos(yaw), np.sin(yaw)])
        if speed < 0.0:
            yaw += np.pi
        add(kind, actor_id, road.point(x, lateral), yaw + turn, velocity, half, offset)

    along(1, 101, 27.0 + 2.6 * t, 0.0, 2.6, (2.35, 0.94), (0.34, -0.12))
    along(1, 102, 70.0 - 4.0 * t, -LANE_WIDTH, -4.0, (2.42, 0.96), (0.20, 0.13))
    along(1, 103, 12.0, LANE_WIDTH, 0.0, (2.34, 0.93), (-0.21, 0.08), turn=0.10)
    along(1, 104, 18.0 + 5.0 * t, LANE_WIDTH, 5.0, (2.49, 1.0), (0.25, 0.04))
    # The rear car closes the gap, then holds back while the scripted car pulls away.
    rear_x = -22.0 + 22.0 * (1.0 - np.exp(-t / 3.0)) + 1.35 * max(t - 4.0, 0.0)
    rear_speed = (22.0 / 3.0) * np.exp(-t / 3.0) + 1.35 * (t > 4.0)
    along(1, 105, rear_x, 0.0, rear_speed, (2.46, 0.93), (0.18, -0.12))
    along(1, 106, -17.0 - 3.1 * t, -LANE_WIDTH, -3.1, (2.20, 0.91), (0.08, 0.04))
    along(1, 107, 39.0 + variation + 3.6 * t, LANE_WIDTH, 3.6, (2.60, 1.02), (0.22, 0.07))
    along(1, 108, 80.0 + variation, -LANE_WIDTH, 0.0, (2.28, 0.92), turn=-0.04)
    along(1, 109, 75.0, 7.7, 0.0, (2.35, 0.94), turn=0.05)
    along(3, 111, 36.0 + 2.7 * t, 4.6, 2.7, (1.02, 0.34), (0.06, 0.03))

    crossing_speed = 1.2
    heading = road.heading(JUNCTION_X) + np.pi * 0.5
    walking = -8.0 + crossing_speed * np.clip(t - 2.1, 0.0, 11.0)
    velocity = crossing_speed * np.array([np.cos(heading), np.sin(heading)]) if 2.1 < t < 13.1 else (0.0, 0.0)
    add(2, 112, road.cross(walking, -3.0), heading, velocity, (0.24, 0.21), (0.06, -0.02))
    along(2, 113, 45.0 + 0.8 * t, 6.5, 0.8, (0.21, 0.23), (0.02, 0.04))
    # Traffic on the other road can be inside the recording circle while
    # outside the lateral reach of the detector centred on the ego origin.
    other = ROADS[1] if road is ROADS[0] else ROADS[0]
    add(1, 114, other.cross(-3.0, -LANE_WIDTH * 0.5), other.heading(JUNCTION_X) + np.pi * 0.5,
        (0.0, 0.0), (2.31, 0.91), (0.16, -0.03))
    for index in range(6):
        along(4, -1 if index % 2 else 200 + index, 30.0 + 2.1 * index, 2.15 + 0.17 * (index % 2),
              0.0, (0.2, 0.18), (0.02, -0.01), turn=0.17 * index)

    if hazard_x is not None and tick < tow_tick:
        along(1, 305, hazard_x, 2.7, 0.0, (2.2, 0.94), (0.20, -0.09), turn=0.15)
    return np.asarray(rows), np.asarray(kinds, np.int8), np.asarray(ids, np.int32)


def _recorded_slots(rows, codes, ids, width, ego, *, perceived=False, readable=False):
    """Store rows in stable order by distance from the recorded vehicle origin."""
    rows = np.asarray(rows, np.float32)
    distances = np.linalg.norm(rows[:, :2].astype(np.float64) - ego[:2], axis=1)
    order = np.argsort(distances, kind="stable")
    order = order[distances[order] <= sim.SceneReader.REACH]
    if perceived:
        candidates = [(index, *rows[index, :2]) for index in order]
        order = np.array([row[0] for row in sim.within_reach(candidates, ego)], dtype=np.intp)
        ids = np.where(ids == 103, -1, ids)          # a parked box without a tracker ID
    if readable:
        origin_frame = sim.ego_frame(*ego[:3])
        x, y = origin_frame.points(sim.mirror(rows[order, :2])).T
        order = order[(x >= -1.0) & (x < 43.0) & (np.abs(y) < 10.0)]

    count = len(order)
    values = np.zeros((width, rows.shape[1]), np.float32)
    kinds = np.zeros(width, np.int8)
    identities = np.full(width, -1, np.int32)
    values[:count], kinds[:count], identities[:count] = rows[order], codes[order], ids[order]
    return values, kinds, identities


def _archive_json(value):
    return np.asarray(json.dumps(value, separators=(",", ":"), sort_keys=True))


def _light_slots(points, ids, tick, width, ego, scope, hold):
    phase = tick % 110
    junction = 3 if phase < 70 else 2 if phase < 75 else 1
    truth = np.array([_primary_signal(tick), junction, 1], np.int8)
    observed = truth.copy()
    # The signal briefly drops out of recognition at both phase changes.
    if hold and 35 <= tick < 44:
        observed[0] = _primary_signal(34)
    if hold and 60 <= tick < 65:
        observed[0] = _primary_signal(59)
    visible_points, visible_states, visible_ids = _recorded_slots(
        points, observed, ids, width, ego, readable=True)
    if scope == "readable":
        return visible_points, visible_states, visible_ids, visible_states
    points, truth_states, truth_ids = _recorded_slots(points, truth, ids, width, ego)
    present = visible_states > 0
    seen = np.zeros(width, np.int8)
    for signal_id, color in zip(visible_ids[present], visible_states[present]):
        seen[truth_ids == signal_id] = color
    return points, truth_states, truth_ids, seen


def _write_scenario(path, seed, road, ticks, variation, scope, light_scope, missing, tow,
                    response, include_light_seen):
    route, signals, ego, station, controls, _ = _make_trajectory(road, 6.8 + variation, ticks, response)
    ego = ego.astype(np.float32)
    offset = np.asarray(EGO_OFFSET, np.float32)
    signal_points = np.vstack([signals[:, 1:], road.cross(9.0, -0.5 * LANE_WIDTH)])
    light_ids = np.array([301, 302, 303])
    limit = np.full(ticks, 30.0, np.float32)
    limit[::31] = np.nan
    tick_ok = np.arange(ticks) >= IDLE_TICKS
    hazards = []
    hazard_x = None
    tow_tick = ticks // 2
    if tow:
        line = sim.Route(route)
        hazard_station = min(station[tow_tick] + 14.0, line.along[-1])
        hazard_x = line.at(hazard_station)[0]
        approached = np.flatnonzero(station[:tow_tick] >= hazard_station - 40.0)
        entered_tick = int(approached[0]) if approached.size else -1
        hazards.append(dict(kind="double-parked", station_m=float(hazard_station), placed=True,
                            towed=True, tow_tick=tow_tick, entered_tick=entered_tick, passed_tick=-1))
        tick_ok[max(tow_tick - round(20.0 / DT), 0):tow_tick + round(1.0 / DT) + 1] = False

    actor_width = 21 if scope == "world" else 20
    light_width = 4 if light_scope == "world" else 3
    actors = np.zeros((ticks, actor_width, 9), np.float32)
    kinds = np.zeros((ticks, actor_width), np.int8)
    ids = np.full((ticks, actor_width), -1, np.int32)
    lights = np.zeros((ticks, light_width, 2), np.float32)
    states = np.zeros((ticks, light_width), np.int8)
    seen = np.zeros_like(states)
    light_id = np.full((ticks, light_width), -1, np.int32)
    missing_tick = min(IDLE_TICKS + 9, ticks - 1) if missing else -1
    for tick in range(ticks):
        if tick == missing_tick:
            ego[tick], station[tick], limit[tick], tick_ok[tick] = np.nan, np.nan, np.nan, False
            continue
        traffic = _traffic(road, tick, variation, hazard_x, tow_tick)
        actors[tick], kinds[tick], ids[tick] = _recorded_slots(
            *traffic, actor_width, ego[tick], perceived=scope == "perceived")
        lights[tick], states[tick], light_id[tick], seen[tick] = _light_slots(
            signal_points, light_ids, tick, light_width, ego[tick], light_scope, include_light_seen)

    meta = dict(format="ado-replay-1", source="synthetic", city_version="synthetic-v1", model="scripted-path",
                map="synthetic-town10", seed=int(seed), dt=DT, scope_actors=scope, scope_lights=light_scope)
    recorded = dict(contacts=[], red_crossings=[], outcome="fixture")
    optional = {"light_seen": seen} if include_light_seen else {}
    np.savez_compressed(path, meta=_archive_json(meta), hazards=_archive_json(hazards), recorded=_archive_json(recorded),
                        route_xy=route, route_signals=signals, ego=ego, ego_offset=offset,
                        ego_half=np.asarray(EGO_HALF, np.float32), station=station.astype(np.float32),
                        limit_kmh=limit, controls=controls.astype(np.float32), chosen=np.zeros(ticks, np.int8),
                        actors=actors, actor_kind=kinds, actor_id=ids, lights=lights,
                        light_state=states, light_id=light_id, tick_ok=tick_ok, **optional)


def write_synthetic(folder, seeds=(13, 14), ticks=96, *, scope="world", light_scope=None, missing=False, tow=False,
                    response=None, include_light_seen=True):
    """Write scenario archives and their shared map. Return (scenario paths, map path).

    Odd seeds use the straight road and even seeds the bent road. The loader
    assigns seeds 1 through 12 to evaluation. The first two seconds are excluded in both
    scopes, and optional tow and missing observations add exclusions. Captures
    with scope='perceived' use readable lights unless overridden.
    Use response='follower-table' and include_light_seen=False for the original fixture.
    """
    if scope not in ("world", "perceived"):
        raise ValueError("scope must be 'world' or 'perceived'")
    if light_scope is None:
        light_scope = "world" if scope == "world" else "readable"
    if light_scope not in ("world", "readable"):
        raise ValueError("light_scope must be 'world' or 'readable'")
    settings = [(seed, *_settings(seed, ticks)) for seed in seeds]
    if not settings or len({seed for seed, _, _ in settings}) != len(settings):
        raise ValueError("provide distinct capture seeds")
    response = load_response(response)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "town10_map.npz"
    _write_map(map_path)
    scenarios = []
    for seed, road, variation in settings:
        path = folder / f"synthetic-{seed:03d}.npz"
        _write_scenario(path, seed, road, ticks, variation, scope, light_scope, missing, tow,
                        response, include_light_seen)
        scenarios.append(path)
    return tuple(scenarios), map_path

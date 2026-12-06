"""Batch the numeric City rules over a CARLA snapshot using the optional C++17 DLL.

City keeps the map, actors, rule state and outgoing commands in Python. load() also exposes
single-query helpers such as along_many(path, points) for comparisons with the Python reference.
"""

import ctypes
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_LIBRARY = Path(__file__).with_name("city_rules") / "city_rules.dll"
_I = ctypes.c_int32
_D = ctypes.c_double
_INTS = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
_DOUBLES = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_PATHS = (_I, _I, _INTS, _INTS, _DOUBLES)
_PAIRS = (_I, _INTS, _INTS)
_CLOSURE_LINE = (_I, _INTS, _DOUBLES)
_SIGNATURES = {
    "cr_along_many": (_I, _DOUBLES, _I, _DOUBLES, _DOUBLES, _DOUBLES),
    "cr_gaps": (_I, _DOUBLES, _INTS, *_PAIRS, *_PATHS, _DOUBLES, _INTS, _INTS, _INTS),
    "cr_guard": (_I, _I, _DOUBLES, _I, *_PAIRS, *_PATHS, _DOUBLES, _DOUBLES, _INTS, _INTS),
    "cr_yield": (_I, _DOUBLES, _I, _DOUBLES, *_PATHS, _I, _DOUBLES, _INTS, _DOUBLES, _DOUBLES, _INTS, _INTS),
    "cr_walker_target": (_I, _DOUBLES, _DOUBLES, _D, _D, _D, _D, _D, _I, _DOUBLES, _DOUBLES),
    "cr_bends": (_I, _DOUBLES, *_PATHS, _DOUBLES, _DOUBLES),
    "cr_closures": (_I, _DOUBLES, _I, _DOUBLES, *_CLOSURE_LINE, *_CLOSURE_LINE, _DOUBLES, _INTS, _DOUBLES),
    "cr_kerb": (_I, _DOUBLES, _I, _DOUBLES, _I, _DOUBLES, _DOUBLES, _INTS, _INTS, _INTS),
    "cr_kerb_refuges": (_I, _I, _INTS, _DOUBLES, *_PATHS, _DOUBLES, _INTS),
}


def _count(value):
    if not 0 <= value <= 2147483647:
        raise ValueError("array length exceeds the city-rules int32 ABI")
    return value


def _matrix(rows, columns):
    data = np.require(rows, dtype=np.float64, requirements=["C", "A"])
    if data.shape == (0,):
        return data.reshape(0, columns)
    if data.ndim != 2 or data.shape[1] != columns:
        raise ValueError(f"expected an (n, {columns}) matrix, got {data.shape}")
    _count(len(data))
    return data


def _int_vector(values, low, high):
    data = np.asarray(values)
    if data.ndim != 1:
        raise ValueError(f"expected a one-dimensional index array, got {data.shape}")
    if data.size and (data.dtype.kind not in "biu" or data.min() < low or data.max() > high):
        raise ValueError(f"expected integer values in [{low}, {high}]")
    return np.require(data, dtype=np.int32, requirements=["C", "A"])


def _pairs(neighbors, n, limit):
    if len(neighbors) != n:
        raise ValueError("expected one neighbor list per car")
    offsets, indices = [0], []
    for group in neighbors:
        indices.extend(group)
        offsets.append(_count(len(indices)))
    return len(indices), np.asarray(offsets, dtype=np.int32), _int_vector(indices, 0, limit - 1)


def _paths(groups, n, *, stations=False):
    if len(groups) != n:
        raise ValueError("expected one path list per car")
    car_offsets, point_offsets = [0], [0]
    pieces = []
    for group in groups:
        for way in group:
            if stations:
                metres, path = way
                xy = _matrix(path, 2)
                metres = np.asarray(metres, dtype=np.float64)
                if metres.shape != (len(xy),):
                    raise ValueError("expected one station per path point")
                piece = np.column_stack((xy, metres))
            else:
                piece = _matrix(way, 2)
            pieces.append(piece)
            point_offsets.append(_count(point_offsets[-1] + len(piece)))
        car_offsets.append(_count(len(pieces)))
    if not pieces:
        points = np.empty((0, 3 if stations else 2))
    elif len(pieces) == 1:
        points = pieces[0]
    else:
        points = np.concatenate(pieces)
    return (len(pieces), len(points), np.asarray(car_offsets, dtype=np.int32),
            np.asarray(point_offsets, dtype=np.int32), points)


def _car_values(cars):
    return _matrix([car[1:] for car in cars], 6)


def _closure_lines(closures, key):
    """Pack each lane's (x, y, distance before closure) rows in hazard order."""
    offsets, lines = [0], []
    for closure in closures:
        line = closure[key]
        if key == "open" and line is None:
            line = ()
        line = _matrix(line, 3)
        lines.append(line)
        offsets.append(_count(offsets[-1] + len(line)))
    if not lines:
        points = np.empty((0, 3))
    elif len(lines) == 1:
        points = lines[0]
    else:
        points = np.concatenate(lines)
    return len(points), np.asarray(offsets, dtype=np.int32), points


def _check_status(status, function, args):
    if status == 2:
        raise MemoryError(f"{function.__name__} could not allocate kernel scratch memory")
    if status == 3:
        raise ArithmeticError(f"{function.__name__} failed inside the city-rules library")
    if status:
        raise ValueError(f"{function.__name__} rejected city-rules inputs (status {status})")
    return status


class _Rules:
    def __init__(self, dll):
        from . import roam

        self.dll = dll
        self.gap_params = np.array([roam.GAP_AHEAD_M, roam.GAP_SIDE, roam.GAP_OUTLINE_M])
        self.guard_params = np.array([roam.GUARD_DECEL, roam.GUARD_GAP, roam.GUARD_SIDE])
        self.yield_params = np.array([roam.YIELD_DECEL, roam.YIELD_SHORT_M, roam.YIELD_WIDTH,
                                      roam.SIDE_ROOM, roam.WAVED_ON_S, roam.PASS_CLOSE])
        self.bend_params = np.array([roam.CURVE_PULL, roam.CURVE_DECEL])
        self.closure_params = np.array([roam.CLOSURE_REACH_M, roam.CLOSURE_MERGE_M,
                                        roam.CLOSURE_WAIT_M, roam.MERGE_ROOM_M])
        self.kerb_params = np.array([roam.KERB_DANGER_MPS, roam.KERB_REACH_M])

    @staticmethod
    def frame(cars, people=(), *, now=0.0, still=None):
        """Copy each entity's numeric fields once, retaining source order for result indices."""
        still = {} if still is None else still
        people_values = [(*person[1:], now - still.get(person[0].id, (now,))[0]) for person in people]
        return SimpleNamespace(source_cars=cars, source_people=people, cars=_car_values(cars),
                               people=_matrix(people_values, 6))

    def along_many(self, path, points):
        xy, queries = _matrix(path, 2), _matrix(points, 2)
        if len(xy) < 2:
            raise ValueError("projection requires at least two path points")
        along, off = np.empty(len(queries)), np.empty(len(queries))
        self.dll.cr_along_many(len(xy), xy, len(queries), queries, along, off)
        return along, off

    def gaps(self, frame, mode, neighbors, ways):
        cars = _matrix(frame.cars, 6)
        n = len(cars)
        if len(mode) != n:
            raise ValueError("expected one gap mode per car")
        modes = _int_vector(mode, 0, 2)
        pairs = _pairs(neighbors, n, n)
        paths = _paths(ways, n, stations=True)
        out, coming, hold = (np.empty(n, dtype=np.int32) for _ in range(3))
        self.dll.cr_gaps(n, cars, modes, *pairs, *paths, self.gap_params, out, coming, hold)
        return out, coming, hold

    def guard(self, frame, extra_things, hero_index, neighbors, paths):
        things = _matrix(frame.cars, 6)
        n = len(things)
        if len(extra_things):
            things = np.concatenate((things, _car_values(extra_things)))
        _count(len(things))
        if not -1 <= hero_index < len(things):
            raise ValueError("hero index is outside the obstacle array")
        pairs = _pairs(neighbors, n, len(things))
        path_data = _paths(paths, n)
        caps = np.empty(n)
        blockers, crossing = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
        self.dll.cr_guard(n, len(things), things, hero_index, *pairs, *path_data,
                          self.guard_params, caps, blockers, crossing)
        return caps, blockers, crossing

    def yield_targets(self, frame, paths, crossing_rooms=None, *, crossing_stops=None):
        """Update crossing_stops[path, person] with the marked stops to retain next tick."""
        cars, people = _matrix(frame.cars, 6), _matrix(frame.people, 6)
        n = len(cars)
        path_data = _paths(paths, n)
        if crossing_rooms is None and crossing_stops is None:
            rooms = np.empty(0, dtype=np.float64)
        else:
            _count(path_data[0] * len(people))
            shape = (path_data[0], len(people))
            rooms = np.full(shape, math.inf) if crossing_rooms is None else _matrix(crossing_rooms, len(people))
            if rooms.shape != shape:
                raise ValueError("expected one crossing-room row per packed path")
        if crossing_stops is None:
            stops = np.zeros(rooms.size, dtype=np.int32)
        else:
            if (not isinstance(crossing_stops, np.ndarray) or crossing_stops.shape != rooms.shape
                    or crossing_stops.dtype != np.int32 or not crossing_stops.flags.c_contiguous
                    or not crossing_stops.flags.aligned or not crossing_stops.flags.writeable):
                raise ValueError("expected a writable contiguous int32 crossing-stop matrix matching crossing rooms")
            stops = crossing_stops.reshape(-1)
        caps = np.empty(n)
        walkers, hits = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
        self.dll.cr_yield(n, cars, len(people), people, *path_data,
                          rooms.size, rooms, stops, self.yield_params, caps, walkers, hits)
        return caps, walkers, hits

    def walker_target(self, path, person, speed, half_len, half_wide, reach, *,
                      standing=0.0, crossing_room=math.inf, crossing_stop=False):
        xy = _matrix(path, 2)
        if len(xy) < 2:
            raise ValueError("walker projection requires at least two path points")
        walker = _matrix([(*person[1:], standing)], 6)
        cap = np.empty(1)
        self.dll.cr_walker_target(len(xy), xy, walker, speed, half_len, half_wide, reach,
                                  crossing_room, crossing_stop, self.yield_params, cap)
        return None if cap[0] == np.inf else float(cap[0])

    def bends(self, frame, paths):
        cars = _matrix(frame.cars, 6)
        n = len(cars)
        path_data = _paths(paths, n)
        caps = np.empty(n)
        self.dll.cr_bends(n, cars, *path_data, self.bend_params, caps)
        return caps

    def closures(self, frame, closures):
        """Return action codes and wait caps for each (closure, vehicle) pair."""
        cars = _matrix(frame.cars, 6)
        h = _count(len(closures))
        if h * len(cars) > np.iinfo(np.intp).max // np.dtype(np.float64).itemsize:
            raise ValueError("closure output matrix exceeds the addressable buffer size")
        meta = _matrix([(c["yaw"], c["tip_back"], c["side"] is not None) for c in closures], 3)
        closed_line = _closure_lines(closures, "chain")
        open_line = _closure_lines(closures, "open")
        actions = np.empty((h, len(cars)), dtype=np.int32)
        caps = np.empty((h, len(cars)))
        self.dll.cr_closures(len(cars), cars, h, meta, *closed_line, *open_line,
                             self.closure_params, actions.reshape(-1), caps.reshape(-1))
        return actions, caps

    def kerb(self, frame, priority, probes4):
        cars = _matrix(frame.cars, 6)
        priority, probes = _matrix(priority, 3), _matrix(probes4, 4)
        danger, crossing, current = (np.empty(len(probes), dtype=np.int32) for _ in range(3))
        self.dll.cr_kerb(len(cars), cars, len(priority), priority, len(probes), probes,
                         self.kerb_params, danger, crossing, current)
        return danger, crossing, current

    def kerb_refuges(self, candidates, blockers):
        """Select the first endpoint clear of every (path, distance) for each walker."""
        n = _count(len(candidates))
        if len(blockers) != n:
            raise ValueError("expected one blocker group per walker")
        offsets, endpoints = [0], []
        for group in candidates:
            points = _matrix(group, 2)
            endpoints.append(points)
            offsets.append(_count(offsets[-1] + len(points)))
        xy = np.concatenate(endpoints) if endpoints else np.empty((0, 2))
        groups, clearances = [], []
        for group in blockers:
            paths = []
            for path, clearance in group:
                paths.append(path)
                clearances.append(clearance)
            groups.append(paths)
        path_data = _paths(groups, n)
        clearances = np.asarray(clearances, dtype=np.float64)
        if clearances.shape != (path_data[0],):
            raise ValueError("expected one scalar clearance per blocker path")
        chosen = np.empty(n, dtype=np.int32)
        self.dll.cr_kerb_refuges(n, len(xy), np.asarray(offsets, dtype=np.int32), xy,
                                 *path_data, clearances, chosen)
        return chosen

    def danger(self, cars, px, py):
        danger, _, _ = self.kerb(self.frame(cars), (), [(px, py, px, py)])
        return bool(danger[0])

    def their_turn(self, priority, px, py):
        _, _, current = self.kerb(self.frame(()), priority, [(px, py, px, py)])
        return bool(current[0])


@lru_cache(maxsize=1)
def load():
    """Load and verify the optional cdecl library on explicit request."""
    build = "Build it with python ado/brain/city_rules/build.py."
    try:
        _LIBRARY.stat()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"City rules library is missing: {_LIBRARY}. {build}") from error
    try:
        dll = ctypes.CDLL(str(_LIBRARY))
        dll.cr_abi_version.argtypes = ()
        dll.cr_abi_version.restype = _I
        version = dll.cr_abi_version()
        if version != 3:
            raise OSError(f"expected ABI version 3, found {version}")
        for name, signature in _SIGNATURES.items():
            function = getattr(dll, name)
            function.argtypes = signature
            function.restype = _I
            function.errcheck = _check_status
    except (AttributeError, OSError) as error:
        raise OSError(f"Cannot use city rules library {_LIBRARY}: {error}. {build}") from error
    return _Rules(dll)

"""Load replay files without simulator, model or pickle dependencies."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import json
import math
import zipfile

import numpy as np

from .contact_geometry import box, distance


DT = 0.1
EVAL_SEEDS = tuple(range(1, 13))


def seed_split(seed):
    """Return the frozen split, or None for a seed outside the sample pools."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    if seed in EVAL_SEEDS:
        return "eval"
    return "train" if seed >= 13 else None


@contextmanager
def _archive(path):
    try:
        data = np.load(path, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive")
        with data:
            yield data
    except (ValueError, zipfile.BadZipFile, EOFError) as error:
        raise ValueError(f"{path}: {error}") from error


def _member(data, key):
    try:
        return data[key]
    except KeyError as error:
        raise ValueError(f"missing {key!r}") from error
    except ValueError as error:
        raise ValueError(f"{key}: {error}") from error


def _array(data, key, dtype, shape):
    value = _member(data, key)
    if dtype is not None:
        dtypes = tuple(np.dtype(item) for item in dtype) if isinstance(dtype, tuple) else (np.dtype(dtype),)
        if value.dtype not in dtypes:
            expected = " or ".join(str(item) for item in dtypes)
            raise ValueError(f"{key} must have dtype {expected}, got {value.dtype}")
    if value.ndim != len(shape) or any(
        expected is not None and actual != expected for actual, expected in zip(value.shape, shape)
    ):
        raise ValueError(f"{key} must have shape {shape}, got {value.shape}")
    return value if value.flags.c_contiguous else value.copy(order="C")


def _json(data, key):
    value = _member(data, key)
    if value.shape != () or value.dtype.kind not in "US":
        raise ValueError(f"{key} must be a Unicode or bytes scalar containing JSON")
    try:
        return json.loads(value.item())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON in {key}: {error}") from error


_TICK_FIELDS = {
    "ego": (np.float32, (5,)),
    "station": (np.float32, ()),
    "limit_kmh": (np.float32, ()),
    "controls": (np.float32, (3,)),
    "chosen": (np.int8, ()),
    "tick_ok": (np.bool_, ()),
}
_ACTOR_FIELDS = {
    "actors": (np.float32, (9,), 0),
    "actor_kind": (np.int8, (), 0),
    "actor_id": (np.int32, (), -1),
}
_LIGHT_FIELDS = {
    "lights": (np.float32, (2,), 0),
    "light_state": (np.int8, (), 0),
    "light_id": (np.int32, (), -1),
}
_START_CACHE_LIMIT = 8
_BOX_PAIRS_PER_CHUNK = 16384


def _near_actor_ticks(ego, offset, half, actors, kinds, tick_ok):
    """Closed physical boxes within 15 cm, including edge crossings and corner-to-edge gaps."""
    unsafe = np.zeros(len(ego), bool)
    if not actors.shape[1]:
        return unsafe
    ego_radius = np.hypot(*half.astype(np.float64))
    chunk = max(1, _BOX_PAIRS_PER_CHUNK // actors.shape[1])
    for start in range(0, len(ego), chunk):
        rows, slots = np.nonzero((kinds[start:start + chunk] != 0) & tick_ok[start:start + chunk, None])
        if not len(rows):
            continue
        index = rows + start
        poses = ego[start:start + chunk]
        # Masked rows can have missing poses. Transform only the occupied valid rows.
        active, inverse = np.unique(rows, return_inverse=True)
        ego_boxes = box(poses[active], offset, np.broadcast_to(half, (len(active), 2)))
        a = actors[index, slots]
        delta = a[:, :2] - ego_boxes[0][inverse]
        # Half an input coordinate ULP covers float32 rounding of a box placed
        # exactly on the inclusive boundary (e.g. a face at x=103.15).
        magnitude = np.maximum(np.abs(a[:, :2]), np.abs(poses[rows, :2])).max(axis=1)
        threshold = .15 + .5 * np.spacing(magnitude).astype(np.float64) + 1.e-12
        actor_half = a[:, 5:7].astype(np.float64)
        actor_offset = a[:, 7:9].astype(np.float64)
        bound = ego_radius + np.hypot(*actor_half.T) + np.hypot(*actor_offset.T) + threshold
        nearby = np.square(delta).sum(axis=1) <= bound ** 2
        if not nearby.any():
            continue
        vehicle = tuple(part[inverse[nearby]] for part in ego_boxes)
        road_user = box(a[nearby], actor_offset[nearby], actor_half[nearby])
        close = distance(vehicle, road_user) <= threshold[nearby]
        unsafe[index[nearby][close]] = True
    return unsafe


def _start_mask(ego, offset, half, controls, actors, kinds, tick_ok):
    unsafe = _near_actor_ticks(ego, offset, half, actors, kinds, tick_ok)
    speed = np.hypot(ego[:, 3], ego[:, 4])
    stalled = (speed < .05) & (controls[:, 1] >= .3) & (controls[:, 2] == 0)
    changes = np.flatnonzero(np.diff(stalled, prepend=False, append=False)).reshape(-1, 2)
    for begin, end in changes[changes[:, 1] - changes[:, 0] >= 10]:
        unsafe[begin:end] = True
    return tick_ok & ~unsafe


def _scenario_meta(data):
    meta = _json(data, "meta")
    if not isinstance(meta, dict) or meta.get("format") != "ado-replay-1":
        raise ValueError("meta.format must be 'ado-replay-1'")
    for name in ("map", "source", "model", "city_version"):
        if not isinstance(meta.get(name), str) or not meta[name]:
            raise ValueError(f"meta.{name} must be a nonempty string")
    try:
        seed_split(meta.get("seed"))
    except ValueError as error:
        raise ValueError(f"meta.{error}") from error
    dt = meta.get("dt")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isclose(dt, DT, abs_tol=1e-8):
        raise ValueError("meta.dt must be 0.1 seconds")
    if meta.get("scope_actors") not in ("perceived", "world"):
        raise ValueError("meta.scope_actors must be 'perceived' or 'world'")
    if meta.get("scope_lights") not in ("readable", "world"):
        raise ValueError("meta.scope_lights must be 'readable' or 'world'")
    return meta


def _slot_arrays(data, ticks, fields):
    key, (dtype, shape, _) = next(iter(fields.items()))
    first = _array(data, key, dtype, (ticks, None, *shape))
    values = {key: first}
    for name, (dtype, shape, _) in list(fields.items())[1:]:
        values[name] = _array(data, name, dtype, (ticks, first.shape[1], *shape))
    return values


@dataclass(frozen=True, eq=False)
class Scenario:
    """One capture with world poses in CARLA axes, and its recorded tick mask.

    Perceived actors and readable lights were available at the recorded ego pose.
    Resampling at another pose cannot reveal unseen actors or reconstruct occlusion.
    The capture producer marks warm-up, tow windows and missing ego rows in tick_ok.
    The separate start mask excludes close boxes and pinned vehicle spells
    from release poses and recorded warm-ups.
    """

    path: Path
    meta: dict
    hazards: object
    recorded: object
    route_xy: np.ndarray
    ego_offset: np.ndarray
    ego_half: np.ndarray
    ego: np.ndarray
    station: np.ndarray
    limit_kmh: np.ndarray
    controls: np.ndarray
    chosen: np.ndarray
    tick_ok: np.ndarray
    actors: np.ndarray
    actor_kind: np.ndarray
    actor_id: np.ndarray
    lights: np.ndarray
    light_state: np.ndarray
    light_id: np.ndarray
    route_signals: np.ndarray
    light_seen: np.ndarray | None = None
    start_ok: np.ndarray = field(init=False, repr=False)
    _start_cache: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)

    def __post_init__(self):
        if self.light_seen is None:
            # Original captures packed the recorded phase for both light scopes.
            object.__setattr__(self, "light_seen", self.light_state)
        safe = _start_mask(self.ego, self.ego_offset, self.ego_half, self.controls,
                           self.actors, self.actor_kind, self.tick_ok)
        safe.setflags(write=False)
        object.__setattr__(self, "start_ok", safe)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with _archive(path) as data:
            meta = _scenario_meta(data)
            hazards, recorded = _json(data, "hazards"), _json(data, "recorded")
            route = _array(data, "route_xy", np.float32, (None, 2))
            offset = _array(data, "ego_offset", np.float32, (2,))
            half = _array(data, "ego_half", np.float32, (2,))
            signals = _array(data, "route_signals", np.float32, (None, 3))
            ego = _array(data, "ego", np.float32, (None, 5))
            if len(ego) == 0:
                raise ValueError("ego must contain at least one tick")
            values = {"ego": ego}
            for name, (dtype, shape) in _TICK_FIELDS.items():
                if name != "ego":
                    values[name] = _array(data, name, dtype, (len(ego), *shape))
            values.update(_slot_arrays(data, len(ego), _ACTOR_FIELDS))
            values.update(_slot_arrays(data, len(ego), _LIGHT_FIELDS))
            if "light_seen" in data.files:
                states = values["light_state"]
                seen = _array(data, "light_seen", np.int8, states.shape)
                if np.any((seen < 0) | (seen > 3)):
                    raise ValueError("light_seen must contain codes in 0..3")
                if meta["scope_lights"] == "readable" and not np.array_equal(seen, states):
                    raise ValueError("light_seen must equal light_state for readable scope")
                values["light_seen"] = seen
            values.update(route_xy=route, ego_offset=offset, ego_half=half, route_signals=signals)
            if len(route) < 2 or not np.isfinite(route).all() or not np.any(route[1:] != route[:-1]):
                raise ValueError("route_xy must contain a finite polyline with at least two distinct points")
            if not np.isfinite(offset).all():
                raise ValueError("ego_offset must be finite")
            if not np.isfinite(half).all() or np.any(half <= 0):
                raise ValueError("ego_half must contain positive finite extents")
            if not np.isfinite(signals).all():
                raise ValueError("route_signals must be finite")
            ok = values["tick_ok"]
            if np.any(ok & ~np.isfinite(ego).all(axis=1)):
                raise ValueError("ego must be finite on valid ticks")
            if np.any(ok & ~np.isfinite(values["station"])):
                raise ValueError("station must be finite on valid ticks")
            limit = values["limit_kmh"]
            if np.any(np.isinf(limit) | (limit < 0)):
                raise ValueError("limit_kmh must contain nonnegative limits or NaN")
            for key, code, last, ids in (("actors", "actor_kind", 4, "actor_id"),
                                         ("lights", "light_state", 3, "light_id")):
                codes = values[code]
                if np.any((codes < 0) | (codes > last)):
                    raise ValueError(f"{code} must contain codes in 0..{last}")
                occupied = codes > 0
                if key == "lights" and "light_seen" in values:
                    occupied |= values["light_seen"] > 0
                if np.any(occupied & ~np.isfinite(values[key]).all(axis=-1)):
                    raise ValueError(f"{key} must be finite in occupied slots")
                if np.any(values[ids] < -1):
                    raise ValueError(f"{ids} must be a nonnegative ID or -1")
            negative_extent = np.any(values["actors"][..., 5:7] < 0, axis=-1)
            if np.any((values["actor_kind"] > 0) & negative_extent):
                raise ValueError("actors must have nonnegative box half-extents in occupied slots")
            for value in values.values():
                value.setflags(write=False)
        return cls(path, meta, hazards, recorded, **values)

    def __len__(self):
        return len(self.ego)

    @property
    def seed(self):
        return self.meta["seed"]

    @property
    def split(self):
        return seed_split(self.seed)

    @property
    def scope_actors(self):
        return self.meta["scope_actors"]

    @property
    def scope_lights(self):
        return self.meta["scope_lights"]

    actor_scope = scope_actors
    light_scope = scope_lights

    def valid_starts(self, episode_ticks=None, warmup_ticks=0, *, length_ticks=None):
        """Return release ticks with a safe recorded warm-up and valid endpoints through the horizon."""
        if length_ticks is not None:  # Original keyword for the scored horizon.
            if episode_ticks is not None:
                raise ValueError("supply only one of episode_ticks and length_ticks")
            episode_ticks = length_ticks
        for name, value in (("episode_ticks (length_ticks)", episode_ticks), ("warmup_ticks", warmup_ticks)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        episode, warmup = int(episode_ticks), int(warmup_ticks)
        key = episode, warmup
        cached = self._start_cache.get(key)
        if cached is not None:
            self._start_cache.move_to_end(key)
            return cached
        window = warmup + episode + 1
        if window > len(self):
            starts = np.empty(0, np.intp)
        else:
            bad = np.empty(len(self) + 1, np.int64)
            bad[0] = 0
            np.cumsum(~self.tick_ok, out=bad[1:])
            usable = bad[window:] == bad[:-window]
            np.cumsum(~self.start_ok, out=bad[1:])
            usable &= bad[warmup + 1:len(self) + 1 - episode] == bad[:len(usable)]
            starts = np.flatnonzero(usable) + warmup
        starts.setflags(write=False)
        self._start_cache[key] = starts
        if len(self._start_cache) > _START_CACHE_LIMIT:
            self._start_cache.popitem(last=False)
        return starts


def _map_geometry(data, key, shape):
    return _array(data, key, (np.float32, np.float64), shape)


@dataclass(frozen=True, eq=False)
class MapPack:
    """Right-handed planner pieces and a raster in CARLA world axes."""

    pieces_v1: np.ndarray
    pieces_v2: np.ndarray
    origin: np.ndarray
    cell: float
    lane_type: np.ndarray
    lane_yaw_deg: np.ndarray
    junction: np.ndarray

    @classmethod
    def load(cls, path):
        with _archive(path) as data:
            p1 = _map_geometry(data, "pieces_v1", (None, 10, 2))
            p2 = _map_geometry(data, "pieces_v2", (None, 10, 2))
            origin = _array(data, "origin", None, (2,))
            if origin.dtype.kind not in "iuf":
                raise ValueError("origin must contain real coordinates")
            cell = float(_map_geometry(data, "cell", ()))
            lane_type = _array(data, "lane_type", np.uint8, (None, None))
            lane_yaw_deg = _array(data, "lane_yaw_deg", np.float32, lane_type.shape)
            junction = _array(data, "junction", np.bool_, lane_type.shape)
            if cell != 0.25:
                raise ValueError("cell must be 0.25 metres")
            for name, value in (("pieces_v1", p1), ("pieces_v2", p2), ("origin", origin)):
                if not np.isfinite(value).all():
                    raise ValueError(f"{name} must be finite")
            if not lane_type.size or np.any(lane_type > 3):
                raise ValueError("lane_type must be a nonempty grid of codes in 0..3")
            driving = lane_type == 1
            if np.any(driving & ~np.isfinite(lane_yaw_deg)) or np.any(~driving & ~np.isnan(lane_yaw_deg)):
                raise ValueError("lane_yaw_deg must be finite at driving cells and NaN elsewhere")
            for value in (p1, p2, origin, lane_type, lane_yaw_deg, junction):
                value.setflags(write=False)
        return cls(p1, p2, origin, cell, lane_type, lane_yaw_deg, junction)


@dataclass(frozen=True, eq=False)
class FrameBatch:
    """Geometries and properties for a vector of `(scenario, tick)` pairs."""

    ego: np.ndarray
    station: np.ndarray
    limit_kmh: np.ndarray
    controls: np.ndarray
    chosen: np.ndarray
    tick_ok: np.ndarray
    actors: np.ndarray
    actor_kind: np.ndarray
    actor_id: np.ndarray
    lights: np.ndarray
    light_state: np.ndarray
    light_id: np.ndarray
    light_seen: np.ndarray | None = None


def _batch_indices(value, name):
    indices = np.asarray(value)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional array of integers")
    return indices


class ScenarioBank:
    """Keep individual captures at native sizes and pad slot counts only in batches."""

    def __init__(self, scenarios):
        self.scenarios = tuple(scenarios)
        self.actor_slots = max((scenario.actors.shape[1] for scenario in self.scenarios), default=0)
        self.light_slots = max((scenario.lights.shape[1] for scenario in self.scenarios), default=0)

    def __len__(self):
        return len(self.scenarios)

    def indices_for_split(self, split):
        """Return bank indices in the seed-defined `train` or `eval` split."""
        if split not in ("train", "eval"):
            raise ValueError("split must be 'train' or 'eval'")
        return np.fromiter((i for i, row in enumerate(self.scenarios) if row.split == split), dtype=np.intp)

    def gather(self, scenario_ids, ticks):
        """Gather in caller order, including duplicates. Codes 0 and IDs -1 pad absent slots."""
        ids = _batch_indices(scenario_ids, "scenario_ids")
        ticks = _batch_indices(ticks, "ticks")
        if ids.shape != ticks.shape:
            raise ValueError("scenario_ids and ticks must have the same length")
        if np.any((ids < 0) | (ids >= len(self))):
            raise IndexError("scenario_ids contains a bank index out of range")
        if np.any(ticks < 0):
            raise IndexError("ticks contains a negative tick")
        size = len(ids)
        batch = {name: np.empty((size, *shape), dtype=dtype) for name, (dtype, shape) in _TICK_FIELDS.items()}
        for fields, width in ((_ACTOR_FIELDS, self.actor_slots), (_LIGHT_FIELDS, self.light_slots)):
            for name, (dtype, shape, pad) in fields.items():
                batch[name] = np.full((size, width, *shape), pad, dtype=dtype)
        batch["light_seen"] = np.zeros((size, self.light_slots), dtype=np.int8)
        if not size:
            return FrameBatch(**batch)
        order = np.argsort(ids, kind="stable")
        sorted_ids = ids[order]
        cuts = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
        for rows in np.split(order, cuts):
            index = ids[rows[0]]
            scenario = self.scenarios[index]
            group_ticks = ticks[rows]
            if np.any(group_ticks >= len(scenario)):
                raise IndexError(f"ticks contains a tick out of range for scenario {index}")
            for name in _TICK_FIELDS:
                batch[name][rows] = getattr(scenario, name)[group_ticks]
            for fields in (_ACTOR_FIELDS, _LIGHT_FIELDS):
                for name in fields:
                    source = getattr(scenario, name)
                    batch[name][rows, :source.shape[1]] = source[group_ticks]
            batch["light_seen"][rows, :scenario.light_seen.shape[1]] = scenario.light_seen[group_ticks]
        return FrameBatch(**batch)

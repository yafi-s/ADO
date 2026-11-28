"""The on-disk format of one recorded drive's sensor data (a "tape"), and how to read it back.

A tape sits in the same folder as the drive's `scenes.jsonl.gz` (the planner's
ground truth, written by ado.brain.sim.Recorder) and has the same number of
ticks, in the same order:

  eyes.json          what the sensors are and where they sit, the ego's box, the traffic lights
  truth.jsonl.gz     per tick: simulator frame, full ego pose, extra facts about each road user
                     of scenes.jsonl.gz (id, height) and the state of every traffic light
  sweeps-NNNN.npz    every lidar's and radar's returns for CHUNK consecutive ticks
  views-NNNN.npz     the camera pictures, reduced, every few ticks (JPEG)
  lamps-NNNN.npz     small cut-outs around mapped traffic-light heads on every tick (PNG)

Everything keeps the simulator's convention (CARLA: metres, +x forward,
+y RIGHT, +z up, yaw in degrees clockwise seen from above), exactly as the
sensors delivered it. Conversion to the planner's frame happens when the data
is used, in one place (ado.eyes.frames).

Lidar points are in the lidar's own frame and are stored the way a scanner
measures them: distance in whole steps of LIDAR_STEP metres, the angle round
the mast (TURNS steps to the circle) and the angle above the horizon in steps
of TILT_STEP degrees, ordered beam by beam. Beams and turn steps repeat from
tick to tick, so this packs to about a third of plain x, y, z. Reading gives
x, y, z back to within a centimetre at 100 m. The simulator's "intensity" is a
fixed function of distance and is not kept. Radar rows are CARLA's (velocity,
azimuth, altitude, depth) per sensor. NumPy only; nothing here needs the simulator.
"""
import gzip
import json
from pathlib import Path

import numpy as np

VERSION = "ado-eyes-tape-v1"
CHUNK = 250                 # ticks per file
LIDAR_STEP = 0.005          # metres per stored unit of distance: uint16 reaches 327 m
TURNS = 65536               # steps to the full circle round the mast
TILT_STEP = 0.003           # degrees per stored unit of the angle above the horizon: int16 reaches +-98
LAMP_STATES = ("Red", "Yellow", "Green", "Off", "Unknown")


def pack_lidar(points):
    """(N, 3+) x y z ... in metres -> (distance uint16, turn uint16, tilt int16), ordered by beam and then round the mast."""
    points = np.asarray(points, dtype=np.float64)[:, :3]
    distance = np.sqrt((points * points).sum(axis=1))
    turn = np.rint(np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi) * TURNS).astype(np.int64) % TURNS
    tilt = np.rint(np.degrees(np.arcsin(np.clip(points[:, 2] / np.maximum(distance, 1e-9), -1.0, 1.0))) / TILT_STEP)
    order = np.lexsort((turn, -tilt))
    return (np.clip(np.rint(distance / LIDAR_STEP), 0, 65535).astype(np.uint16)[order], turn.astype(np.uint16)[order],
            tilt.astype(np.int16)[order])


def unpack_lidar(distance, turn, tilt):
    """What pack_lidar wrote -> (N, 3) float32 x y z in metres."""
    reach = distance.astype(np.float64) * LIDAR_STEP
    round_mast, up = turn.astype(np.float64) * (2 * np.pi / TURNS), np.radians(tilt.astype(np.float64) * TILT_STEP)
    flat = reach * np.cos(up)
    return np.column_stack([flat * np.cos(round_mast), flat * np.sin(round_mast), reach * np.sin(up)]).astype(np.float32)


PARTS = ("distance", "turn", "tilt")


class Writer:
    """Collects ticks and writes a chunk file whenever CHUNK of them are in hand."""

    def __init__(self, folder, header):
        self.folder = Path(folder)
        self.lidars = list(header["lidars"])
        self.radars = list(header["radars"])
        self.cameras = list(header["cameras"])
        self.ticks = 0
        self._sweeps, self._views, self._lamps = [], [], []
        (self.folder / "eyes.json").write_text(json.dumps(dict(header, format=VERSION, chunk=CHUNK,
                                                                 complete=False)),
                                               encoding="utf8")
        self._header = header
        self._truth = gzip.open(self.folder / "truth.jsonl.gz", "wt", encoding="utf8")

    def add(self, truth, lidar, radar, views=(), lamps=()):
        """truth: a JSON-ready dict. lidar: {name: (N, 3+)}. radar: {name: (n, 4)}.
        views: (camera name, JPEG bytes). lamps: (dict of numbers, PNG bytes)."""
        self._truth.write(json.dumps(truth))
        self._truth.write(chr(10))
        self._sweeps.append(([pack_lidar(lidar[name]) for name in self.lidars],
                             [np.asarray(radar[name], np.float16).reshape(-1, 4) for name in self.radars]))
        self._views.extend((self.ticks, self.cameras.index(name), data) for name, data in views)
        self._lamps.extend((self.ticks, facts, data) for facts, data in lamps)
        self.ticks += 1
        if self.ticks % CHUNK == 0:
            self._flush()

    def _flush(self):
        if not self._sweeps:
            return
        number = (self.ticks - 1) // CHUNK
        first = number * CHUNK
        with (self.folder / f"sweeps-{number:04d}.npz").open("wb") as stream:
            np.savez_compressed(
                stream, first_tick=first,
                radar=np.concatenate([r for s in self._sweeps for r in s[1]]),
                radar_count=np.array([[len(r) for r in s[1]] for s in self._sweeps], np.int32),
                **{f"{name}_{part}": _steps(np.concatenate([s[0][index][which] for s in self._sweeps]), part)
                   for index, name in enumerate(self.lidars) for which, part in enumerate(PARTS)},
                **{f"{name}_count": np.array([len(s[0][index][0]) for s in self._sweeps], np.int32)
                   for index, name in enumerate(self.lidars)})
        with (self.folder / f"views-{number:04d}.npz").open("wb") as stream:
            np.savez(stream, jpeg=_join([v[2] for v in self._views]),
                     tick=np.array([v[0] for v in self._views], np.int32),
                     camera=np.array([v[1] for v in self._views], np.int8),
                     size=np.array([len(v[2]) for v in self._views], np.int32))
        keys = ("light", "head", "camera", "left", "top", "right", "bottom", "state")
        with (self.folder / f"lamps-{number:04d}.npz").open("wb") as stream:
            np.savez(stream, png=_join([v[2] for v in self._lamps]),
                     tick=np.array([v[0] for v in self._lamps], np.int32),
                     size=np.array([len(v[2]) for v in self._lamps], np.int32),
                     distance=np.array([v[1]["distance"] for v in self._lamps], np.float32),
                     facing=np.array([v[1]["facing"] for v in self._lamps], np.float32),
                     **{key: np.array([v[1][key] for v in self._lamps], np.int32) for key in keys})
        self._sweeps, self._views, self._lamps = [], [], []

    def close(self, complete=True):
        self._flush()
        self._truth.close()
        (self.folder / "eyes.json").write_text(json.dumps(dict(self._header, format=VERSION, chunk=CHUNK,
                                                                 ticks=self.ticks,
                                                                 complete=bool(complete))), encoding="utf8")


def _steps(values, part):
    """The turn column is kept as the step from each point to the next, which is nearly always the same number."""
    return np.diff(values, prepend=values[:1] * 0) if part == "turn" else values


def _join(blobs):
    return np.frombuffer(b"".join(blobs), np.uint8) if blobs else np.zeros(0, np.uint8)


class Tape:
    """Reads one recorded drive tick by tick. Chunk files are opened as they are needed."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.header = json.loads((self.folder / "eyes.json").read_text(encoding="utf8"))
        if self.header.get("format") != VERSION:
            raise ValueError(f"{self.folder} is not an {VERSION} tape")
        self.chunk = int(self.header["chunk"])
        self.cameras = list(self.header["cameras"])
        self._loaded = {}

    def __len__(self):
        if "ticks" in self.header:
            return int(self.header["ticks"])
        return len(self.truth())

    def truth(self):
        if "truth" not in self._loaded:
            with gzip.open(self.folder / "truth.jsonl.gz", "rt", encoding="utf8") as stream:
                self._loaded["truth"] = [json.loads(line) for line in stream]
        return self._loaded["truth"]

    def scenes(self):
        """(header, rows) of the planner's ground truth recorded on the same ticks."""
        from ado.brain import sim
        if "scenes" not in self._loaded:
            self._loaded["scenes"] = sim.load_recording(self.folder / "scenes.jsonl.gz")
        return self._loaded["scenes"]

    def _file(self, kind, tick):
        number = tick // self.chunk
        if self._loaded.get(kind, (None,))[0] != number:
            with np.load(self.folder / f"{kind}-{number:04d}.npz") as data:
                held = {name: data[name] for name in data.files}
            if kind == "sweeps":
                held["radar_end"] = np.cumsum(held["radar_count"].ravel())
                for name in self.header["lidars"]:
                    held[f"{name}_end"] = np.cumsum(held[f"{name}_count"])
                    held[f"{name}_turn"] = np.cumsum(held[f"{name}_turn"], dtype=np.uint16)
            self._loaded[kind] = (number, held)
        return self._loaded[kind][1], tick - number * self.chunk

    def lidar(self, tick, name):
        """(N, 3) float32 x y z in that lidar's frame (CARLA convention)."""
        data, at = self._file("sweeps", tick)
        end = int(data[f"{name}_end"][at])
        start = end - int(data[f"{name}_count"][at])
        return unpack_lidar(*(data[f"{name}_{part}"][start:end] for part in PARTS))

    def radar(self, tick):
        """{radar name: (n, 4) float32 velocity azimuth altitude depth}."""
        data, at = self._file("sweeps", tick)
        out = {}
        for index, name in enumerate(self.header["radars"]):
            flat = at * len(self.header["radars"]) + index
            end = int(data["radar_end"][flat])
            out[name] = data["radar"][end - int(data["radar_count"][at, index]):end].astype(np.float32)
        return out

    def views(self, tick):
        """{camera name: JPEG bytes} saved on this tick (empty on most ticks)."""
        data, _ = self._file("views", tick)
        return {self.cameras[int(data["camera"][i])]: data["jpeg"][start:start + size].tobytes()
                for i, start, size in _blobs(data, tick)}

    def lamps(self, tick):
        """A list of (facts, PNG bytes) for the traffic-light heads cut out on this tick."""
        data, _ = self._file("lamps", tick)
        keys = ("light", "head", "camera", "left", "top", "right", "bottom", "state", "distance", "facing")
        return [({key: data[key][i].item() for key in keys}, data["png"][start:start + size].tobytes())
                for i, start, size in _blobs(data, tick)]


def _blobs(data, tick):
    if "start" not in data:
        data["start"] = np.concatenate([[0], np.cumsum(data["size"])[:-1]]).astype(np.int64)
    return [(int(i), int(data["start"][i]), int(data["size"][i])) for i in np.flatnonzero(data["tick"] == tick)]

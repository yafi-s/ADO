"""Recorded drives as training and scoring examples for the detector.

One example is one tick: the grid the detector is shown (this tick's lidar
sweep, four earlier sweeps carried to where the car is now, and the radar),
and the labelled boxes of that tick. The same `grid` function builds the input
on the car (ado.eyes.runtime), so training and driving cannot drift apart.

NumPy only.
"""
import math
from pathlib import Path

import numpy as np

from ado.brain import sim

from . import bev, frames, label, tape

TAUGHT_NOW, TAUGHT_TRAIL = 4, 5         # returns that make a box worth teaching: see taught()
# The map's own parked vehicles, by the simulator's label, as the kind the planner's free-roam reader lists them
# under (ado.brain.roam.CityReader): a detector for a city is taught them, since the planner is shown them.
PARKED = dict(Car=0, Truck=0, Bus=0, Motorcycle=0, Bicycle=2)


def taught(near, trail):
    """Which labelled boxes the detector is taught and which are left unjudged. Returns (care, drop).

    care: enough of the box is touched that a detector should find it. drop: nothing touched it on any
    sweep the detector is shown, so there is nothing to find and the place is taught as empty. What is
    in between is left unjudged: finding it is welcome and missing it is not punished.
    """
    care = (near >= TAUGHT_NOW) | ((near >= 2) & (trail >= TAUGHT_TRAIL))
    return care, trail <= 0


def radar_points(echoes, mounts, ego_velocity, offset):
    """Radar returns of one tick -> (M, 3): x, y in the planner's ego frame and speed along the beam over the ground.

    echoes: {name: (n, 4) velocity azimuth altitude depth}. mounts: {name: (x, y, z, yaw)} on the car (CARLA
    convention). ego_velocity: the car's own (vx, vy) along its axes in CARLA convention, removed from each
    return, so a standing wall reads zero and a car coming closer reads negative.
    """
    out = []
    for name, rows in echoes.items():
        if not len(rows):
            continue
        x, y, _, yaw = mounts[name]
        velocity, azimuth, altitude, depth = np.asarray(rows, np.float32).T
        bearing = azimuth + math.radians(yaw)
        flat = depth * np.cos(altitude)
        ux, uy = np.cos(bearing), np.sin(bearing)
        over_ground = velocity + (ego_velocity[0] * ux + ego_velocity[1] * uy) * np.cos(altitude)
        out.append(np.column_stack([x + flat * ux - offset[0], -(y + flat * uy - offset[1]), over_ground]))
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def ego_velocity(raw_ego):
    """The car's velocity along its own axes (CARLA convention) from raw["ego"] = x y yaw vx vy."""
    yaw = math.radians(raw_ego[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return raw_ego[3] * c + raw_ego[4] * s, -raw_ego[3] * s + raw_ego[4] * c


def grid_points(sweeps, poses, mount, ego, radar=None, velocity=(0.0, 0.0), mounts=None):
    """Bring what the sensors delivered into the planner's ego frame as it is now.

    sweeps: lidar returns (N, 3) in the lidar's frame for this tick and for each of bev.PAST ticks back
    (None where there is none). poses: the vehicle's (x y z pitch yaw roll) on those same ticks.
    mount: the lidar's place on the car. ego: dict(offset, extent). Returns (now, [past...], radar).
    """
    offset, extent = ego["offset"], ego["extent"]
    level = dict(x=0.0, y=0.0, z=0.0)
    now = bev.off_ego(frames.to_ego(sweeps[0], mount, offset), extent[0], extent[1])
    past = []
    for points, pose in zip(sweeps[1:], poses[1:]):
        if points is None:
            past.append(None)
            continue
        on_car = np.array(points[:, :3], dtype=np.float32, copy=True)
        on_car += np.array([mount["x"], mount["y"], mount["z"]], np.float32)
        on_car = on_car[(np.abs(on_car[:, 0] - offset[0]) > extent[0] + 0.35) | (np.abs(on_car[:, 1] - offset[1]) > extent[1] + 0.35)]
        past.append(frames.to_ego(frames.carried(on_car, pose, poses[0]), level, offset))
    echoes = radar_points(radar, mounts, velocity, offset) if radar is not None else None
    return now, past, echoes


class Drive:
    """One recorded drive, giving any tick's points and labels.

    lean: for training on many drives at once. The lidar returns (most of a gigabyte a drive) are kept in
    plain files beside the tape, written the first time, and read through the page cache instead of being
    held by every process; and of each tick's ground truth only the car's own pose is kept, which is all an
    example is built from. A lean drive is cheap to hand to a loader process.
    """

    def __init__(self, folder, lidar=bev.LIDAR, lean=False, parked=False):
        self.teach_parked = parked
        self.folder = Path(folder)
        recorded = tape.Tape(folder)
        self.header = recorded.header
        self.scene_header, self.rows = recorded.scenes()
        self.truth = recorded.truth()
        self.labels = label.load(folder)
        self.ticks = len(self.truth)
        self.mount = self.header["lidars"][lidar]
        self.mounts = self.header["radars"]
        self._kept = [self.folder / f"cache-{lidar}-{part}.npy" for part in tape.PARTS] if lean else None
        fresh = lean and not all(path.is_file() for path in self._kept)
        parts, count, echoes, echo_count = [], [], [], []
        for number in range((self.ticks + recorded.chunk - 1) // recorded.chunk):
            with np.load(self.folder / f"sweeps-{number:04d}.npz") as data:
                if fresh or not lean:
                    parts.append([data[f"{lidar}_distance"], np.cumsum(data[f"{lidar}_turn"], dtype=np.uint16),
                                  data[f"{lidar}_tilt"]])
                count.append(data[f"{lidar}_count"])
                echoes.append(data["radar"])
                echo_count.append(data["radar_count"])
        if fresh or not lean:
            self.parts = [np.concatenate([chunk[which] for chunk in parts]) for which in range(3)]
        self.end = np.cumsum(np.concatenate(count))
        self.echoes = np.concatenate(echoes)
        self.echo_end = np.cumsum(np.concatenate(echo_count).ravel())
        self.static = self._static()
        if lean:
            self.rows = [dict(ego=row["ego"]) for row in self.rows]
            self.truth = [dict(ego=row["ego"]) for row in self.truth]
            if fresh:
                for path, part in zip(self._kept, self.parts):
                    with path.with_suffix(".part").open("wb") as stream:
                        np.save(stream, part)
                    path.with_suffix(".part").replace(path)
            self._open()

    def _open(self):
        self.parts = [np.load(path, mmap_mode="r") for path in self._kept]

    def __getstate__(self):
        state = dict(self.__dict__)
        if self._kept is not None:
            del state["parts"]                    # a loader process opens the files itself
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._kept is not None:
            self._open()

    def _static(self):
        """The map's own parked vehicles as right-handed world rows (x, y, heading, length, width)."""
        # Some map meshes (e.g. mirrored Nissan Patrol props in Town05_Opt) report negative Unreal extents.
        rows = [(x, -y, -math.radians(yaw), 2 * abs(ex), 2 * abs(ey))
                for _, _, x, y, _, ex, ey, _, yaw in self.header["static"]]
        # The same ones as the planner's free-roam reader lists them: no slivers, and one of two that the map
        # holds in the same place. Rows: x, y, heading, length, width, kind, centre height, half height.
        listed = []
        for name, _, x, y, z, ex, ey, ez, yaw in self.header["static"]:
            ex, ey, ez = abs(ex), abs(ey), abs(ez)
            if name in PARKED and ex > 0.3 and ey > 0.15 and not any(math.hypot(x - r[0], -y - r[1]) < 1.2 for r in listed):
                listed.append((x, -y, -math.radians(yaw), 2 * ex, 2 * ey, PARKED[name], z, ez))
        self.parked = np.array(listed, np.float64).reshape(-1, 8)
        return np.array(rows, np.float64).reshape(-1, 5)

    def sweep(self, tick):
        end = int(self.end[tick])
        start = int(self.end[tick - 1]) if tick else 0
        return tape.unpack_lidar(*(part[start:end] for part in self.parts))

    def radar(self, tick):
        out, names = {}, list(self.mounts)
        for index, name in enumerate(names):
            flat = tick * len(names) + index
            end = int(self.echo_end[flat])
            start = int(self.echo_end[flat - 1]) if flat else 0
            out[name] = self.echoes[start:end].astype(np.float32)
        return out

    def points(self, tick, use_radar=True):
        """(now, past, radar) in the ego frame of `tick`, ready for bev.raster."""
        ticks = [tick] + [tick - back for back in bev.PAST]
        sweeps = [self.sweep(t) if t >= 0 else None for t in ticks]
        poses = [self.truth[max(t, 0)]["ego"] for t in ticks]
        return grid_points(sweeps, poses, self.mount, self.header["ego"],
                           self.radar(tick) if use_radar else None, ego_velocity(self.rows[tick]["ego"]), self.mounts)

    def boxes(self, tick, now=None):
        """(boxes (N, 8), care (N,), ids (N,)) for this tick: labelled road users the lidar touched, then the
        map's parked vehicles nearby. Those are never judged (the city course's ground truth does not list
        them), unless the drive was opened with parked=True and this tick's points `now` are given: then
        the ones the lidar touches are taught as standing road users."""
        at = label.at(self.labels, tick)
        boxes, near, trail = self.labels["box"][at].astype(np.float64), self.labels["near"][at], self.labels["trail"][at]
        care, drop = taught(near, trail)
        boxes, care, ids = boxes[~drop], care[~drop], self.labels["id"][at][~drop]
        if len(self.static):
            ego = self.rows[tick]["ego"]
            frame = sim.ego_frame(ego[0], ego[1], ego[2], *self.scene_header["offset"][:2])
            xy = frame.points(self.static[:, :2])
            close = (xy[:, 0] > bev.X_RANGE[0]) & (xy[:, 0] < bev.X_RANGE[1]) & (xy[:, 1] > bev.Y_RANGE[0]) & (xy[:, 1] < bev.Y_RANGE[1])
            if close.any():
                parked = np.zeros((int(close.sum()), frames.BOX))
                parked[:, 0:2] = xy[close]
                parked[:, 2] = self.static[close, 2] - frame.heading
                parked[:, 5:7] = self.static[close, 3:5]
                boxes = np.vstack([boxes, parked])
                care = np.concatenate([care, np.zeros(len(parked), bool)])
                ids = np.concatenate([ids, np.full(len(parked), -1, ids.dtype)])
            if self.teach_parked and now is not None and len(self.parked):
                xy = frame.points(self.parked[:, :2])
                close = (xy[:, 0] > bev.X_RANGE[0]) & (xy[:, 0] < bev.X_RANGE[1]) & (xy[:, 1] > bev.Y_RANGE[0]) & (xy[:, 1] < bev.Y_RANGE[1])
                if close.any():
                    standing = np.zeros((int(close.sum()), frames.BOX))
                    standing[:, 0:2] = xy[close]
                    standing[:, 2] = self.parked[close, 2] - frame.heading
                    standing[:, 5:8] = self.parked[close, 3:6]
                    middle = self.parked[close, 6] - self.truth[tick]["ego"][2]
                    floor = np.column_stack([middle - self.parked[close, 7], middle + self.parked[close, 7]])
                    touched = label.inside(now, standing, floor) >= TAUGHT_NOW
                    boxes = np.vstack([boxes, standing])
                    care = np.concatenate([care, touched])
                    ids = np.concatenate([ids, np.full(len(standing), -1, ids.dtype)])
        return boxes, care, ids


def turned(now, past, radar, boxes, angle, flip, shift):
    """The same scene turned by `angle` about the car, optionally mirrored left-right, and moved by `shift`.

    Road users do not care which way the grid's axes point, so each recorded tick teaches many.
    """
    c, s = math.cos(angle), math.sin(angle)
    side = -1.0 if flip else 1.0

    def move(points):
        if points is None or not len(points):
            return points
        out = np.array(points, dtype=np.float32, copy=True)
        x, y = points[:, 0], points[:, 1] * side
        out[:, 0], out[:, 1] = c * x - s * y + shift[0], s * x + c * y + shift[1]
        return out

    boxes = np.array(boxes, dtype=np.float64, copy=True)
    if len(boxes):
        x, y = boxes[:, 0].copy(), boxes[:, 1] * side
        boxes[:, 0], boxes[:, 1] = c * x - s * y + shift[0], s * x + c * y + shift[1]
        boxes[:, 2] = boxes[:, 2] * side + angle
        vx, vy = boxes[:, 3].copy(), boxes[:, 4] * side
        boxes[:, 3], boxes[:, 4] = c * vx - s * vy, s * vx + c * vy
    return move(now), [move(points) for points in past], move(radar), boxes


def example(drive, tick, random=None, use_radar=True):
    """(grid, heat, answers, centres, judged) for one tick. With `random`, the scene is turned, mirrored and shifted."""
    now, past, radar = drive.points(tick, use_radar)
    boxes, care, _ = drive.boxes(tick, now)
    if random is not None:
        now, past, radar, boxes = turned(now, past, radar, boxes, random.uniform(-math.pi / 4, math.pi / 4),
                                          random.random() < 0.5, random.uniform(-1.0, 1.0, 2))
    return (bev.raster(now, past, radar), *bev.targets(boxes, care))

"""The eyes on the car: sensor readings of one tick in, the planner's ground-truth-shaped row out.

`Eyes.see` is the whole perception step: detector network on the lidar and
radar grid, tracker, and the lamp reader on the mapped traffic-light heads.
What it returns has the shape of ado.brain.sim.SceneReader.raw(), so
`EyesReader` can stand in for SceneReader and ado.brain.sim.Driver drives from
it unchanged.

Three things here come from the map or the simulator and not from sensors, and
every result should say so: where the car is (localisation is taken as given,
as the planner already takes it), where the traffic-light heads and stop
lines are (the map), and the lanes and route (the map, in the planner's reader).

onnxruntime and NumPy only. Nothing above EyesReader touches the simulator, so
the same `Eyes` runs over a recorded tape (ado.eyes.score).
"""
import json
from pathlib import Path

import numpy as np

from ado.brain import sim

from . import bev, data, frames, lights, track

LAMPS = ("red", "yellow", "green", "dark")        # what the lamp reader answers; "dark" is shown to nobody
LAMP_SIZE = (24, 48)                              # width, height of the cut-out the reader is shown


def _session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, path, threads=4, least=0.3):
        self.meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf8"))
        if self.meta["channels"] != bev.CHANNELS or self.meta["cell"] != bev.CELL or self.meta["stride"] != bev.STRIDE:
            raise ValueError(f"{path} was trained for another grid than this code builds")
        bev.use(tuple(self.meta["x_range"]), tuple(self.meta["y_range"]))     # the stretch of road it was trained on
        self.session, self.least = _session(path, threads), least
        self.lidar, self.radar = self.meta["lidar"], self.meta.get("radar", True)

    def detect(self, now, past, radar=None):
        """Ego-frame points (data.grid_points) -> (N, 9) boxes with a confidence, most confident first."""
        grid = bev.raster(now, past, radar if self.radar else None)
        heat, answers = self.session.run(None, {"grid": grid[None]})
        return bev.decode(heat[0], answers[0], self.least)


def lamp_input(crops):
    """RGB cut-outs of any size -> (N, 3, 48, 24) float32 for the lamp reader."""
    import cv2
    out = np.zeros((len(crops), 3, LAMP_SIZE[1], LAMP_SIZE[0]), np.float32)
    for index, crop in enumerate(crops):
        small = cv2.resize(np.ascontiguousarray(crop), LAMP_SIZE, interpolation=cv2.INTER_AREA)
        out[index] = small.transpose(2, 0, 1).astype(np.float32) / 255.0
    return out


class LampReader:
    def __init__(self, path, threads=1):
        self.session = _session(path, threads)
        meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf8"))
        self.reach, self.least_height = float(meta["reach_m"]), int(meta["least_height_px"])
        self.least_facing = float(meta.get("least_facing", 0.0))      # readers before Town10 took any head cut out

    def trusted(self, facts):
        """True for a cut-out no further away, no smaller and no more turned away than those the reader learnt from."""
        return (facts["distance"] <= self.reach and facts["bottom"] - facts["top"] >= self.least_height
                and facts["facing"] >= self.least_facing)

    def read(self, crops):
        """-> (N, 4) probabilities over LAMPS."""
        if not len(crops):
            return np.zeros((0, len(LAMPS)), np.float32)
        logits = self.session.run(None, {"picture": lamp_input(crops)})[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        odds = np.exp(logits)
        return odds / odds.sum(axis=1, keepdims=True)


class LightWatch:
    """Keeps the last colour read on each mapped light, and forgets it when it has not been seen for a while."""

    def __init__(self, table, reader, hold=20, sure=0.6, hold_near=60):
        self.table, self.reader, self.hold, self.sure = table, reader, hold, sure
        self.hold_near = max(int(hold), int(hold_near))
        self.stops = {row["id"]: [stop[:2] for stop in row["stops"]] for row in table}
        self._stop_rows = {row["id"]: [list(stop) for stop in row["stops"]] for row in table}
        self.state = {}                                   # light id -> (name, ticks since read)

    def _near_stop(self, key, pose):
        """True while approaching or stopped right before a stop line of this light (before 3 m past it)."""
        px, py = float(pose[0]), float(pose[1])
        for stop in self._stop_rows.get(key, ()):
            dx, dy = float(stop[0]) - px, float(stop[1]) - py
            if len(stop) >= 4:
                ax, ay = float(stop[2]), float(stop[3])
                along = dx * ax + dy * ay
                across = -dx * ay + dy * ax
                if -3.0 <= along <= 16.0 and abs(across) <= 5.0:
                    return True
            elif np.hypot(dx, dy) <= 16.0:
                return True
        return False

    def see(self, pose, pictures, cameras, reach):
        """-> lights as SceneReader.raw() lists them: [name, x, y] per stop point within `reach` of the car."""
        return self.absorb(lights.cutouts(self.table, pose, pictures, cameras), pose, reach)

    def absorb(self, found, pose, reach):
        """found: (facts, RGB cut-out) pairs of this tick, as lights.cutouts or a tape gives them."""
        votes = {}
        if self.reader is not None:
            found = [(facts, crop) for facts, crop in found
                     if crop.size and facts["light"] in self.stops and self.reader.trusted(facts)]
        if found and self.reader is not None:
            odds = self.reader.read([crop for _, crop in found])
            for (facts, crop), row in zip(found, odds):
                weight = float(crop.shape[0]) * max(facts["facing"], 0.0)       # near, square-on heads count most
                votes[facts["light"]] = votes.get(facts["light"], 0.0) + weight * row
        for key in list(self.state):
            name, age = self.state[key]
            self.state[key] = (name, age + 1)
            limit = self.hold_near if name in ("red", "yellow") and self._near_stop(key, pose) else self.hold
            if age + 1 > limit:
                del self.state[key]
        for key, vote in votes.items():
            share = vote / max(float(vote.sum()), 1e-9)
            best = int(share.argmax())
            if share[best] >= self.sure and LAMPS[best] != "dark":
                self.state[key] = (LAMPS[best], 0)                # the planner's own names: red, yellow, green
            elif share[best] >= self.sure:
                self.state.pop(key, None)                 # plainly dark or turned away: stop believing the old colour
        out = []
        for key, (name, _) in self.state.items():
            out.extend([name, x, y] for x, y in self.stops[key]
                       if np.hypot(x - pose[0], y - pose[1]) <= reach)
        return out


class Eyes:
    """The perception step. Holds the last few sweeps, the tracker and the light memory of one drive."""

    def __init__(self, detector, lamp_reader, layout, use_tracker=True):
        """layout: the tape header (or the recorder's live copy): lidars, radars, cameras, ego, lights."""
        self.detector, self.layout = detector, layout
        self.mount = layout["lidars"][detector.lidar]
        self.tracker = track.Tracker() if use_tracker else None
        self.watch = LightWatch(layout["lights"], lamp_reader)
        self.sweeps, self.poses = [], []
        self.detections = np.zeros((0, frames.BOX + 1))       # this tick's raw detections, for scoring
        self.ids = np.zeros(0, np.int64)

    def see(self, ego, pose, sweep, radar=None, pictures=None, reach=sim.SceneReader.REACH):
        """ego: x y yaw vx vy as raw() gives it. pose: the vehicle's x y z pitch yaw roll. sweep: (N, 3+) lidar
        returns in the lidar's frame. radar: {name: rows}. pictures: {camera: RGB}. -> dict(ego, actors, lights)."""
        self.sweeps.insert(0, np.asarray(sweep, np.float32)[:, :3])
        self.poses.insert(0, list(pose))
        keep = max(bev.PAST) + 1
        del self.sweeps[keep:], self.poses[keep:]
        ticks = [0, *bev.PAST]
        sweeps = [self.sweeps[t] if t < len(self.sweeps) else None for t in ticks]
        poses = [self.poses[min(t, len(self.poses) - 1)] for t in ticks]
        offset = self.layout["ego"]["offset"]
        now, past, echoes = data.grid_points(sweeps, poses, self.mount, self.layout["ego"], radar,
                                             data.ego_velocity(ego), self.layout["radars"])
        self.detections = self.detector.detect(now, past, echoes)
        rows = self.detections
        if self.tracker is not None:
            rows, self.ids = self.tracker.update(rows, sim.ego_frame(ego[0], ego[1], ego[2], *offset[:2]))
        self.rows = rows
        seen = self.watch.see(pose, pictures, self.layout["cameras"], reach) if pictures is not None else []
        return dict(ego=list(ego), actors=frames.to_actors(rows[:, :frames.BOX], ego, offset), lights=seen)


class EyesReader(sim.SceneReader):
    """SceneReader whose road users and light states come from the sensors. The simulator still gives the
    car's own pose and speed (localisation), and the map gives lanes, route and where the lights are."""

    def __init__(self, world, ego, route, eyes, tap, road_map=None, *, pass_v2=False):
        super().__init__(world, ego, route, road_map, pass_v2=pass_v2)
        self.eyes, self.tap = eyes, tap
        self.truth = None                 # the simulator's own row for the same tick, kept for scoring only

    def raw(self):
        self.truth = super().raw()
        got = self.tap.latest
        if got is None:
            raise RuntimeError("The sensor rig has delivered nothing to see.")
        pose = self.ego.get_transform()
        six = (pose.location.x, pose.location.y, pose.location.z, pose.rotation.pitch, pose.rotation.yaw,
               pose.rotation.roll)
        seen = self.eyes.see(self.truth["ego"], six, got[self.eyes.detector.lidar],
                             {name: got[name] for name in self.eyes.layout["radars"]}, got, self.REACH)
        # The simulator's row with the eyes' road users and lights in place of its own: whatever else the
        # planner's reader puts in the row (it is not the eyes' to know) stays.
        return dict(self.truth, actors=seen["actors"], lights=seen["lights"])

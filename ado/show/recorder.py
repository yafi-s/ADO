"""Keep a drive of the learned driver as it happens, for the in-car display.

A harness that drives with the eyes and the brain (the city course, or a free drive through any town) makes one
Recorder, calls `tick` once per simulator tick with what the driver saw and decided, and `close` at the end:

    recorder = Recorder(folder, map_name="Town10HD_Opt", route=centre_line, offset=planner_offset, layout=eyes.layout,
                        seed=7, destination="Town10 loop", models=dict(brain=..., eyes=..., lamps=...))
    recorder.tick(frame=..., sim_time=..., pose=(x, y, z, pitch, yaw, roll), speed_mps=..., steer=..., throttle=...,
                  brake=..., progress_m=..., actors=eyes_rows, ids=tracker_numbers, lights=light_rows, plan=plan,
                  lamps=cut_outs, pictures=camera_pictures, lidar=sweep, radar=radar_rows, limit_kmh=..., hazard=...)
    recorder.close(outcome="complete", score=dict(...), hazards=[...])

The folder then holds the same files a paired course drive leaves (trace, seen, scenes, summary, and `show/` with
the pictures, the per-tick notes and the sensor layout), so `python -m ado.show build <folder>` makes it playable.
Nothing here touches the simulator or changes what the driver reads; the caller hands over copies of what it has.

    actors    the eyes' road users, rows of [kind, x, y, heading_deg, vx, vy, half_length, half_width, ...] in the world
    ids       the eyes' tracker's number for each of those rows
    lights    the light states the eyes listed: [colour, stop_x, stop_y] each
    plan      dict(paths=(modes, steps, 2) in the planner's own frame, confidence=(modes,), chosen=int), or None
    lamps     which mapped light heads the lamp reader was shown on this tick:
              [light id, head number, camera name, left, top, right, bottom] each, in that camera's pixels
    pictures  {camera name: H x W x 3 RGB picture} for any of front, left, right, rear_left, rear_right, chase
    lidar     the sweep the eyes read, (N, 3+) in the lidar's own frame;  radar  {radar name: its raw rows}
    hazard    the staged hazard under way, in words ("stalled car in lane"), or None

Standard library, NumPy and OpenCV (for the pictures) only.
"""
import gzip
import json
from pathlib import Path

import numpy as np

FILMS = ("front", "left", "right", "rear_left", "rear_right", "chase")
RETURNS = 800               # lidar points kept per tick for the screen
RADAR_EACH = 24             # radar returns kept per radar


def thin(points, count):
    return points[::max(1, -(-len(points) // count))]


def lidar_for_screen(sweep, mast, count=RETURNS):
    """A lidar sweep (N, 3+) in the lidar's own frame -> at most `count` returns [x ahead, y right, z above road]
    of things that stand on the road: the road surface itself and anything above 5 m is left out."""
    points = np.asarray(sweep, dtype=np.float32)[:, :3].copy()
    points[:, 2] += mast
    points = points[(points[:, 2] > 0.20) & (points[:, 2] < 5.0)]
    return thin(points, count).astype(float).round(2).tolist()


def radar_for_screen(got, names):
    """The radars' raw rows -> the display's front plot rows [x, y, doppler] and corner rows [x, y, z, doppler]."""
    from crosswalk.radar_geometry import ego_returns
    front, corners = [], {}
    for name in names:
        if name not in got:
            continue
        rows = thin(ego_returns(got[name], name), RADAR_EACH).astype(float)
        if name == "radar":
            front = np.column_stack([rows[:, 0], rows[:, 1], rows[:, 3]]).round(1).tolist()
        else:
            corners[name] = rows.round(3).tolist()
    return front, corners


class Recorder:
    def __init__(self, folder, *, map_name, route, offset, layout, seed=None, dt=0.1, destination="free drive",
                 scenario="roam", policy="ado-brain-eyes", weather=None, models=None, lidar_mast=None,
                 jpeg_quality=90, extra=None):
        """route: the centre line the car is to follow, [[x, y], ...] in the world, about a metre apart.
        offset: where the planner's origin sits in the car's frame (x ahead, y right), as the scene header has it.
        layout: the eyes' sensor layout (lidars, cameras, radars, lights, ego), saved as it is.
        extra: anything else worth keeping in the drive's header (traffic density, hazard plan, ...)."""
        self.folder = Path(folder)
        self.show = self.folder / "show"
        self.show.mkdir(parents=True, exist_ok=True)
        self.layout = dict(layout)
        self.dt, self.map, self.seed, self.destination = dt, map_name, seed, destination
        self.scenario, self.policy, self.weather = scenario, policy, weather
        self.models = dict(models or {})
        self.route = [[float(x), float(y)] for x, y, *_ in route]
        self.route_length = float(sum(np.hypot(*np.subtract(b, a)) for a, b in zip(self.route, self.route[1:])))
        self.mast = lidar_mast if lidar_mast is not None else next(iter(self.layout.get("lidars", {}).values()),
                                                                    {}).get("z", 2.3)
        (self.show / "layout.json").write_text(json.dumps(self.layout), encoding="utf8")
        self.header = dict(seed=seed, map=map_name, dt=dt, offset=[float(offset[0]), float(offset[1])],
                           route=self.route, scene="ado-brain-scene-v1", scenario=scenario,
                           destination=destination, **(extra or {}))
        self.streams = {name: gzip.open(path, "wt", encoding="utf8") for name, path in (
            ("trace", self.folder / "trace.jsonl.gz"), ("seen", self.folder / "seen.jsonl.gz"),
            ("ticks", self.show / "ticks.jsonl.gz"))}
        with gzip.open(self.folder / "scenes.jsonl.gz", "wt", encoding="utf8") as stream:
            stream.write(json.dumps(self.header, separators=(",", ":")) + "\n")
        self.films, self.sizes, self.quality = {}, {}, jpeg_quality
        self.count, self.first, self.last = 0, None, None
        self.hazards_seen = []

    def _line(self, name, row):
        self.streams[name].write(json.dumps(row, separators=(",", ":")) + "\n")

    def _picture(self, name, picture):
        import cv2
        picture = np.asarray(picture)
        ok, data = cv2.imencode(".jpg", picture[:, :, 2::-1] if picture.shape[2] >= 3 else picture,
                                [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError(f"Could not encode the {name} camera's picture.")
        if name not in self.films:
            if self.count:
                raise ValueError(f"The {name} camera has no picture for the drive's first ticks.")
            self.films[name] = (self.show / f"{name}.mjpeg").open("wb")
        self.films[name].write(data.tobytes())
        self.sizes[name] = picture.shape[:2]

    def tick(self, *, frame, sim_time, pose, speed_mps, steer, throttle, brake, progress_m, actors, ids,
             lights=(), plan=None, lamps=(), pictures=None, lidar=None, radar=None, limit_kmh=None, hazard=None,
             collisions=0, red_lights=0, yaw_rate=0.0, **more):
        """One simulator tick. `more` is kept in the trace row as it is (lat_error_m, target speed, ...)."""
        actors = [list(row) for row in actors]
        ids = [int(number) for number in ids]
        if len(ids) != len(actors):
            raise ValueError("The tracker's numbers do not line up with the road users listed.")
        x, y, z, pitch, yaw, roll = (float(value) for value in pose)
        missing = set(self.films) - set(pictures or {})
        if missing:
            raise ValueError(f"No picture this tick from: {', '.join(sorted(missing))}.")
        for name, picture in (pictures or {}).items():
            if name not in FILMS:
                raise ValueError(f"Unknown camera {name}. The display has: {', '.join(FILMS)}.")
            self._picture(name, picture)
        trace = dict(frame=int(frame), sim_time=round(float(sim_time), 3), scenario=self.scenario, seed=self.seed,
                     policy=self.policy, map=self.map, speed_mps=round(float(speed_mps), 3),
                     steer=round(float(steer), 5), throttle=round(float(throttle), 5), brake=round(float(brake), 5),
                     progress_m=round(float(progress_m), 3), route_length_m=round(self.route_length, 2),
                     collision_count=int(collisions), red_light_violations=int(red_lights),
                     destination=self.destination)
        if self.weather:
            trace["weather"] = self.weather
        if hazard:
            trace["phase"] = str(hazard)
            if not self.hazards_seen or self.hazards_seen[-1]["label"] != str(hazard) or \
                    self.hazards_seen[-1]["end_tick"] != self.count - 1:
                self.hazards_seen.append(dict(label=str(hazard), start_s=trace["sim_time"]))
            self.hazards_seen[-1].update(end_s=trace["sim_time"], end_tick=self.count)
        if limit_kmh is not None:
            trace["planner"] = dict(posted_limit_kmh=round(float(limit_kmh), 1))
        trace.update(more)
        self._line("trace", trace)
        self._line("seen", dict(ego=[round(x, 3), round(y, 3), round(yaw, 3), round(float(speed_mps), 3),
                                     round(float(yaw_rate), 4)],
                                actors=actors, lights=[list(row) for row in lights]))
        kept = None
        if plan is not None:
            confidence = np.asarray(plan["confidence"], dtype=np.float64)
            kept = dict(paths=np.round(np.asarray(plan["paths"], dtype=np.float64), 3).tolist(),
                        confidence=np.round(confidence, 4).tolist(),
                        chosen=int(plan.get("chosen", confidence.argmax())))
        cuts = []
        for item in lamps:
            light, head, camera, left, top, right, bottom = item[:7]
            if len(item) >= 9:
                width, height = int(item[7]), int(item[8])
            else:
                height, width = self.sizes.get(camera, (0, 0))
            cuts.append([int(light), int(head), camera, int(left), int(top), int(right), int(bottom),
                         int(width), int(height)])
        sensors = {}
        if lidar is not None:
            sweep = lidar_for_screen(lidar, self.mast)
            sensors.update(lidar_xyz=sweep, lidar=[point[:2] for point in sweep[::2]])
        if radar:
            front, corners = radar_for_screen(radar, self.layout.get("radars", radar))
            sensors.update(radar=front, corner_radar=corners)
        self._line("ticks", dict(frame=int(frame), pose=[round(v, 4) for v in (x, y, z, pitch, yaw, roll)],
                                 ids=ids, plan=kept, lamps=cuts, sensors=sensors))
        self.first = trace if self.first is None else self.first
        self.last = trace
        self.count += 1

    def close(self, *, outcome="complete", score=None, hazards=None, **more):
        """End the drive. score: the harness's own totals (distance, time, collisions, red lights, average speed
        against the limit, ...). hazards: the staged hazards as the harness logged them, each a dict with at least
        `kind` and `start_s`, and whatever else it knows (label, end_s, result). Without it, the hazards named
        tick by tick are listed. Returns the summary that was written."""
        for stream in (*self.streams.values(), *self.films.values()):
            stream.close()
        if not self.count:
            raise ValueError("The drive has no ticks.")
        listed = hazards if hazards is not None else [
            dict(kind=row["label"], label=row["label"], start_s=row["start_s"], end_s=row["end_s"])
            for row in self.hazards_seen]
        summary = dict(scenario=self.scenario, seed=self.seed, policy=self.policy, map=self.map, outcome=outcome,
                       frames=self.count, duration_s=round(self.last["sim_time"] - self.first["sim_time"] + self.dt, 2),
                       progress_m=self.last["progress_m"], route_length_m=round(self.route_length, 2),
                       collision_events=self.last["collision_count"],
                       red_light_violations=self.last["red_light_violations"], destination=self.destination,
                       models=self.models, score=dict(score or {}), hazards=list(listed), **more)
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
        return summary

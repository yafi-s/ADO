"""A free drive through a town on the eyes and the brain, kept for the in-car display and as a film.

    python -m ado.show roam --brain brain.onnx --eyes eyes.onnx --lamps lamps.onnx --town Town10HD_Opt --seed 1
                            [--length 1800] [--vehicles 45] [--walkers 50] [--hazards 6] [--no-chase] [--name NAME]

This is `ado.brain.roam.drive` with the eyes' own reader (`ado.eyes.live.Reader`): the same route choice, traffic,
staged hazards, follower and scoring. Through the two hooks that loop offers, every tick is handed to
`ado.show.recorder.Recorder`: the road users and lights the eyes listed, every path the brain weighed, the car's
pose and pedals, the five cameras' pictures, a thinned lidar and radar sweep, and the staged hazard under way.
A chase camera (1280 x 720, behind and above the car) is mounted for a film; the driver never sees its picture.

Afterwards the drive is built for the display (ado.show.build) into A:\\ADO-Private-Research\\show\\<name>, with
`chase.mp4` beside it: the chase camera's film with the path the brain followed drawn on the road.

Nothing in ado.brain or ado.eyes is edited. The lamp reader's class is swapped at run time for a subclass that
remembers which light heads it was shown, the way ado.show.capture does.

Needs the simulator with rendering, so it runs only while the PC is free. Raw pictures are large (about 2 GB for
ten minutes); they go to --raw, by default under %LOCALAPPDATA%\\ADO\\show-drives on C:.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from . import build
from .recorder import Recorder

CAMERAS = build.CAMERAS
CHASE = dict(x=-7.5, z=4.1, pitch=-15.0, width=1280, height=720, fov=90.0)
# The harness's hazard kinds, in words for the screen.
WORDS = {"stalled": "stalled car in the lane", "double-parked": "van double-parked, half in the lane",
         "cones": "cones closing the lane", "slow-lead": "slow vehicle ahead (9 km/h)",
         "jaywalker": "pedestrian steps out", "bystander": "pedestrian standing at the kerb"}


def words(kind):
    return WORDS.get(kind, str(kind).replace("-", " ").replace("_", " "))


def hazard_rows(rows, tow):
    """The harness's hazard rows -> the rows the recording lists: what was staged, when the car was at it, and how
    it went, in plain words. A hazard the car never reached has no time and gets no mark on the timeline."""
    out = []
    for row in rows:
        if row.get("towed"):
            result = f"did not pass: obstacle removed after {tow:.0f} s"
        elif row.get("passed"):
            result = "passed"
        elif row.get("reached"):
            result = "reached, not passed"
        else:
            result = "not reached"
        label = words(row.get("kind")) + (f" ({result})" if row.get("towed") else "")
        item = dict(row, label=label, result=result)
        if isinstance(row.get("entered_s"), (int, float)):
            item["start_s"] = float(row["entered_s"])
            if isinstance(row.get("passed_s"), (int, float)):
                item["end_s"] = float(row["passed_s"])
        out.append(item)
    return out


class Lamps:
    """Which light heads the lamp reader was shown since the last `take`."""
    seen = []

    @classmethod
    def install(cls):
        import ado.eyes.runtime as eyes_runtime

        class LampReader(eyes_runtime.LampReader):
            def trusted(self, facts):
                fine = super().trusted(facts)
                if fine:
                    Lamps.seen.append([int(facts[key]) for key in ("light", "head", "camera", "left", "top",
                                                                    "right", "bottom")])
                return fine
        eyes_runtime.LampReader = LampReader

    @classmethod
    def take(cls):
        seen, cls.seen = cls.seen, []
        return seen


class Chase:
    """A camera behind and above the car, for the film only."""

    def __init__(self, world, ego):
        import carla
        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in dict(image_size_x=CHASE["width"], image_size_y=CHASE["height"], fov=CHASE["fov"]).items():
            blueprint.set_attribute(key, str(value))
        where = carla.Transform(carla.Location(x=CHASE["x"], z=CHASE["z"]), carla.Rotation(pitch=CHASE["pitch"]))
        self.queue, self.last, self.missed = Queue(), None, 0
        self.sensor = world.spawn_actor(blueprint, where, attach_to=ego)
        self.sensor.listen(self.queue.put)

    def picture(self, frame):
        """The picture of simulator frame `frame` as RGB. A frame the camera did not deliver (the tick it was
        mounted on) repeats the one before, or is black if there is none yet; `missed` counts them."""
        found = None
        try:
            while found is None or found.frame < frame:
                found = self.queue.get(timeout=2.0 if self.last is None else 12.0)
        except Empty:
            found = None
        if found is not None and found.frame == frame:
            data = np.frombuffer(found.raw_data, np.uint8).reshape(found.height, found.width, 4)
            self.last = data[:, :, 2::-1].copy()
        else:
            self.missed += 1
            if self.last is None:
                self.last = np.zeros((CHASE["height"], CHASE["width"], 3), np.uint8)
        return self.last

    def close(self):
        if self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()


class Keeper:
    """The two hooks of ado.brain.roam.drive, feeding a Recorder."""

    def __init__(self, folder, models, chase=True, destination=None):
        self.folder, self.models, self.want_chase, self.destination = Path(folder), models, chase, destination
        self.recorder, self.chase, self.views = None, None, []

    def on_start(self, start):
        from ado.eyes import lights
        reader, town = start["reader"], start["town"]
        layout = reader.eyes.layout
        self.views = [*layout["cameras"], lights.SHARP]
        dt = start["world"].get_settings().fixed_delta_seconds or 0.1
        self.recorder = Recorder(
            self.folder, map_name=town, route=[(x, y) for x, y, _ in start["route"]], offset=reader.offset,
            layout=layout, seed=start["seed"], dt=dt, weather="ClearNoon",
            destination=self.destination or f"{town.removesuffix('_Opt')} free drive", models=self.models,
            lidar_mast=reader.eyes.mount["z"],
            extra=dict(staged=[dict(kind=hazard.kind, words=words(hazard.kind)) for hazard in start["staged"]]))
        if self.want_chase:
            self.chase = Chase(start["world"], start["ego"])
        Lamps.take()

    def on_tick(self, tick):
        reader, ego, raw = tick["reader"], tick["ego"], tick["raw"]
        frame = tick["world"].get_snapshot().frame
        pose, got = ego.get_transform(), reader.readings
        pictures = {name: got[name] for name in CAMERAS if name in got}
        if self.chase is not None:
            pictures["chase"] = self.chase.picture(frame)
        lamps = []
        for light, head, camera, *box in Lamps.take():
            src = self.views[camera]
            view = "front" if src == "front_optical" else src
            arr = got.get(src)
            if arr is not None:
                lamps.append([light, head, view, *box, int(arr.shape[1]), int(arr.shape[0])])
            else:
                lamps.append([light, head, view, *box])
        steer, throttle, brake = tick["control"]
        staged_list = tick.get("staged") or ()
        at_h = next((h for h in staged_list if h.in_encounter and not h.towed), None)
        upcoming_h = at_h or min(
            (h for h in staged_list if h.ready and not h.towed and h.passed is None and -15.0 <= h.station - tick["station"] <= 80.0),
            key=lambda h: abs(h.station - tick["station"]),
            default=None,
        )
        hazard_xy = None
        hazard_kind = None
        if upcoming_h is not None:
            loc = upcoming_h.actors[0].get_location() if upcoming_h.actors and upcoming_h.actors[0].is_alive else upcoming_h.wp.transform.location
            hazard_xy = [round(float(loc.x), 2), round(float(loc.y), 2)]
            hazard_kind = str(upcoming_h.kind)
        events_tick = [
            dict(
                id=f"hazard-{idx}",
                kind=str(h.kind),
                label=words(h.kind)[:1].upper() + words(h.kind)[1:],
                station_m=round(float(h.station), 1),
                phase=("towed" if h.towed else "passed" if h.passed is not None else "active" if h.in_encounter else "ready" if h.ready else "upcoming"),
                triggered=bool(h.triggered is not None or h.entered is not None),
                cleared=bool(h.passed is not None and not h.towed),
                exposed=bool(h.entered is not None),
                exposed_s=round(float(h.entered), 1) if h.entered is not None else None,
                passed=bool(h.passed is not None and not h.towed),
                handled=bool(h.passed is not None and not h.towed),
                violation=bool(h.towed),
            )
            for idx, h in enumerate(staged_list)
        ]
        self.recorder.tick(
            frame=frame, sim_time=tick["t"],
            pose=(pose.location.x, pose.location.y, pose.location.z, pose.rotation.pitch, pose.rotation.yaw,
                  pose.rotation.roll),
            speed_mps=tick["speed"], steer=steer, throttle=throttle, brake=brake, progress_m=tick["station"],
            actors=raw["actors"], ids=reader.eyes.ids, lights=raw["lights"],
            plan=dict(paths=tick["paths"], confidence=tick["confidence"], chosen=tick["chosen"]),
            lamps=lamps, pictures=pictures, lidar=got[reader.eyes.detector.lidar],
            radar={name: got[name] for name in reader.eyes.layout["radars"] if name in got},
            limit_kmh=tick["limit_kmh"], hazard=words(tick["hazard"]) if tick["hazard"] else None,
            collisions=tick["collisions"], red_lights=tick["red_lights"],
            events=events_tick, active_event=hazard_kind, hazard_xy=hazard_xy, hazard_kind=hazard_kind)

    def close(self, summary, tow, **extra):
        """After the drive. Returns the summary the recorder wrote."""
        if self.chase is not None:
            self.chase.close()
        if self.recorder is None:
            raise RuntimeError("The drive ended before its first tick.")
        rows = hazard_rows(summary.get("hazards", []), tow)
        timed = any("start_s" in row for row in rows)
        score = dict(distance_m=summary.get("progress_m"), time_s=summary.get("duration_s"),
                     collisions=summary.get("collisions"), red_lights=summary.get("red_light_violations"),
                     average_kmh=summary.get("mean_speed_kmh"),
                     open_road_speed_over_limit=summary.get("open_road_speed_over_limit"),
                     driving_score=summary.get("driving_score"),
                     hazards_passed=summary.get("hazards_passed"), hazards_to_pass=summary.get("hazards_to_pass"))
        # Without times from the harness, the timeline marks come from the hazard named tick by tick.
        return self.recorder.close(outcome=summary.get("outcome", "complete"), score=score,
                                   hazards=rows if timed else None, staged=rows, traffic=summary.get("traffic"),
                                   chase_missed=self.chase.missed if self.chase is not None else None, harness=summary,
                                   **extra)

    def abandon(self):
        if self.chase is not None:
            self.chase.close()
        if self.recorder is not None:
            for stream in (*self.recorder.streams.values(), *self.recorder.films.values()):
                stream.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brain", type=Path, required=True)
    parser.add_argument("--eyes", type=Path, required=True)
    parser.add_argument("--lamps", type=Path, required=True)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--port", type=int, default=2468)
    parser.add_argument("--length", type=float, default=1800.0, help="route length in metres")
    parser.add_argument("--vehicles", type=int, default=45)
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--hazards", type=int, default=6)
    parser.add_argument("--course", choices=("roam", "hazardous-city"), default="roam")
    parser.add_argument("--variant", type=int, default=0, help="hazardous-city tour variant (0, 1, 2)")
    parser.add_argument("--tow", type=float, default=60.0, help="take a hazard away after the car stood at it this long")
    parser.add_argument("--no-chase", action="store_true", help="no chase camera (one camera less to render)")
    parser.add_argument("--name", help="the recording's name; default roam-<town>-<seed>")
    parser.add_argument("--raw", type=Path, help="where the drive's raw files go; default on C:")
    parser.add_argument("--no-build", action="store_true", help="leave the drive as it is; build it later")
    args = parser.parse_args(argv)
    name = args.name or f"roam-{args.town.removesuffix('_Opt')}-{args.seed}"
    raw = args.raw or Path(os.environ.get("LOCALAPPDATA", "C:/")) / "ADO/show-drives"
    folder = raw / name
    if build.ROOT in folder.resolve().parents:
        parser.error("Recordings of the learned driver stay outside the repository.")
    if (folder / "summary.json").exists():
        parser.error(f"{folder} already holds a drive. Give another --name.")

    Lamps.install()
    import carla
    from ado.brain import roam
    from ado.brain.runtime import Planner
    from ado.eyes import live
    from crosswalk import runtime

    dest = (f"{args.town.removesuffix('_Opt')} Hazardous City · tour {args.variant}"
            if args.course == "hazardous-city" else None)
    keeper = Keeper(folder, dict(brain=str(args.brain), eyes=str(args.eyes), lamps=str(args.lamps)),
                    chase=not args.no_chase, destination=dest)
    planner = Planner(args.brain)
    try:
        with runtime.simulator(args.port, map_name=args.town, with_manager=True, quality="Low") as (world, tm):
            world.set_weather(carla.WeatherParameters.ClearNoon)
            summary, trace = roam.drive(
                world, tm, planner, args.seed, args.length, args.vehicles, args.walkers, args.hazards, tow=args.tow,
                course=args.course, variant=args.variant,
                make_reader=lambda world, ego, points: live.Reader(world, ego, points, args.eyes, args.lamps,
                                                                 pass_v2=planner.pass_v2),
                on_start=keeper.on_start, on_tick=keeper.on_tick)
            kept = keeper.close(summary, args.tow, course=args.course, variant=args.variant)
    except BaseException:
        keeper.abandon()
        raise
    with gzip.open(folder / "roam-trace.jsonl.gz", "wt", encoding="utf8") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in trace)
    print(f"ADO_SHOW_ROAM drove {folder}: {roam.line(summary)}", flush=True)
    if not args.no_build:
        manifest = build.build(folder, build.DEFAULT_OUT / name)
        print(f"ADO_SHOW_ROAM built {build.DEFAULT_OUT / name}: {manifest['ticks']} ticks, cameras "
              f"{manifest['cameras']}, chase film {manifest.get('chase_film')}, chase frames missed "
              f"{kept.get('chase_missed')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Drive the city course on the eyes and the brain once more, keeping what the in-car display wants to show.

    python -m ado.show capture --brain brain.onnx --eyes eyes.onnx --lamps lamps.onnx --seed 343 \
        --speed-drag --near-in-bends --stop-where-planned

This is `python -m ado.eyes.drive` itself: the same course, rig, networks,
follower, scoring and files. While it drives, three things are noted that an
ordinary paired drive lets go of, into `<drive folder>\\show`:

  <camera>.mjpeg     the five cameras' pictures of every tick, as the rig delivered them
  ticks.jsonl.gz     per tick: the eyes' tracker numbers, every path the brain weighed with its confidence,
                     which mapped light heads the lamp reader was shown, the car's full pose, and a thinned
                     sweep of the lidar and the radars the eyes read
  layout.json        where the sensors sit and the map's traffic-light table

Nothing is added to the car and nothing the driver reads is changed: the
pictures and returns are the ones the eyes got on that tick. Afterwards the
drive is built for the display (ado.show.build).

Nothing in ado.eyes or ado.brain is edited. Three of their classes are
swapped at run time for subclasses that remember what passes through them,
the way ado.eyes.drive itself rests v0.7's perception.

Needs the simulator with rendering (the cameras), so it runs only while the PC is free.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import build

CAMERAS = build.CAMERAS
RETURNS = 420               # lidar points kept per tick for the screen
RADAR_EACH = 24             # radar returns kept per corner radar, as v0.7's display keeps
MAST = 2.30                 # the lidar's height above the road: returns are stored as height above ground


def thin(points, count):
    return points[::max(1, math.ceil(len(points) / count))]


def lidar_for_screen(sweep, mast=MAST, count=RETURNS):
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


class Kept:
    """What the swapped classes saw on the tick in hand."""
    plan = None
    lamps = []
    folder = None


def install():
    """Swap the planner, the lamp reader and the drive's witness for ones that remember. Returns nothing."""
    import ado.brain.runtime as brain_runtime
    import ado.eyes.drive as drive
    import ado.eyes.runtime as eyes_runtime
    from ado.eyes import lights, record

    class Planner(brain_runtime.Planner):
        def plan(self, sample):
            paths, confidence = super().plan(sample)
            Kept.plan = dict(paths=np.round(paths, 3).tolist(), confidence=np.round(confidence, 4).tolist(),
                             chosen=int(confidence.argmax()))
            return paths, confidence

    class LampReader(eyes_runtime.LampReader):
        def trusted(self, facts):
            fine = super().trusted(facts)
            if fine:                                     # this head's cut-out goes to the reader on this tick
                Kept.lamps.append([int(facts[key]) for key in ("light", "head", "camera", "left", "top", "right",
                                                              "bottom")])
            return fine

    class Witness(drive.Witness):
        def __getattr__(self, name):
            value = super().__getattr__(name)
            if name != "observe_and_predict":
                return value

            def kept(*args, **kwargs):
                Kept.plan, Kept.lamps = None, []
                control = value(*args, **kwargs)
                self._keep()
                return control
            return kept

        def _open(self):
            reader = self._reader
            folder = Kept.folder
            folder.mkdir(parents=True, exist_ok=True)
            layout = dict(reader.eyes.layout)
            self.__dict__.update(_ticks=gzip.open(folder / "ticks.jsonl.gz", "wt", encoding="utf8"),
                                 _films={name: (folder / f"{name}.mjpeg").open("wb") for name in CAMERAS},
                                 _views=[*layout["cameras"], lights.SHARP])
            (folder / "layout.json").write_text(json.dumps(layout), encoding="utf8")

        def _keep(self):
            import cv2
            if "_ticks" not in self.__dict__:
                self._open()
            reader, got = self._reader, record.Tap.latest
            eyes = reader.eyes
            ids = [int(number) for number in eyes.ids]
            if len(ids) != len(reader.last["actors"]):
                raise RuntimeError("The eyes' tracker numbers do not line up with the road users it listed.")
            pose = reader.ego.get_transform()
            sizes = {}
            for name, film in self.__dict__["_films"].items():
                ok, data = cv2.imencode(".jpg", got[name][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise RuntimeError(f"Could not encode the {name} camera's picture.")
                film.write(data.tobytes())
            views = self.__dict__["_views"]
            lamps = []
            for light, head, camera, left, top, right, bottom in Kept.lamps:
                name = views[camera]
                height, width = sizes.setdefault(name, got[name].shape[:2])
                lamps.append([light, head, name, left, top, right, bottom, int(width), int(height)])
            front, corners = radar_for_screen(got, eyes.layout["radars"])
            sweep = lidar_for_screen(got[eyes.detector.lidar], eyes.mount["z"])
            row = dict(frame=int(record.Tap.frame),
                       pose=[round(v, 4) for v in (pose.location.x, pose.location.y, pose.location.z,
                                                   pose.rotation.pitch, pose.rotation.yaw, pose.rotation.roll)],
                       ids=ids, plan=Kept.plan, lamps=lamps,
                       sensors=dict(lidar_xyz=sweep, lidar=[point[:2] for point in sweep[::2]], radar=front,
                                    corner_radar=corners))
            self.__dict__["_ticks"].write(json.dumps(row, separators=(",", ":")))
            self.__dict__["_ticks"].write(chr(10))

        def save(self, *args, **kwargs):
            for stream in (self.__dict__.get("_ticks"), *self.__dict__.get("_films", {}).values()):
                if stream is not None:
                    stream.close()
            return super().save(*args, **kwargs)

    brain_runtime.Planner = Planner
    eyes_runtime.LampReader = LampReader
    drive.Witness = Witness


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help=f"drive folder; default {build.DEFAULT_OUT}\\drives\\<name>")
    parser.add_argument("--seed", type=int, default=343)
    parser.add_argument("--no-build", action="store_true", help="leave the drive as it is; build it for the display later")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    out = args.out or build.DEFAULT_OUT / "drives" / f"learned-drive-{args.seed}"
    if build.ROOT in out.resolve().parents:
        parser.error("Recordings of the learned driver stay outside the repository.")
    Kept.folder = out / "show"
    install()
    from ado.eyes import drive, queue
    if "--schedule" not in rest and "--crossing-delay" not in rest:
        # The traffic schedule and crossing delay the paired drives of this seed are made with.
        _, schedule, delay = queue.plan(args.seed)
        rest = ["--schedule", schedule, "--crossing-delay", str(delay), *rest]
    result = drive.main(["--out", str(out), "--seed", str(args.seed), *rest])
    if result == 0 and not args.no_build:
        manifest = build.build(out, build.DEFAULT_OUT / out.name)
        print(f"ADO_SHOW_CAPTURE built {build.DEFAULT_OUT / out.name}: {manifest['ticks']} ticks, cameras "
              f"{manifest['cameras']}, grade passed={(manifest['grade'] or {}).get('passed')}", flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

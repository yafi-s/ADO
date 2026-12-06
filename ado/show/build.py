"""Turn a finished learned-driver drive into a recording the in-car display plays.

    python -m ado.show build <drive folder> [--out <folder>]

<drive folder> is what ado.eyes.drive (or ado.show.capture) wrote: trace,
seen, scenes, summary, grade. The result goes to
A:\\ADO-Private-Research\\show\\<name> unless --out says otherwise, never into
the repository:

  replay.json.gz     one frame per tick, as ado.show.screen writes them
  manifest.json      what the drive was, its grade, and what on the screen is perceived and what is given
  entry.json         the line the display's catalogue needs for this recording
  town.json          the town's road geometry for the 3D scene (copied from the repository)
  <camera>.mp4       the car's cameras, when the drive was made by ado.show.capture

A drive made by ado.show.capture carries the tracker's own numbers, every
planned path, each lamp reading and a thinned lidar sweep per tick. For an
older drive those are filled in: the plans by running the planner again on
the saved list (ado.show.replan), numbers by following each road user from
tick to tick, and the light heads from the table of another drive on the
same map. It has no camera footage and no lidar returns, and the screen says so.
"""
import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

from . import screen, towns
from .paths import DEFAULT_OUT, PRIVATE, ROOT

DEFAULT_TABLE = PRIVATE / "eyes/recordings/341-later-gap-d0.0/eyes.json"
CAMERAS = ("front", "left", "right", "rear_left", "rear_right")
FPS = 10


def read_lines(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def posts(map_name):
    path = ROOT / "web/media/map-features" / f"{map_name}.json"
    return json.loads(path.read_text(encoding="utf8")).get("signals", []) if path.is_file() else []


def frames(trace, seen, header, table, *, ticks=None, plans=None, run_id, map_name):
    """Every display frame of a drive. ticks: ado.show.capture's rows, if it made the drive.
    plans: per tick dict(paths, confidence, chosen) in the planner's own frame, for a drive without ticks."""
    if not len(trace) == len(seen) or (ticks is not None and len(ticks) != len(seen)):
        raise ValueError("The drive's files do not hold the same number of ticks.")
    lights = screen.Lights(table, posts(map_name))
    numbering = screen.Numbering(header.get("dt", 0.1))
    out = []
    for index, (row, mine) in enumerate(zip(trace, seen)):
        tick = ticks[index] if ticks is not None else None
        if tick is not None and tick["frame"] != row["frame"]:
            raise ValueError(f"Tick {index}: the capture and the trace are of different simulator frames.")
        plan = tick.get("plan") if tick is not None else plans[index] if plans is not None else None
        if plan is not None:
            plan = dict(plan, paths=screen.plan_world(plan["paths"], mine["ego"], header["offset"]))
        ids = tick["ids"] if tick is not None else numbering.update(mine["actors"])
        read = None
        if tick is not None:
            read = {(light, head): dict(view=screen_camera(camera), pixel_box=box, pixel_size=size)
                    for light, head, camera, *box, size in ((*lamp[:7], lamp[7:9]) for lamp in tick["lamps"])}
        signals = lights.signals(mine["lights"], mine["ego"], read)
        out.append(screen.frame(index, row, mine, route=header["route"], ids=ids, signals=signals, plan=plan,
                                ego_z=tick["pose"][2] if tick is not None else None,
                                sensors=tick.get("sensors") if tick is not None else None, run_id=run_id,
                                destination=row.get("destination", "market-loop"), dt=header.get("dt", 0.1)))
    return out


def screen_camera(name):
    return "front" if name == "front_optical" else name


def encode(source, target, count):
    """A stream of JPEG pictures, one per tick -> an H.264 film the browser steps through tick by tick."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is needed to make the camera films.")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", "-f", "mjpeg", "-framerate", str(FPS),
                    "-i", str(source), "-frames:v", str(count), "-an", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "20", "-g", str(FPS), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
                   check=True)


def build(drive, out, table_path=DEFAULT_TABLE, brain=None, threads=2):
    drive, out = Path(drive), Path(out)
    if ROOT in out.resolve().parents:
        raise ValueError("Recordings of the learned driver stay outside the repository.")
    name = drive.name
    summary = json.loads((drive / "summary.json").read_text(encoding="utf8"))
    roam = summary.get("scenario") == "roam"       # a free drive through a town, not the staged course
    grade_path = drive / "grade.json"
    grade = json.loads(grade_path.read_text(encoding="utf8")) if grade_path.is_file() else None
    scenes = read_lines(drive / "scenes.jsonl.gz")
    header = scenes[0]
    trace, seen = read_lines(drive / "trace.jsonl.gz"), read_lines(drive / "seen.jsonl.gz")
    capture = drive / "show"
    captured = (capture / "ticks.jsonl.gz").is_file()
    notes, ticks, plans, check = [], None, None, None
    if captured:
        ticks = read_lines(capture / "ticks.jsonl.gz")
        layout = json.loads((capture / "layout.json").read_text(encoding="utf8"))
        table = layout["lights"]
    else:
        from ado.brain.runtime import Planner

        from . import replan
        table = json.loads(Path(table_path).read_text(encoding="utf8"))["lights"]
        brain = Path(brain or summary["models"]["brain"])
        planner = Planner(brain, threads)
        pieces = replan.lane_pieces(header["map"], pass_v2=header.get("pass_v2", planner.pass_v2))
        plans = replan.plans(header, seen, planner, pieces)
        check = replan.check(plans, trace)
        if check["differ"]:
            raise ValueError(f"Planning again gave other plans than the drive noted on {check['differ']} of "
                             f"{check['compared']} ticks. Is {brain} the planner that drove?")
        notes = ["No camera footage and no lidar returns were kept from this drive.",
                 "Planned paths were worked out again from the saved list; they match what the drive noted on "
                 f"all {check['compared']} ticks.",
                 "Road-user numbers were given afterwards by following each one from tick to tick."]
    rows = frames(trace, seen, header, table, ticks=ticks, plans=plans, run_id=name, map_name=header["map"])
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "replay.json.gz", "wt", encoding="utf8", compresslevel=6) as stream:
        json.dump(rows, stream, separators=(",", ":"), allow_nan=False)
    shutil.copyfile(towns.town_file(header["map"]), out / "town.json")
    cameras = []
    if captured:
        for camera in CAMERAS:
            source = capture / f"{camera}.mjpeg"
            if source.is_file():
                encode(source, out / f"{camera}.mp4", len(rows))
                cameras.append(camera)
    chase_film = None
    if captured and (capture / "chase.mjpeg").is_file():
        # The chase camera is for a film only: it is not one of the car's views, so the page does not list it.
        from . import chase
        from .roam import CHASE
        chase_film = chase.film(capture / "chase.mjpeg", out / "chase.mp4", ticks, trace, header["offset"], CHASE)
    models = summary.get("models", {})
    label = f"Learned driver · seed {header.get('seed', summary.get('seed'))}"
    if roam:
        town_short = header["map"].removesuffix("_Opt")
        if summary.get("course") == "hazardous-city":
            label = f"Learned driver · {town_short} Hazardous City · tour {summary.get('variant', 0)}"
        else:
            label = f"Learned driver · {town_short} free drive · seed {header.get('seed')}"
    entry = dict(label=label, path=name, cameras=cameras, trial_id=name, manifest=f"./media/{name}/manifest.json",
                 cohort="learned", map_url=f"./media/{name}/town.json", map=header["map"],
                 replay_url=f"./media/{name}/replay.json.gz")
    manifest = dict(trial_id=name, first_frame=rows[0]["frame"], last_frame=rows[-1]["frame"],
                    perception_version=screen.VERSION, perceived=list(screen.PERCEIVED),
                    given=list(screen.GIVEN_ROAM if roam else screen.GIVEN),
                    notes=notes, models={key: Path(value).parent.name if isinstance(value, str) else value
                                         for key, value in models.items()},
                    grade=grade, outcome=summary.get("outcome"), duration_s=summary.get("duration_s"),
                    progress_m=summary.get("progress_m"), route_length_m=summary.get("route_length_m"),
                    events=screen.hazard_events(summary.get("hazards", [])) if roam else summary.get("events", []),
                    roam=roam, score=summary.get("score"), hazards=summary.get("hazards"),
                    staged=summary.get("staged"), traffic=summary.get("traffic"), chase_film=chase_film,
                    seed=header.get("seed"), schedule=header.get("schedule"),
                    map=header["map"], cameras=cameras, ticks=len(rows), captured=captured, plan_check=check)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    (out / "entry.json").write_text(json.dumps(entry, indent=1), encoding="utf8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("drive", type=Path)
    parser.add_argument("--out", type=Path, help=f"default: {DEFAULT_OUT}\\<drive name>")
    parser.add_argument("--light-table", type=Path, default=DEFAULT_TABLE,
                        help="eyes.json of a recording on the same map, for a drive that saved no light table")
    parser.add_argument("--brain", type=Path, help="planner to work the paths out with; default: the one the drive names")
    args = parser.parse_args(argv)
    out = args.out or DEFAULT_OUT / args.drive.name
    manifest = build(args.drive, out, args.light_table, args.brain)
    print(f"ADO_SHOW_BUILD {out}: {manifest['ticks']} ticks, cameras {manifest['cameras'] or 'none'}, "
          f"plan check {manifest['plan_check']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

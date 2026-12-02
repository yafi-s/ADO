"""Drive the Town03 city course with either driver and grade both with one list of checks.

    python -m ado.brain.city teacher --seed 211 --out <folder>
    python -m ado.brain.city student --model <brain.onnx> --seed 212 --out <folder>

`teacher` runs the v0.7 driver with its own cameras, lidar and radar, exactly as
`ado city-drive` does, and saves what the planner would have seen on every
tick. `student` runs the planner on simulator ground truth, camera-free.

The checks are the published City Maneuvers ones (crosswalk.journey_capture).
Two of them read v0.7's own planner state, which the planner does not have, so
the student gets scene-side stand-ins, named in the grade:

  * legal lanes: v0.7 may leave the route's lane while its planner is committed
    to a pass and its whole body is inside the pass's two lanes. The student may
    do so whenever its whole body is inside one of the two lane pairs v0.7 used.
  * separate manoeuvres: v0.7 must show its "yield" phase while it waits beside
    traffic. The student is checked on the physical order alone: it rejoined
    after the cones before it waited behind the slow car.

The check on how crowded the camera views are needs a film and is left out for
both drivers. Neither driver is given stop signs.
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from . import sim

COURSE = dict(destination="market-loop", population_profile="city-maneuvers")
PASSING_LANES = (((67, -2), (67, -1)), ((67, 3), (67, 2)))
V07 = Path(__file__).resolve().parents[2] / "models/city-maneuvers/stationary-driver.json"


def grade(summary, trace, student, readable=False):
    from crosswalk.journey import required_event_kinds
    from crosswalk.journey_capture import _result
    from crosswalk.maneuver_scene import score_sequence
    result = _result(summary, required_event_kinds("Town03_Opt", barriers=True, maneuvers=True))
    failures = list(result["failure_reasons"])
    events = {event["kind"]: event for event in summary["events"]}
    cones, slow = events.get("in-lane-obstruction", {}), events.get("slow-traffic", {})
    rejoined, waited = cones.get("returned_to_route_s"), slow.get("occupied_gap_wait_s")
    ordered = rejoined is not None and waited is not None and rejoined < waited
    if student:
        separate = bool(cones.get("handled") and slow.get("handled") and ordered)
    else:
        separate = bool(cones and slow and score_sequence(summary["events"], trace)["passed"])
    if not separate:
        failures.append("separate_physical_maneuvers_unconfirmed")
    traffic = summary["background_traffic_activity"]
    if traffic["participant_contacts"]:
        failures.append("background_participant_contact")
    if any(v["left_corridor"] for v in traffic["vehicles"]):
        failures.append("background_vehicle_outside_corridor")
    if any(v["maximum_step_m"] > 3. or v["maximum_lane_center_error_m"] > 1.75 for v in traffic["maneuver_vehicles"]):
        failures.append("maneuver_vehicle_discontinuous_or_outside_corridor")
    if summary["sidewalk_activity"]["missing_pedestrians"]:
        failures.append("background_walker_missing")
    # The owner's rule: speed does not fail a drive. How far over the posted limit it went is reported only.
    over = [3.6 * row["speed_mps"] - limit for row in trace
            for limit in [row.get("posted_limit_kmh", row.get("planner", {}).get("posted_limit_kmh"))] if limit]
    handled = [event["kind"] for event in summary["events"] if event["handled"]]
    return dict(passed=not failures, failure_reasons=failures, outcome=summary["outcome"],
                duration_s=summary["duration_s"], progress_m=summary["progress_m"],
                route_length_m=summary["route_length_m"], collisions=summary["collision_events"],
                red_light_violations=summary["red_light_violations"], yield_violations=summary["yield_violations"],
                encounters_handled=len(handled), encounters=len(summary["events"]),
                unhandled=[event["kind"] for event in summary["events"] if not event["handled"]],
                junctions_completed=sum(summary["turns_completed"].values()),
                top_speed_kmh=round(3.6 * max(row["speed_mps"] for row in trace), 1),
                most_over_limit_kmh=round(max(over), 1) if over else None,
                seconds_over_limit=round(0.1 * sum(v > 0.5 for v in over), 1),
                stand_ins=["legal lanes", "separate manoeuvres"] if student else [],
                perception=("simulator ground truth" + (", lights limited to those a camera can read" if readable else ""))
                if student else "cameras, lidar and radar")


def _scene_class(student):
    import carla  # noqa: F401  (the scoring below runs inside the simulator session)
    from crosswalk.journey import JourneyScenario
    from crosswalk.route_maneuvers import RouteManeuvers

    class Course(JourneyScenario):
        made = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            Course.made = self
            if student:
                self.tactical_lane_scoring = True       # the bus approach is scored on its two lanes, as for v0.7

        def metrics(self):
            state = super().metrics()
            if student and state["route_departure"]:
                for source, target in PASSING_LANES:
                    probe = SimpleNamespace(info={"committed": True},
                                            corridor=SimpleNamespace(source_key=source, target_key=target))
                    if RouteManeuvers.legal_footprint(probe, self.ego, self._map):
                        state["route_departure"] = False
                        state["passing_footprint_in_legal_lanes"] = True
                        break
            return state
    return Course


def run(world, args, planner=None):
    from crosswalk.drive import episode
    student = planner is not None
    Course = _scene_class(student)
    scene_factory = partial(Course, barriers=True, maneuver_case=args.schedule,
                            population_profile=COURSE["population_profile"])
    made = {}
    common = dict(max_steps=args.steps, destination=COURSE["destination"], run_id=args.out.name,
                  scene_factory=scene_factory, crossing_delay=args.crossing_delay)
    started = time.time()
    if student:
        pass_v2 = getattr(args, "pass_v2", False) or getattr(planner, "pass_v2", False) is True

        def observer():
            made["reader"] = sim.SceneReader(world, Course.made.ego, Course.made.route, readable=args.readable_lights,
                                             hold=args.light_hold, eyes_reach=args.eyes_reach, pass_v2=pass_v2)
            driver = sim.Driver(planner, made["reader"], sim.Follower(drag_by_speed=args.speed_drag, near_in_bends=args.near_in_bends,
                                             stop_where_planned=args.stop_where_planned))
            if args.record:
                driver = made["recorder"] = sim.Recorder(driver, made["reader"])
            return driver
        if args.film:
            # A chase camera for people to watch. The planner still reads the simulator's ground truth.
            from crosswalk.journey_capture import JourneyWorld
            from crosswalk.showcase import ChaseCapture
            with (args.out / "chase.mjpeg").open("wb") as stream:
                camera = ChaseCapture(1920, 1080, 67, stream)
                try:
                    summary, trace, _, _ = episode(JourneyWorld(world, camera), "journey", args.seed, "ado-brain", None,
                                                   range_only=True, observation_factory=observer, **common)
                finally:
                    camera.close()
                    made["film"] = camera.rows          # where each frame is in the file, and the camera's pose
        else:
            summary, trace, _, _ = episode(world, "journey", args.seed, "ado-brain", None, range_only=True,
                                           observation_factory=observer, **common)
    else:
        from crosswalk.city_drive import LoggedDriver, load_driver
        driver, _, schema = load_driver(V07)
        model = LoggedDriver(driver)

        def observer():
            made["reader"] = sim.SceneReader(world, Course.made.ego, Course.made.route)
            made["recorder"] = sim.Recorder(model.new_observer(), made["reader"])
            return made["recorder"]
        summary, trace, _, _ = episode(world, "journey", args.seed, schema, model, observation_factory=observer,
                                       surround=True, tactical=True, **common)
    summary.update(traffic_schedule=args.schedule, driver="planner" if student else "v0.7",
                   wall_seconds_total=round(time.time() - started, 1))
    return summary, trace, made


def pack(argv):
    """Turn graded teacher drives into planner samples: python -m ado.brain.city pack --runs DIR --out DIR --val 214"""
    import carla
    import numpy as np

    from . import scene
    parser = argparse.ArgumentParser(description=pack.__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="folder of teacher drives")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", nargs="*", type=int, default=[], help="seeds kept whole for scoring")
    parser.add_argument("--readable-lights", type=Path, metavar="EYES_JSON",
                        help="list only the lights a camera could read; the file is the eyes.json of any sensor "
                             "recording of this map (its light table and camera layout)")
    parser.add_argument("--leave-out", nargs="*", type=int, default=[], help="seeds not to use at all (kept for testing)")
    parser.add_argument("--map", type=Path, default=next(Path(__file__).resolve().parents[2].glob(
        ".local/carla-1.0/**/Town03_Opt.xodr"), None), help="OpenDRIVE file of the course's map")
    parser.add_argument("--pass-v2", action="store_true", help="deduplicate overlapping CARLA lane centre lines")
    parser.add_argument("--partial", type=float, metavar="SECONDS",
                        help="also use a failed drive, up to this long before the car last made progress")
    parser.add_argument("--tag", default="", help="word added to the output file names, to keep sets apart")
    parser.add_argument("--drop-unhandled", type=float, nargs=2, metavar=("BEFORE_M", "AFTER_M"),
                        help="leave out ticks from this far before to this far after each encounter the driver got wrong")
    parser.add_argument("--set-back", type=float, default=0.0,
                        help="share of the ticks where the driver stands that also get a copy with the car at rest "
                             "a few metres further back")
    parser.add_argument("--stalled", type=float, default=0.0,
                        help="share of the ticks where the driver keeps going that also get a copy with the car at rest")
    parser.add_argument("--nudges", type=int, default=0,
                        help="extra copies of each moving tick with the car slightly off the driver's line and speed")
    args = parser.parse_args(argv)
    road_map = carla.Map("Town03_Opt", args.map.read_text(encoding="utf8"))
    pieces = sim.map_lane_pieces(road_map, pass_v2=args.pass_v2)
    if args.readable_lights:
        layout = json.loads(args.readable_lights.read_text(encoding="utf8"))
        lights_seen = (layout["lights"], layout["cameras"])
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for folder in sorted(p for p in args.runs.iterdir() if (p / "grade.json").is_file()):
        result = json.loads((folder / "grade.json").read_text(encoding="utf8"))
        header, rows = sim.load_recording(folder / "scenes.jsonl.gz")
        if header["seed"] in args.leave_out:
            continue
        if args.readable_lights:
            rows = [dict(row, lights=sim.readable_lights(row["lights"], row["ego"], *lights_seen)) for row in rows]
        import gzip
        progress, limits = [], []
        with gzip.open(folder / "trace.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                tick = json.loads(line)
                progress.append(tick["progress_m"])
                limits.append(tick.get("posted_limit_kmh", (tick.get("planner") or {}).get("posted_limit_kmh")))
        progress = np.array(progress)
        if len(limits) == len(rows):      # city records one scene for each trace tick, in order
            for row, limit in zip(rows, limits):
                if limit is not None and row.get("posted_limit_kmh") is None:
                    row["posted_limit_kmh"] = limit
        keep, note = np.ones(len(rows), bool), dict(passed=result["passed"])
        if args.drop_unhandled:
            # Around an encounter the driver got wrong, what it did is not a demonstration.
            summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
            for event in summary["events"]:
                if not event["handled"]:
                    keep &= ~((progress >= event["station_m"] - args.drop_unhandled[0])
                              & (progress <= event["station_m"] + args.drop_unhandled[1]))
            note["dropped_ticks"] = int((~keep).sum())
        if not result["passed"]:
            if args.partial is None:
                report[folder.name] = dict(used=False, why=result["failure_reasons"])
                continue
            note.update(why=result["failure_reasons"])
            if result["outcome"] != "complete":
                # What led up to getting stuck is not a demonstration. Keep the drive only while it still went well.
                moving = np.flatnonzero(np.diff(np.maximum.accumulate(progress)) > 0.01)
                last = int(moving[-1]) if len(moving) else 0
                cut = max(0, last - round(args.partial / header["dt"]))
                keep &= np.arange(len(rows)) < cut
                note.update(kept_until_s=round(cut * header["dt"], 1))
        prefix = "val" if header["seed"] in args.val else "train"
        extras = dict(nudges=args.nudges, stalled=args.stalled, set_back=args.set_back) if prefix == "train" else {}
        samples, futures, _ = sim.training_samples(header, rows, pieces, keep, seed=header["seed"], **extras)
        if not samples:
            report[folder.name] = dict(note, used=False)
            continue
        target = args.out / f"{prefix}-carla-{args.tag}{folder.name}.npz"
        with target.open("wb") as stream:
            np.savez_compressed(stream, **scene.stack(samples, futures))
        report[folder.name] = dict(note, used=True, split=prefix, samples=len(samples), ticks=len(rows))
    (args.out / f"manifest{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("ADO_PACK " + json.dumps(report))
    return 0


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["pack"]:
        return pack(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("driver", choices=("teacher", "student"))
    parser.add_argument("--model", type=Path, help="brain.onnx for the student")
    parser.add_argument("--pass-v2", action="store_true", help="student: deduplicate overlapping CARLA lane centre lines")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=212)
    parser.add_argument("--schedule", default="continuous")
    parser.add_argument("--crossing-delay", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--port", type=int)
    parser.add_argument("--quality", default="Low")
    parser.add_argument("--record", action="store_true", help="student: also save what the planner saw on every tick")
    parser.add_argument("--readable-lights", action="store_true",
                        help="student: list only the traffic lights a camera on the car could read")
    parser.add_argument("--stop-where-planned", action="store_true",
                        help="student: when the plan ends at rest, brake to be standing within the distance it covers")
    parser.add_argument("--eyes-reach", action="store_true",
                        help="student: list only road users inside the box the detector covers (100 m behind and ahead, "
                             "52 m to either side)")
    parser.add_argument("--near-in-bends", action="store_true",
                        help="student: steer for a nearer point where the plan turns, so tight corners are not cut")
    parser.add_argument("--speed-drag", action="store_true",
                        help="student: the pedals allow for how little the car slows by itself at a crawl")
    parser.add_argument("--light-hold", type=float, default=0.0, metavar="SECONDS",
                        help="student, with --readable-lights: keep a light listed in its last read colour this long "
                             "after it was last readable, as the sensor stack does (2)")
    parser.add_argument("--film", action="store_true",
                        help="student: film the drive from a chase camera (implies --rendered)")
    parser.add_argument("--rendered", action="store_true", help="student: use a rendering server (still no cameras)")
    args = parser.parse_args(argv)
    if (args.out / "summary.json").is_file():
        parser.error(f"{args.out} already holds a drive")
    from crosswalk.experiment import write_json, write_trace
    from crosswalk.runtime import simulator
    student = args.driver == "student"
    planner = None
    if student:
        if args.model is None:
            parser.error("the student needs --model")
        from .runtime import Planner
        planner = Planner(args.model)
    port = args.port or (2568 if student else 2468)
    options = dict(physics_only=True) if student and not (args.rendered or args.film) else dict(quality=args.quality)
    args.out.mkdir(parents=True, exist_ok=True)
    with simulator(port, map_name="Town03_Opt", **options) as world:
        summary, trace, made = run(world, args, planner)
    write_trace(args.out / "trace.jsonl.gz", trace)
    if "recorder" in made:
        if len(made["recorder"].rows) != len(trace):
            raise RuntimeError(f"{len(made['recorder'].rows)} recorded scenes for {len(trace)} scored frames")
        made["recorder"].save(args.out / "scenes.jsonl.gz", seed=args.seed, schedule=args.schedule,
                              crossing_delay=args.crossing_delay)
    if "film" in made:
        write_json(args.out / "chase-frames.json", made["film"])
    full = args.steps >= 9000
    result = (grade(summary, trace, student, student and args.readable_lights)
              if full or summary["outcome"] != "timeout" else None)
    summary["ego_front_m"] = round(made["reader"].front, 3)
    write_json(args.out / "summary.json", summary)
    if result is not None:
        write_json(args.out / "grade.json", result)
    handled = sum(event["handled"] for event in summary["events"])
    print(f"ADO_CITY {args.driver} seed {args.seed}: {summary['outcome']} at {summary['progress_m']:.1f} of "
          f"{summary['route_length_m']:.1f} m in {summary['duration_s']:.1f} s, {handled}/{len(summary['events'])} "
          f"encounters handled, wall {summary['wall_seconds_total']} s"
          + (f", passed={result['passed']} {result['failure_reasons']}" if result else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

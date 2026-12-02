"""Drive the city course with the planner reading the eyes instead of simulator ground truth.

    python -m ado.eyes.drive --brain brain.onnx --eyes eyes.onnx --lamps lamps.onnx --seed 341 --out <folder>

The course, the scoring and the planner's driver are those of
`python -m ado.brain.city student`. The one difference is where the planner's
object list and light states come from: the car carries v0.7's sensor rig plus
the eyes' own lidar, and ado.eyes.runtime.Eyes turns each tick's readings into
that list. The simulator still supplies the car's own pose and speed, and the
map supplies lanes, route, stop lines and where the traffic-light heads hang.

Next to the usual trace, summary and grade, the folder gets `seen.jsonl.gz`
(what the eyes reported on every tick) and `scenes.jsonl.gz` (the simulator's
ground truth of the same ticks), so a drive can be examined afterwards.

The harness is built around v0.7 and starts v0.7's own camera detectors
whenever cameras are mounted. They have no part in this drive, so they are
replaced by stand-ins that do nothing; nothing in `crosswalk` is edited.
"""
import argparse
import gzip
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from ado.brain import city, sim

from . import record, runtime

PERCEPTION = "eyes: lidar, radar and camera cut-outs of mapped signal heads; own pose and map given"


class _Idle:
    """Stands in for a v0.7 perception part the harness insists on starting."""
    barrier_review, radar_points, view_detections, view_ages = None, [], {}, {}

    def __init__(self, *args, **kwargs):
        pass

    def detect(self, *args, **kwargs):
        return []

    detect_front = detect

    def update(self, *args, **kwargs):
        return []


def rest_v07_perception():
    import crosswalk.drive as drive
    import crosswalk.surround as surround
    import crosswalk.surround_vision as surround_vision
    drive.Detector = _Idle
    surround.SurroundPerception = _Idle
    surround_vision.SurroundDetector = _Idle


class Witness(sim.Recorder):
    """Notes what the eyes reported and what was really there on every tick. The wrapped driver does the driving."""

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name != "observe_and_predict":
            return value

        def noted(*args, **kwargs):
            control = value(*args, **kwargs)
            self.rows.append(self._reader.truth)
            # The detector's own boxes go along, so a changed tracker can be tried on this drive afterwards.
            self.seen.append(dict(self._reader.last, detections=np.round(self._reader.eyes.detections, 3).tolist()))
            return control
        return noted


class Reader(runtime.EyesReader):
    lights_from_truth = False

    def raw(self):
        self.last = super().raw()
        if self.lights_from_truth:
            self.last["lights"] = self.truth["lights"]
        return self.last


def run(world, args, planner, detector, lamp_reader):
    from crosswalk.drive import episode
    Course = city._scene_class(True)
    scene_factory = partial(Course, barriers=True, maneuver_case=args.schedule,
                            population_profile=city.COURSE["population_profile"])
    made = {}

    def observer():
        ego = Course.made.ego
        box = ego.bounding_box
        layout = dict(record.rig_layout(), lights=record.light_table(world),
                      ego=dict(offset=[box.location.x, box.location.y, box.location.z],
                               extent=[box.extent.x, box.extent.y, box.extent.z]))
        eyes = runtime.Eyes(detector, lamp_reader, layout)
        made["reader"] = Reader(world, ego, Course.made.route, eyes, record.Tap,
                                pass_v2=getattr(planner, "pass_v2", False) is True)
        made["reader"].lights_from_truth = args.lights == "truth"
        follower = sim.Follower(drag_by_speed=args.speed_drag, near_in_bends=args.near_in_bends,
                                stop_where_planned=args.stop_where_planned)
        made["witness"] = Witness(sim.Driver(planner, made["reader"], follower), made["reader"])
        made["witness"].seen = []
        return made["witness"]

    started = time.time()
    summary, trace, _, _ = episode(world, "journey", args.seed, "ado-brain-eyes", None, surround=True,
                                   observation_factory=observer, max_steps=args.steps,
                                   destination=city.COURSE["destination"], run_id=args.out.name,
                                   scene_factory=scene_factory, crossing_delay=args.crossing_delay)
    summary.update(traffic_schedule=args.schedule, driver="planner on eyes",
                   wall_seconds_total=round(time.time() - started, 1))
    return summary, trace, made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brain", type=Path, required=True)
    parser.add_argument("--eyes", type=Path, required=True)
    parser.add_argument("--lamps", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=341)
    parser.add_argument("--schedule", default="continuous")
    parser.add_argument("--crossing-delay", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--port", type=int, default=2468)
    parser.add_argument("--quality", default="Low")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--least", type=float, default=0.3, help="confidence a detection needs")
    parser.add_argument("--stop-where-planned", action="store_true",
                        help="follower: when the plan ends at rest, brake to stand within the distance it covers "
                             "(ado.brain.sim.Follower stop_where_planned), as the same option of ado.brain.city student")
    parser.add_argument("--near-in-bends", action="store_true",
                        help="follower: steer no further ahead than where the plan turns (ado.brain.sim.Follower "
                             "near_in_bends), as --near-in-bends does for ado.brain.city student")
    parser.add_argument("--speed-drag", action="store_true",
                        help="follower: reckon with the car slowing less at low speed when both pedals are up "
                             "(ado.brain.sim.Follower drag_by_speed), as --speed-drag does for ado.brain.city student")
    parser.add_argument("--lights", choices=("eyes", "truth"), default="eyes",
                        help="truth: take every light's state from the simulator, to test the detector alone")
    args = parser.parse_args(argv)
    if (args.out / "summary.json").is_file():
        parser.error(f"{args.out} already holds a drive")
    from crosswalk.experiment import write_json, write_trace
    from crosswalk.runtime import simulator

    from ado.brain.runtime import Planner
    planner = Planner(args.brain)
    detector = runtime.Detector(args.eyes, args.threads, args.least)
    lamp_reader = runtime.LampReader(args.lamps) if args.lamps else None
    record.install_tap()
    rest_v07_perception()
    args.out.mkdir(parents=True, exist_ok=True)
    with simulator(args.port, map_name="Town03_Opt", quality=args.quality) as world:
        summary, trace, made = run(world, args, planner, detector, lamp_reader)
    write_trace(args.out / "trace.jsonl.gz", trace)
    witness = made["witness"]
    witness.save(args.out / "scenes.jsonl.gz", seed=args.seed, schedule=args.schedule,
                 crossing_delay=args.crossing_delay)
    with gzip.open(args.out / "seen.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in witness.seen:
            stream.write(json.dumps(row))
            stream.write(chr(10))
    full = args.steps >= 9000
    result = city.grade(summary, trace, True) if full or summary["outcome"] != "timeout" else None
    summary["ego_front_m"] = round(made["reader"].front, 3)
    summary["models"] = dict(brain=str(args.brain), eyes=str(args.eyes), lamps=str(args.lamps) if args.lamps else None,
                             lights=args.lights,
                             follower=dict(drag_by_speed=args.speed_drag, near_in_bends=args.near_in_bends,
                                           stop_where_planned=args.stop_where_planned))
    write_json(args.out / "summary.json", summary)
    if result is not None:
        result["perception"] = PERCEPTION if args.lights == "eyes" else (
            "eyes for road users (lidar and radar); light states from simulator ground truth; own pose and map given")
        write_json(args.out / "grade.json", result)
    handled = sum(event["handled"] for event in summary["events"])
    print(f"ADO_EYES_DRIVE seed {args.seed}: {summary['outcome']} at {summary['progress_m']:.1f} of "
          f"{summary['route_length_m']:.1f} m in {summary['duration_s']:.1f} s, {handled}/{len(summary['events'])} "
          f"encounters handled, wall {summary['wall_seconds_total']} s"
          + (f", passed={result['passed']} {result['failure_reasons']}" if result else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

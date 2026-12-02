"""Closed-loop gate for the planner: drive Town01 cases in CARLA with ground-truth objects.

    python -m ado.brain.gate --model A:\\ADO-Private-Research\\brain\\runs\\<run>\\brain.onnx --out <folder>

Starts a camera-free simulator (no rendering), runs each case for each seed
through the same harness and scoring the rule driver uses
(crosswalk.drive.episode), and writes one summary and trace per drive. A drive
is clean when it finishes the route with no collision and no red-light or yield
violation. Seeds 101-110 are the project's held-out test and are refused here unless --final-test is given.
"""
import argparse
import gzip
import json
from pathlib import Path

from . import sim
from .runtime import Planner

CASES = ("clear", "lead", "pedestrian", "occluded")
SEEDS = (31, 32, 33, 34, 35)
HELD_OUT = range(101, 111)


def clean(summary):
    return (summary["outcome"] == "complete" and not summary["collision_events"]
            and not summary["red_light_violations"] and not summary["yield_violations"])


def drive(world, planner, kind, seed, record=None, readable=False, hold=0.0, speed_drag=False, near_in_bends=False, eyes_reach=False,
          stop_where_planned=False):
    from crosswalk.drive import episode
    from crosswalk.world import Scenario
    made = {}

    def make_scene(*args, **kwargs):
        made["scene"] = Scenario(*args, **kwargs)
        return made["scene"]

    def make_driver():
        made["reader"] = sim.SceneReader(world, made["scene"].ego, made["scene"].route, readable=readable, hold=hold,
                                        eyes_reach=eyes_reach, pass_v2=getattr(planner, "pass_v2", False) is True)
        made["recorder"] = sim.Recorder(sim.Driver(planner, made["reader"], sim.Follower(drag_by_speed=speed_drag, near_in_bends=near_in_bends, stop_where_planned=stop_where_planned)), made["reader"])
        return made["recorder"] if record is not None else sim.Driver(planner, made["reader"], sim.Follower(drag_by_speed=speed_drag, near_in_bends=near_in_bends, stop_where_planned=stop_where_planned))

    summary, rows, _, _ = episode(world, kind, seed, "ado-brain", None, range_only=True,
                                  scene_factory=make_scene, observation_factory=make_driver,
                                  run_id=f"{seed}-{kind}-brain")
    if record is not None:
        record.parent.mkdir(parents=True, exist_ok=True)
        made["recorder"].save(record, seed=seed, kind=kind)
    summary.update(clean=clean(summary), ego_front_m=round(made["reader"].front, 3),
                   ego_front_trained_m=sim.EGO_FRONT_TRAINED, perception="simulator ground truth")
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="brain.onnx exported by ado.brain.train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--port", type=int, default=2468)
    parser.add_argument("--readable-lights", action="store_true",
                        help="list only the traffic lights a camera on the car could read")
    parser.add_argument("--stop-where-planned", action="store_true",
                        help="when the plan ends at rest, brake to be standing within the distance it covers")
    parser.add_argument("--eyes-reach", action="store_true",
                        help="list only road users inside the box the detector covers (100 m behind and ahead, "
                             "52 m to either side)")
    parser.add_argument("--near-in-bends", action="store_true",
                        help="steer for a nearer point where the plan turns, so tight corners are not cut")
    parser.add_argument("--speed-drag", action="store_true",
                        help="the pedals allow for how little the car slows by itself at a crawl")
    parser.add_argument("--light-hold", type=float, default=0.0, metavar="SECONDS",
                        help="with --readable-lights: keep a light listed in its last read colour this long after it "
                             "was last readable, as the sensor stack does (2)")
    parser.add_argument("--final-test", action="store_true",
                        help="allow the held-out seeds 101-110: for the single run on a planner that is frozen")
    parser.add_argument("--record", action="store_true", help="also save what the planner saw on every tick")
    parser.add_argument("--map", default=None, help="CARLA map to drive in (default: the simulator's own, Town01)")
    args = parser.parse_args(argv)
    if any(seed in HELD_OUT for seed in args.seeds):
        if not args.final_test:
            parser.error("seeds 101-110 are the held-out test; pick development seeds, or pass --final-test "
                         "for the one run on a frozen planner")
    from crosswalk import runtime
    planner = Planner(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    options = dict(map_name=args.map) if args.map else {}
    with runtime.simulator(args.port, physics_only=True, **options) as world:
        for kind in args.cases:
            for seed in args.seeds:
                folder = args.out / f"{seed}-{kind}"
                if (folder / "summary.json").is_file():
                    results.append(json.loads((folder / "summary.json").read_text(encoding="utf8")))
                    continue
                try:
                    summary, rows = drive(world, planner, kind, seed,
                                          folder / "scenes.jsonl.gz" if args.record else None, args.readable_lights,
                                          args.light_hold, args.speed_drag, args.near_in_bends, args.eyes_reach,
                                          args.stop_where_planned)
                except Exception as problem:            # a scene this map cannot build is reported, not hidden
                    print(f"{kind:12} seed {seed}: could not run ({type(problem).__name__}: {problem})"[:200], flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                with gzip.open(folder / "trace.jsonl.gz", "wt", encoding="utf8") as stream:
                    stream.writelines(json.dumps(row) + "\n" for row in rows)
                (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
                results.append(summary)
                print(f"{kind:12} seed {seed}: {summary['outcome']:15} progress {summary['progress_m']:6.1f} m of "
                      f"{summary['route_length_m']:.0f}, closest gap {summary['min_hazard_gap_m']:.1f} m", flush=True)
    table = {kind: [r for r in results if r["scenario"] == kind] for kind in args.cases}
    report = {kind: dict(drives=len(rows), clean=sum(r["clean"] for r in rows),
                         outcomes={o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})})
              for kind, rows in table.items()}
    (args.out / "gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("ADO_GATE " + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

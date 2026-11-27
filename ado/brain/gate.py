"""Closed-loop gate for the planner: drive Town01 cases in CARLA with ground-truth objects.

    python -m ado.brain.gate --model A:\\ADO-Private-Research\\brain\\runs\\<run>\\brain.onnx --out <folder>

Starts a camera-free simulator (no rendering), runs each case for each seed
through the same harness and scoring the rule driver uses
(crosswalk.drive.episode), and writes one summary and trace per drive. A drive
is clean when it finishes the route with no collision and no red-light or yield
violation. Seeds 101-110 are the project's held-out test and are refused here.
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


def drive(world, planner, kind, seed):
    from crosswalk.drive import episode
    from crosswalk.world import Scenario
    made = {}

    def make_scene(*args, **kwargs):
        made["scene"] = Scenario(*args, **kwargs)
        return made["scene"]

    def make_driver():
        made["reader"] = sim.SceneReader(world, made["scene"].ego, made["scene"].route)
        return sim.Driver(planner, made["reader"])

    summary, rows, _, _ = episode(world, kind, seed, "ado-brain", None, range_only=True,
                                  scene_factory=make_scene, observation_factory=make_driver,
                                  run_id=f"{seed}-{kind}-brain")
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
    args = parser.parse_args(argv)
    if any(seed in HELD_OUT for seed in args.seeds):
        parser.error("seeds 101-110 are the held-out test; pick development seeds")
    from crosswalk import runtime
    planner = Planner(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with runtime.simulator(args.port, physics_only=True) as world:
        for kind in args.cases:
            for seed in args.seeds:
                folder = args.out / f"{seed}-{kind}"
                if (folder / "summary.json").is_file():
                    results.append(json.loads((folder / "summary.json").read_text(encoding="utf8")))
                    continue
                summary, rows = drive(world, planner, kind, seed)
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

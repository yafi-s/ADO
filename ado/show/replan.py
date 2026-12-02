"""The brain's plans for a drive that was saved without them, worked out again from what the eyes listed.

A paired drive (ado.eyes.drive) keeps the eyes' list of every tick in
`seen.jsonl.gz` but, of the plan, only which candidate was followed, its
confidence and how far it reaches. The planner is a fixed function of the
list, the map and the route, so running it again on the saved list gives the
same paths. `check` compares the three saved numbers of every tick to make
sure it did.

Needs the simulator's Python client (to read the town's road description
from its file; no simulator is started) and onnxruntime.
"""
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def lane_pieces(map_name, *, pass_v2=False):
    """The planner's lanes of a town, read from its OpenDRIVE file as the driving car reads them from the world."""
    import carla

    from ado.brain import sim
    found = sorted((ROOT / ".local").glob(f"carla-*/**/{map_name}.xodr"))
    if not found:
        raise FileNotFoundError(f"No {map_name}.xodr under {ROOT / '.local'}")
    road_map = carla.Map(map_name, found[0].read_text(encoding="utf8"))
    return sim.map_lane_pieces(road_map, pass_v2=pass_v2)


def plans(header, seen, planner, pieces):
    """-> per tick dict(paths (modes, steps, 2) in the planner's frame, confidence (modes,), chosen), or None
    where the route no longer passes the car."""
    from ado.brain import sim
    path = sim.mirror(header["route"])
    out = []
    for row in seen:
        sample = sim.pack(row, header["offset"], pieces, path)
        if sample is None:
            out.append(None)
            continue
        paths, confidence = planner.plan(sample)
        out.append(dict(paths=paths, confidence=confidence, chosen=int(confidence.argmax())))
    return out


def check(plans_, trace):
    """How many ticks' plans differ from what the drive itself noted (chosen candidate, confidence, reach)."""
    differ = compared = 0
    for plan, row in zip(plans_, trace):
        noted = row.get("planner")
        if plan is None or not noted:
            continue
        compared += 1
        chosen = plan["chosen"]
        reach = float(np.hypot(*plan["paths"][chosen][-1]))
        if (chosen != noted["chosen"] or abs(float(plan["confidence"][chosen]) - noted["confidence"]) > 2e-3
                or abs(reach - noted["planned_travel_m"]) > 0.02):
            differ += 1
    return dict(compared=compared, differ=differ)


def world_error(plans_world, seen, seconds=2.0, dt=0.1):
    """Mean distance between where the followed path said the car would be `seconds` on and where it then was.
    A path put into the world the wrong way round (left for right) shows up here as many metres in bends."""
    from ado.brain import scene
    step, point = int(round(seconds / dt)), int(round(seconds / scene.FUTURE_DT))     # point 0 is the car itself
    gaps = []
    for index, plan in enumerate(plans_world):
        if plan is None or index + step >= len(seen) or len(plan) <= point:
            continue
        x, y = seen[index + step]["ego"][:2]
        gaps.append(math.hypot(plan[point][0] - x, plan[point][1] - y))
    return float(np.mean(gaps)) if gaps else float("nan")

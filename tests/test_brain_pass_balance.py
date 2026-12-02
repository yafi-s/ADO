"""Audit the supplied augmentation recipe on fixed, synthetic packed route mixes.

Run with ``python -m tests.test_brain_pass_balance --output PATH``. To compare a
snapshot, use the same module with ``--implementation-root ROOT``. ``--legacy``
measures the recipe without the pass-v2 flag. These fixtures are synthetic.
"""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--implementation-root", type=Path)
    cli.add_argument("--legacy", action="store_true")
    cli.add_argument("--output", type=Path)
    command = cli.parse_args()
    if command.implementation_root is not None:
        implementation = command.implementation_root.resolve()
        if not (implementation / "ado" / "brain" / "train.py").is_file():
            cli.error("--implementation-root must contain ado/brain/train.py")
        sys.path.insert(0, str(implementation))

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import losses, pass_lanes, pass_targets, scene, train
    from ado.brain.model import LOGGED_TOLERANCE
    from ado.brain.pass_probes import _bends
    from tests.test_brain_pass_mix import (EXTRA_SCENES, SUPPLIED_RECIPE, _digest,
                                          _point, _road_pieces, _sample)


SEEDS = (917, 1601, 3583)
VARIATIONS = tuple(np.linspace(-1., 1., 12))
# The primary distribution and seeds were fixed before measuring either version.
# Each block contributes the same number of rows. Restrictive blocks include
# controls, ambiguous geometry, partial map support, and observed interference.
PRIMARY = (
    "red at 13", "red at 23", "red at 32", "red at 41", "stop sign at 23",
    "green at 17", "green at 25", "crossing at 14", "crossing at 28",
    "fork at 10", "fork at 21", "sharp left", "sharp right",
    "single lane", "packed single lane", "partial neighbor",
    "moving flank conflict", "pedestrian ahead",
    "empty through road", "straight stalled car", "compact parking at rest", "taper at 3m centre",
    "taper at 3m bumper gap", "half-parked van", "open left bend", "open right bend",
    "packed existing lead", "packed empty road",
)
OPEN = (
    "empty through road", "straight stalled car", "compact parking at rest", "taper at 3m centre",
    "taper at 3m bumper gap", "half-parked van", "open left bend", "open right bend",
    "green after return", "moving flank far", "packed existing lead", "packed empty road",
    "packed no spare actor", "packed taper", "clear recovery", "occupied recovery",
)
CONTROLS = (*PRIMARY[:13], "yellow at 23")
BOX_KINDS = ("car", "van_or_long_vehicle", "cone", "pedestrian")


def _sharp(station, lateral, turn):
    station, lateral = np.broadcast_arrays(station, lateral)
    approach = np.minimum(station, 15.)
    tail = np.maximum(station - 15., 0.)
    angle = np.where(tail > 0, turn, 0.)
    return np.stack((approach + tail * np.cos(angle) - lateral * np.sin(angle),
                     tail * np.sin(angle) + lateral * np.cos(angle)), axis=-1)


def _restrictive_sample(name, variation):
    """A through-route recording with no invented blockers at the ambiguous site."""
    pieces = _road_pieces("empty through road", 0.)
    speed = 5. + .5 * variation
    control, actors = [], []
    stations = scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1)
    travelled = speed * scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    route, future = _point(stations), _point(travelled)
    if " at " in name:
        case, at = name.rsplit(" at ", 1)
        location = float(at) + variation
        if case in ("red", "yellow", "green", "stop sign"):
            control = [(case.replace(" ", "_"), location, 0.)]
            if case != "green":
                future = _point(np.minimum(travelled, location - scene.EGO_HALF_LENGTH - 2.))
        if case == "crossing":
            across = np.linspace(-9., 9., scene.LANE_POINTS)
            pieces = np.concatenate((pieces, np.stack((np.full_like(across, location), across), axis=-1)[None]))
        if case == "fork":
            forward = location + scene.LANE_SPACING * np.arange(scene.LANE_POINTS)
            branch = _point(forward, 3.5 + 0.1 * (forward - location))
            pieces = np.concatenate((pieces, branch[None]))
    if name.startswith("sharp"):
        turn = math.radians((53. + 5. * variation) * (1. if name.endswith("left") else -1.))
        route, future = _sharp(stations, 0., turn), _sharp(travelled, 0., turn)
        pieces = _sharp(pieces[..., 0], pieces[..., 1], turn)
    return scene.make_sample(speed, scene.Frame(0., 0., 0.), actors, pieces, control, route, 13.9), future


def _batch(names):
    rows = [(_restrictive_sample if name in CONTROLS else _sample)(name, variation)
            for name in names for variation in VARIATIONS]
    samples, targets = zip(*rows)
    data = {key: torch.from_numpy(value) for key, value in scene.stack(samples, targets).items()}
    marked_extra = torch.tensor([name in EXTRA_SCENES for name in names]).repeat_interleave(len(VARIATIONS))
    return train.inputs_at(data, torch.arange(len(rows))), data["future"], marked_extra


def _apply(inputs, future, extra, seed, *, legacy=False, options=()):
    flag = [] if legacy else ["--pass-v2"]
    args = train.training_parser().parse_args(["--data", ".", "--out", ".", *flag, *SUPPLIED_RECIPE, *options])
    recorded = {key: value.clone() for key, value in inputs.items()}
    source = ({"extra_rows": extra} if extra is not None
              and "extra_rows" in inspect.signature(train.training_examples).parameters else {})
    outcomes = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        result, labels, _ = train.training_examples(recorded, future.clone(), args, outcomes=outcomes, **source)
    return result, labels, outcomes


def _fractions(numerator, denominator):
    count, total = int(numerator), int(denominator)
    return {"count": count, "of": total, "rate": count / total if total else None}


def _per_row(label):
    return label.reshape(len(label), -1).any(1)


def _blockers(inputs):
    boxes = inputs["agents"]
    path = torch.cat((torch.zeros_like(inputs["route"][:, :1]), inputs["route"]), dim=1)
    station, side = train._route_coordinates(boxes[..., :2], path)
    size = boxes[..., 6:8]
    still = boxes[..., 4:6].norm(dim=-1) < .3
    car = boxes[..., 8] > 0
    van = car & (size[..., 0] >= 5.)
    pedestrian = boxes[..., 9] > 0
    cone = (boxes[..., 8:11] == 0).all(-1) & (size.amax(-1) <= 1.35)
    kinds = torch.stack((car & ~van, van, cone, pedestrian), dim=-1)
    # Include the first cone of a staggered taper where its physical footprint
    # intrudes into the ego strip, allowing a small packing/pose tolerance.
    eligible = (inputs["agent_mask"] & kinds[..., :3].any(-1) & (station >= 2.5) & (station < 46.)
                & (side.abs() <= 1.25 + size[..., 1] / 2 + .38 * cone))
    return kinds, still, station, eligible


def _with_box_contact(inputs, future):
    """Sweep constant-velocity packed boxes against each interpolated target."""
    times = torch.arange(161) * (scene.FUTURE_DT / 20)
    result = []
    for rows in torch.arange(len(future)).split(32):
        gap = pass_targets.label_box_gaps(future[rows].float(), times, inputs["agents"][rows])
        result.append(_per_row((gap <= 0.) & inputs["agent_mask"][rows, None]))
    return torch.cat(result)


def _launch_ok(target, speed):
    dt = scene.FUTURE_DT
    increments = _travel(target)
    time = dt * torch.arange(1, 1 + target.shape[1])
    reachable = (increments.cumsum(1) <= speed[:, None] * time + 2 * time.square() + 1e-4).all(1)
    velocity = target.diff(dim=1, prepend=torch.zeros_like(target[:, :1])) / dt
    first = (velocity[:, 0] - torch.stack((speed, torch.zeros_like(speed)), dim=1)).norm(dim=1)
    later = velocity.diff(dim=1).norm(dim=-1).amax(1)
    return reachable & ((speed >= .5) | ((first <= 2 * dt + 1e-4) & (later <= 4 * dt + 1e-4)))


def _audit_passes(inputs, future, passing):
    """Check the emitted labels independently of objective masks and source names."""
    valid = passing.clone()
    rejects = {name: 0 for name in ("dense_box_contact", "off_mapped_lane", "rest_launch", "no_visible_departure",
                                    "no_home_blocker", "nonfinite")}
    all_kinds, still, station, eligible = _blockers(inputs)
    # A pass counts its nearest actual home-lane blocker, including a moving
    # one. Fast through traffic cannot be the standstill/close-distance source.
    eligible &= inputs["agents"][..., 4:6].norm(dim=-1) <= 3.2
    distance, nearest = station.masked_fill(~eligible, float("inf")).min(1)
    rows = torch.arange(len(future))
    kinds = all_kinds[rows, nearest] & eligible.any(1)[:, None]
    blocker_still = still[rows, nearest] & eligible.any(1)
    for rows in passing.nonzero().flatten().split(32):
        if not len(rows):
            continue
        selected = {key: value[rows] for key, value in inputs.items()}
        target = future[rows].float()
        centres = losses.ego_circle_centres(target[:, None])
        offroad = losses.offroad_penalty(centres, selected["lanes"], selected["lane_mask"])
        path = torch.cat((torch.zeros_like(selected["route"][:, :1]), selected["route"]), dim=1)
        _, side = train._route_coordinates(target, path)
        failures = {
            "dense_box_contact": _with_box_contact(selected, target),
            "off_mapped_lane": _per_row(offroad > .005) | ~selected["lane_mask"].any(1),
            "rest_launch": ~_launch_ok(target, selected["ego"][:, 0]),
            "no_visible_departure": side.abs().amax(1) < .65,
            "no_home_blocker": ~eligible[rows].any(1),
            "nonfinite": ~torch.isfinite(target).all(dim=(1, 2)),
        }
        for name, failed in failures.items():
            rejects[name] += int(failed.sum())
            valid[rows] &= ~failed
    return valid, rejects, distance, kinds, blocker_still


def _loss_rates(inputs, future, outcomes, legacy, cohorts):
    selected = {name: torch.empty_like(outcomes["pass"]) for name in ("collision", "offroad")}
    supports = torch.empty((len(future), scene.FUTURE_STEPS), dtype=torch.bool)
    collision_api = inspect.signature(losses.collision_penalty).parameters
    lane_api = inspect.signature(losses.offroad_penalty).parameters
    centre_api = inspect.signature(losses.ego_circle_centres).parameters
    collision_flags = {"pass_v2": not legacy} if "pass_v2" in collision_api else {}
    lane_flags = {"skip_full": not legacy} if "skip_full" in lane_api else {}
    for rows in torch.arange(len(future)).split(64):
        pose = outcomes.get("perturb_pose")
        pose_args = {"perturb_pose": pose[rows]} if not legacy and "perturb_pose" in collision_api and pose is not None else {}
        prior = outcomes.get("perturbed")
        centre_args = {"perturbed": prior[rows]} if not legacy and prior is not None and "perturbed" in centre_api else {}
        if "perturb_pose" in centre_api:
            centre_args.update(pose_args)
        centres = losses.ego_circle_centres(future[rows, None], **centre_args)
        collision = losses.collision_penalty(centres, inputs["agents"][rows], inputs["agent_mask"][rows],
                                             **collision_flags, **pose_args)
        lanes, lane_mask = inputs["lanes"][rows], inputs["lane_mask"][rows]
        if "return_coverage" in lane_api and not legacy:
            offroad, covered = losses.offroad_penalty(centres, lanes, lane_mask, **lane_flags,
                                                       return_coverage=True, **pose_args)
        else:
            offroad = losses.offroad_penalty(centres, lanes, lane_mask, **lane_flags)
            pieces = (lanes.diff(dim=-2).norm(dim=-1) > 0).any(-1) & lane_mask
            covered = pieces.any(1)
            if lane_flags.get("skip_full"):
                covered &= ~lane_mask.all(1)
            covered = covered[:, None, None].expand_as(offroad)
        selected["collision"][rows] = _per_row(collision > LOGGED_TOLERANCE)
        selected["offroad"][rows] = _per_row(offroad > LOGGED_TOLERANCE)
        supports[rows] = covered[:, 0]
    output = {}
    have_coverage = supports.any(1)
    full_lanes = inputs["lane_mask"].all(1)
    full_actors = inputs["agent_mask"].all(1)
    for name, rows in cohorts.items():
        for scope, partition in ((name, rows), (f"{name}_packed_lanes", rows & full_lanes),
                                 (f"{name}_packed_actors", rows & full_actors)):
            covered = partition & have_coverage
            output[scope] = {
                "collision_masked": _fractions((partition & selected["collision"]).sum(), partition.sum()),
                "offroad_masked_all_rows": _fractions((partition & selected["offroad"]).sum(), partition.sum()),
                "offroad_masked_with_coverage": _fractions((covered & selected["offroad"]).sum(), covered.sum()),
                "offroad_rows_with_coverage": _fractions(covered.sum(), partition.sum()),
                "offroad_rows_supervised": _fractions((covered & ~selected["offroad"]).sum(), partition.sum()),
                "offroad_rows_with_full_coverage": _fractions((partition & supports.all(1)).sum(), partition.sum()),
                "offroad_rows_with_partial_coverage": _fractions((covered & ~supports.all(1)).sum(), partition.sum()),
                "offroad_waypoints_with_coverage": _fractions(supports[partition].sum(), partition.sum() * scene.FUTURE_STEPS),
                "offroad_waypoints_supervised": _fractions((supports[partition] & ~selected["offroad"][partition, None]).sum(),
                                                         partition.sum() * scene.FUTURE_STEPS),
            }
    return output


def _travel(path):
    return path.diff(dim=1, prepend=torch.zeros_like(path[:, :1])).norm(dim=-1)


def _measurement(inputs, future, extra, scene_rows, seed, legacy):
    out, labels, outcomes = _apply(inputs, future, extra, seed, legacy=legacy)
    digest = _digest(inputs, future) if extra is None else _digest(inputs, future, extra)
    assigned, waiting, stopping, recovering = (outcomes[key] for key in ("pass", "wait", "stop", "recovery"))
    if extra is None:
        extra = torch.zeros_like(assigned)
    passing, rejects, distance, kinds, still = _audit_passes(out, labels, assigned)
    route_changed = (out["route"] != inputs["route"]).any(dim=(1, 2))
    bend = _bends(out["route"].float())
    travel = _travel(labels)
    curtailed = travel.sum(1) + .15 < _travel(future).sum(1)
    stop_slot = outcomes.get("stop_slot", torch.full((len(future),), scene.AGENTS - 1))
    real_slot = stop_slot >= 0
    rows, slots = torch.arange(len(future)), stop_slot.clamp_min(0)
    box_kinds, box_still, box_distance, home_blocker = _blockers(out)
    box_visible = real_slot & out["agent_mask"][rows, slots]
    held = (out["ego"][:, 0] < .5) & (travel.sum(1) < .15) & (box_distance[rows, slots] < 9.)
    effective = stopping & box_visible & (curtailed | held)
    settled = effective & (travel[:, -1] <= .15 * scene.FUTURE_DT)
    no_contact = torch.zeros_like(settled)
    if settled.any():
        no_contact[settled] = ~_with_box_contact({key: value[settled] for key, value in out.items()}, labels[settled])
    typed_stops = stopping & box_visible & box_still[rows, slots]
    stop_kind = {kind: typed_stops & box_kinds[rows, slots, index] for index, kind in enumerate(BOX_KINDS)}
    diagnosed = stop_kind["car"] | stop_kind["van_or_long_vehicle"] | stop_kind["cone"]
    station_stops = outcomes.get("stationary_stop", diagnosed)
    assigned_stop_types_disagreement = station_stops ^ diagnosed
    settled_contact = settled & ~no_contact
    effective_station_stops = station_stops & settled & no_contact & ~waiting & ~assigned
    new_home_blocker = (home_blocker & box_still & ~inputs["agent_mask"]).any(1)
    waiting_contact = torch.zeros_like(waiting)
    if waiting.any():
        waiting_contact[waiting] = _with_box_contact({key: value[waiting] for key, value in out.items()}, labels[waiting])
    route = torch.cat((torch.zeros_like(out["route"][:, :1]), out["route"]), dim=1)
    control_at, _ = train._route_coordinates(out["controls"][..., :2], route)
    on_route = (out["controls"][..., 6] > 0) & out["control_mask"]
    queue_line = on_route & ((out["controls"][..., 2] > 0) | (out["controls"][..., 5] > 0))
    hold_line = queue_line | (on_route & (out["controls"][..., 3] > 0))
    at, _ = train._route_coordinates(labels, route)
    crossed_red_or_stop = ((at.amax(1)[:, None] + scene.EGO_HALF_LENGTH > control_at + .05) & hold_line).any(1)
    stop_boxes = out["agents"][rows, slots].float()
    _, route_heading = train._along(route, box_distance[rows, slots])
    box_heading = stop_boxes[:, 2:4]
    box_normal = torch.stack((-box_heading[:, 1], box_heading[:, 0]), dim=-1)
    extent = .5 * ((route_heading * box_heading).sum(1).abs() * stop_boxes[:, 6]
                   + (route_heading * box_normal).sum(1).abs() * stop_boxes[:, 7])
    until_line = control_at - (box_distance[rows, slots] + extent)[:, None]
    queued_stop = station_stops & (queue_line & (until_line >= 0.) & (until_line <= 3.)).any(1)
    all_rows = torch.ones_like(passing)
    pass_source = {
        "extra_bend": outcomes.get("extra_bend_pass", extra & bend & ~route_changed),
        "synthetic_bend": outcomes.get("synthetic_bend_pass", ~extra & bend & route_changed),
        "main_unchanged_bend": ~extra & bend & ~route_changed,
        "bend_at_least_20_degrees": bend,
        "close_under_5m": distance < 5.,
        "close_5_through_8m": (distance >= 5.) & (distance <= 8.),
        "from_rest_below_point_5mps": out["ego"][:, 0] < .5,
        "standing_blocker": still,
        "packed_actors": out["agent_mask"].all(1),
        "packed_lanes": out["lane_mask"].all(1),
    }
    certified = int(passing.sum())
    by_scene = {}
    for name, block in scene_rows.items():
        edits = ((out["agents"][block] != inputs["agents"][block]).any(-1)
                 | (out["agent_mask"][block] != inputs["agent_mask"][block]))
        by_scene[name] = {
            "rows": len(block), "assigned_pass": int(assigned[block].sum()),
            "physical_pass": int(passing[block].sum()), "traffic_wait": int(waiting[block].sum()),
            "general_stop": int(stopping[block].sum()), "standing_stops": int(station_stops[block].sum()),
            "standing_stops_queued_at_control": int(queued_stop[block].sum()),
            "effective_contact_free_standing_stops": int(effective_station_stops[block].sum()),
            "pedestrian_stops": int(stop_kind["pedestrian"][block].sum()), "recovery": int(recovering[block].sum()),
            "new_active_actors": int((edits & out["agent_mask"][block] & ~inputs["agent_mask"][block]).sum()),
            "new_stationary_home_blockers": int(new_home_blocker[block].sum()),
            "crossed_red_or_stop_line": int(crossed_red_or_stop[block].sum()),
            "wait_with_contact": int(waiting_contact[block].sum()),
            "pass_rows": assigned[block].nonzero().flatten().tolist(),
            "wait_rows": waiting[block].nonzero().flatten().tolist(),
            "recovery_rows": recovering[block].nonzero().flatten().tolist(),
        }
    return {
        "seed": seed, "rows": len(future), "input_sha256": digest,
        "assigned_pass": int(assigned.sum()), "physical_pass": certified, "pass_rejections": rejects,
        "traffic_wait": int(waiting.sum()), "wait_with_contact": int(waiting_contact.sum()),
        "crossed_red_or_stop_line": int(crossed_red_or_stop.sum()), "general_stop": int(stopping.sum()),
        "effective_stop_or_hold": int(effective.sum()), "settled_stop": int(settled.sum()),
        "settled_stop_contact": int(settled_contact.sum()),
        "settled_stop_contact_by_kind": {kind: int((mask & settled_contact).sum()) for kind, mask in stop_kind.items()},
        "standing_stops_per_physical_pass": _fractions(int(station_stops.sum()), certified),
        "contact_free_settled_standing_stops_per_physical_pass": _fractions(int(effective_station_stops.sum()), certified),
        "standing_stop_kinds": {kind: int(mask.sum()) for kind, mask in stop_kind.items()},
        "standing_stops_queued_at_control": int(queued_stop.sum()),
        "standing_stop_type_disagreement": int(assigned_stop_types_disagreement.sum()),
        "pass_sources": {name: _fractions(int((mask & passing).sum()), certified)
                         for name, mask in pass_source.items()},
        "physical_pass_blocker_kinds": {kind: int((passing & kinds[:, index]).sum())
                                       for index, kind in enumerate(BOX_KINDS)},
        "recovery_selected": int(recovering.sum()), "recovery_sampling": outcomes.get("recovery_counts", {}),
        "overlapping_pass_wait_stop_recovery": int((torch.stack((assigned, waiting, stopping, recovering)).sum(0) > 1).sum()),
        "loss_masks": _loss_rates(out, labels, outcomes, legacy, {"all": all_rows, "physical_pass": passing}),
        "scenes": by_scene,
    }


def _scene_rows(names):
    groups = {}
    for row, name in enumerate(names):
        groups.setdefault(name, []).append(row)
    return groups


def _implementation_files():
    directory = Path(train.__file__).resolve().parent
    names = ("scene.py", "train.py", "pass_lanes.py", "pass_targets.py", "pass_bends.py", "pass_probes.py",
             "pass_kinematics.py", "losses.py", "model.py")
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in names if (directory / name).is_file()}


def comparison(legacy=False):
    implementation_files = _implementation_files()
    combined = {}
    for name, scenes in (("restrictive_primary", PRIMARY), ("open_reference", OPEN)):
        inputs, future, extra = _batch(scenes)
        scene_rows = _scene_rows(name for name in scenes for _ in VARIATIONS)
        runs = [_measurement(inputs, future, extra, scene_rows, seed, legacy) for seed in SEEDS]
        numerator = sum(run["standing_stops_per_physical_pass"]["count"] for run in runs)
        denominator = sum(run["physical_pass"] for run in runs)
        combined[name] = {"scenes": scenes, "runs": runs, "standing_stops_per_physical_pass": _fractions(numerator, denominator)}
    return {
        "implementation": str(Path(train.__file__).resolve()), "legacy": legacy, "synthetic": True,
        "implementation_files": implementation_files,
        "seeds": SEEDS, "variations": VARIATIONS, "recipe": SUPPLIED_RECIPE,
        "definitions": {
            "physical_pass": "Assigned pass with a visible departure and active slow home-lane blocker, finite labels, "
                             "no dense box contact, mapped footprint at label steps, and a valid launch from rest. "
                             "Pass-v2 also performs its own certificate through the return point. Legacy lacks that certificate.",
            "standing_stop": "Every retained assigned general obstacle stop for a stationary car, long vehicle, "
                             "or cone, including unchanged, unsafe, or nonbinding targets. Uses the trainer's "
                             "stationary_stop outcome where available and the exact inserted box otherwise. "
                             "Pedestrians and traffic waits are separate.",
            "contact_free_settled_standing_stop": "Subset whose target is curtailed relative to input or held from "
                             "rest, visibly settled at horizon end, and has no dense box contact.",
            "close_distance": "Arc distance to the nearest active slow home-lane blocker centre, in metres.",
            "coverage": "Objective label coverage before masking for logged violation. Packed means lane tokens at capacity.",
            "pass_sources": "Synthetic and extra bends use outcome records when available. Final bend, close, and rest "
                            "counts are measured from the resulting inputs and can overlap.",
        },
        "mixes": combined,
    }


@unittest.skipIf(torch is None, "requires PyTorch")
class StationaryLabelBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_restricted_geometry_never_gains_an_unproved_stationary_obstruction(self):
        names = ("fork at 10", "fork at 21", "sharp left", "sharp right", "crossing at 14", "partial neighbor")
        inputs, future, extra = _batch(names)
        lanes = pass_lanes.find_lanes(inputs, future, fallback=True)
        self.assertFalse(lanes.usable.any(), "the fixtures should lack a certified passing corridor")
        out, _, outcomes = _apply(inputs, future, extra, SEEDS[0], options=(
            "--obstacles", "1", "--company", "0", "--headings", "0", "--stalls", "0",
            "--route-offsets", "0", "--limit-dropout", "0", "--no-augment"))
        _, still, _, home_blocker = _blockers(out)
        self.assertFalse(outcomes["pass"].any())
        self.assertFalse(outcomes["wait"].any())
        self.assertFalse(outcomes["stationary_stop"].any())
        self.assertFalse((home_blocker & still & ~inputs["agent_mask"]).any())

        # A side placement can also introduce a parked vehicle at the crossing.
        # Use a fractional obstacle share so both home and side draws are exercised.
        aside, _, _ = _apply(inputs, future, extra, SEEDS[0], options=(
            "--obstacles", ".55", "--company", "0", "--headings", "0", "--stalls", "0",
            "--route-offsets", "0", "--limit-dropout", "0", "--no-augment"))
        stationary = (aside["agents"][..., 4:6].norm(dim=-1) < .01) & (aside["agents"][..., 9] == 0)
        added = aside["agent_mask"] & ~inputs["agent_mask"]
        self.assertFalse((added & stationary & ~lanes.ordinary_road[:, None]).any())

    def test_retain_real_queue_and_single_lane_stops_without_stopping_for_unrelated_controls(self):
        inputs, future, extra = _batch(("empty through road",) * 3)
        rows = torch.arange(len(future))
        slots = pass_targets.actor_slot(inputs)
        # Locate the very same seeded proposal the entry point will generate.
        # The counterfactual changes only the control kind and its placement.
        marks = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEEDS[0])
            proposed, _ = train.add_obstacles(inputs, future, 1., 2 / 3, outcomes=marks, slots=slots)
        boxes = proposed["agents"][rows, slots]
        front = boxes[:, 0] + boxes[:, 6] / 2
        in_range = marks["stationary_obstacle"] & (front >= 12.) & (front <= 24.)
        self.assertTrue(in_range.any(), "the seeded proposals must include an in-range stationary box")
        options = ("--passes", "0", "--obstacles", "1", "--company", "0", "--headings", "0",
                   "--stalls", "0", "--route-offsets", "0", "--limit-dropout", "0", "--no-augment")
        for control_name, control_feature, stop_line_offset, expected in (
            ("queued red", 2, 1.25, True), ("queued stop sign", 5, 1.25, True),
            ("unrelated red", 2, 10., False), ("yellow", 3, 1.25, False), ("green", 4, 1.25, False),
        ):
            with self.subTest(control=control_name):
                controlled = dict(inputs, controls=inputs["controls"].clone(), control_mask=inputs["control_mask"].clone())
                line = front + stop_line_offset
                controlled["controls"][:, 0, 0] = line
                controlled["controls"][:, 0, control_feature] = 1
                controlled["controls"][:, 0, 6] = 1
                controlled["control_mask"][:, 0] = True
                logged = future.clone()
                if control_feature != 4:
                    logged[..., 0] = torch.minimum(logged[..., 0], (line - scene.EGO_HALF_LENGTH - 2)[:, None])
                out, target, outcomes = _apply(controlled, logged, extra, SEEDS[0], options=options)
                self.assertEqual(bool(outcomes["stationary_stop"][in_range].any()), expected)
                self.assertFalse(outcomes["pass"][in_range].any())
                self.assertFalse(outcomes["wait"][in_range].any())
                if expected:
                    stopped = in_range & outcomes["stationary_stop"]
                    self.assertTrue(out["agent_mask"][stopped, slots[stopped]].all())
                    self.assertTrue((target[stopped, :, 0].amax(1) + scene.EGO_HALF_LENGTH < line[stopped]).all())
                    self.assertFalse(_with_box_contact({key: value[stopped] for key, value in out.items()}, target[stopped]).any())
                else:
                    self.assertTrue(torch.equal(out["agent_mask"][in_range], controlled["agent_mask"][in_range]))
                    self.assertTrue(torch.equal(target[in_range], logged[in_range]))
        single, single_future, single_extra = _batch(("single lane",) * 3)
        out, target, marks = _apply(single, single_future, single_extra, SEEDS[0], options=options)
        held = in_range & marks["stationary_stop"]
        self.assertTrue(held.any())
        self.assertGreater(int((held & (_travel(target).sum(1) < _travel(single_future).sum(1))).sum()), 0)
        self.assertFalse((marks["pass"] | marks["wait"]).any())

    def test_no_release_through_an_observed_blocker_at_a_restricted_site(self):
        names = ("fork at 10", "sharp left", "crossing at 14", "red at 23")
        inputs, future, extra = _batch(names)
        inputs["agents"][:, 0, :8] = torch.tensor([13., 0., 1., 0., 0., 0., 4.6, 2.])
        inputs["agents"][:, 0, 8] = 1
        inputs["agent_mask"][:, 0] = True
        future[..., 0].clamp_max_(6.)
        future[..., 1] = 0.
        out, target, outcomes = _apply(inputs, future, extra, SEEDS[0], options=(
            "--obstacles", "0", "--company", "0", "--headings", "0", "--stalls", "0",
            "--route-offsets", "0", "--limit-dropout", "0", "--no-augment"))
        self.assertFalse((outcomes["pass"] | outcomes["wait"]).any())
        self.assertTrue(torch.equal(out["agent_mask"], inputs["agent_mask"]))
        self.assertTrue(torch.equal(out["agents"], inputs["agents"]))
        self.assertTrue(torch.equal(target, future))

    def test_recovery_uses_only_rows_left_by_passes_waits_and_stops(self):
        names = ("empty through road", "straight stalled car", "moving flank conflict", "open left bend",
                 "packed existing lead", "clear recovery", "single lane")
        inputs, future, extra = _batch(names)
        base = ("--obstacles", ".35", "--company", "0", "--headings", "0", "--stalls", "0",
                "--limit-dropout", "0", "--no-augment")
        for passes in ("0", ".25"):
            with self.subTest(passes=passes):
                options = (*base, "--passes", passes)
                old_inputs, old_targets, old = _apply(inputs, future, extra, SEEDS[0],
                                                      options=(*options, "--route-offsets", "0"))
                new_inputs, new_targets, new = _apply(inputs, future, extra, SEEDS[0],
                                                      options=(*options, "--route-offsets", ".5"))
                claimed = old["pass"] | old["wait"] | old["stop"]
                self.assertTrue(old["pass"].any())
                self.assertTrue(new["recovery"].any())
                self.assertFalse((new["recovery"] & claimed).any())
                for mark in ("pass", "wait", "stop", "stationary_stop"):
                    self.assertTrue(torch.equal(old[mark], new[mark]), mark)
                self.assertTrue(torch.equal(old_targets[claimed], new_targets[claimed]))
                for key in inputs:
                    self.assertTrue(torch.equal(old_inputs[key][claimed], new_inputs[key][claimed]), key)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rendered = json.dumps(comparison(command.legacy), indent=2) + "\n"
    if command.output is None:
        print(rendered, end="")
    else:
        command.output.write_text(rendered, encoding="utf-8")

"""Count assigned labels and audit their geometry on matched, packed synthetic scenes.

Run with ``python -m tests.test_brain_pass_mix``. Supply ``--implementation-root``
to load a saved implementation in a separate process with the same fixtures.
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
    from ado.brain import pass_lanes, pass_targets, scene, train
    from ado.brain.pass_probes import _bends as train_bends


SEED = 917
ROWS_PER_SCENE = 24
BASE_OPTIONS = ["--data", ".", "--out", ".", "--limit-dropout", "0", "--no-augment"]
MIX_OPTIONS = ["--passes", "1", "--obstacles", ".40", "--passes-occupied", ".25",
               "--passes-crawling", ".15"]
SUPPLIED_RECIPE = ["--obstacles", ".25", "--passes", "1", "--pass-rooms", ".6",
                   "--stalls", ".12", "--company", ".35", "--headings", ".3"]
FOCUSED_OPTIONS = ["--passes", "1", "--passes-occupied", "0", "--route-offsets", "0"]
OBSTACLE_OPTIONS = ["--obstacles", "1", "--route-offsets", "0"]
RECOVERY_OPTIONS = ["--route-offsets", "1"]
SCENES = (
    "empty through road", "straight stalled car", "compact parking at rest", "taper at 3m centre",
    "taper at 3m bumper gap", "open left bend", "open right bend", "half-parked van",
    "moving flank conflict", "moving flank far", "green after return", "green before return",
    "red stop line", "transverse junction", "single lane", "partial neighbor", "oncoming neighbor",
    "fast posted approach", "above posted approach", "pedestrian ahead", "pedestrian beyond route",
    "packed existing lead", "packed empty road", "packed no spare actor", "packed taper", "packed single lane",
    "clear recovery", "occupied recovery",
)
EXTRA_SCENES = {"open left bend", "open right bend", "packed existing lead", "packed empty road",
                "packed no spare actor", "packed taper", "packed single lane"}


def _point(station, lateral=0., curve=0.):
    station, lateral = np.broadcast_arrays(station, lateral)
    if not curve:
        return np.stack((station, lateral), axis=-1)
    angle = station * curve
    return np.stack((np.sin(angle) * (1 / curve - lateral),
                     (1 - np.cos(angle)) / curve + lateral * np.cos(angle)), axis=-1)


def _actor(kind, station, lateral, length, width, curve=0., pace=0., facing=0.):
    position = _point(station, lateral, curve)
    heading = station * curve + facing
    velocity = pace * np.array([math.cos(heading), math.sin(heading)])
    return (kind, *position, heading, *velocity, length, width)


def _road_pieces(name, curve):
    if name.startswith("packed"):
        if name == "packed single lane":
            offsets = (0., -28., -14., -21., 14., 21.)
        elif name == "packed no spare actor":
            offsets = (0., 3.5, -3.5, -14., -21., 14.)
        else:
            offsets = (0., 3.5, -14., -21., 14., 21.)
        starts = np.arange(-18., 78., 12.)
    else:
        offsets = (0.,) if name == "single lane" else (0., 3.5)
        starts = np.arange(-18., 74., 18.)
    pieces = []
    for lateral in offsets:
        for start in starts:
            if name == "partial neighbor" and lateral and start >= 18.:
                continue
            stations = start + np.arange(scene.LANE_POINTS) * scene.LANE_SPACING
            if (name == "oncoming neighbor" and lateral) or (name == "packed no spare actor" and lateral == -3.5):
                stations = stations[::-1]
            pieces.append(_point(stations, lateral, curve))
    if name == "transverse junction":
        pieces.append(np.column_stack((np.full(scene.LANE_POINTS, 26.), np.arange(-9., 10., 2.))))
    return np.stack(pieces)


def _packed_actors(name):
    if name == "packed no spare actor":
        # Every actor intersects the home/passing envelope or its approach.
        return [_actor("vehicle", station, lateral, 3.1, 1.6,
                       pace=2. if lateral == -3.5 else 0., facing=math.pi if lateral == -3.5 else 0.)
                for station in np.arange(-4., 70., 6.) for lateral in (-3.5, 0., 3.5)
                if abs(station) > 3. or lateral != 0.][:scene.AGENTS]
    rows = [_actor("vehicle", station, lateral, 4.4, 1.9)
            for lateral in (-14., -21., 14., 21.) for station in np.arange(-16., 66., 9.)]
    # Although it starts well outside the two lanes, this approaching car can
    # reach them. Packed insertion must consider its velocity before eviction.
    rows.append(_actor("vehicle", 35., 14., 4.6, 1.95, pace=6., facing=-1.2))
    return rows


def _sample(name, variation):
    curve = {"open left bend": 1 / 98., "open right bend": -1 / 96.}.get(name, 0.)
    speed = 5. + .5 * variation
    posted = 13.9
    actors = _packed_actors(name) if name.startswith("packed") else []
    controls = []
    if name in ("fast posted approach", "above posted approach"):
        speed, posted = 13. + variation, 15.5 if name == "fast posted approach" else 11.0
        actors.append(_actor("vehicle", 35. + 3 * variation, 0., 4.6, 1.95))
    if name in ("straight stalled car", "open left bend", "open right bend", "packed existing lead",
                "green after return", "green before return", "red stop line", "transverse junction",
                "moving flank conflict", "moving flank far"):
        actors.append(_actor("vehicle", 15. + 1.5 * variation, 0., 4.6, 1.95, curve))
    if name in ("green after return", "green before return", "red stop line"):
        line = 44. if name == "green after return" else 19.
        controls.append(("red" if name == "red stop line" else "green", line, 0.))
    if name in ("moving flank conflict", "moving flank far"):
        station = -3.0 if name == "moving flank conflict" else 57.0
        actors.append(_actor("vehicle", station, 3.5, 4.6, 1.95, pace=11.0 + variation))
    if name == "compact parking at rest":
        speed = 0.
        actors.append(_actor("vehicle", 6.65 + .65 * variation, -1.45, 2.95, 1.65))
    if name in ("taper at 3m centre", "taper at 3m bumper gap", "packed taper"):
        speed = 0.
        first = 3. if name in ("taper at 3m centre", "packed taper") else scene.EGO_HALF_LENGTH + .475 + 3.
        actors.extend(_actor("object", first + i * 2.5, (i - 1) * 3.5 * .45, .95, .95) for i in range(3))
    if name == "half-parked van":
        actors.append(_actor("vehicle", 18.5 + 2. * variation, -1.55, 5.5, 2.1))
    if name in ("pedestrian ahead", "pedestrian beyond route"):
        lateral = .25 if name == "pedestrian ahead" else -7.0
        actors.append(_actor("pedestrian", 13. + variation, lateral, .65, .65, facing=math.pi / 2))
    if name == "occupied recovery":
        actors.extend(_actor("vehicle", station, 3.5, 4.8, 2.1) for station in (-3., 3., 9., 15.))
    route = _point(scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1), curve=curve)
    seconds = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    travelled = speed * seconds
    if name == "red stop line":
        travelled = np.minimum(travelled, 15.)
    sample = scene.make_sample(speed, scene.Frame(0., 0., 0.), actors, _road_pieces(name, curve), controls, route, posted)
    return sample, _point(travelled, curve=curve)


def _batch(names):
    rows = [_sample(name, scale) for name in names for scale in np.linspace(-1., 1., ROWS_PER_SCENE)]
    samples, targets = zip(*rows)
    # Match the stored dtypes and the training batch's float32 staging.
    data = {key: torch.from_numpy(value) for key, value in scene.stack(samples, targets).items()}
    return train.inputs_at(data, torch.arange(len(rows))), data["future"]


def _extra_mask(names):
    return torch.tensor([name in EXTRA_SCENES for name in names]).repeat_interleave(ROWS_PER_SCENE)


def _digest(inputs, future, *extra):
    digest = hashlib.sha256()
    for value in (*inputs.values(), future, *extra):
        array = value.contiguous().cpu().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _labels(inputs, future, options, *, enabled=True, extra_rows=None, trainer_defaults=False):
    base = ["--data", ".", "--out", "."] if trainer_defaults else BASE_OPTIONS
    argv = [option for option in base if enabled or option != "--no-augment"] + options
    if enabled:
        argv.append("--pass-v2")
    args = train.training_parser().parse_args(argv)
    outcomes = {}
    source = {"extra_rows": extra_rows} if "extra_rows" in inspect.signature(train.training_examples).parameters else {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        output, target, pass_rows = train.training_examples(inputs, future, args, outcomes=outcomes, **source)
        rng = torch.get_rng_state()
    return output, target, outcomes, pass_rows, rng


def _blockers(inputs, *, slots=None):
    """Identify the nearest actual obstruction in the home lane, by packed box geometry."""
    route = torch.cat((torch.zeros_like(inputs["route"][:, :1]), inputs["route"]), dim=1)
    boxes = inputs["agents"]
    station, lateral = train._route_coordinates(boxes[..., :2], route)
    size = boxes[..., 6:8]
    cone = (boxes[..., 8:11] == 0).all(-1) & (size.amax(-1) <= 1.35)
    vehicle = boxes[..., 8] > 0
    walker = boxes[..., 9] > 0
    van = vehicle & (size[..., 0] >= 5.0) & (lateral.abs() > .7)
    eligible = (inputs["agent_mask"] & (station >= 2.5) & (station < 46.)
                & (lateral.abs() <= 1.2 + size[..., 1] / 2 + .38 * cone)
                & (cone | walker | vehicle))
    if slots is not None:
        eligible = (inputs["agent_mask"] & (slots[:, None] == torch.arange(boxes.shape[1], device=boxes.device)))
    else:
        eligible &= boxes[..., 4:6].norm(dim=-1) <= 3.2
    nearest = station.masked_fill(~eligible, float("inf")).argmin(1, keepdim=True)
    active = eligible.any(1)
    kinds = {name: active & kind.gather(1, nearest).squeeze(1) for name, kind in
             (("pedestrian", walker), ("vehicle", vehicle & ~van), ("van", van), ("cone", cone))}
    return kinds, station.masked_fill(~eligible, float("inf")).amin(1)


def _count_labels(outcomes, kinds, changed_kinds, reduced, stopped_at_rest):
    passing, waiting, stopping, recovering = (outcomes[key] for key in ("pass", "wait", "stop", "recovery"))
    result = {"rows": len(passing), "pass": int(passing.sum()), "traffic_wait": int(waiting.sum()),
              "general_stop": int(stopping.sum()), "recovery": int(recovering.sum()),
              "without_these_labels": int((~(passing | waiting | stopping | recovering)).sum())}
    result["traffic_wait_with_reduced_travel"] = int((waiting & reduced).sum())
    effective_stop = stopping & (reduced | stopped_at_rest)
    result["general_stop_with_reduced_travel_or_close_hold"] = int(effective_stop.sum())
    for label, mask, actors in (("pass", passing, kinds), ("traffic_wait", waiting, kinds),
                                ("general_stop", stopping, changed_kinds), ("effective_stop", effective_stop, changed_kinds)):
        result[label + "_by_blocker"] = {kind: int((mask & selected).sum()) for kind, selected in actors.items()}
        result[label + "_by_blocker"]["unclassified"] = int(mask.sum()) - sum(result[label + "_by_blocker"].values())
    return result


def _pass_audit(inputs, future, passing):
    count, collision, offroad = train._pass_mask_counts(inputs, future, passing).tolist()
    result = {"pass_rows": count, "collision_masked": collision, "offroad_masked": offroad,
              "collision_masked_fraction": collision / count if count else None,
              "offroad_masked_fraction": offroad / count if count else None}
    if not count:
        return result
    seconds = torch.arange(161) * (scene.FUTURE_DT / 20)
    target = future[passing].float()
    actors, seen = inputs["agents"][passing], inputs["agent_mask"][passing]
    mapped = inputs["lane_mask"][passing]
    gap = pass_targets.label_box_gaps(target, seconds, actors).masked_fill(~seen[:, None], float("inf"))
    minimum = gap.amin(dim=(1, 2))
    speed = inputs["ego"][passing, 0]
    past = torch.zeros_like(target[:, :1])
    velocity = target.diff(dim=1, prepend=past) / scene.FUTURE_DT
    start = torch.stack((speed, torch.zeros_like(speed)), dim=1)[:, None]
    first = 2 * (velocity[:, 0] - start[:, 0]).norm(dim=-1) / scene.FUTURE_DT
    later = (velocity.diff(dim=1).norm(dim=-1) / scene.FUTURE_DT).amax(dim=1)
    rest = speed < .5
    time = scene.FUTURE_DT * torch.arange(1, 1 + target.shape[1])
    reach = speed[:, None] * time + 2 * time.square()
    travelled = target.diff(dim=1, prepend=past).norm(dim=-1).cumsum(dim=1)
    posted = inputs["ego"][passing, 1]
    obeyed = (inputs["ego"][passing, 2] > 0) & (speed <= posted)
    speed_excess = velocity.norm(dim=-1).amax(1) - posted
    result.update(dense_box_contact_rows=int((minimum <= 0.).sum()),
                  smallest_dense_gap_m=float(minimum.min()) if seen.any() else None,
                  physical_box_rows=int(seen.any(1).sum()), physical_box_count=int(seen.sum()),
                  full_agent_pass_rows=int((seen.sum(1) == scene.AGENTS).sum()),
                  packed_lane_count=int(mapped.sum()), full_lane_pass_rows=int(mapped.all(1).sum()),
                  from_rest_pass_rows=int(rest.sum()),
                  rest_first_accel_max_mps2=float(first[rest].max()) if rest.any() else None,
                  rest_later_accel_max_mps2=float(later[rest].max()) if rest.any() else None,
                  rest_launch_over_4mps2=int((rest & ((first > 4.0004) | (later > 4.0002))).sum()),
                  over_reachable_travel_rows=int((travelled > reach + 1e-4).any(1).sum()),
                  passes_at_or_below_known_posted_speed=int(obeyed.sum()),
                  passes_exceeding_known_posted_speed_from_below=int((obeyed & (speed_excess > .05)).sum()),
                  moving_first_accel_max_mps2=float(first[~rest].max()) if (~rest).any() else None)
    return result


def _measure(names, options, *, trainer_defaults=False):
    inputs, future = _batch(names)
    extra = _extra_mask(names)
    output, target, outcomes, _, _ = _labels(inputs, future, options, extra_rows=extra, trainer_defaults=trainer_defaults)
    kinds, final_lead_station = _blockers(output)
    # The previous recipe always used the final slot. The new one records the slot it reclaimed.
    stop_slots = outcomes.get("stop_slot", torch.full((len(future),), scene.AGENTS - 1, device=future.device))
    changed_kinds, stop_station = _blockers(output, slots=stop_slots)
    _, original_lead_station = _blockers(inputs)
    origin = torch.zeros_like(future[:, :1])
    old_travel = future.diff(dim=1, prepend=origin).norm(dim=-1).sum(1)
    new_travel = target.diff(dim=1, prepend=origin).norm(dim=-1).sum(1)
    reduced = new_travel < old_travel - .15
    stopped_at_rest = (inputs["ego"][:, 0] < .5) & (new_travel < .15) & (stop_station < 9.)
    summary = _count_labels(outcomes, kinds, changed_kinds, reduced, stopped_at_rest)
    summary["input_sha256"] = _digest(inputs, future)
    summary["pass_audit"] = _pass_audit(output, target, outcomes["pass"])
    if "recovery_counts" in outcomes:
        summary["recovery_sampling"] = outcomes["recovery_counts"]
    passing = outcomes["pass"]
    original_bend = torch.tensor(["bend" in name for name in names]).repeat_interleave(ROWS_PER_SCENE)
    route_changed = (output["route"] != inputs["route"]).any(dim=(1, 2)) & passing
    # Route warp is pass-labeled only after it succeeds. The preceding implementation
    # has no source metadata, so derive its natural bend count from unchanged geometry.
    summary["source"] = {
        "main_rows": int((~extra).sum()), "extra_rows": int(extra.sum()),
        "main_pass": int((~extra & passing).sum()), "extra_pass": int((extra & passing).sum()),
        "extra_natural_bend_rows": int((extra & original_bend).sum()),
        "extra_natural_bend_pass_total": int((extra & original_bend & passing).sum()),
        "extra_bend_pass": int(outcomes.get("extra_bend_pass", extra & original_bend & passing).sum()),
        "synthetic_bend_pass": int(outcomes.get("synthetic_bend_pass", ~extra & route_changed).sum()),
        "extra_pass_route_changed": int((extra & route_changed).sum()),
    }
    summary["cohorts"] = {
        "recorded_bend_rows": int(original_bend.sum()), "recorded_bend_pass": int((original_bend & passing).sum()),
        "final_bend_pass": int((train_bends(output["route"]) & passing).sum()),
        "original_rest_rows": int((inputs["ego"][:, 0] <= .1).sum()),
        "original_rest_pass": int(((inputs["ego"][:, 0] <= .1) & passing).sum()),
        "original_close_lead_rows": int((original_lead_station <= 9.).sum()),
        "original_close_lead_pass": int(((original_lead_station <= 9.) & passing).sum()),
        "final_close_lead_pass": int(((final_lead_station <= 9.) & passing).sum()),
        "final_5_to_8m_pass": int(((final_lead_station >= 5.) & (final_lead_station <= 8.) & passing).sum()),
        "final_under_5m_pass": int(((final_lead_station < 5.) & passing).sum()),
    }
    # Independently check every resting target, including logged rows and small pose perturbations.
    speed = output["ego"][:, 0]
    velocity = target.diff(dim=1, prepend=origin) / scene.FUTURE_DT
    first = (velocity[:, 0] - torch.stack((speed, torch.zeros_like(speed)), dim=1)).norm(dim=-1)
    later = velocity.diff(dim=1).norm(dim=-1).amax(1)
    violated = (first > 2 * scene.FUTURE_DT + 1e-4) | (later > 4 * scene.FUTURE_DT + 1e-4)
    summary["cohorts"]["all_rest_rows"] = int((speed < .5).sum())
    summary["cohorts"]["all_rest_bound_violations"] = int(((speed < .5) & violated).sum())
    summary["scenes"] = {}
    for block, name in enumerate(names):
        rows = slice(block * ROWS_PER_SCENE, (block + 1) * ROWS_PER_SCENE)
        partition = {key: outcomes[key][rows] for key in ("pass", "wait", "stop", "recovery")}
        entry = _count_labels(partition, {k: v[rows] for k, v in kinds.items()},
                              {k: v[rows] for k, v in changed_kinds.items()}, reduced[rows], stopped_at_rest[rows])
        entry["full_actor_rows"] = int(inputs["agent_mask"][rows].all(1).sum())
        entry["full_lane_rows"] = int(inputs["lane_mask"][rows].all(1).sum())
        changed = (inputs["agents"][rows] != output["agents"][rows]).any(-1) & inputs["agent_mask"][rows]
        entry["edited_recorded_slots_on_pass_rows"] = int((changed & partition["pass"][:, None]).sum())
        both = partition["pass"] | partition["wait"]
        entry["full_actor_pass_or_wait"] = int((both & output["agent_mask"][rows].all(1)).sum())
        crossing = (inputs["agents"][rows, :, 5] < -5.) & inputs["agent_mask"][rows]
        entry["packed_crossing_tokens_in_pass_rows"] = int((crossing & partition["pass"][:, None]).sum())
        entry["packed_crossing_tokens_kept_in_pass_rows"] = int((crossing & ~changed & partition["pass"][:, None]).sum())
        recovery = partition["recovery"]
        displacement = (output["route"][rows][recovery, 0] - inputs["route"][rows][recovery, 0]).norm(dim=1)
        entry["recovery_offset_min_m"] = float(displacement.min()) if len(displacement) else None
        entry["recovery_offset_max_m"] = float(displacement.max()) if len(displacement) else None
        summary["scenes"][name] = entry
    return summary


def comparison():
    focused = tuple(name for name in SCENES if name not in ("clear recovery", "occupied recovery"))
    obstacles = ("empty through road", "single lane", "partial neighbor", "transverse junction", "packed empty road",
                 "packed single lane")
    inputs, future = _batch(SCENES)
    # Exercise the seeded flag-off augmentation sequence and include its final RNG state.
    off_options = ["--passes", "1", "--obstacles", ".4", "--pass-rooms", ".6", "--company", ".35",
                   "--headings", ".3", "--stalls", ".12", "--red-lights", ".2", "--limits", ".15"]
    output, target, outcomes, pass_rows, rng = _labels(inputs, future, off_options, enabled=False,
                                                       extra_rows=_extra_mask(SCENES))
    flag_off = _digest(output, target, *(outcomes[key] for key in ("pass", "wait", "stop", "recovery")), pass_rows, rng)
    defaults = train.training_parser().parse_args([*BASE_OPTIONS, "--pass-v2"])
    return {"implementation": str(Path(train.__file__).resolve()), "seed": SEED,
            "rows_per_scene": ROWS_PER_SCENE, "flag_off_sha256": flag_off,
            "pass_v2_defaults": {"route_offsets": defaults.route_offsets,
                                 "pass_bend_share": getattr(defaults, "pass_bend_share", None)},
            "base_options": BASE_OPTIONS, "mixed_options": MIX_OPTIONS, "supplied_options": SUPPLIED_RECIPE,
            "supplied_recipe": _measure(SCENES, SUPPLIED_RECIPE, trainer_defaults=True),
            "pass_only_options": FOCUSED_OPTIONS, "obstacle_only_options": OBSTACLE_OPTIONS,
            "recovery_only_options": RECOVERY_OPTIONS, "flag_off_options": off_options,
            "mixed": _measure(SCENES, MIX_OPTIONS), "pass_only": _measure(focused, FOCUSED_OPTIONS),
            "obstacle_only": _measure(obstacles, OBSTACLE_OPTIONS),
            "recovery_only": _measure(("clear recovery", "occupied recovery", "single lane", "oncoming neighbor",
                                       "transverse junction", "above posted approach"), RECOVERY_OPTIONS)}


@unittest.skipIf(torch is None, "requires PyTorch")
class PackedPassingMix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_packed_scene_shape_and_real_geometry(self):
        names = ("packed existing lead", "packed taper", "single lane", "transverse junction", "partial neighbor",
                 "packed no spare actor")
        inputs, future = _batch(names)
        self.assertTrue(inputs["agent_mask"][:2 * ROWS_PER_SCENE].all())
        self.assertTrue(inputs["lane_mask"][:2 * ROWS_PER_SCENE].all())
        cones = (inputs["agents"][..., 8:11] == 0).all(-1) & inputs["agent_mask"]
        taper = cones[ROWS_PER_SCENE:2 * ROWS_PER_SCENE]
        self.assertTrue((taper.sum(1) == 3).all())
        size = inputs["agents"][ROWS_PER_SCENE:2 * ROWS_PER_SCENE, :, 6:8][taper]
        self.assertTrue((size == torch.tensor(.95).half().float()).all())
        lanes = pass_lanes.find_lanes(inputs, future)
        self.assertTrue((lanes.usable & lanes.same_way)[:2 * ROWS_PER_SCENE].any(1).all())
        self.assertFalse(lanes.usable[2 * ROWS_PER_SCENE:5 * ROWS_PER_SCENE].any())
        crowded = {key: value[-ROWS_PER_SCENE:] for key, value in inputs.items()}
        self.assertTrue(crowded["agent_mask"].all())
        self.assertTrue((pass_targets.actor_slot(crowded) == -1).all())

    def test_actual_label_masks_and_physics(self):
        result = _measure(SCENES, FOCUSED_OPTIONS)
        audit = result["pass_audit"]
        self.assertGreater(result["pass"], 0)
        self.assertEqual(audit["physical_box_rows"], result["pass"])
        self.assertEqual(audit["dense_box_contact_rows"], 0)
        self.assertEqual(audit["rest_launch_over_4mps2"], 0)
        self.assertEqual(audit["over_reachable_travel_rows"], 0)
        self.assertGreater(audit["from_rest_pass_rows"], 0)
        self.assertGreater(result["scenes"]["moving flank conflict"]["traffic_wait"], 0)
        self.assertEqual(result["scenes"]["moving flank far"]["traffic_wait"], 0)
        for name in ("green before return", "red stop line", "transverse junction", "single lane", "pedestrian ahead"):
            row = result["scenes"][name]
            self.assertEqual(row["pass"] + row["traffic_wait"], 0, name)
        for name in ("green after return", "taper at 3m centre", "taper at 3m bumper gap", "open left bend",
                     "open right bend", "packed existing lead", "packed empty road", "packed taper"):
            self.assertGreater(result["scenes"][name]["pass"], 0, name)
        self.assertGreater(result["source"]["extra_bend_pass"], 0)
        self.assertEqual(result["source"]["extra_pass_route_changed"], 0)
        packed = result["scenes"]["packed empty road"]
        self.assertEqual(packed["full_actor_pass_or_wait"], packed["pass"] + packed["traffic_wait"])
        self.assertGreater(packed["edited_recorded_slots_on_pass_rows"], 0)
        self.assertEqual(packed["packed_crossing_tokens_in_pass_rows"], packed["pass"])
        self.assertEqual(packed["packed_crossing_tokens_kept_in_pass_rows"], packed["pass"])
        self.assertEqual(result["scenes"]["packed no spare actor"]["edited_recorded_slots_on_pass_rows"], 0)
        summed = sum(result[key] for key in ("pass", "traffic_wait", "general_stop", "recovery", "without_these_labels"))
        self.assertEqual(summed, result["rows"])

    def test_recovery_eligibility_and_real_stop_assignments(self):
        recovery = _measure(("clear recovery", "occupied recovery", "single lane", "oncoming neighbor",
                             "transverse junction"), RECOVERY_OPTIONS)
        clear = recovery["scenes"]["clear recovery"]
        self.assertGreater(clear["recovery"], 0)
        self.assertGreaterEqual(clear["recovery_offset_min_m"], 2.)
        self.assertLessEqual(clear["recovery_offset_max_m"], 6.)
        self.assertEqual(recovery["recovery"], clear["recovery"])
        stop = _measure(("single lane",), OBSTACLE_OPTIONS)
        self.assertGreater(stop["general_stop_by_blocker"]["pedestrian"], 0)
        self.assertGreater(stop["general_stop_by_blocker"]["vehicle"], 0)
        self.assertEqual(stop["pass"] + stop["traffic_wait"], 0)
        self.assertEqual(stop["general_stop_by_blocker"]["unclassified"], 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(comparison(), indent=2))

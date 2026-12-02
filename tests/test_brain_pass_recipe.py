"""Matched synthetic batch comparison of the legacy and opt-in passing recipes."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import losses, model, scene, train
    from tests.test_brain_train import passing_road


SEED = 173
ROWS_PER_SCENE = 32
SCENES = (
    "straight clear", "close launch", "gentle left", "gentle right", "single lane",
    "flank occupied", "flank traffic far", "red signal",
)
BASE_OPTIONS = ["--obstacles", "0.25", "--passes", "1", "--pass-rooms", "0.6",
                "--stalls", "0.12", "--company", "0.35", "--headings", "0.3"]


def _recipe(pass_v2):
    argv = ["--data", ".", "--out", ".", *BASE_OPTIONS]
    if pass_v2:
        argv.extend(["--pass-v2", "--route-offsets", "0.10"])
    return train.training_parser().parse_args(argv)


def _road_point(station, offset, curvature):
    angle = curvature * station
    sine, cosine = angle.sin(), angle.cos()
    centre = torch.stack((sine, 1.0 - cosine), dim=-1) / curvature
    normal = torch.stack((-sine, cosine), dim=-1)
    return centre + offset * normal


def _matched_batch():
    def rows(name):
        start = SCENES.index(name) * ROWS_PER_SCENE
        return slice(start, start + ROWS_PER_SCENE)

    inputs, future = passing_road(len(SCENES) * ROWS_PER_SCENE)
    # The road is mapped behind the ego too, including the rear bumper at rest.
    inputs["lane_mask"][:, :10] = True
    for piece in range(5):
        inputs["lanes"][:, 2 * piece:2 * piece + 2, :, 0] = -18 + 18 * piece + 2 * torch.arange(scene.LANE_POINTS)
        inputs["lanes"][:, 2 * piece + 1, :, 1] = 3.5
    for name, curvature in (("gentle left", 1 / 95), ("gentle right", -1 / 105)):
        chosen = rows(name)
        inputs["route"][chosen] = _road_point(inputs["route"][chosen, :, 0], 0.0, curvature)
        future[chosen] = _road_point(future[chosen, :, 0], 0.0, curvature)
        for lane in range(10):
            station = inputs["lanes"][chosen, lane, :, 0]
            inputs["lanes"][chosen, lane] = _road_point(station, 3.5 * (lane % 2), curvature)

    close = rows("close launch")
    inputs["ego"][close, 0] = 0.0
    future[close] = 0.0
    inputs["agents"][close, 0] = torch.tensor([8.0, 0.0, 1, 0, 0, 0, 4.6, 2, 1, 0, 0])
    inputs["agents"][close, 0, 0] += torch.linspace(-1.0, 1.0, ROWS_PER_SCENE)
    inputs["agent_mask"][close, 0] = True
    inputs["lane_mask"][rows("single lane"), 1::2] = False
    inputs["lanes"][rows("single lane"), 1::2] = 0.0
    for name, station, speed in (("flank occupied", -3.0, 13.0), ("flank traffic far", 68.0, 12.0)):
        chosen = rows(name)
        inputs["agents"][chosen, 0] = torch.tensor([station, 3.5, 1, 0, speed, 0, 4.6, 2, 1, 0, 0])
        inputs["agent_mask"][chosen, 0] = True
    red = rows("red signal")
    inputs["controls"][red, 0] = torch.tensor([18.0, 0.0, 1, 0, 0, 0, 1])
    inputs["control_mask"][red, 0] = True
    future[red, :, 0].clamp_max_(14.0)
    return inputs, future


def _legacy_passes(inputs, future, args, available):
    """Frozen pre-v2 ordering and rollback for the CLI regression."""
    recorded = inputs
    inputs, made = train.make_passable(inputs, future, args.pass_rooms)
    lanes = train._pass_lanes(inputs, future)
    inputs, future = train.add_passes(inputs, future, args.passes, args.passes_occupied, args.passes_crawling,
                                      beside_lane=lanes, stand_off=args.stand_off, ease=args.ease, available=available)
    back = made & available
    inputs = dict(inputs, agent_mask=torch.where(back[:, None], recorded["agent_mask"], inputs["agent_mask"]),
                  lanes=torch.where(back[:, None, None, None], recorded["lanes"], inputs["lanes"]),
                  lane_mask=torch.where(back[:, None], recorded["lane_mask"], inputs["lane_mask"]))
    return inputs, future, lanes.passable


def _finish(inputs, future, args):
    inputs, future = train.add_company(inputs, future, args.company)
    inputs, future = train.perturb(inputs, future)
    inputs = train.turn_standing(inputs, args.headings)
    return train.drop_limits(inputs, args.limit_dropout), future


def _pass_progress(inputs, future):
    """Check lane departure alongside the lead, then whether the ego rear clears by 4 s."""
    route = torch.cat((torch.zeros_like(inputs["route"][:, :1]), inputs["route"]), dim=1)
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
    agents = inputs["agents"]
    current, lateral = train._route_coordinates(agents[..., :2], route)
    blocker = inputs["agent_mask"] & (current > 0) & (current < 40) & (lateral.abs() <= 2.0)
    moving = agents[:, :, None, :2] + seconds[None, None, :, None] * agents[:, :, None, 4:6]
    actor_station, _ = train._route_coordinates(moving.flatten(1, 2), route)
    station, shift = train._route_coordinates(future, route)
    ahead = station[:, None] - actor_station.reshape_as(moving[..., 0])
    beside = blocker[..., None] & (ahead.abs() <= 5.0) & (shift[:, None].abs() >= 1.25)
    started = beside.any(dim=(1, 2))
    clearance = scene.EGO_HALF_LENGTH + agents[..., 6] / 2
    cleared = started & ((ahead[:, :, -1] >= clearance) | ~blocker).all(1)
    return started, cleared


def _target_masks(inputs, future, rows):
    """Apply Round 1's footprint losses and logged-target mask threshold to the final scenes."""
    if not rows.any():
        return dict(rows=0, collision=0, offroad=0, neither=0)
    target = future[rows]
    centres = losses.ego_circle_centres(target[:, None])
    collision = losses.collision_penalty(centres, inputs["agents"][rows], inputs["agent_mask"][rows])
    offroad = losses.offroad_penalty(centres, inputs["lanes"][rows], inputs["lane_mask"][rows])
    collision = collision[:, 0].amax(dim=1) > model.LOGGED_TOLERANCE
    offroad = offroad[:, 0].amax(dim=1) > model.LOGGED_TOLERANCE
    return dict(rows=len(target), collision=int(collision.sum()), offroad=int(offroad.sum()),
                neither=int((~collision & ~offroad).sum()))


def _measure(pass_v2):
    torch.manual_seed(SEED)
    originals, original_future = _matched_batch()
    args = _recipe(pass_v2)
    stalls_allowed = ~train.heading_onto_route(originals)
    outcomes = {}
    inputs, future, _ = train.training_examples(originals, original_future, args,
                                                clear_to_go=stalls_allowed, outcomes=outcomes)
    passing, waiting, assigned_stop = (outcomes[key] for key in ("pass", "wait", "stop"))
    recorded_travel = original_future.diff(dim=1).norm(dim=2).sum(dim=1)
    target_travel = future.diff(dim=1).norm(dim=2).sum(dim=1)
    lead = inputs["agents"][:, -1]
    close_at_rest = (originals["ego"][:, 0] < 0.1) & (lead[:, :2].norm(dim=1) < 10.0)
    stopping = assigned_stop & ((target_travel < recorded_travel - 0.15) | close_at_rest)
    started, cleared = (passing & reached for reached in _pass_progress(inputs, future))
    changed = (future != original_future).any(dim=(1, 2))
    for name in inputs:
        different = (inputs[name] != originals[name]).reshape(len(future), -1).any(dim=1)
        changed = changed | different
    untouched = ~(passing | waiting | stopping | changed)
    rows = dict(passes=passing, waits=waiting, stops=stopping, untouched=untouched,
                other=~(passing | waiting | stopping | untouched))
    report = {name: int(mask.sum()) for name, mask in rows.items()}
    report["rows"] = len(future)
    report["stop_assignments"] = int(assigned_stop.sum())
    report["stops_for_pedestrians"] = int((stopping & (lead[:, 9] == 1)).sum())
    report["route_offset_rows"] = int(outcomes["recovery"].sum())
    report["started"] = int(started.sum())
    report["cleared"] = int(cleared.sum())
    report["pass_target_masks"] = _target_masks(inputs, future, passing)
    report["started_target_masks"] = _target_masks(inputs, future, started)
    report["cleared_target_masks"] = _target_masks(inputs, future, cleared)
    report["scenes"] = {name: {**{key: int(mask[sl].sum()) for key, mask in rows.items()},
                                "started": int(started[sl].sum()), "cleared": int(cleared[sl].sum()),
                                "rows": ROWS_PER_SCENE}
                        for name, sl in zip(SCENES, torch.arange(len(future)).split(ROWS_PER_SCENE), strict=True)}
    return report


def comparison():
    """Reproduce the counts with `python -m tests.test_brain_pass_recipe`."""
    with torch.random.fork_rng(devices=[]):
        return {"seed": SEED, "shared_options": BASE_OPTIONS, "pass_v2_options": ["--pass-v2", "--route-offsets", "0.10"],
                "legacy": _measure(False), "pass_v2": _measure(True)}


@unittest.skipIf(torch is None, "requires PyTorch")
class PassingRecipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_opt_in_changes_the_matched_batch_and_keeps_most_pass_supervision(self):
        result = comparison()
        legacy, candidate = result["legacy"], result["pass_v2"]
        for recipe in (legacy, candidate):
            self.assertEqual(sum(recipe[key] for key in ("passes", "waits", "stops", "untouched", "other")),
                             recipe["rows"])
            self.assertGreater(recipe["stops"], 0)
            self.assertGreater(recipe["waits"], 0)
            self.assertEqual(recipe["scenes"]["red signal"]["passes"], 0)
            self.assertEqual(recipe["scenes"]["red signal"]["waits"], 0)
        self.assertGreater(candidate["passes"], legacy["passes"])
        self.assertGreater(candidate["started_target_masks"]["neither"], legacy["started_target_masks"]["neither"])
        self.assertGreater(candidate["cleared_target_masks"]["neither"], legacy["cleared_target_masks"]["neither"])
        self.assertGreater(candidate["scenes"]["close launch"]["started"], 0)
        self.assertGreater(candidate["scenes"]["gentle left"]["passes"], 0)
        self.assertGreater(candidate["scenes"]["gentle right"]["passes"], 0)
        self.assertGreater(candidate["scenes"]["flank occupied"]["waits"], candidate["scenes"]["flank traffic far"]["waits"])
        one_lane = candidate["scenes"]["single lane"]
        self.assertEqual(one_lane["passes"] + one_lane["waits"], 0)
        self.assertGreater(one_lane["stops"], 0)
        masks = candidate["pass_target_masks"]
        for term in ("collision", "offroad"):
            self.assertLess(masks[term] / masks["rows"], 0.10, msg=str(masks))

    def test_pass_stage_preserves_preclaimed_rows(self):
        inputs, future = _matched_batch()
        inputs = {name: value[:ROWS_PER_SCENE] for name, value in inputs.items()}
        future = future[:ROWS_PER_SCENE]
        available = torch.arange(len(future)) % 2 == 0
        start = available.clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            output, target, passing, waiting = train.pass_examples(inputs, future, _recipe(True), available)
        self.assertTrue((passing | waiting).any())
        torch.testing.assert_close(available, start & ~(passing | waiting))
        self.assertFalse(((passing | waiting) & ~start).any())
        for name in inputs:
            torch.testing.assert_close(output[name][~start], inputs[name][~start], rtol=0, atol=0)
        torch.testing.assert_close(target[~start], future[~start], rtol=0, atol=0)

    def test_flag_off_matches_the_seeded_legacy_augmentation(self):
        inputs, future = _matched_batch()
        data = {name: tensor.numpy() for name, tensor in dict(inputs, future=future).items()}
        captured = []
        augmented_rng = []
        original_pass = train.make_passable
        original_dropout = train.drop_limits
        original_loss = train.planning_loss

        def capture_legacy_start(inputs, target, *args, **kwargs):
            captured.append((inputs, target, torch.get_rng_state()))
            return original_pass(inputs, target, *args, **kwargs)

        def capture_legacy_end(inputs, share):
            result = original_dropout(inputs, share)
            augmented_rng.append(torch.get_rng_state())
            return result

        def compare(paths, logits, target, *args, **kwargs):
            original, recorded, rng = captured.pop()
            actual = augmented_rng.pop()
            with (torch.random.fork_rng(devices=[]), patch.object(train, "make_passable", original_pass),
                  patch.object(train, "drop_limits", original_dropout)):
                torch.set_rng_state(rng)
                expected = _recipe(False)
                free = torch.ones(len(recorded), dtype=torch.bool)
                stall_ok = ~train.heading_onto_route(original)
                batch, wanted, passable = _legacy_passes(original, recorded, expected, free)
                batch, wanted = train.add_stalls(batch, wanted, expected.stalls, stall_ok, expected.bystanders,
                                                 available=free)
                batch, wanted = train.add_obstacles(batch, wanted, expected.obstacles, expected.obstacles * 2 / 3,
                                                    expected.stand_off, expected.walker_stand_off, ease=expected.ease,
                                                    slow=expected.slow_leads, passable=passable, available=free)
                batch, wanted = _finish(batch, wanted, expected)
                after = torch.get_rng_state()
            torch.testing.assert_close(actual, after, rtol=0, atol=0)
            torch.testing.assert_close(target, wanted, rtol=0, atol=0)
            torch.testing.assert_close(kwargs["inputs"], batch, rtol=0, atol=0)
            return original_loss(paths, logits, target, *args, **kwargs)

        def stub_export(network, output, example):
            output.write_bytes(b"export stub")
            return 0.0

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            directory = Path(directory)
            # Include both geometry classes and the road-user fixtures in a single optimizer batch.
            sample = slice(0, None, 4)
            np.savez(directory / "train-0.npz", **{name: values[sample] for name, values in data.items()})
            np.savez(directory / "val-0.npz", **{name: values[:4] for name, values in data.items()})
            argv = ["--data", str(directory), "--out", str(directory / "run"), "--device", "cpu", "--seed", str(SEED),
                    "--epochs", "1", "--batch", "128", "--dim", "8", "--heads", "2", "--layers", "1",
                    "--decoder-layers", "1", "--modes", "3", *BASE_OPTIONS]
            with (patch.object(train, "make_passable", side_effect=capture_legacy_start),
                  patch.object(train, "drop_limits", side_effect=capture_legacy_end),
                  patch.object(train, "planning_loss", side_effect=compare) as objective,
                  patch.object(train, "export", side_effect=stub_export), redirect_stdout(StringIO())):
                self.assertEqual(train.main(argv), 0)
            self.assertEqual(objective.call_count, 1)
            self.assertEqual(captured, [])
            self.assertEqual(augmented_rng, [])


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(comparison(), indent=2))

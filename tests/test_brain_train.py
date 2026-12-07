import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tests.test_brain_model import synthetic


def passing_road(count, speed=10.0):
    from ado.brain import scene

    inputs = {name: torch.zeros((count, *shape), dtype=torch.bool if np.dtype(dtype) == np.dtype(bool) else torch.float32)
              for name, (shape, dtype) in scene.ARRAYS.items()}
    inputs["ego"][:, 0] = speed
    inputs["route"][..., 0] = scene.ROUTE_SPACING * torch.arange(1, scene.ROUTE_POINTS + 1)
    inputs["lane_mask"][:, :8] = True
    for i in range(4):
        inputs["lanes"][:, i * 2:i * 2 + 2, :, 0] = 18 * i + 2 * torch.arange(scene.LANE_POINTS)
        inputs["lanes"][:, i * 2 + 1, :, 1] = 3.5
    future = torch.zeros(count, scene.FUTURE_STEPS, 2)
    future[..., 0] = speed * scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
    return inputs, future


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class Training(unittest.TestCase):
    def test_room_for_a_pass_is_made_only_where_a_pass_then_gets_its_designed_target(self):
        from ado.brain import scene, train

        torch.manual_seed(5)
        inputs, future = passing_road(60)
        inputs["lane_mask"][:30, 1::2] = False                      # the first half have no lane beside the route
        inputs["agents"][:, 0, :2] = torch.tensor([25.0, 0.0])      # a recorded car ahead on the route
        inputs["agents"][:, 0, 8] = 1.0
        inputs["agent_mask"][:, 0] = True
        inputs["controls"][50:, 0, [0, 2, 6]] = torch.tensor([30.0, 1.0, 1.0])     # a red light: no pass here
        inputs["control_mask"][50:, 0] = True
        self.assertFalse(train._pass_lanes(inputs, future).passable.any())
        out, made = train.make_passable(inputs, future, 1.0)
        self.assertTrue(made[:50].all() and not made[50:].any())
        self.assertFalse(out["agent_mask"][:50, 0].any(), "the car ahead is taken out of the list")
        self.assertTrue(out["lane_mask"][:30, -4:].all(), "a lane is drawn where there was none")
        drawn = out["lanes"][:30, -4:]
        self.assertTrue(((drawn[..., 1].abs() - 3.5).abs() < 1e-3).all() and float(drawn[..., 0].max()) >= 58.0)
        for name in inputs:
            torch.testing.assert_close(out[name][50:], inputs[name][50:], atol=0, rtol=0)
        lanes = train._pass_lanes(out, future)
        available = torch.ones(60, dtype=torch.bool)
        train.add_passes(out, future, 1.0, 0.3, 0.3, beside_lane=lanes, stand_off=4.5, ease=2.0, available=available)
        self.assertFalse(available[made].any(), "every row given room gets the designed target")

    def test_a_posted_limit_below_the_recorded_pace_caps_the_target(self):
        from ado.brain import scene, train

        torch.manual_seed(2)
        inputs, future = passing_road(300, speed=12.0)
        out, target = train.add_limits(inputs, future, 1.0)
        cap = out["ego"][:, 1]
        self.assertTrue((out["ego"][:, 2] == 1).all() and (cap >= 0.45 * 12.0 - 1e-4).all() and (cap <= 1.6 * 12.0 + 1e-4).all())
        self.assertTrue(100 < int((cap < 12.0).sum()) < 200, "about half the limits shown are below the car's speed")
        steps = torch.cat([target[:, :1], target[:, 1:] - target[:, :-1]], dim=1).norm(dim=-1) / scene.FUTURE_DT
        over = cap < 12.0
        easing = torch.maximum(cap[over], torch.full_like(cap[over], 12.0 - 1.2 * 3.75))
        self.assertTrue((steps[over, -1] <= easing + 0.31).all(), "it is down at the limit within the horizon or easing to it")
        self.assertTrue((steps[over, 0] <= 12.0 + 1e-3).all() and (steps[over, 0] >= 12.0 - 0.6 - 1e-3).all(), "at 1.2 m/s2, not a jab")
        self.assertTrue((steps[:, 1:] <= steps[:, :-1] + 1e-3).all(), "it never speeds up past the recorded pace")
        torch.testing.assert_close(target[~over], future[~over], atol=1e-4, rtol=0)
        torch.testing.assert_close(target[..., 1], future[..., 1], atol=1e-4, rtol=0)
        slow, slow_future = passing_road(50, speed=3.0)
        _, kept = train.add_limits(slow, slow_future, 1.0)
        torch.testing.assert_close(kept, slow_future, atol=1e-4, rtol=0)

    def test_a_yellow_light_the_car_can_stop_for_means_stop(self):
        from ado.brain import train

        torch.manual_seed(4)
        inputs, future = passing_road(400, speed=6.0)
        out, target = train.add_red_lights(inputs, future, 1.0, harmless=0.0, nose_to_line=2.0, yellow=1.0)
        shown = out["control_mask"][:, -1]
        amber = shown & (out["controls"][:, -1, 3] == 1)
        red = shown & (out["controls"][:, -1, 2] == 1)
        self.assertTrue(amber.any() and not (amber & red).any())
        stopped = (target[:, -1] - target[:, -2]).norm(dim=-1) < 0.05
        ahead = out["controls"][amber, -1, 0]
        self.assertTrue(stopped[amber][ahead < 15.0].all(), "a yellow close ahead ends with the car at rest")
        self.assertTrue((target[amber][:, -1, 0] <= ahead - 2.0 + 0.3).all(), "and never past the stop point")

    def test_company_adds_only_traffic_that_cannot_matter_and_leaves_the_target(self):
        from ado.brain import scene, train

        torch.manual_seed(3)
        inputs, future = passing_road(400, speed=0.0)
        inputs["agents"][:, 0, :2] = torch.tensor([30.0, 0.0])           # a recorded road user in the first place
        inputs["agent_mask"][:, 0] = True
        inputs["agent_mask"][:5, -7] = True                               # these rows have no room for a follower
        out, target = train.add_company(inputs, future, 1.0)
        torch.testing.assert_close(target, future, atol=0, rtol=0)
        torch.testing.assert_close(out["ego"], inputs["ego"], atol=0, rtol=0)
        torch.testing.assert_close(out["agents"][:, 0], inputs["agents"][:, 0], atol=0, rtol=0)
        self.assertTrue(out["agent_mask"][:, 0].all())
        torch.testing.assert_close(out["agents"][:5, -7], inputs["agents"][:5, -7], atol=0, rtol=0)
        added = out["agent_mask"] & ~inputs["agent_mask"]
        rows = out["agents"][added]
        self.assertGreater(len(rows), 800)
        ahead, side = rows[:, 0], rows[:, 1]
        in_lane = side.abs() < 1.0
        self.assertTrue((ahead[in_lane] < -5.0).all(), "nothing is added in the car's own lane ahead of it")
        self.assertTrue((side[~in_lane].abs() >= 2.5).all(), "what is beside the route leaves the car room")
        followers = out["agents"][5:, -7]
        self.assertTrue((followers[:, 4:6].abs() < 1e-6).all(), "a car at rest is followed by cars at rest")
        moving, future = passing_road(50, speed=8.0)
        out, _ = train.add_company(moving, future, 1.0)
        self.assertTrue(((out["agents"][:, -7, 4] - 8.0).abs() < 1e-5).all(), "a moving car's follower keeps its speed")
        untouched, _ = train.add_company(moving, future, 0.0)
        self.assertFalse(untouched["agent_mask"].any())

    def test_load_mixes_v1_and_v2_packs(self):
        from ado.brain import train

        old, new = synthetic(2, 1), synthetic(2, 2)
        old["ego"] = old["ego"][:, :1]
        new["ego"][:, 1:] = [[13.89, 1], [0, 0]]
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "train-00001.npz", **old)
            np.savez(Path(folder) / "train-00002.npz", **new)
            data = train.load(folder, "train")
        self.assertEqual(data["ego"].shape, (4, 3))
        self.assertEqual(data["ego"].dtype, np.float32)
        np.testing.assert_array_equal(data["ego"][:2, :1], old["ego"])
        np.testing.assert_array_equal(data["ego"][:2, 1:], 0)
        np.testing.assert_array_equal(data["ego"][2:], new["ego"])
        np.testing.assert_array_equal(data["future"][2:], new["future"])
        np.testing.assert_array_equal(train.constant_speed_along_route(data["ego"], data["route"]),
                                      train.constant_speed_along_route(data["ego"][:, :1], data["route"]))

    def test_generators_leave_posted_limits_in_place(self):
        from ado.brain import train

        data = {k: torch.from_numpy(v) for k, v in synthetic(32, 3).items()}
        data["ego"][::2, 1] = torch.linspace(8, 25, 16)
        data["ego"][::2, 2] = 1
        inputs, future = train.inputs_at(data, slice(None)), data["future"]
        original = inputs["ego"].clone()
        torch.manual_seed(4)
        for generator, options in (
            (train.perturb, dict(share=1)),
            (train.add_bends, dict(share=1)),
            (train.add_stalls, dict(share=1, allowed=torch.ones(len(future), dtype=torch.bool))),
            (train.add_obstacles, dict(on_route=0.8, beside=0.2, ease=2)),
            (train.add_passes, dict(share=1)),
            (train.add_margins, dict(share=1)),
            (train.add_red_lights, dict(share=1)),
            (train.add_crossers, dict(share=1, turning=1, ease=2)),
            (train.add_left_waits, dict(share=1)),
        ):
            with self.subTest(generator=generator.__name__):
                out, _ = generator(inputs, future, **options)
                torch.testing.assert_close(out["ego"][:, 1:], original[:, 1:], rtol=0, atol=0)
                torch.testing.assert_close(inputs["ego"], original, rtol=0, atol=0)
                if generator is train.add_stalls:
                    self.assertTrue((out["ego"][:, 0] < original[:, 0]).any())
        for generator in (train.turn_standing, train.limit_view):
            out = generator(inputs, share=1)
            torch.testing.assert_close(out["ego"], original, rtol=0, atol=0)

    def test_limit_dropout_only_hides_limit_and_flag(self):
        from ado.brain import train

        ego = torch.stack([torch.arange(20), 10 + torch.arange(20), torch.ones(20)], dim=1).float()
        original = ego.clone()
        inputs = {"ego": ego}
        torch.manual_seed(5)
        for share, count in ((0, 0), (0.15, 3), (1, 20)):
            with self.subTest(share=share):
                out = train.drop_limits(inputs, share)["ego"]
                hidden = out[:, 2] == 0
                self.assertEqual(int(hidden.sum()), count)
                torch.testing.assert_close(out[:, 0], original[:, 0], rtol=0, atol=0)
                self.assertEqual(torch.count_nonzero(out[hidden, 1:]).item(), 0)
                torch.testing.assert_close(out[~hidden, 1:], original[~hidden, 1:], rtol=0, atol=0)
                torch.testing.assert_close(ego, original, rtol=0, atol=0)

    def test_clear_lane_passes_with_box_clearance_and_keeps_the_pace(self):
        from ado.brain.train import EGO_FRONT, add_passes

        from unittest.mock import patch
        from ado.brain import train as trainer
        inputs, future = passing_road(256)
        torch.manual_seed(15)
        with patch.object(trainer, "PASS_MISREAD", 0.0):          # the obstacle listed where it is, to measure the room
            out, target = add_passes(inputs, future, 1, occupied=0, crawling=0)
        self.assertTrue(out["agent_mask"][:, -1].all())
        car = out["agents"][:, -1]
        centred = (car[:, 6] == 4.6) & (car[:, 1] == 0)
        van = car[:, 6] == 5.5
        self.assertTrue(centred.any() and van.any())
        torch.testing.assert_close(target[..., 0], future[..., 0], atol=1e-4, rtol=0)

        for slot in (-1, -2, -3):
            box = out["agents"][:, slot]
            alongside = ((target[..., 0] - box[:, None, 0]).abs() < EGO_FRONT + box[:, None, 6] / 2)
            alongside = alongside & out["agent_mask"][:, slot, None]
            room = (target[..., 1] - box[:, None, 1]).abs() - 1.0 - box[:, None, 7] / 2
            self.assertTrue((room[alongside] >= 0.3 - 1e-4).all())
            if slot == -1:
                self.assertTrue((target[..., 1][alongside & centred[:, None]] >= 3.0).all())
                self.assertTrue((room[alongside & van[:, None]] >= 1.3 - 1e-4).all())
        self.assertTrue((target[van, :, 1].amax(dim=1) < 2.6).all())
        self.assertTrue((target[centred, :, 1].amax(dim=1) >= 3.5 - 1e-4).all())    # every pass reaches the lane beside
        self.assertTrue((target[centred, -1, 1] == 0).any())
        cones = car[:, 8:].sum(dim=1) == 0
        taper = out["agents"][cones, -3:].flip(dims=(1,))
        self.assertTrue(len(taper) > 0 and (taper[..., 8:] == 0).all())
        torch.testing.assert_close(taper[..., 0].diff(dim=1), torch.full((len(taper), 2), 2.5))

    def test_standing_ego_pulls_out_and_respects_a_known_limit(self):
        from ado.brain.train import add_passes

        inputs, future = passing_road(256, speed=0.0)
        inputs["ego"][::2, 1:] = torch.tensor([3.0, 1.0])
        ego = inputs["ego"].clone()
        torch.manual_seed(15)
        out, target = add_passes(inputs, future, 1, occupied=0, crawling=0)
        car = out["agents"][:, -1]
        near = ((car[:, 0] - 9.0).abs() < 0.2) & (car[:, 6] == 4.6) & (ego[:, 2] == 0)
        self.assertTrue(near.any())
        self.assertTrue((target[near, -1, 0] >= 6.0).all())
        self.assertTrue((target[near, -1, 1] >= 3.0).all())
        logged = torch.cat([future[::2, :1, 0], target[::2, :, 0]], dim=1)
        self.assertTrue((logged.diff(dim=1) <= 1.5 + 1e-4).all())
        torch.testing.assert_close(out["ego"], ego, rtol=0, atol=0)

    def test_occupied_lane_stops_or_follows_using_the_obstacle_stand_off(self):
        from ado.brain.train import EGO_FRONT, add_passes

        inputs, future = passing_road(128)
        for crawling in (0, 1):
            with self.subTest(crawling=crawling):
                torch.manual_seed(15)
                out, target = add_passes(inputs, future, 1, occupied=1, crawling=crawling, stand_off=4.0, ease=2.0)
                car = out["agents"][:, -1]
                beside = out["agents"][:, -4:-1]
                in_lane = beside[..., 8] == 1
                self.assertTrue((in_lane.sum(dim=1) == 1).all())
                self.assertTrue((beside[..., 1][in_lane] == 3.5).all())
                self.assertTrue((beside[..., 4][in_lane] >= 10.0).all())
                self.assertTrue(((beside[..., 0][in_lane] >= -25.0) & (beside[..., 0][in_lane] <= 12.0)).all())
                pace = car[:, 4]
                self.assertTrue((pace[car[:, 8] == 1] >= 0.5).all() if crawling else (pace == 0).all())
                self.assertTrue((pace <= 3.0).all())
                times = 0.5 * torch.arange(1, future.shape[1] + 1)
                short = (car[:, None, 0] + pace[:, None] * (times - 0.8)
                         - car[:, None, 6] / 2 - EGO_FRONT - 4.0).clamp_min(0.0)
                self.assertTrue((target[..., 0] <= short + 1e-4).all())
                self.assertTrue((target[..., 0] <= future[..., 0] + 1e-4).all())
                self.assertTrue((target[..., 1].abs() <= 0.3).all())
                self.assertTrue((target[:, -1, 0] < future[:, -1, 0]).any())

    def test_pass_candidates_require_a_straight_clear_route_and_a_continuous_lane(self):
        from ado.brain.train import _pass_lanes, add_passes

        inputs, future = passing_road(10)
        inputs["lane_mask"][1, 1::2] = False                        # no lane beside
        inputs["controls"][2, 0, [0, 2, 6]] = torch.tensor([44.0, 1.0, 1.0])   # a red light inside the pass stretch
        inputs["control_mask"][2, 0] = True
        inputs["agents"][3, 0, :2] = torch.tensor([48.0, 1.9])
        inputs["agent_mask"][3, 0] = True
        inputs["lane_mask"][4, 3] = False                           # gap in the beside lane
        future[5, -1, 1] = 1.1
        inputs["route"][6, 8:, 1] = torch.arange(1, 13)             # route bends inside the pass stretch
        inputs["lane_mask"][7, [3, 5]] = False                     # isolated piece past 45 m cannot extend coverage
        inputs["controls"][8, 0, [0, 3, 6]] = torch.tensor([40.0, 1.0, 1.0])
        inputs["controls"][9, 0, [0, 5, 6]] = torch.tensor([40.0, 1.0, 1.0])
        inputs["control_mask"][8:, 0] = True
        self.assertEqual(_pass_lanes(inputs, future).passable.tolist(), [True] + [False] * 9)
        out, target = add_passes(inputs, future, 1, occupied=0)
        self.assertTrue(out["agent_mask"][0, -1])
        for name, value in inputs.items():
            torch.testing.assert_close(out[name][1:], value[1:], atol=0, rtol=0)
        torch.testing.assert_close(target[1:], future[1:], atol=0, rtol=0)

    def test_pass_lane_direction_and_traffic_behind_or_past_the_route(self):
        from ado.brain.train import _pass_lanes, add_passes

        inputs, future = passing_road(256)
        inputs["lanes"][128:, 1::2] = inputs["lanes"][128:, 1::2].flip(dims=(2,))
        inputs["agent_mask"][[0, 1, 128], 0] = True
        inputs["agents"][[0, 1, 128], 0, :2] = torch.tensor([[-20, 3.5], [72, 3.5], [72, 3.5]])
        offset, same_way, clear = _pass_lanes(inputs, future)
        self.assertTrue((offset == 3.5).all())
        self.assertTrue(same_way[:128].all() and not same_way[128:].any())
        self.assertTrue(not clear[0] and clear[1] and not clear[128] and clear[129])
        torch.manual_seed(19)
        out, target = add_passes(inputs, future, 1, occupied=0, crawling=0)
        count = int(out["agent_mask"][129:, -1].sum())
        self.assertTrue(45 < count < 85)
        self.assertTrue((target[[0, 128], :, 1] == 0).all())
        oncoming = out["agents"][128, -4:-1]
        oncoming = oncoming[oncoming[:, 8] == 1].squeeze(0)
        self.assertTrue(15.0 <= oncoming[0] <= 60.0 and -12.0 <= oncoming[4] <= -6.0)

    def test_passable_rows_only_get_on_route_pedestrians_from_add_obstacles(self):
        from ado.brain.train import _pass_lanes, add_obstacles, add_passes

        inputs, future = passing_road(128)
        lanes = _pass_lanes(inputs, future)
        available = torch.ones_like(lanes.passable)
        torch.manual_seed(13)
        out, target = add_obstacles(inputs, future, on_route=1, beside=0, passable=lanes.passable, available=available)
        placed = out["agent_mask"][:, -1]
        self.assertTrue(placed.any() and not placed.all())
        self.assertTrue((out["agents"][placed, -1, 9] == 1).all())
        self.assertTrue((target[placed, -1, 0] < future[placed, -1, 0]).any())
        torch.testing.assert_close(target[~placed], future[~placed], atol=0, rtol=0)
        self.assertTrue((available == ~placed).all())
        final, passed = add_passes(out, target, 1, occupied=0, beside_lane=lanes, available=available)
        self.assertTrue(final["agent_mask"][:, -1].all() and not available.any())
        torch.testing.assert_close(final["agents"][placed], out["agents"][placed], atol=0, rtol=0)
        torch.testing.assert_close(passed[placed], target[placed], atol=0, rtol=0)

    def test_beside_pedestrians_often_walk_along_the_road_with_no_change_to_the_target(self):
        from ado.brain.train import add_obstacles

        inputs, future = passing_road(512)
        torch.manual_seed(5)
        out, target = add_obstacles(inputs, future, on_route=0, beside=1)
        person = out["agents"][:, -1]
        walkers = person[:, 9] == 1
        pace = person[:, 4].abs()
        walking = pace > 0
        self.assertTrue(0.6 < float(walking.sum() / walkers.sum()) < 0.8)
        self.assertTrue((walking <= walkers).all() and (person[:, 5] == 0).all())
        self.assertTrue(((pace[walking] >= 0.8) & (pace[walking] <= 1.6)).all())
        self.assertTrue((person[walking, 4] > 0).any() and (person[walking, 4] < 0).any())
        torch.testing.assert_close(target, future, atol=0, rtol=0)

    def test_pass_share_draws_from_eligible_rows_to_fill_the_batch_quota(self):
        from ado.brain.train import add_passes

        inputs, future = passing_road(100)
        inputs["lane_mask"][40:, 1::2] = False
        torch.manual_seed(12)
        for share, count in ((0.0, 0), (0.3, 30), (0.8, 40)):
            with self.subTest(share=share):
                out, target = add_passes(inputs, future, share, occupied=0)
                placed = out["agent_mask"][:, -1]
                self.assertEqual(int(placed.sum()), count)
                self.assertFalse(placed[40:].any())
                torch.testing.assert_close(target[~placed], future[~placed], atol=0, rtol=0)

    def test_bend_sideways_changes_the_speed_through_the_same_curve(self):
        from ado.brain.train import add_bends

        inputs, future = passing_road(128)
        torch.manual_seed(21)
        tight, slow = add_bends(inputs, future, 1, sideways=1.0)
        torch.manual_seed(21)
        wide, fast = add_bends(inputs, future, 1, sideways=4.0)
        same = (tight["route"] == wide["route"]).all(dim=(1, 2)) & (tight["route"] != inputs["route"]).any(dim=(1, 2))
        self.assertTrue(same.any())
        self.assertTrue((fast[same, -1].norm(dim=1) > slow[same, -1].norm(dim=1) + 1.0).any())


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ObeyedLimits(unittest.TestCase):
    def test_a_limit_the_recorded_driver_breaks_is_hidden(self):
        from ado.brain import scene
        from ado.brain.train import hide_exceeded_limits
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        speeds = torch.tensor([8.0, 12.0, 12.0, 5.0])
        future = torch.stack([speeds[:, None] * times[None], torch.zeros(4, len(times))], dim=-1)
        ego = torch.tensor([[8.0, 8.33, 1.0],        # at the limit: shown
                            [12.0, 8.33, 1.0],       # well over it: hidden
                            [12.0, 0.0, 0.0],        # no limit known: nothing to hide
                            [5.0, 8.33, 1.0]])       # under it: shown
        out, hidden = hide_exceeded_limits({"ego": ego}, future)
        self.assertEqual(hidden.tolist(), [False, True, False, False])
        self.assertEqual(out["ego"][1].tolist(), [12.0, 0.0, 0.0])
        torch.testing.assert_close(out["ego"][[0, 3]], ego[[0, 3]])
        self.assertEqual(float(ego[1, 2]), 1.0)                                # the batch it was given is not changed

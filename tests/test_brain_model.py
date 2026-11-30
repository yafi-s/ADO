"""Smoke test of the planner on a synthetic rule: stop for a red light on the route, else keep going.

Needs PyTorch, onnx and onnxruntime, which the simulator environment does not
install. The test is skipped there and runs wherever training runs.
"""
import math
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
except ImportError:
    torch = None

from ado.brain import scene


def synthetic(count, seed):
    """Straight road. Half the samples have a red stop point on the route; the car must stop 4 m short of it."""
    rng = np.random.default_rng(seed)
    lanes = {1: (scene.resample(np.column_stack([np.linspace(-30, 150, 361), np.zeros(361)]), 2.0), ())}
    pieces = scene.lane_pieces(lanes)
    frame = scene.Frame(0, 0, 0)
    route = scene.route_from_path(lanes[1][0], frame)
    times = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    samples, futures = [], []
    for _ in range(count):
        speed = rng.uniform(0, 10)
        controls, agents = [], []
        if rng.random() < 0.5:
            agents.append(("vehicle", rng.uniform(5, 60), rng.choice([-3.5, 3.5]), 0, rng.uniform(0, 8), 0, 4.5, 2.0))
        if rng.random() < 0.5:
            stop = rng.uniform(8, 45)
            controls.append(("red", stop, 0))
            room = max(stop - 4.0, 0.0)
            # Constant deceleration that stops in `room` metres, capped at the distance the speed allows.
            if speed > 0.1 and room > 0:
                decel = speed ** 2 / (2 * room)
                travelled = np.where(times < speed / decel, speed * times - 0.5 * decel * times ** 2, room)
            else:
                travelled = np.zeros_like(times)
        else:
            if rng.random() < 0.3:
                controls.append(("green", rng.uniform(8, 45), 0))
            target = 8.0
            reach = np.clip(target - speed, -3.0 * times, 1.5 * times)       # accelerate or slow towards 8 m/s
            travelled = np.cumsum((speed + reach) * scene.FUTURE_DT)
        samples.append(scene.make_sample(speed, frame, agents, pieces, controls, route))
        futures.append(np.column_stack([travelled, np.zeros_like(travelled)]))
    return scene.stack(samples, futures)


@unittest.skipIf(torch is None, "PyTorch, onnx and onnxruntime are only installed where training runs")
class Planner(unittest.TestCase):
    def test_v1_checkpoint_gives_identical_paths_and_logits_with_any_limit(self):
        from ado.brain.model import Brain, SPEED
        from ado.brain.train import inputs_at

        torch.manual_seed(8)
        legacy = Brain(dim=32, layers=1, decoder_layers=1).eval()
        legacy.ego[0] = torch.nn.Linear(1, 32)
        legacy.ego.register_forward_pre_hook(lambda _, args: (args[0] / SPEED,))
        checkpoint = legacy.state_dict()
        model = Brain(dim=32, layers=1, decoder_layers=1).eval()
        model.load_state_dict(checkpoint)
        torch.testing.assert_close(model.ego[0].weight[:, :1], checkpoint["ego.0.weight"], rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(model.ego[0].weight[:, 1:]).item(), 0)
        inputs = inputs_at({k: torch.from_numpy(v) for k, v in synthetic(8, 6).items()}, slice(None))
        with torch.no_grad():
            expected = legacy(**dict(inputs, ego=inputs["ego"][:, :1].contiguous()))
            for limit in (None, 8.33, 13.89, 33.33):
                with self.subTest(limit=limit):
                    inputs["ego"][:, 1:] = torch.from_numpy(scene.ego_features(0, limit)[1:])
                    for actual, before in zip(model(**inputs), expected):
                        torch.testing.assert_close(actual, before, rtol=0, atol=0)
        model.ego[0](inputs["ego"]).sum().backward()
        self.assertTrue((model.ego[0].weight.grad[:, 1:] != 0).all())

    def test_model_shapes_and_loss(self):
        from ado.brain.model import Brain, INPUTS, planning_loss
        data = synthetic(8, 0)
        inputs = {n: torch.from_numpy(data[n]) if data[n].dtype == bool else torch.from_numpy(data[n]).float()
                  for n in INPUTS}
        model = Brain(dim=32, layers=1, decoder_layers=1)
        paths, logits = model(**inputs)
        self.assertEqual(tuple(paths.shape), (8, 6, scene.FUTURE_STEPS, 2))
        self.assertEqual(tuple(logits.shape), (8, 6))
        loss, _, _ = planning_loss(paths, logits, torch.from_numpy(data["future"]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # With every optional token hidden the network must still produce finite paths.
        for name in ("agent_mask", "lane_mask", "control_mask"):
            inputs[name] = torch.zeros_like(inputs[name])
        self.assertTrue(torch.isfinite(model(**inputs)[0]).all())

    def test_perturbation_is_a_rigid_move(self):
        from ado.brain.train import perturb
        data = synthetic(64, 1)
        inputs = {n: torch.from_numpy(data[n]) if data[n].dtype == bool else torch.from_numpy(data[n]).float()
                  for n in ("agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route", "ego")}
        future = torch.from_numpy(data["future"])
        torch.manual_seed(3)
        moved, moved_future = perturb(inputs, future, share=1.0)
        # Distances between the first agent and the last route point are unchanged by a rigid move.
        has_agent = inputs["agent_mask"][:, 0]
        before = (inputs["agents"][:, 0, :2] - inputs["route"][:, -1]).norm(dim=-1)[has_agent]
        after = (moved["agents"][:, 0, :2] - moved["route"][:, -1]).norm(dim=-1)[has_agent]
        torch.testing.assert_close(before, after, atol=1e-3, rtol=0)
        steps_before = (future[:, 1:] - future[:, :-1]).norm(dim=-1)
        steps_after = (moved_future[:, 1:] - moved_future[:, :-1]).norm(dim=-1)
        torch.testing.assert_close(steps_before, steps_after, atol=1e-3, rtol=0)
        self.assertTrue((moved["agents"][~inputs["agent_mask"]] == 0).all())     # padding stays empty
        self.assertGreater(float((moved_future - future).abs().max()), 0.05)

    def test_made_up_obstacles_cut_the_target_short_of_the_object(self):
        from unittest.mock import patch
        from ado.brain import train as _trainer
        plain = patch.multiple(_trainer, FAST_LEADS=0.0, CONES_ON_ROUTE=0.0, LONG_LEADS=0.0)   # cars and walkers only
        plain.start()
        self.addCleanup(plain.stop)
        from ado.brain.train import EGO_FRONT, STAND_OFF, _along, add_obstacles
        # Arc-length lookup on an L-shaped path.
        path = torch.tensor([[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]])
        point, direction = _along(path, torch.tensor([15.0]))
        torch.testing.assert_close(point, torch.tensor([[10.0, 5.0]]), atol=1e-4, rtol=0)
        torch.testing.assert_close(direction, torch.tensor([[0.0, 1.0]]), atol=1e-4, rtol=0)
        torch.testing.assert_close(_along(path, torch.tensor([99.0]))[0], torch.tensor([[10.0, 10.0]]), atol=1e-4, rtol=0)

        count = 400
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        inputs = {"route": route.expand(count, -1, -1).clone(),
                  "ego": torch.tensor([[10.0, 0.0, 0.0]]).expand(count, -1).clone(),
                  "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool)}
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([10.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()   # 10 m/s
        torch.manual_seed(5)
        out, target = add_obstacles(inputs, future, on_route=0.5, beside=0.3)
        placed = out["agent_mask"][:, -1]
        obstacle = out["agents"][:, -1]
        blocked = placed & (obstacle[:, 1].abs() < 1.6)                    # a pedestrian blocks up to 1.5 m off the centre line
        beside = placed & (obstacle[:, 1].abs() > 3.0)
        self.assertGreater(int(blocked.sum()), 100)
        self.assertGreater(int(beside.sum()), 50)
        self.assertEqual(int((blocked | beside).sum()), int(placed.sum()))
        # On the route: the car ends a stand-off short of the object and never beyond the recorded path.
        half = torch.where(obstacle[:, 9] > 0, 0.4, 2.3)
        limit = (obstacle[:, 0] - half - EGO_FRONT - STAND_OFF).clamp_min(0)
        expected = torch.minimum(future[:, -1, 0], limit)
        torch.testing.assert_close(target[blocked, -1, 0], expected[blocked], atol=0.6, rtol=0)   # object sits within 0.5 m of the route centre
        self.assertTrue((target[blocked, :, 0] <= future[blocked, :, 0] + 1e-4).all())
        self.assertTrue((target[blocked, 1:, 0] >= target[blocked, :-1, 0] - 1e-4).all())          # never reverses
        # Beside the route and untouched samples: the recorded target is unchanged.
        torch.testing.assert_close(target[~blocked], future[~blocked])
        self.assertTrue((obstacle[blocked | (placed & (obstacle[:, 9] == 0)), 4:6] == 0).all())     # stationary

    def test_standing_road_users_can_be_reported_facing_another_way(self):
        from ado.brain.train import turn_standing
        torch.manual_seed(4)
        agents = torch.zeros(200, scene.AGENTS, scene.AGENT_FEATURES)
        agents[..., 2] = 1.0                                              # everyone faces forward
        agents[:, 1::2, 4] = 5.0                                          # every second one is moving
        mask = torch.ones(200, scene.AGENTS, dtype=torch.bool)
        mask[:, -4:] = False
        out = turn_standing({"agents": agents, "agent_mask": mask}, 0.5)["agents"]
        changed = (out[..., 2:4] - agents[..., 2:4]).abs().sum(dim=-1) > 1e-4
        self.assertFalse(changed[:, 1::2].any())                          # moving ones are left alone
        self.assertFalse(changed[:, -4:].any())                           # so are empty slots
        share = changed[:, 0:-4:2].float().mean()
        self.assertTrue(0.4 < float(share) < 0.6)
        torch.testing.assert_close(out[..., 2:4].norm(dim=-1), torch.ones(200, scene.AGENTS), atol=1e-5, rtol=0)
        self.assertGreater(int((out[..., 2] < -0.99).sum()), 0.15 * changed.sum())     # many are turned right round
        torch.testing.assert_close(out[..., [0, 1, 4, 5, 6, 7]], agents[..., [0, 1, 4, 5, 6, 7]])

    def test_sideways_error_can_count_for_more(self):
        from ado.brain.model import planning_loss
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([8.0 * times, torch.zeros_like(times)], dim=-1)[None]          # 8 m/s straight ahead
        logits = torch.zeros(1, 1)
        wide = (future + torch.tensor([0.0, 0.3]))[:, None]                                 # 0.3 m to the side
        late = (future - torch.tensor([0.3, 0.0]))[:, None]                                 # 0.3 m behind
        plain_wide, plain_late = planning_loss(wide, logits, future)[1], planning_loss(late, logits, future)[1]
        self.assertAlmostEqual(float(plain_wide), float(plain_late), places=6)              # as before: no difference
        heavy_wide, heavy_late = planning_loss(wide, logits, future, 4.0)[1], planning_loss(late, logits, future, 4.0)[1]
        self.assertGreater(float(heavy_wide), 5.0 * float(heavy_late))
        turned = torch.stack([torch.zeros_like(times), 8.0 * times], dim=-1)[None]          # the same road heading left
        aside = (turned + torch.tensor([0.3, 0.0]))[:, None]
        self.assertAlmostEqual(float(planning_loss(aside, logits, turned, 4.0)[1]), float(heavy_wide), places=5)
        still = torch.zeros(1, scene.FUTURE_STEPS, 2)                                       # standing: finite and small
        self.assertTrue(torch.isfinite(planning_loss(still[:, None] + 0.05, logits, still, 4.0)[0]))

    def test_a_left_turn_meets_a_vehicle_coming_straight_at_it(self):
        from ado.brain.train import add_crossers
        count = 600
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        angle = (times / 4.0) * (math.pi / 2)                             # a quarter turn to the left in 4 s
        radius = 4.0 * 5.0 / (math.pi / 2)
        future = torch.stack([radius * torch.sin(angle), radius * (1 - torch.cos(angle))], dim=-1).expand(count, -1, -1).clone()
        inputs = {"ego": torch.full((count, 1), 5.0), "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool)}
        torch.manual_seed(9)
        out, target = add_crossers(inputs, future, 1.0, harmless=0.0)
        car = out["agents"][:, -4]
        head_on = (car[:, 8] > 0) & (car[:, 2] < -0.98)                    # a vehicle facing back down the road
        self.assertGreater(int(head_on.sum()), 0.35 * count)
        self.assertTrue((car[head_on, 0] > 5.0).all())                     # ahead of the car
        self.assertTrue((car[head_on, 1] > 0.5).all())                     # in the lane to its left
        self.assertTrue((car[head_on, 4] < -3.9).all())                    # and coming this way
        held = target[head_on]
        self.assertTrue((held[:, 1:].norm(dim=-1) >= held[:, :-1].norm(dim=-1) - 1e-3).all())
        moved = (target[head_on] - future[head_on]).abs().amax(dim=(1, 2)) > 0.5
        self.assertGreater(float(moved.float().mean()), 0.9)               # nearly all of them hold short
        # the car keeps to the left of the oncoming vehicle's line until it has gone by: never across it early
        across_early = (target[head_on, :3, 1] > car[head_on, None, 1] - 1.0).any(dim=1)
        self.assertLess(float(across_early.float().mean()), 0.05)
        # A set share of left turns can be given one whatever the ordinary draw: here half, two in three giving way.
        torch.manual_seed(10)
        out, target = add_crossers(inputs, future, 0.0, turning=0.5)
        car, placed = out["agents"][:, -4], out["agent_mask"][:, -4]
        self.assertTrue(0.4 * count < int(placed.sum()) < 0.6 * count)
        self.assertTrue((car[placed, 8] > 0).all() and (car[placed, 2] < -0.98).all())      # all vehicles, head on
        changed = (target - future).abs().amax(dim=(1, 2)) > 0.5
        self.assertTrue((changed <= placed).all())
        self.assertTrue(0.5 < float(changed[placed].float().mean()) < 0.75)
        # With a green light's stop point before the junction the car waits there, not out in the junction.
        from ado.brain.train import EGO_FRONT
        lit = dict(inputs, route=future[:, :1].expand(-1, scene.ROUTE_POINTS, -1) * 0 + torch.stack(
                       [3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1),
                   controls=torch.zeros(count, scene.CONTROLS, scene.CONTROL_FEATURES),
                   control_mask=torch.zeros(count, scene.CONTROLS, dtype=torch.bool))
        torch.manual_seed(10)
        plain, waits_in = add_crossers(inputs, future, 0.0, turning=1.0)
        torch.manual_seed(10)
        out, target = add_crossers(lit, future, 0.0, turning=1.0, line=1.0, nose_to_line=2.0)
        shown = out["control_mask"][:, -2]
        stop = out["controls"][:, -2]
        self.assertGreater(int(shown.sum()), 0.3 * count)
        self.assertTrue((stop[shown, 4] == 1).all() and (stop[shown, 6] == 1).all() and (stop[shown, 2] == 0).all())
        gives = shown & ((target - future).abs().amax(dim=(1, 2)) > 0.5)
        self.assertGreater(int(gives.sum()), 0.15 * count)
        self.assertGreater(int((shown & ~gives).sum()), 20)                    # harmless ones get the light too
        steps = torch.diff(torch.cat([torch.zeros(count, 1, 2), target], dim=1), dim=1).norm(dim=-1).cumsum(dim=1)
        before = steps[gives, :3]                                              # the first second: nothing has passed yet
        # the test's route runs straight east, so the stop point's x is how far along the road it is
        self.assertTrue((before[:, :2] <= (stop[gives, None, 0] - EGO_FRONT - 2.0).clamp_min(0.0) + 1e-3).all())
        self.assertTrue((target[gives].norm(dim=-1) <= waits_in[gives].norm(dim=-1) + 1e-3).all())   # never further in
        straight = torch.stack([5.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()
        out, target = add_crossers(inputs, straight, 0.0, turning=0.5)                     # no turn: nothing is added
        self.assertFalse(out["agent_mask"][:, -4].any() or bool((target != straight).any()))

    def test_a_made_up_bend_is_slowed_for_in_time_and_followed_round(self):
        from ado.brain.train import BEND_SIDEWAYS, _bent, add_bends
        # The bending itself: a left turn of 90 degrees on a 10 m radius starting 20 m ahead.
        start, radius, angle = torch.tensor([20.0]), torch.tensor([10.0]), torch.tensor([math.pi / 2])
        points = torch.tensor([[[5.0, 1.0], [20.0, 0.0], [20.0 + 10.0 * math.pi / 2, 0.0], [20.0 + 10.0 * math.pi / 2 + 7.0, -2.0]]])
        moved, turned = _bent(points, start[:, None], radius[:, None], angle[:, None])
        torch.testing.assert_close(moved[0, 0], points[0, 0])                       # before the bend: untouched
        torch.testing.assert_close(moved[0, 2], torch.tensor([30.0, 10.0]), atol=1e-4, rtol=0)   # the end of the arc
        torch.testing.assert_close(moved[0, 3], torch.tensor([32.0, 17.0]), atol=1e-4, rtol=0)   # 7 m on, 2 m to its right
        torch.testing.assert_close(turned[0], torch.tensor([0.0, 0.0, math.pi / 2, math.pi / 2]), atol=1e-5, rtol=0)
        mirrored, _ = _bent(points * torch.tensor([1.0, -1.0]), start[:, None], radius[:, None], -angle[:, None])
        torch.testing.assert_close(mirrored, moved * torch.tensor([1.0, -1.0]), atol=1e-5, rtol=0)

        count = 600
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([9.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()    # 9 m/s
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        inputs = {"ego": torch.full((count, 1), 9.0), "route": route.expand(count, -1, -1).clone(),
                  "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool),
                  "lanes": torch.zeros(count, scene.LANES, scene.LANE_POINTS, 2),
                  "lane_mask": torch.zeros(count, scene.LANES, dtype=torch.bool),
                  "controls": torch.zeros(count, scene.CONTROLS, scene.CONTROL_FEATURES),
                  "control_mask": torch.zeros(count, scene.CONTROLS, dtype=torch.bool)}
        inputs["lanes"][:, 0] = torch.stack([2.0 * torch.arange(scene.LANE_POINTS) + 20.0, torch.zeros(scene.LANE_POINTS)], dim=-1)
        inputs["lane_mask"][:, 0] = True
        inputs["agents"][:, 0, :6] = torch.tensor([50.0, 0.0, 1.0, 0.0, 6.0, 0.0])   # a car 50 m up the road, going our way
        inputs["agent_mask"][:, 0] = True
        inputs["route"][500:, :, 1] = 0.05 * inputs["route"][500:, :, 0]             # these roads already curve away
        torch.manual_seed(12)
        out, target = add_bends(inputs, future, 0.8)
        bent = (out["route"] - inputs["route"]).abs().amax(dim=(1, 2)) > 1.0
        self.assertFalse(bent[500:].any() or bool((target[500:] != future[500:]).any()))
        self.assertGreater(int(bent[:500].sum()), 150)
        self.assertTrue(((target - future).abs().amax(dim=(1, 2)) > 1e-4)[~bent].sum() == 0)
        r = out["route"][bent]
        gaps = (r[:, 1:] - r[:, :-1]).norm(dim=-1)
        torch.testing.assert_close(gaps, torch.full_like(gaps, 3.0), atol=0.35, rtol=0)   # still a road: no tears
        swing = torch.atan2(r[:, -1, 1] - r[:, -2, 1], r[:, -1, 0] - r[:, -2, 0]).abs()
        self.assertTrue((swing > math.radians(55)).all() and (swing < math.radians(105)).all())
        car = out["agents"][bent, 0]
        self.assertTrue((car[:, 2] < 0.6).all())                                    # the car beyond it has turned too
        torch.testing.assert_close(car[:, 4:6].norm(dim=-1), torch.full((int(bent.sum()),), 6.0), atol=1e-3, rtol=0)
        # The target stays on the bent route, never ahead of the recorded pace, and is slow enough where it turns.
        path = torch.cat([torch.zeros(int(bent.sum()), 1, 2), target[bent]], dim=1)
        steps = path[:, 1:] - path[:, :-1]
        pace = steps.norm(dim=-1) / scene.FUTURE_DT
        self.assertTrue((pace <= 9.0 + 1e-3).all())
        nearest = (target[bent][:, :, None] - torch.cat([torch.zeros_like(r[:, :1]), r], dim=1)[:, None]).norm(dim=-1).min(dim=2).values
        self.assertLess(float(nearest.max()), 1.6)                                  # route points are 3 m apart
        heading = torch.atan2(steps[..., 1], steps[..., 0])
        turning = (heading[:, 1:] - heading[:, :-1]).abs() / scene.FUTURE_DT        # rad/s
        sideways = turning * pace[:, 1:]
        self.assertLess(float(sideways.max()), BEND_SIDEWAYS + 0.8)
        slowing = -(pace[:, 1:] - pace[:, :-1]) / scene.FUTURE_DT
        self.assertLess(float(slowing.max()), 3.2)
        self.assertGreater(float((pace.amin(dim=1) < 6.0).float().mean()), 0.5)     # most reach the bend within 4 s

    def test_a_made_up_object_moving_slowly_along_the_route_is_followed_not_driven_into(self):
        from unittest.mock import patch
        from ado.brain import train as _trainer
        plain = patch.multiple(_trainer, FAST_LEADS=0.0, CONES_ON_ROUTE=0.0, LONG_LEADS=0.0)   # cars and walkers only
        plain.start()
        self.addCleanup(plain.stop)
        from ado.brain.train import EGO_FRONT, add_obstacles
        count = 800
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([2.0 * times + 0.5 * 1.8 * times ** 2, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()
        inputs = {"ego": torch.full((count, 1), 2.0), "route": route.expand(count, -1, -1).clone(),
                  "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool)}
        torch.manual_seed(5)
        out, target = add_obstacles(inputs, future, on_route=0.6, beside=0.0, stand_off=4.5, ease=2.0, slow=0.5)
        car = out["agents"][:, -1]
        pace = car[:, 4]
        moving = out["agent_mask"][:, -1] & (pace > 0) & (car[:, 8] > 0)
        standing = out["agent_mask"][:, -1] & (pace == 0)
        self.assertGreater(int(moving.sum()), 100)
        self.assertGreater(int(standing.sum()), 100)
        self.assertTrue((pace[moving] >= 0.5).all() and (pace[moving] <= 5.0).all())
        self.assertTrue((car[moving, 5].abs() < 1e-4).all())                 # along the route, which runs east
        back = car[moving, 0:1] + pace[moving, None] * times[None] - 2.3      # its rear bumper at each waypoint
        nose = target[moving, :, 0] + EGO_FRONT
        self.assertTrue((nose <= back - 4.5 - 0.8 * pace[moving, None] + 1e-3).logical_or(target[moving, :, 0] < 1e-3).all())
        self.assertTrue((target[moving, 1:, 0] >= target[moving, :-1, 0] - 1e-4).all())
        near = moving & (car[:, 0] < 16.0)                                    # close ones: it ends up following
        self.assertGreater(int(near.sum()), 10)
        self.assertTrue((target[near, -1, 0] < future[near, -1, 0] - 3.0).all())
        last = (target[near, -1, 0] - target[near, -2, 0]) / scene.FUTURE_DT
        self.assertTrue((last <= pace[near] + 0.6).all())                    # at about its speed by the end

    def test_made_up_stops_are_braked_into_and_never_cut_short(self):
        from ado.brain.train import EGO_FRONT, _ease_to, add_red_lights
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        travelled = (8.0 * times)[None].repeat(3, 1)                         # 8 m/s for 4 s
        speed = torch.full((3,), 8.0)
        limit = torch.tensor([24.0, 4.0, 100.0])
        cut = _ease_to(travelled, speed, limit, 0.0)
        torch.testing.assert_close(cut, torch.minimum(travelled, limit[:, None]))
        eased = _ease_to(travelled, speed, limit, 2.0)
        self.assertTrue((eased <= cut + 1e-4).all() and (eased[:, 1:] >= eased[:, :-1] - 1e-5).all())
        torch.testing.assert_close(eased[2], travelled[2])                   # nothing to stop for: untouched
        pace = torch.diff(torch.cat([torch.zeros(3, 1), eased], dim=1), dim=1) / scene.FUTURE_DT
        slowing = -torch.diff(pace, dim=1) / scene.FUTURE_DT
        self.assertLess(float(slowing[0].max()), 2.3)                        # 24 m off: 2 m/s2, not a wall
        self.assertGreater(float(eased[0, -1]), 23.0)                        # and it gets there
        self.assertTrue(8.0 < float(slowing[1].max()) and float(eased[1, -1]) <= 4.0 + 1e-4)   # 4 m off: all it has
        moving = torch.tensor([[24.0] * 4 + [60.0] * 4])                     # the limit lifts after 2 s
        lifted = _ease_to(travelled[:1], speed[:1], moving, 2.0)
        self.assertGreater(float(lifted[0, -1]), float(eased[0, -1]) + 4.0)
        # A car pulling away 12 m before a red light rolls up to it and stands there, not where it started.
        count = 400
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        future = torch.stack([0.5 * 1.5 * times ** 2, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()
        inputs = {"ego": torch.full((count, 1), 0.2), "route": route.expand(count, -1, -1).clone(),
                  "controls": torch.zeros(count, scene.CONTROLS, scene.CONTROL_FEATURES),
                  "control_mask": torch.zeros(count, scene.CONTROLS, dtype=torch.bool)}
        torch.manual_seed(2)
        out, target = add_red_lights(inputs, future, 1.0, harmless=0.0, nose_to_line=2.0)
        line = out["controls"][:, -1, 0]
        near = out["control_mask"][:, -1] & (line > 5.5) & (line < 11.0)
        self.assertGreater(int(near.sum()), 20)
        nose = target[near, :, 0] + EGO_FRONT
        self.assertTrue((nose <= line[near, None] - 2.0 + 1e-3).all())
        self.assertTrue((nose[:, -1] >= line[near] - 2.0 - 0.6).all())       # at the stop point within the 4 s
        self.assertTrue((target[near, -1, 0] > 1.0).all())                   # it did move up
        there = out["control_mask"][:, -1] & (line < 4.4)                    # already as close as it should get
        self.assertGreater(int(there.sum()), 5)
        self.assertLess(float(target[there].abs().max()), 1e-4)              # it stays where it is

    def test_waits_before_the_junction_for_oncoming_traffic_when_the_left_turn_is_still_ahead(self):
        from ado.brain.train import EGO_FRONT, add_left_waits
        count = 900
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        # A road that runs east for 24 m and then turns left (north); the car does 6 m/s, so the recorded four
        # seconds only just reach the corner.
        along = 3.0 * torch.arange(1, scene.ROUTE_POINTS + 1)
        route = torch.stack([along.clamp_max(24.0), (along - 24.0).clamp_min(0.0)], dim=-1)
        future = torch.stack([6.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()
        inputs = {"ego": torch.full((count, 1), 6.0), "route": route.expand(count, -1, -1).clone(),
                  "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool),
                  "controls": torch.zeros(count, scene.CONTROLS, scene.CONTROL_FEATURES),
                  "control_mask": torch.zeros(count, scene.CONTROLS, dtype=torch.bool)}
        inputs["route"][800:] = torch.stack([along, torch.zeros_like(along)], dim=-1)       # these roads run straight on
        torch.manual_seed(13)
        out, target = add_left_waits(inputs, future, 0.5, nose_to_line=2.0, line_any=True, setting_off=0.4)
        placed = out["agent_mask"][:, -5]
        car = out["agents"][:, -5]
        changed = (target - future).abs().amax(dim=(1, 2)) > 1e-4
        self.assertFalse(placed[800:].any() or changed[800:].any())
        self.assertTrue((changed <= placed).all())
        self.assertGreater(int(changed.sum()), 200)
        self.assertGreater(int((placed & ~changed).sum()), 80)                       # the harmless ones
        self.assertTrue((car[placed, 8] == 1).all() and (car[placed, 2] < -0.98).all())      # vehicles, head on
        setting_off = changed & (car[:, 4].abs() > 0) & (car[:, 4].abs() < 3.6)      # only just moving, and near
        self.assertGreater(int(setting_off.sum()), 40)
        self.assertTrue((car[setting_off, 0] - 24.0 <= 50.0 + 1e-3).all() and (car[setting_off, 0] - 24.0 >= 15.0 - 1e-3).all())
        self.assertTrue((target[setting_off, 3, 0] + EGO_FRONT <= 24.0 - 3.0 + 1e-3).all())   # waited for all the same
        moving = changed & (car[:, 4].abs() >= 4.0 - 1e-3)                           # the ones at a steady speed
        when = (car[moving, 0] - 24.0) / -car[moving, 4]                             # when it reaches the corner
        self.assertTrue((when >= 0.3 - 1e-3).all() and (when <= 4.0 + 3.0 + 1e-3).all())         # the car would at 4 s
        open_road = moving & ~out["control_mask"][:, -2]                             # no stop point: only a near miss
        when_open = (car[open_road, 0] - 24.0) / -car[open_road, 4]
        self.assertTrue((when_open >= 4.0 - 2.0 - 1e-3).all())
        when = (car[moving, 0] - 24.0) / -car[moving, 4]
        gone = target[moving, :, 0]
        self.assertTrue((gone <= future[moving, :, 0] + 1e-4).all() and (gone[:, 1:] >= gone[:, :-1] - 1e-4).all())
        for k in range(scene.FUTURE_STEPS):                                          # before the junction until it has gone
            still = float(times[k]) <= when + 1.0
            self.assertTrue((gone[still, k] + EGO_FRONT <= 24.0 - 3.0 + 1e-3).all())
        shown = out["control_mask"][:, -2] & changed
        self.assertGreater(int(shown.sum()), 100)                                    # most wait at a stop point
        stop = out["controls"][shown, -2]
        self.assertTrue((stop[:, 4] == 1).all() and (stop[:, 0] <= 24.0 - 6.0 + 1e-3).all())
        first = target[shown, :2, 0] + EGO_FRONT
        self.assertTrue((first <= (stop[:, None, 0] - 2.0).clamp_min(EGO_FRONT) + 1e-3).all())
        slowing = -torch.diff(torch.diff(torch.cat([torch.zeros(int(moving.sum()), 1), gone], dim=1), dim=1), dim=1) / scene.FUTURE_DT ** 2
        self.assertLess(float(slowing.max()), 3.5)                                   # braked into, not a wall

        # With caution, a car standing at the far side is come up to slowly and passed, not stopped for.
        torch.manual_seed(14)
        out, target = add_left_waits(inputs, future, 0.5, nose_to_line=2.0, caution=3.5)
        car = out["agents"][:, -5]
        stands = out["agent_mask"][:, -5] & (car[:, 4:6].abs().sum(dim=-1) == 0)
        self.assertGreater(int(stands.sum()), 20)
        self.assertTrue((car[stands, 0] - 24.0 <= 45.0 + 1e-3).all())
        gone = target[stands, :, 0]
        pace = torch.diff(torch.cat([torch.zeros(int(stands.sum()), 1), gone], dim=1), dim=1) / scene.FUTURE_DT
        slowed = pace.amin(dim=1) < 5.0
        self.assertGreater(float(slowed.float().mean()), 0.6)                        # most ease off from 6 m/s
        self.assertTrue((pace.amin(dim=1) >= 3.5 - 0.3).all())                       # none stops for it
        self.assertTrue((gone[:, -1] > 14.0).all())                                  # and all are well on their way
        self.assertLess(float((-torch.diff(pace, dim=1) / scene.FUTURE_DT).max()), 3.2)

    def test_stops_with_its_nose_short_of_a_made_up_red_light(self):
        from ado.brain.train import EGO_FRONT, NOSE_TO_LINE, add_red_lights
        count = 900
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([6.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()    # 6 m/s
        inputs = {"ego": torch.full((count, 1), 6.0), "route": route.expand(count, -1, -1).clone(),
                  "controls": torch.zeros(count, scene.CONTROLS, scene.CONTROL_FEATURES),
                  "control_mask": torch.zeros(count, scene.CONTROLS, dtype=torch.bool)}
        inputs["controls"][800:, 0, 0], inputs["controls"][800:, 0, 2], inputs["controls"][800:, 0, 6] = 20.0, 1.0, 1.0
        inputs["control_mask"][800:, 0] = True                             # these already have a red light ahead
        torch.manual_seed(6)
        out, target = add_red_lights(inputs, future, 0.5)
        placed = out["control_mask"][:, -1]
        light = out["controls"][:, -1]
        changed = (target - future).abs().amax(dim=(1, 2)) > 1e-4
        self.assertFalse(placed[800:].any() or changed[800:].any())
        red_on_route = placed & (light[:, 2] > 0) & (light[:, 6] > 0)
        self.assertTrue((changed <= red_on_route).all())
        self.assertGreater(int(changed.sum()), 200)
        self.assertGreater(int((placed & (light[:, 4] > 0)).sum()), 40)                    # green ones: left alone
        self.assertGreater(int((placed & (light[:, 2] > 0) & (light[:, 6] == 0)).sum()), 40)   # red, off the route
        self.assertTrue((light[placed & (light[:, 6] == 0), 1].abs() >= 8.0 - 1e-3).all())
        nose = target[red_on_route, :, 0] + EGO_FRONT
        line = light[red_on_route, 0]
        self.assertTrue((nose <= line[:, None] - NOSE_TO_LINE + 1e-3).all())               # never over the stop point
        self.assertTrue((target[red_on_route, 1:, 0] >= target[red_on_route, :-1, 0] - 1e-4).all())
        self.assertTrue((target[red_on_route, :, 0] <= future[red_on_route, :, 0] + 1e-4).all())
        near = line < 13.0                                                # close ones are reached within the 4 s
        self.assertGreater(int(near.sum()), 10)
        torch.testing.assert_close(nose[near][:, -1], (line - NOSE_TO_LINE)[near], atol=0.05, rtol=0)
        self.assertTrue((line - EGO_FRONT - NOSE_TO_LINE >= 36.0 / 6.0 - 1e-3).all())       # 3 m/s2 or gentler

    def test_holds_short_of_a_vehicle_crossing_ahead(self):
        from ado.brain.train import CLEAR_OF_CROSSER, EGO_FRONT, add_crossers
        count = 900
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([8.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()    # 8 m/s east
        inputs = {"ego": torch.full((count, 1), 8.0), "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool)}
        inputs["ego"][800:] = 0.2                                        # these cars are staying where they are:
        future[800:] *= 0.05                                             # nothing to cross, so they are left alone
        inputs["ego"][700:800] = 0.3                                     # these are pulling away from rest: used
        future[700:800, :, 0] = 0.5 * 1.5 * times ** 2
        torch.manual_seed(11)
        out, target = add_crossers(inputs, future, 0.5, linger=0.5)
        self.assertGreater(int(((target - future).abs().amax(dim=(1, 2)) > 1e-4)[700:800].sum()), 15)
        self.assertTrue((target[700:800, :, 0] <= future[700:800, :, 0] + 1e-4).all())
        placed = out["agent_mask"][:, -4]
        car = out["agents"][:, -4]
        changed = (target - future).abs().amax(dim=(1, 2)) > 1e-4
        self.assertFalse(placed[800:].any() or changed[800:].any())
        self.assertTrue((changed <= placed).all())                       # only cars given a vehicle are changed
        self.assertGreater(int(changed.sum()), 250)
        self.assertGreater(int((placed & ~changed).sum()), 100)          # the harmless ones
        self.assertFalse(out["agent_mask"][:, -3:].any())                # other made-up objects keep their slots
        speed = car[:, 4:6].norm(dim=-1)
        # Where its course crosses the road ahead (y = 0), and when it and the car get there.
        moving = changed & (speed > 0)
        moving[700:] = False                                             # the timing checks below are for 8 m/s
        self.assertTrue((speed[changed] >= 0.8 - 1e-4).all())
        self.assertGreater(int((car[changed, 9] > 0).sum()), 30)                    # pedestrians among them
        when = -car[moving, 1] / car[moving, 5]
        where = car[moving, 0] + car[moving, 4] * when
        on_foot = car[moving, 9] > 0
        self.assertTrue(((when - where / 8.0).abs() <= 2.0 + 1e-3)[~on_foot].all())  # within two seconds of each other
        self.assertTrue((when - where / 8.0 <= 2.0 + 1e-3)[on_foot].all())           # a pedestrian may be there sooner
        self.assertTrue((when - where / 8.0 >= -4.0 - 1e-3)[on_foot].all())
        self.assertGreater(int(((when - where / 8.0) < -2.2)[on_foot].sum()), 5)
        self.assertTrue((where >= 16.0 - 1e-3).all() and (where <= 32.0 + 1e-3).all())
        ends = target[moving, :, 0]
        self.assertTrue((ends <= future[moving, :, 0] + 1e-4).all())                # never ahead of the driver
        self.assertTrue((ends[:, 1:] >= ends[:, :-1] - 1e-4).all())                 # never reverses
        for k in range(scene.FUTURE_STEPS):                                         # short of it until it has gone
            before = float(times[k]) <= when + 1.0
            nose = ends[:, k] + EGO_FRONT
            side = torch.where(car[moving, 9] > 0, 0.4 + 4.0, 1.0 + CLEAR_OF_CROSSER)
            self.assertTrue((nose[before] <= (where - side)[before] + 1e-3).all())
        waited = (ends[:, -1] < future[moving, -1, 0] - 6.0)
        self.assertGreater(int((waited & on_foot & (when + 1.0 < 2.0)).sum()), 3)    # some pedestrians linger in the road
        late = (when + 1.0 < 2.5) & ~on_foot                                         # gone early: the car moves on
        self.assertTrue((ends[late, -1] > ends[late, 2] + 0.5).all())
        # Harmless ones: already past the crossing, or standing well short of it.
        calm = placed & ~changed
        stands = calm & (speed == 0)
        self.assertGreater(int(stands.sum()), 30)
        self.assertGreater(int((calm & (speed > 0)).sum()), 30)
        # 6 m back at 30 degrees off or more, or a pedestrian already 3 m across at 70 degrees or more
        self.assertTrue((car[stands, 1].abs() >= 3.0 * math.sin(math.radians(70.0)) - 1e-3).all())
        went = calm & (speed > 0)
        self.assertTrue((-car[went, 1] / car[went, 5] <= -1.0 + 1e-3).all())         # crossed at least a second ago

    def test_small_objects_at_the_lane_edge_are_given_room(self):
        from ado.brain.train import MOST_SHIFT, ROOM, add_margins
        count = 600
        route = torch.stack([3.0 * torch.arange(1, scene.ROUTE_POINTS + 1), torch.zeros(scene.ROUTE_POINTS)], dim=-1)
        inputs = {"route": route.expand(count, -1, -1).clone(),
                  "agents": torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                  "agent_mask": torch.zeros(count, scene.AGENTS, dtype=torch.bool)}
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([10.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()   # 10 m/s
        future[500:, :, 1] = 2.0                                        # these drivers are not on the route
        torch.manual_seed(3)
        out, target = add_margins(inputs, future, 1.0)
        placed = out["agent_mask"][:, -2]
        self.assertTrue(placed[:500].all() and not placed[500:].any())
        torch.testing.assert_close(target[500:], future[500:])
        self.assertFalse(out["agent_mask"][:, -1].any())                # the last slot is left for a blocking object
        first, second = out["agents"][:500, -2], out["agents"][:500, -3]
        torch.testing.assert_close(second[:, 0] - first[:, 0], torch.full((500,), 5.0), atol=1e-3, rtol=0)
        self.assertTrue((first[:, 8:] == 0).all() and (first[:, 6:8] == 0.5).all())
        side, moved = first[:, 1], target[:500, :, 1]
        self.assertTrue((side.abs() >= 1.5 - 1e-4).all() and (side.abs() <= 2.1 + 1e-4).all())
        self.assertTrue((moved * side[:, None] <= 1e-5).all())          # always away from the object
        self.assertLessEqual(float(moved.abs().max()), MOST_SHIFT + 1e-4)
        torch.testing.assert_close(target[:500, :, 0], future[:500, :, 0], atol=1e-4, rtol=0)   # same pace
        for k in range(8):
            beside = (target[:500, k, 0] > first[:, 0] - 3.0) & (target[:500, k, 0] < first[:, 0] + 8.0)
            room = side.abs() - moved[:, k].abs() * 0 - 0.25 - 1.0 + moved[:, k].abs()      # edge of box to side of car
            self.assertTrue((room[beside] >= torch.clamp(side.abs()[beside] - 1.25, min=0) - 1e-4).all())
            full = beside & (side.abs() >= 1.5 + 1e-4)
            self.assertTrue((room[full] >= torch.minimum(torch.full_like(room[full], ROOM),
                                                         side.abs()[full] - 1.25 + MOST_SHIFT) - 1e-3).all())
        expected = (2.0 - side.abs()).clamp(0.0, MOST_SHIFT)            # 1 m of car, 0.25 m of box, ROOM
        torch.testing.assert_close(moved.abs().max(dim=1).values, expected, atol=1e-3, rtol=0)
        self.assertGreater(int((expected == 0).sum()), 20)              # objects 2 m out or more move nothing
        far = (target[:500, :, 0] < first[:, None, 0] - 11.0) | (target[:500, :, 0] > first[:, None, 0] + 16.0)
        self.assertTrue((moved[far].abs() < 1e-5).all())                # untouched well before and after

    def test_road_users_outside_the_sensors_box_are_hidden_for_a_share_of_samples(self):
        from ado.brain.train import limit_view
        count = 400
        agents = torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES)
        agents[:, 0, :2] = torch.tensor([30.0, 3.5])                      # a car ahead in the next lane: always kept
        agents[:, 1, :2] = torch.tensor([46.0, 58.0])                     # a pedestrian 58 m to the side
        agents[:, 2, :2] = torch.tensor([-120.0, 0.0])                    # a car far behind
        mask = torch.zeros(count, scene.AGENTS, dtype=torch.bool)
        mask[:, :3] = True
        torch.manual_seed(7)
        out = limit_view({"agents": agents, "agent_mask": mask}, 0.5)
        self.assertTrue(out["agent_mask"][:, 0].all())
        hidden = ~out["agent_mask"][:, 1]
        self.assertTrue(120 < int(hidden.sum()) < 280)
        self.assertTrue((hidden == ~out["agent_mask"][:, 2]).all())      # a sample is limited as a whole
        self.assertEqual(float(out["agents"][hidden, 1].abs().max()), 0.0)
        torch.testing.assert_close(out["agents"][~hidden], agents[~hidden])
        self.assertTrue(mask[:, 1].all())                                 # the input is left alone

    def test_a_stalled_copy_pulls_away_along_the_recorded_path(self):
        from ado.brain.train import PULL_AWAY, add_stalls
        count = 300
        times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1)
        future = torch.stack([10.0 * times, torch.zeros_like(times)], dim=-1).expand(count, -1, -1).clone()   # 10 m/s
        future[200:] *= 0.1                                              # these drivers travel 4 m: about to stop
        inputs = {"ego": torch.full((count, 1), 10.0)}
        allowed = torch.ones(count, dtype=torch.bool)
        allowed[:100] = False                                           # someone is heading onto their route
        torch.manual_seed(2)
        out, target = add_stalls(inputs, future, 1.0, allowed)
        stalled = out["ego"][:, 0] == 0
        self.assertTrue(stalled[100:200].all())
        self.assertFalse(stalled[:100].any() or stalled[200:].any())
        torch.testing.assert_close(target[~stalled], future[~stalled])
        torch.testing.assert_close(target[stalled][:, :, 0], (0.5 * PULL_AWAY * times ** 2).expand(100, -1), atol=1e-4, rtol=0)
        self.assertTrue((target[:, :, 0] <= future[:, :, 0] + 1e-4).all())    # never ahead of the driver
        self.assertEqual(float(inputs["ego"].min()), 10.0)                     # the input batch is left alone
        # With bystanders, half of the at-rest copies have someone standing clear of the road, and still pull away.
        crowd = dict(inputs, agents=torch.zeros(count, scene.AGENTS, scene.AGENT_FEATURES),
                     agent_mask=torch.zeros(count, scene.AGENTS, dtype=torch.bool))
        torch.manual_seed(2)
        out, with_people = add_stalls(crowd, future, 1.0, allowed, bystanders=0.5)
        there = out["agent_mask"][:, -6]
        person = out["agents"][:, -6]
        self.assertTrue(20 < int(there.sum()) < 80 and not there[:100].any() and not there[200:].any())
        self.assertTrue((person[there, 9] == 1).all() and (person[there, 4:6] == 0).all())
        self.assertTrue((person[there, 1].abs() >= 3.0 - 1e-3).all() and (person[there, 1].abs() <= 8.0 + 1e-3).all())
        self.assertTrue((person[there, 0] >= 0).all() and (person[there, 0] <= 14.0 + 1e-3).all())
        torch.testing.assert_close(with_people, target)                        # the answer is the same: go

    def test_situations_tell_a_parked_car_from_one_that_waits(self):
        from ado.brain.train import situations
        lanes = {1: (scene.resample(np.column_stack([np.linspace(-30, 150, 361), np.zeros(361)]), 2.0), ())}
        pieces, frame = scene.lane_pieces(lanes), scene.Frame(0, 0, 0)
        route = scene.route_from_path(lanes[1][0], frame)
        still = np.zeros((scene.FUTURE_STEPS, 2))
        away = np.column_stack([np.linspace(0.5, 8.0, scene.FUTURE_STEPS), np.zeros(scene.FUTURE_STEPS)])
        crossing = ("pedestrian", 10.0, 6.0, -1.57, 0.0, -1.5, 0.8, 0.8)
        passing = ("vehicle", -10.0, 3.6, 0.0, 8.0, 0.0, 4.5, 2.0)       # overtakes in the next lane
        cases = [([], [], still),                          # 0 parked: nothing explains standing
                 ([crossing], [], still),                  # 1 waits for someone walking onto the route
                 ([], [("red", 12.0, 0.0)], still),        # 2 waits at a red light
                 ([], [("green", 12.0, 0.0)], away),       # 3 pulls away on green
                 ([], [], away),                           # 4 pulls away with no light
                 ([passing], [], still)]                   # 5 parked while traffic passes in the next lane
        data = scene.stack([scene.make_sample(0.0, frame, agents, pieces, controls, route)
                            for agents, controls, _ in cases], [future for _, _, future in cases])
        groups, _ = situations({name: torch.from_numpy(value) for name, value in data.items()})
        self.assertEqual(groups["hold_idle"].tolist(), [True, False, False, False, False, True])
        self.assertEqual(groups["hold_waiting"].tolist(), [False, True, False, False, False, False])
        self.assertEqual(groups["hold_unexplained"].tolist(), [True, True, False, False, False, True])
        self.assertEqual(groups["launch_green"].tolist(), [False, False, False, True, False, False])
        self.assertEqual(groups["launch_unsignalled"].tolist(), [False, False, False, False, True, False])

    def test_training_learns_the_rule_exports_and_runs(self):
        from ado.brain import train
        from ado.brain.runtime import Planner as Runtime
        with tempfile.TemporaryDirectory() as folder:
            data, out = Path(folder) / "data", Path(folder) / "run"
            data.mkdir()
            np.savez_compressed(data / "train-00000.npz", **synthetic(3000, 10))
            np.savez_compressed(data / "val-00000.npz", **synthetic(600, 11))
            np.savez_compressed(data / "val-00001.npz", **synthetic(600, 13))
            train.main(["--data", str(data), "--out", str(out), "--epochs", "25", "--batch", "256",
                        "--dim", "64", "--layers", "2", "--device", "cpu", "--emphasis", "3", "--obstacles", "0.15"])
            report = json.loads((out / "metrics.json").read_text())
            self.assertEqual(report["scene"], "ado-brain-scene-v2")
            self.assertEqual(report["arguments"]["limit_dropout"], 0.15)
            scores = report["validation"]
            self.assertLess(scores["model"]["ade"], 0.5 * scores["constant_speed"]["ade"])
            # The red light is the only cue for stopping, so hiding the controls must hurt.
            self.assertGreater(scores["without_controls"]["ade"], 2 * scores["model"]["ade"])
            self.assertLess(report["onnx_max_difference"], 1e-2)
            self.assertTrue(scores["scored_on_separate_shards"])
            probe = scores["obstacle_probe"]
            self.assertGreater(probe["samples"], 0)
            # Nothing in this synthetic rule teaches stopping for objects; the probe only has to run and be sane.
            for key in ("stops_for_stopped_car", "stops_for_pedestrian", "stops_with_nothing_there"):
                self.assertTrue(0.0 <= probe[key] <= 1.0)
            planner = Runtime(out / "brain.onnx")
            self.assertEqual(planner.ego_width, 3)
            self.assertEqual(planner.session.get_modelmeta().custom_metadata_map["scene"], report["scene"])
            sample = {k: v[0] for k, v in synthetic(1, 12).items() if k != "future"}
            paths, weights = planner.plan(sample)
            self.assertEqual(paths.shape, (6, scene.FUTURE_STEPS, 2))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

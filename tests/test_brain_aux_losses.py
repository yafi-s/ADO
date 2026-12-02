"""Synthetic CPU coverage for the planner's training-only geometry losses."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene

try:
    import torch
except ImportError:
    torch = None


def straight_path(y=0.0, step=4.0):
    path = torch.full((scene.FUTURE_STEPS, 2), y, dtype=torch.float32)
    path[:, 0] = step * torch.arange(1, scene.FUTURE_STEPS + 1)
    return path


def pack_agents(*batches):
    frame = scene.Frame(0, 0, 0)
    rows, masks = zip(*(scene.pack_agents(batch, frame) for batch in batches))
    return torch.from_numpy(np.stack(rows)), torch.from_numpy(np.stack(masks))


def lane_batch(count):
    lanes = torch.zeros(count, scene.LANES, scene.LANE_POINTS, 2)
    # The two distinct samples define a long segment; its last point pads the piece.
    lanes[:, 0, 0, 0] = -12.0
    lanes[:, 0, 1:, 0] = 45.0
    mask = torch.zeros(count, scene.LANES, dtype=torch.bool)
    mask[:, 0] = True
    return lanes, mask


def packed_grid(count):
    # Forty-eight real 2 m-sampled pieces. There is an 8 m gap between the
    # first two parallel lanes, well inside the visible map at local x = 20.
    pieces = [np.column_stack((start + np.arange(10) * 2., np.full(10, y)))
              for y in (0, 8, 11.5, 15, 18.5, 22, 25.5, 29)
              for start in (-18, 0, 18, 36, 54, 72)]
    lanes, mask = scene.pack_lanes(np.array(pieces), scene.Frame(0, 0, 0))
    return torch.from_numpy(lanes).repeat(count, 1, 1, 1), torch.from_numpy(mask).repeat(count, 1)


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class GeometryLosses(unittest.TestCase):
    def test_collision_depth_decreases_with_lateral_clearance(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres

        paths = torch.stack([straight_path(y) for y in (0.0, 1.5, 3.5)])[None].requires_grad_()
        agents, mask = pack_agents([("vehicle", 16, 0, 0, 0, 0, 4.6, 2.0)])
        depth = collision_penalty(ego_circle_centres(paths), agents, mask)
        self.assertEqual(depth.shape, paths.shape[:-1])
        deepest, grazing, clear = depth[0].amax(dim=1)
        self.assertGreater(deepest.item(), grazing.item())
        self.assertGreater(grazing.item(), 0.0)
        self.assertEqual(clear.item(), 0.0)
        grazing.backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        self.assertLess(paths.grad[0, 1, :, 1].sum().item(), 0.0)

    def test_collision_uses_time_aligned_constant_velocity(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres

        # At 8 m/s either start is at the parked ego centre exactly at t = 1.5 s.
        paths = torch.zeros(3, 1, scene.FUTURE_STEPS, 2, requires_grad=True)
        agents, mask = pack_agents(
            [("pedestrian", 0, -12, math.pi / 2, 0, 8, 0.8, 0.8)],
            [("pedestrian", -12, 0, 0, 8, 0, 0.8, 0.8)],
            [("pedestrian", 0, -12, math.pi / 2, 0, 0, 0.8, 0.8)],
        )
        depth = collision_penalty(ego_circle_centres(paths), agents, mask)
        expected = torch.zeros(3, 1, scene.FUTURE_STEPS, dtype=torch.bool)
        expected[:2, 0, 2] = True
        torch.testing.assert_close(depth > 0, expected)
        depth.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        self.assertTrue((paths.grad[:2].flatten(1).norm(dim=1) > 0).all())

    def test_collision_uses_box_heading_and_agent_mask(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres

        aligned = ("vehicle", 16, 3.5, 0, 0, 0, 8.0, 0.8)
        across = ("vehicle", 16, 3.5, math.pi / 2, 0, 0, 8.0, 0.8)
        agents, mask = pack_agents([aligned], [across], [across], [])
        mask[2, 0] = False
        paths = straight_path()[None, None].expand(4, 1, -1, -1)
        depth = collision_penalty(ego_circle_centres(paths), agents, mask)
        self.assertGreater(depth[1, 0, 3].item(), 0.0)
        torch.testing.assert_close(depth[[0, 2, 3]], torch.zeros_like(depth[[0, 2, 3]]))

    def test_collision_covers_the_ego_corner(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres

        paths = torch.zeros(2, 1, scene.FUTURE_STEPS, 2)
        agents, mask = pack_agents(
            [("cone", 2.4, 0.98, 0, 0, 0, 0.1, 0.1)],
            [("cone", 2.4, 3.0, 0, 0, 0, 0.1, 0.1)],
        )
        depth = collision_penalty(ego_circle_centres(paths), agents, mask)
        self.assertTrue((depth[0] > 0).all())
        torch.testing.assert_close(depth[1], torch.zeros_like(depth[1]))

    def test_collision_adds_intrusions_from_distinct_agents(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres

        front = ("cone", 1.6, 0.8, 0, 0, 0, 0.4, 0.4)
        rear = ("cone", -1.6, 0.9, 0, 0, 0, 0.4, 0.4)
        far = ("vehicle", 30, 0, 0, 0, 0, 4.6, 2.0)
        padded = ("cone", 0, 0, 0, 0, 0, 0.4, 0.4)
        agents, mask = pack_agents([front], [rear], [front, rear, far, padded], [far, padded])
        mask[2:, 0] = False  # the padded box is packed closest to the parked ego
        paths = torch.zeros(4, 1, scene.FUTURE_STEPS, 2, requires_grad=True)
        depth = collision_penalty(ego_circle_centres(paths), agents, mask)
        self.assertTrue((depth[:2] > 0).all())
        torch.testing.assert_close(depth[2], depth[0] + depth[1])
        torch.testing.assert_close(depth[3], torch.zeros_like(depth[3]))
        depth.sum().backward()
        self.assertTrue((paths.grad[:2, ..., 1] > 0).all())
        torch.testing.assert_close(paths.grad[2], paths.grad[0] + paths.grad[1])
        torch.testing.assert_close(paths.grad[3], torch.zeros_like(paths.grad[3]))

    def test_collision_counts_untyped_cones_from_obstacle_augmentation(self):
        from ado.brain import train
        from ado.brain.losses import collision_penalty, ego_circle_centres

        count = 16
        inputs = {name: torch.zeros(count, *shape, dtype=torch.bool if dtype == np.bool_ else torch.float32)
                  for name, (shape, dtype) in scene.ARRAYS.items()}
        inputs["ego"][:, 0] = 12.0
        inputs["route"][..., 0] = scene.ROUTE_SPACING * torch.arange(1, scene.ROUTE_POINTS + 1)
        future = straight_path(step=6.0).expand(count, -1, -1)
        with torch.random.fork_rng(devices=[]), patch.object(train, "CONES_ON_ROUTE", 1.0):
            torch.random.default_generator.manual_seed(15)
            augmented, _ = train.add_obstacles(inputs, future, on_route=1.0, beside=0.0)
        last = augmented["agents"][:, -1]
        cones = augmented["agent_mask"][:, -1] & (last[:, 8:] == 0).all(dim=1)
        self.assertTrue(cones.any())
        # Drive through each inserted box at the middle knot of a straight path.
        time = torch.arange(1, scene.FUTURE_STEPS + 1) / 4
        paths = last[cones][:, None, None, :2] * time[None, None, :, None]
        depth = collision_penalty(ego_circle_centres(paths), augmented["agents"][cones], augmented["agent_mask"][cones])
        self.assertTrue((depth[:, 0, 3] > 0).all())

    def test_offroad_checks_segment_interior_and_footprint(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty

        paths = torch.stack([straight_path(y) for y in (0.0, 1.5, 4.0)])[None].requires_grad_()
        lanes, mask = lane_batch(1)
        depth = offroad_penalty(ego_circle_centres(paths), lanes, mask)
        self.assertEqual(depth.shape, paths.shape[:-1])
        torch.testing.assert_close(depth[0, 0], torch.zeros(scene.FUTURE_STEPS))
        # A 1.5 m centre offset still lies inside a 3.5 m lane. Its outer edge is over the allowance.
        self.assertTrue((depth[0, 1, 1:] > 0).all())
        self.assertTrue((depth[0, 2, 1:] > depth[0, 1, 1:]).all())
        depth.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        self.assertGreater(paths.grad[0, 1, :, 1].sum().item(), 0.0)

    def test_offroad_ignores_masked_and_degenerate_lane_pieces(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty

        lanes, mask = lane_batch(4)
        mask[1, 0] = False
        lanes[2, 0] = 0.0
        lanes[3, 1] = lanes[3, 0]
        lanes[3, 1, :, 1] = 4.0  # this tempting centreline is masked out
        paths = straight_path(4.0)[None, None].expand(4, 1, -1, -1).clone().requires_grad_()
        depth = offroad_penalty(ego_circle_centres(paths), lanes, mask)
        self.assertTrue((depth[0] > 0).all())
        torch.testing.assert_close(depth[1:3], torch.zeros_like(depth[1:3]))
        torch.testing.assert_close(depth[3], depth[0])
        depth.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        torch.testing.assert_close(paths.grad[1:3], torch.zeros_like(paths.grad[1:3]))

    def test_offroad_allows_the_footprint_to_span_adjacent_lanes(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty

        lanes, mask = lane_batch(2)
        lanes[:, 1] = lanes[:, 0]
        lanes[:, 1, :, 1] = 3.5
        mask[0, 1] = True
        paths = straight_path(1.75)[None, None].expand(2, 1, -1, -1)
        depth = offroad_penalty(ego_circle_centres(paths), lanes, mask)
        torch.testing.assert_close(depth[0], torch.zeros_like(depth[0]))
        self.assertTrue((depth[1] > 0).all())

    def test_stopped_footprint_keeps_its_previous_heading(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty

        paths = straight_path(0.6, step=0.0)[None, None].requires_grad_()
        lanes, mask = lane_batch(1)
        centres = ego_circle_centres(paths)
        torch.testing.assert_close(centres[:, :, 1:], centres[:, :, :1].expand_as(centres[:, :, 1:]))
        depth = offroad_penalty(centres, lanes, mask)
        self.assertTrue((depth > 0).all())
        depth.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())

    def test_threshold_only_road_check_matches_exact_depth_and_rejects_missing_map(self):
        from ado.brain.losses import ego_circle_centres, footprint_on_lanes, offroad_penalty

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(371)
            paths = torch.randn(6, 4, 33, 2)
            paths[..., 0] += torch.linspace(-12, 70, 33)
            paths[..., 1] *= 3
        lanes, mask = packed_grid(6)
        lanes[2, 0, 2:4] = float("nan")
        mask[3] = False
        lanes[4] = 0
        lanes[5, 1:] = float("inf")
        centres = ego_circle_centres(paths)
        depth = offroad_penalty(centres, lanes, mask)
        for tol in (0., .005, .01):
            on_road = footprint_on_lanes(centres, lanes, mask, tol=tol)
            expected = depth <= tol
            expected[3:5] = False
            torch.testing.assert_close(on_road, expected)
        self.assertFalse(footprint_on_lanes(centres, lanes[:, :0], mask[:, :0]).any())


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class PlanningLossIntegration(unittest.TestCase):
    def test_braking_ego_excludes_followers_but_keeps_adjacent_and_conflicting_traffic(self):
        from ado.brain.losses import collision_penalty, ego_circle_centres, following_agent_mask
        from ado.brain.model import planning_loss

        follower = ("vehicle", -8, 0, 0, 8, 0, 4.6, 2)
        agents, mask = pack_agents(
            [follower],
            [("vehicle", -8, 3.5, 0, 8, 0, 4.6, 2)],  # adjacent fast car as ego merges
            [("vehicle", -8, 3, -.3, 8, -2, 4.6, 2)],  # converging from behind
            [("vehicle", 12, 0, math.pi, -8, 0, 4.6, 2)],
            [("vehicle", 4, -8, math.pi / 2, 0, 8, 4.6, 2)],
            [("vehicle", -3, .2, 0, 8, 0, 4.6, 2)],  # boxes already overlap
            [("vehicle", 5, .2, 0, 0, 0, 4.6, 2)],
            [("cyclist", -8, 0, 0, 8, 0, 1.8, .8)],
            [("vehicle", -8, 0, 0, 8, 1.5, 4.6, 2)],  # motion leaves own lane strip
        )
        n = len(agents)
        future = torch.zeros(n, scene.FUTURE_STEPS, 2)
        future[..., 0] = torch.tensor([2.0, 3.25, 3.9, 4.1, 4.1, 4.1, 4.1, 4.1])
        future[1, :, 1] = torch.tensor([.4, 1.3, 2.5, 3.5, 3.5, 3.5, 3.5, 3.5])
        following = following_agent_mask(agents, mask).any(1)
        self.assertEqual(following.tolist(), [True, False, False, False, False, False, False, True, False])
        centres = ego_circle_centres(future[:, None])
        raw = collision_penalty(centres, agents, mask)
        self.assertTrue((raw[:8].amax((1, 2)) > .5).all())
        corrected = collision_penalty(centres, agents, mask, pass_v2=True)
        self.assertEqual(corrected[following].amax().item(), 0.)
        torch.testing.assert_close(corrected[~following], raw[~following], atol=0, rtol=0)

        args = dict(inputs=dict(agents=agents, agent_mask=mask), collision_weight=.35)
        for options, excluded in (({}, 0), ({"pass_v2": True}, 2)):
            metrics = {}
            planning_loss(future[:, None], torch.zeros(n, 1), future, metrics=metrics, **options, **args)
            self.assertEqual(metrics["collision_masked"], (raw.amax((1, 2)) > .5).sum() - excluded)
            if excluded:
                self.assertEqual(metrics["collision_follower_rows"], excluded)

        # Two modes on the same row: backing towards a following car restores
        # its physical forecast. A braking candidate incurs no follower penalty.
        behind, valid = pack_agents([("vehicle", -6, 0, 0, 1, 0, 4.6, 2)])
        alternatives = torch.stack((future[0], straight_path(step=-.8)))[None].requires_grad_()
        centres = ego_circle_centres(alternatives)
        depth = collision_penalty(centres, behind, valid, pass_v2=True)
        original = collision_penalty(centres, behind, valid)
        self.assertEqual(depth[0, 0].sum(), 0)
        self.assertGreater(depth[0, 1].sum(), 0)
        torch.testing.assert_close(depth[0, 1], original[0, 1])
        depth.sum().backward()
        self.assertTrue(torch.isfinite(alternatives.grad).all())
        self.assertGreater(alternatives.grad[0, 1].norm(), 0)

        cut_back = future[:1, None].clone()
        cut_back[0, 0, 1:3, 1] = torch.tensor([2.4, 1.5])
        centres = ego_circle_centres(cut_back)
        old = collision_penalty(centres, agents[:1], mask[:1])
        new = collision_penalty(centres, agents[:1], mask[:1], pass_v2=True)
        self.assertGreater(new[0, 0, 2], .5)
        torch.testing.assert_close(new[..., 1:], old[..., 1:])

    def test_actual_pose_perturbation_preserves_follower_and_conflict_classification(self):
        from ado.brain import train
        from ado.brain.losses import collision_penalty, ego_circle_centres, following_agent_mask
        from ado.brain.model import LOGGED_TOLERANCE

        # A matched population of 64 braking scenes and three genuine conflicts.
        count = 67
        future = straight_path(step=.5)[None].repeat(count, 1, 1)
        inputs = {name: torch.zeros(count, *shape, dtype=torch.bool if dtype == np.bool_ else torch.float32)
                  for name, (shape, dtype) in scene.ARRAYS.items()}
        inputs["ego"][:, 0] = 8.
        actors = [[("vehicle", -8, float(i % 2), 0, 8, 0, 4.6, 2)] for i in range(64)]
        actors += [[("vehicle", -8, 2.2, 0, 8, 0, 4.6, 2)],  # adjacent vehicle touched by cut-in
                   [("vehicle", 8, 0, math.pi, -8, 0, 4.6, 2)],
                   [("vehicle", 1, -8, math.pi / 2, 0, 8, 4.6, 2)]]
        future[64, :, 1] = 2.2
        inputs["agents"], inputs["agent_mask"] = pack_agents(*actors)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(133)
            outcomes = {}
            shifted, target = train.perturb(inputs, future, share=1., pass_v2=True, outcomes=outcomes)
        pose = outcomes["perturb_pose"]
        self.assertTrue(outcomes["perturbed"].all())
        mask = shifted["agent_mask"]
        original = following_agent_mask(inputs["agents"], mask)
        self.assertEqual(original.any(1).sum(), 64)
        self.assertLess(following_agent_mask(shifted["agents"], mask).any(1).sum(), 64)
        torch.testing.assert_close(following_agent_mask(shifted["agents"], mask, perturb_pose=pose), original)
        legacy_centres = ego_circle_centres(target[:, None], perturbed=outcomes["perturbed"])
        legacy = collision_penalty(legacy_centres, shifted["agents"], mask, pass_v2=True)
        centres = ego_circle_centres(target[:, None], perturb_pose=pose)
        corrected = collision_penalty(centres, shifted["agents"], mask, pass_v2=True, perturb_pose=pose)
        clean = collision_penalty(ego_circle_centres(future[:, None]), inputs["agents"], mask, pass_v2=True)
        self.assertGreater((legacy[:64].amax((1, 2)) > LOGGED_TOLERANCE).sum(), 0)
        torch.testing.assert_close(clean.amax((1, 2)) > LOGGED_TOLERANCE,
                                   corrected.amax((1, 2)) > LOGGED_TOLERANCE)
        self.assertEqual(int((corrected.amax((1, 2)) > LOGGED_TOLERANCE).sum()), 3)

        # Each mode gets its own historical lane departure/backing test in the
        # traffic frame. After either one, the full actor forecast is restored.
        modes = future[:1, None].repeat(1, 3, 1, 1)
        modes[0, 1, :2, 1] = torch.tensor([2.25, 0.])
        modes[0, 2, 0, 0] = -.5
        offset, angle = pose[0]
        x, y = modes[..., 0], modes[..., 1] - offset
        local = torch.stack((angle.cos() * x + angle.sin() * y,
                             -angle.sin() * x + angle.cos() * y), -1).requires_grad_()
        centres = ego_circle_centres(local)
        raw = collision_penalty(centres, shifted["agents"][:1], mask[:1])
        fixed = collision_penalty(centres, shifted["agents"][:1], mask[:1], pass_v2=True, perturb_pose=pose[:1])
        self.assertEqual(fixed[0, 0].sum(), 0)
        self.assertTrue((fixed[0, 1:].sum(-1) > 0).all())
        torch.testing.assert_close(fixed[0, 1:], raw[0, 1:])
        fixed.sum().backward()
        self.assertEqual(local.grad[0, 0].norm(), 0)
        self.assertTrue((local.grad[0, 1:].flatten(1).norm(dim=1) > 0).all())

    def test_small_static_cones_use_physical_boxes_and_keep_penetration_gradients(self):
        from ado.brain.losses import CONE_MARGIN, collision_penalty, ego_circle_centres

        agents, valid = pack_agents(
            [("cone", 2.925, 1.475, 0., 0., 0., .95, .95)],
            [("cone", 0., 1.75, math.pi / 4, 0., 0., 1.3, .8)],
            [("cone", 0., 0., 0., 0., 0., .95, .95)],
            [("pedestrian", 2.925, 1.475, 0., 0., 0., .95, .95)],
            [("cone", 2.925, 1.475, 0., 1., 0., .95, .95)],
        )
        agents[2, 0, 2:4] = torch.tensor([-1., 0.])  # antiparallel axes at exact coincidence
        paths = torch.zeros(5, 1, scene.FUTURE_STEPS, 2, requires_grad=True)
        centres = ego_circle_centres(paths)
        old = collision_penalty(centres, agents, valid)
        new = collision_penalty(centres, agents, valid, pass_v2=True)
        self.assertGreater(old[0].max(), .05)
        self.assertLess(new[0].max(), 1e-5)
        self.assertGreater(new[1].min(), 0)
        torch.testing.assert_close(new[2], torch.full_like(new[2], 1.475 + CONE_MARGIN))
        torch.testing.assert_close(new[3:], old[3:])
        new.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        self.assertGreater(paths.grad[1].norm(), 0.)
        self.assertGreater(paths.grad[2].norm(), 0.)

    def test_shifted_targets_take_their_own_first_heading_and_candidates_still_start_at_ego(self):
        from ado.brain.losses import EGO_CELL_LENGTH, ego_circle_centres
        from ado.brain.model import planning_loss

        points = torch.tensor([[[0., .8], [0., .8], [0., .8], [0., .8]],
                               [[0., 4.], [1., 4.], [1., 5.], [1., 5.]],
                               [[0., 4.], [1., 4.], [1., 5.], [1., 5.]]])
        changed = torch.tensor([True, True, False])
        centres = ego_circle_centres(points[:, None], perturbed=changed)
        heading = (centres[:, 0, :, 2] - centres[:, 0, :, 1]) / EGO_CELL_LENGTH
        forward, left = [1., 0.], [0., 1.]
        torch.testing.assert_close(heading, torch.tensor([[forward] * 4, [forward, forward, left, left],
                                                          [left, forward, left, left]]))

        future = points[:1]
        candidate = future[:, None].clone().requires_grad_()
        lanes, lane_mask = lane_batch(1)
        weights = dict(inputs=dict(lanes=lanes, lane_mask=lane_mask), offroad_weight=.7)
        logits = torch.zeros(1, 1)
        legacy, corrected = {}, {}
        planning_loss(candidate, logits, future, metrics=legacy, **weights)
        value = planning_loss(candidate, logits, future, pass_v2=True, perturbed=changed[:1],
                              metrics=corrected, **weights)[0]
        self.assertEqual(legacy["offroad_masked"], 1)
        self.assertEqual(corrected["offroad_masked"], 0)
        # The prediction starts at ego even when it matches the translated target.
        self.assertGreater(corrected["offroad_loss"], 0)
        value.backward()
        self.assertTrue(torch.isfinite(candidate.grad).all())
        self.assertGreater(candidate.grad.norm(), 0)

        miss = candidate.detach().clone()
        miss[:, :, 0, 1] += .5
        opts = dict(sideways=4., perturbed=changed[:1])
        legacy_reg = planning_loss(miss, logits, future, **opts)[1]
        corrected_reg = planning_loss(miss, logits, future, pass_v2=True, **opts)[1]
        self.assertGreater(corrected_reg, legacy_reg)
        torch.testing.assert_close(corrected_reg, planning_loss(miss-future[:, None], logits, future-future, 4.)[1])

    def test_logged_footprints_preserve_parked_and_turning_headings_under_known_pose(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty
        from ado.brain.model import LOGGED_TOLERANCE, planning_loss

        future = torch.zeros(3, 4, 2)
        future[2] = torch.tensor(((1, 0), (1, 1), (1, 2), (1, 2)))
        pose = torch.tensor(((.65, .12), (-.70, -.11), (.32, .10)))

        def transform(points):
            shape = (len(points),) + (1,) * (points.ndim - 2)
            offset, angle = pose.unbind(-1)
            c, s = angle.cos().view(shape), angle.sin().view(shape)
            x, y = points[..., 0], points[..., 1] - offset.view(shape)
            return torch.stack((c*x + s*y, -s*x + c*y), -1)

        shifted = transform(future)
        actual = ego_circle_centres(shifted[:, None], perturb_pose=pose)
        expected = transform(ego_circle_centres(future[:, None]))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        fallback = ego_circle_centres(shifted[:, None], perturbed=torch.ones(3, dtype=torch.bool))
        self.assertGreater((actual[2, :, 0] - fallback[2, :, 0]).abs().max(), 1)
        # A one-centimetre change to either side of the logged-GT mask threshold
        # remains distinguishable after shifting and rotating a stationary car.
        lanes, mask = lane_batch(3)
        lanes[0, 0, :, 1] = 1.74
        lanes[1, 0, :, 1] = 1.76
        depth = offroad_penalty(actual, transform(lanes), mask)
        mask_flags = (depth.amax((1, 2)) > LOGGED_TOLERANCE)
        self.assertEqual(mask_flags[:2].tolist(), [False, True])
        old = offroad_penalty(fallback, transform(lanes), mask)
        self.assertGreater(old[0].max(), LOGGED_TOLERANCE)

        candidate = shifted[:1, None].clone().requires_grad_()
        metrics = {}
        value = planning_loss(candidate, torch.zeros(1, 1), shifted[:1], offroad_weight=1., pass_v2=True,
                              perturb_pose=pose[:1], inputs=dict(lanes=transform(lanes)[:1], lane_mask=mask[:1]),
                              metrics=metrics)[0]
        self.assertEqual(metrics["offroad_masked"], 0)
        self.assertEqual(metrics["offroad_supervised_waypoints"], 4)
        # Predictions still use the new ego origin and acquire a different first heading.
        self.assertGreater(metrics["offroad_loss"], 0)
        value.backward()
        self.assertTrue(torch.isfinite(candidate.grad).all())
        self.assertGreater(candidate.grad.norm(), 0)

    def test_packed_map_counts_covered_candidate_footprints_and_masks_unsafe_targets(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty
        from ado.brain.model import planning_loss

        lanes, lane_mask = packed_grid(6)
        self.assertTrue(lane_mask.all())
        lane_mask[5] = False
        future = straight_path()[None].repeat(6, 1, 1)
        future[3, -1, 1] = 4.                # this observed excursion vetoes the row
        future[4, -1] = torch.tensor((105., 4.))  # beyond observed coverage
        paths = straight_path(2.)[None, None].repeat(6, 2, 1, 1)
        paths[1, 1, 4:, 0] += 100
        paths[2, ..., 0] += 100
        paths.requires_grad_()
        logits = torch.zeros(6, 2)
        args = dict(inputs=dict(lanes=lanes, lane_mask=lane_mask), offroad_weight=1.)
        legacy, explicit, corrected = {}, {}, {}
        previous = planning_loss(paths, logits, future, metrics=legacy, **args)
        disabled = planning_loss(paths, logits, future, pass_v2=False, perturbed=torch.ones(6, dtype=torch.bool),
                                 perturb_pose=torch.ones(6, 2),
                                 metrics=explicit, **args)
        for actual, expected in zip(disabled, previous):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(legacy, explicit)
        loss = planning_loss(paths, logits, future, pass_v2=True, metrics=corrected, **args)[0]
        self.assertEqual(legacy["offroad_masked"], 2)
        self.assertEqual(corrected["offroad_masked"], 1)
        self.assertEqual(corrected["offroad_coverage_full_rows"], 3)
        self.assertEqual(corrected["offroad_coverage_partial_rows"], 1)
        self.assertEqual(corrected["offroad_coverage_masked"], 2)
        self.assertEqual(corrected["offroad_coverage_waypoints"], 60)
        self.assertEqual(corrected["offroad_total_waypoints"], 96)
        self.assertEqual(corrected["offroad_supervised_rows"], 3)
        self.assertEqual(corrected["offroad_supervised_waypoints"], 44)
        base = planning_loss(paths, logits, future)[0]
        grad = torch.autograd.grad(loss - base, paths)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad[[2, 3, 5]].norm(), 0)
        self.assertEqual(grad[1, 1, 4:].norm(), 0)
        for row in (0, 1, 4):
            self.assertGreater(grad[row, 0, :, 1].sum(), 0)

        # A spurious long chord through the gap must not erase its gradient.
        centres = ego_circle_centres(paths[:1])
        old = offroad_penalty(centres, lanes[:1], lane_mask[:1], skip_full=True)
        lanes[0, -1, 0] = torch.tensor((-12., 2.))
        lanes[0, -1, 1:] = torch.tensor((72., 2.))
        guarded = offroad_penalty(centres, lanes[:1], lane_mask[:1], skip_full=True)
        torch.testing.assert_close(guarded, old)

        # The centre alone lies within the region here. Its front bumper crosses the cutoff.
        edge = straight_path(step=0.)[None, None]
        edge[..., 0] = 71.5
        depth, covered = offroad_penalty(ego_circle_centres(edge), lanes[:1], lane_mask[:1],
                                         skip_full=True, return_coverage=True)
        self.assertFalse(covered.any())
        self.assertEqual(depth.sum(), 0)

    def test_wide_observed_road_gap_has_a_gradient_and_distant_map_has_none(self):
        from ado.brain.losses import ego_circle_centres, offroad_penalty

        lanes, mask = packed_grid(2)
        y = lanes[..., 1].clone()
        lanes[0, ..., 1] = torch.where(y[0] == 0, -15., y[0] + 4.)
        lanes[1, ..., 1] = 20. + y[1] / 2
        # An isolated discontinuous sample outside the cluster supplies no boundary.
        lanes[1, -1, 0] = torch.tensor((0., -15.))
        paths = straight_path(2.)[None, None].repeat(2, 1, 1, 1).requires_grad_()
        depth, covered = offroad_penalty(ego_circle_centres(paths), lanes, mask,
                                         skip_full=True, return_coverage=True)
        self.assertTrue(covered[0].all())
        self.assertTrue((depth[0] > 7).all())  # no probe needs to be near either road
        self.assertFalse(covered[1].any())
        self.assertEqual(depth[1].sum(), 0)
        depth.sum().backward()
        self.assertTrue(torch.isfinite(paths.grad).all())
        self.assertLess(paths.grad[0, ..., 1].sum(), 0)  # gradient descent approaches the road at y=12
        self.assertEqual(paths.grad[1].norm(), 0)

    def test_best_imitation_mode_gets_full_weight_and_all_modes_get_reduced_weight(self):
        from ado.brain.model import planning_loss

        paths = straight_path(1.5)[None, None].repeat(1, 3, 1, 1)
        paths[0, [0, 2], -1, 0] += torch.tensor([2.0, -2.0])  # mode 1 is closest to the target
        paths.requires_grad_()
        future = straight_path()[None]
        logits = torch.tensor([[3.0, -2.0, 0.0]], requires_grad=True)
        agents, agent_mask = pack_agents([("vehicle", 16, 3.0, 0, 0, 0, 4.6, 2.0)])
        lanes, lane_mask = lane_batch(1)
        inputs = dict(agents=agents, agent_mask=agent_mask, lanes=lanes, lane_mask=lane_mask)
        all_modes_weight = 0.3
        weight_per_mode = all_modes_weight / paths.shape[1]
        safe_winner = paths.detach().clone()
        safe_winner[:, 1] = future
        safe_winner.requires_grad_()

        for term in ("collision", "offroad"):
            with self.subTest(term=term):
                baseline, base_reg, base_class = planning_loss(paths, logits, future)
                metrics = {}
                weight = 0.7
                loss, reg, cls = planning_loss(paths, logits, future, inputs=inputs, aux_all_modes=all_modes_weight,
                                               metrics=metrics, **{f"{term}_weight": weight})
                torch.testing.assert_close(reg, base_reg, rtol=0, atol=0)
                torch.testing.assert_close(cls, base_class, rtol=0, atol=0)
                torch.testing.assert_close(loss - baseline, weight * torch.as_tensor(metrics[f"{term}_loss"]))
                self.assertEqual(metrics[f"{term}_masked"], 0)
                gradients, score_gradients = torch.autograd.grad(loss - baseline, (paths, logits))
                torch.testing.assert_close(score_gradients, torch.zeros_like(logits))
                # The paths differ at the last knot only, beyond the box and still on the same heading.
                other, winner, second_other = gradients[0, :, :-2]
                self.assertGreater(other.norm().item(), 0.0)
                torch.testing.assert_close(other, second_other)
                torch.testing.assert_close(winner, other * ((1.0 + weight_per_mode) / weight_per_mode))

                loss, _, _ = planning_loss(safe_winner, logits, future, inputs=inputs, aux_all_modes=all_modes_weight,
                                           **{f"{term}_weight": weight})
                (safe_gradients,) = torch.autograd.grad(loss, (safe_winner,))
                torch.testing.assert_close(safe_gradients[0, 1], torch.zeros_like(safe_gradients[0, 1]))
                torch.testing.assert_close(safe_gradients[0, [0, 2]], gradients[0, [0, 2]])

    def test_unsafe_logged_future_masks_only_the_corresponding_term(self):
        from ado.brain.model import planning_loss

        future = torch.stack([straight_path(), straight_path(), straight_path(4.0), straight_path(1.45)])
        future[3, 0, 1] = 1.05  # the logged path grazes both tolerances by less than 0.5 m
        paths = straight_path(1.6)[None, None].repeat(4, 1, 1, 1).requires_grad_()
        logits = torch.zeros(4, 1)
        agents, agent_mask = pack_agents(
            [("vehicle", 16, 2.9, 0, 0, 0, 4.6, 2.0)],
            [("vehicle", 16, 0, 0, 0, 0, 4.6, 2.0)],  # logged path hits a box
            [("vehicle", 16, 0, 0, 0, 0, 4.6, 2.0)],  # logged path is beyond the lane instead
            [("vehicle", 16, 3.8, 0, 0, 0, 4.6, 2.0)],
        )
        lanes, lane_mask = lane_batch(4)
        inputs = dict(agents=agents, agent_mask=agent_mask, lanes=lanes, lane_mask=lane_mask)
        for term, masked, kept in (("collision", 1, 2), ("offroad", 2, 1)):
            with self.subTest(term=term):
                baseline, _, _ = planning_loss(paths, logits, future)
                metrics = {}
                loss, _, _ = planning_loss(paths, logits, future, inputs=inputs, aux_all_modes=0.0,
                                           metrics=metrics, **{f"{term}_weight": 1.0})
                self.assertEqual(metrics[f"{term}_masked"], 1)
                self.assertGreater(metrics[f"{term}_loss"], 0.0)
                (gradients,) = torch.autograd.grad(loss - baseline, (paths,))
                self.assertTrue(torch.isfinite(gradients).all())
                torch.testing.assert_close(gradients[masked], torch.zeros_like(gradients[masked]))
                self.assertGreater(gradients[0].norm().item(), 0.0)
                self.assertGreater(gradients[kept].norm().item(), 0.0)
                self.assertGreater(gradients[3].norm().item(), 0.0)

                retained = [0, kept, 3]
                retained_inputs = {name: value[retained] for name, value in inputs.items()}
                retained_metrics = {}
                with torch.no_grad():
                    planning_loss(paths[retained], logits[retained], future[retained], inputs=retained_inputs,
                                  aux_all_modes=0.0, metrics=retained_metrics, **{f"{term}_weight": 1.0})
                self.assertEqual(retained_metrics[f"{term}_masked"], 0)
                torch.testing.assert_close(torch.as_tensor(metrics[f"{term}_loss"]),
                                           0.75 * torch.as_tensor(retained_metrics[f"{term}_loss"]))

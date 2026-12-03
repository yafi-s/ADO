"""Synthetic CPU checks for the optional hold and offroad objectives."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class StillnessLoss(unittest.TestCase):
    def test_hold_threshold_origin_step_winner_and_batch_mean(self):
        from ado.brain.model import planning_loss

        future = torch.tensor([[[2., 0.], [2., 0.], [2., .25]],
                               [[0., 0.], [.25, 0.], [.5, 0.]],
                               [[0., 0.], [.375, 0.], [0., 0.]]])
        paths = future[:, None].repeat(1, 2, 1, 1)
        paths[:, 0, :, 1] += .2
        paths[:, 1] += torch.tensor([[.125, 0.], [0., .125], [0., 0.]])
        paths.requires_grad_()
        logits = torch.tensor([[3., -2.]] * 3, requires_grad=True)
        metrics = {}
        baseline, base_reg, base_cls = planning_loss(paths, logits, future)
        loss, reg, cls = planning_loss(paths, logits, future, stillness_weight=.8, metrics=metrics)

        # Row 0 starts far from ego and is still a hold. Mode 0 wins on logits and
        # displacement error, but mode 1 wins the planner's waypoint comparison.
        # Row 1 travels exactly 0.5 m. Row 2 doubles back and travels 0.75 m.
        expected = torch.tensor((.125 + math.hypot(.125, .125) + .125) / 3)
        torch.testing.assert_close(metrics["stillness_loss"], expected)
        self.assertFalse(metrics["stillness_loss"].requires_grad)
        torch.testing.assert_close(loss - baseline, .8 * expected)
        torch.testing.assert_close(reg, base_reg, rtol=0, atol=0)
        torch.testing.assert_close(cls, base_cls, rtol=0, atol=0)

        path_grad, score_grad = torch.autograd.grad(loss - baseline, (paths, logits))
        self.assertGreater(path_grad[0, 1].norm(), 0)
        self.assertEqual(path_grad[0, 0].norm(), 0)
        self.assertEqual(path_grad[1:].norm(), 0)
        self.assertEqual(score_grad.norm(), 0)

    def test_disabled_no_holds_and_bfloat16(self):
        from ado.brain.losses import stillness_penalty
        from ado.brain.model import planning_loss

        future = torch.tensor([[[.25, 0.], [.5, 0.], [.75, 0.]]])
        paths = (future[:, None] + .125).requires_grad_()
        logits = torch.zeros(1, 1)
        default, disabled, enabled = {}, {}, {}
        baseline = planning_loss(paths, logits, future, metrics=default)
        off = planning_loss(paths, logits, future, stillness_weight=0., metrics=disabled)
        on = planning_loss(paths, logits, future, stillness_weight=.7, metrics=enabled)
        for base, disabled_result, enabled_result in zip(baseline, off, on):
            torch.testing.assert_close(disabled_result, base, rtol=0, atol=0)
            torch.testing.assert_close(enabled_result, base, rtol=0, atol=0)
        self.assertEqual(default, disabled)
        self.assertNotIn("stillness_loss", default)
        self.assertEqual(enabled["stillness_loss"], 0)
        difference_grad, = torch.autograd.grad(on[0] - baseline[0], paths)
        self.assertEqual(difference_grad.norm(), 0)

        target = torch.zeros(2, 3, 2, dtype=torch.bfloat16)
        target[1] = future[0]
        chosen = target.clone()
        chosen[:, 0, 0] += .125
        chosen.requires_grad_()
        value = stillness_penalty(chosen, target)
        self.assertEqual(value.dtype, torch.float32)
        torch.testing.assert_close(value, torch.tensor(.125))
        gradient, = torch.autograd.grad(value, chosen)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[0].float().norm(), 0)
        self.assertEqual(gradient[1].float().norm(), 0)


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class StableOffroadHeading(unittest.TestCase):
    def test_short_steps_hold_forward_or_last_reliable_heading_without_gradient(self):
        from ado.brain.losses import EGO_CELL_LENGTH, ego_circle_centres

        paths = torch.tensor([[[[.0625, 0.], [.0625, .1], [.09375, .1], [.09375, .1],
                                 [.34375, .1]]]], requires_grad=True)
        legacy = ego_circle_centres(paths)
        stable = ego_circle_centres(paths, stable_heading=True)
        torch.testing.assert_close(stable, legacy, rtol=0, atol=0)
        legacy_heading = (legacy[..., 2, :] - legacy[..., 1, :]) / EGO_CELL_LENGTH
        stable_heading = (stable[..., 2, :] - stable[..., 1, :]) / EGO_CELL_LENGTH
        torch.testing.assert_close(stable_heading[0, 0], torch.tensor([[1., 0.], [0., 1.], [0., 1.],
                                                                    [0., 1.], [1., 0.]]))

        for step in (0, 2, 3):
            grad, = torch.autograd.grad(stable_heading[0, 0, step, 0], paths, retain_graph=True)
            self.assertEqual(grad.norm(), 0)
        reused_grad, = torch.autograd.grad(legacy_heading[0, 0, 2, 0], paths, retain_graph=True)
        self.assertGreater(reused_grad.norm(), 0)
        reliable_grad, = torch.autograd.grad(stable_heading[0, 0, 1, 0], paths, retain_graph=True)
        old_grad, = torch.autograd.grad(legacy_heading[0, 0, 1, 0], paths)
        self.assertGreater(reliable_grad.norm(), 0)
        torch.testing.assert_close(reliable_grad, old_grad, rtol=0, atol=0)

        translation, = torch.autograd.grad(stable[0, 0, 2, 2, 0], paths)
        expected = torch.zeros_like(paths)
        expected[0, 0, 2, 0] = 1.
        torch.testing.assert_close(translation, expected, rtol=0, atol=0)

    def test_planning_applies_stable_heading_to_offroad_target_and_candidates_only(self):
        from ado.brain import losses
        from ado.brain.model import planning_loss

        target = torch.tensor([[[1., 0.], [2., 0.], [3., 0.], [4., 0.]]])
        paths = torch.tensor([[[[1., .8], [1.5, 1.4], [1.51, 1.4], [1.52, 1.4]],
                               [[1., 0.], [2., .1], [3., .2], [4., .3]]]], requires_grad=True)
        inputs = dict(lanes=torch.tensor([[[[-12., 0.], [45., 0.]]]]), lane_mask=torch.ones(1, 1, dtype=torch.bool),
                      agents=torch.tensor([[[1.5, 3., 1., 0., 0., 0., 4.6, 2., 1., 0., 0.]]]),
                      agent_mask=torch.ones(1, 1, dtype=torch.bool))
        controls = dict(inputs=inputs, pass_v2=True, perturbed=torch.tensor([True]),
                        perturb_pose=torch.tensor([[.35, .1]]))
        logits = torch.zeros(1, 2)

        def evaluate(**kwargs):
            metrics = {}
            value = planning_loss(paths, logits, target, metrics=metrics, **controls, **kwargs)[0]
            gradient, = torch.autograd.grad(value, paths)
            return value, gradient, metrics

        both_before = evaluate(collision_weight=.5, offroad_weight=.7)
        with patch.object(losses, "ego_circle_centres", wraps=losses.ego_circle_centres) as geometry:
            both_after = evaluate(collision_weight=.5, offroad_weight=.7, stable_offroad_heading=True)
        self.assertEqual(geometry.call_count, 4)
        collision_target, collision_paths, offroad_target, offroad_paths = geometry.call_args_list
        for logged, candidates, stable in ((collision_target, collision_paths, False),
                                           (offroad_target, offroad_paths, True)):
            self.assertEqual(logged.kwargs["stable_heading"], stable)
            self.assertIs(logged.kwargs["perturb_pose"], controls["perturb_pose"])
            self.assertEqual(candidates.kwargs, dict(stable_heading=stable))
            self.assertEqual(logged.args[0].shape[1], 1)
            self.assertEqual(candidates.args[0].shape[1], 2)

        torch.testing.assert_close(both_after[0], both_before[0], rtol=0, atol=0)
        self.assertEqual(both_after[2], both_before[2])
        self.assertGreater(both_after[2]["offroad_loss"], 0)
        self.assertGreater(both_after[2]["collision_loss"], 0)
        self.assertGreater((both_after[1] - both_before[1]).norm(), 0)
        offroad_before = evaluate(offroad_weight=.7)
        offroad_after = evaluate(offroad_weight=.7, stable_offroad_heading=True)
        torch.testing.assert_close(both_after[1] - both_before[1], offroad_after[1] - offroad_before[1])
        collision_before = evaluate(collision_weight=.5)
        collision_after = evaluate(collision_weight=.5, stable_offroad_heading=True)
        torch.testing.assert_close(collision_after[0], collision_before[0], rtol=0, atol=0)
        torch.testing.assert_close(collision_after[1], collision_before[1], rtol=0, atol=0)

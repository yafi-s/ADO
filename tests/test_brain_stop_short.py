"""Synthetic stop-short targets use measured footprints and the observed approach speed."""
import unittest

try:
    import torch
except ImportError:
    torch = None

from tests.test_brain_pass_targets import actor, road


@unittest.skipIf(torch is None, "requires PyTorch")
class StopShort(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(79)

    def test_taper_braking_at_comfort_emergency_and_cap(self):
        from ado.brain import pass_targets, scene

        speeds = torch.tensor([4., 8., 10., 10., 6.])
        first = torch.tensor([8., 12., 12., 7., 14.])
        inputs, future = road(len(speeds))
        inputs["ego"][:, 0] = speeds
        future[..., 0] = speeds[:, None] * scene.FUTURE_DT * torch.arange(1, 9)
        available = torch.ones_like(speeds, dtype=torch.bool)
        outcomes = {}
        out, target, go, wait = pass_targets.design(
            inputs, future, 1., 0., 0., kind=2, pace=0., cone_taper=True, distance=first,
            stop_short=True, outcomes=outcomes, available=available)
        short = outcomes["stop_short"]
        self.assertEqual(short.tolist(), [True, True, True, False, False])
        self.assertEqual(outcomes["stop_short_impossible"].tolist(), [False, False, False, True, False])
        self.assertEqual(go.tolist(), [False, False, False, False, True])
        self.assertFalse(wait.any())
        self.assertTrue(torch.equal(available, ~(short | go)))
        self.assertTrue(torch.equal(target[3], future[3]))
        self.assertEqual(out["agent_mask"].sum(1).tolist(), [3, 3, 3, 0, 3])
        self.assertFalse(inputs["agent_mask"].any())
        # Compute the eight target samples independently from the prescribed
        # approach speed, cone edge, ego nose and feasible deceleration.
        speed = speeds[short]
        desired = first[short] - .475 - scene.EGO_HALF_LENGTH - 2.
        rate = (speed.square() / (2 * desired)).clamp(3., 6.)
        self.assertEqual(float(rate[0]), 3.)
        self.assertTrue(3. < float(rate[1]) < 6.)
        self.assertEqual(float(rate[2]), 6.)
        coast = ((desired - speed.square() / (2 * rate)) / speed).clamp_min(0)
        t = torch.arange(1, 9) * scene.FUTURE_DT
        elapsed = torch.minimum((t - coast[:, None]).clamp_min(0), (speed / rate)[:, None])
        expected = speed[:, None] * (torch.minimum(t, coast[:, None]) + elapsed) - .5 * rate[:, None] * elapsed.square()
        torch.testing.assert_close(target[short, :, 0], expected, atol=2e-5, rtol=0)
        self.assertTrue((target[short, :, 1] == 0.).all())
        final_gap = first[short] - .475 - scene.EGO_HALF_LENGTH - target[short, -1, 0]
        torch.testing.assert_close(final_gap[:2], torch.full((2,), 2.), atol=2e-5, rtol=0)
        self.assertTrue(.05 < float(final_gap[2]) < 2.)
        # Rebuild the stopped fixtures from their committed actor coordinates.
        # The capped row must still have a clean from-rest steering solution.
        stopped, recorded = road(int(short.sum()))
        stopped["agent_mask"] = out["agent_mask"][short]
        stopped["agents"] = out["agents"][short].clone()
        stopped["agents"][..., 0] -= target[short, -1:, 0]
        _, _, launch, hold = pass_targets.design(stopped, recorded, 1., 0., 0.)
        self.assertTrue(launch.all() and not hold.any())

    def test_vehicle_gap_includes_margin_and_requires_clear_lane(self):
        from ado.brain.pass_targets import design

        inputs, future = road(6, 10.)
        inputs["agents"][:, 2] = actor(17., 0.)
        inputs["agent_mask"][:, 2] = True
        inputs["agents"][1, 0] = actor(14., 3.5)
        inputs["agents"][2, 0] = actor(-7., 0., vx=10.)
        inputs["agents"][3, 0] = actor(25., 3.5, vx=-5.)
        inputs["agent_mask"][1:4, 0] = True
        inputs["controls"][4, 0, [0, 2, 6]] = torch.tensor([25., 1., 1.])
        inputs["control_mask"][4, 0] = True
        inputs["lane_mask"][5, 1::2] = False
        outcomes = {}
        out, target, go, wait = design(inputs, future, 1., 0., 0., stop_short=True, outcomes=outcomes,
                                       blocker_index=2)
        self.assertEqual(outcomes["stop_short"].tolist(), [True, False, False, False, False, False])
        self.assertFalse(go.any() or wait.any())
        torch.testing.assert_close(target[0, -1], torch.tensor([8.5, 0.]))
        torch.testing.assert_close(target[1:], future[1:])
        torch.testing.assert_close(out["agents"], inputs["agents"])
        torch.testing.assert_close(out["agent_mask"], inputs["agent_mask"])

    def test_emergency_steering_requires_certified_room_through_lane_return(self):
        from ado.brain import pass_targets, scene

        inputs, future = road(2, 5.5)
        inputs["agents"][1, 0] = actor(9., 3.5)
        inputs["agent_mask"][1, 0] = True
        obstacle = dict(kind=2, pace=0., cone_taper=True, distance=5.)
        _, _, ordinary, _ = pass_targets.design(inputs, future, 1., 0., 0., **obstacle)
        self.assertFalse(ordinary.any())
        accepted = []
        outcomes = {}
        out, target, go, wait = pass_targets.design(inputs, future, 1., 0., 0., **obstacle,
                                                     stop_short=True, outcomes=outcomes,
                                                     continuation=lambda *data: accepted.append(data))
        self.assertEqual(go.tolist(), [True, False])
        self.assertTrue(torch.equal(go, outcomes["emergency_pass"]))
        self.assertFalse(wait.any() or outcomes["stop_short"].any() or outcomes["stop_short_impossible"].any())
        self.assertTrue(torch.equal(out["agent_mask"][1], inputs["agent_mask"][1]))
        self.assertTrue(torch.equal(target[1], future[1]))
        (rows, poses, yaw, travel, _, end_arc, lead), = accepted
        self.assertEqual(rows.tolist(), [0])
        self.assertTrue(out["agent_mask"][rows, lead].all())
        dt = scene.FUTURE_DT / 4
        active = travel <= end_arc[:, None] + scene.EGO_HALF_LENGTH
        longitudinal = (poses.diff(dim=1).diff(dim=1) * yaw[:, 1:-1]).sum(-1) / dt ** 2
        deceleration = -longitudinal[active[:, 2:]].min().item()
        self.assertTrue(3. < deceleration <= 6.)
        boxes = out["agents"][:1, out["agent_mask"][0]]
        gap = pass_targets.box_separation(poses, yaw, torch.arange(poses.shape[1]) * dt, boxes)
        self.assertGreaterEqual(float(gap[active].min()), .2)

    def test_legacy_outputs_rng_and_empty_masks(self):
        from ado.brain.pass_targets import design

        inputs, future = road(6, 8.)
        rng = torch.get_rng_state()
        expected = design(inputs, future, 1.)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        outcomes = {}
        got = design(inputs, future, 1., outcomes=outcomes, stop_short=False)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(outcomes, {})
        for name in got[0]:
            self.assertTrue(torch.equal(expected[0][name], got[0][name]))
        for old, new in zip(expected[1:], got[1:]):
            self.assertTrue(torch.equal(old, new))
        design(inputs, future, 0., stop_short=True, outcomes=outcomes)
        self.assertFalse(outcomes["stop_short"].any() or outcomes["stop_short_impossible"].any())

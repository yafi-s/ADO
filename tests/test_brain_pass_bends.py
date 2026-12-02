"""Metric geometry and pass labels on proposed road bends."""
import math
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tests.test_brain_pass_targets import actor, road


@unittest.skipIf(torch is None, "requires PyTorch")
class PassBends(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)

    def test_same_world_transform_for_route_future_map_controls_and_actor_motion(self):
        from ado.brain.pass_bends import bend_scenes
        from ado.brain.pass_probes import _bends

        inputs, future = road(12, speed=6.)
        inputs["controls"][:, 0, :2] = torch.tensor([24., 0.])
        inputs["controls"][:, 0, 4] = inputs["controls"][:, 0, 6] = 1.
        inputs["control_mask"][:, 0] = True
        token = actor(18., 3.5, length=5.27, width=1.82)
        token[2:6] = torch.tensor([.6, .8, -2.1, 1.7])
        inputs["agents"][:, :3] = token
        inputs["agent_mask"][:, :3] = True
        eps = .001
        inputs["agents"][:, 1, :2] += eps * token[2:4]
        inputs["agents"][:, 2, :2] += eps * token[4:6]
        # Nonzero masked storage must survive the transformation verbatim.
        inputs["agents"][:, -1] = 19.
        inputs["lanes"][:, -1] = 11.
        inputs["controls"][:, -1] = 13.
        original = {k: v.clone() for k, v in inputs.items()}
        out, label, warped = bend_scenes(inputs, future, 1.)
        self.assertTrue(warped.all() and _bends(out["route"]).all())
        self.assertTrue((out["route"][:, -1, 1] > 0).any() and (out["route"][:, -1, 1] < 0).any())
        torch.testing.assert_close(label, out["route"][:, :8])
        torch.testing.assert_close(out["controls"][:, 0, :2], label[:, -1])
        torch.testing.assert_close(out["agents"][:, 0, :2], out["lanes"][:, 1, -1])
        measured = (out["agents"][:, 1:3, :2] - out["agents"][:, :1, :2]) / eps
        h = torch.nn.functional.normalize(measured[:, 0], dim=-1)
        torch.testing.assert_close(out["agents"][:, 0, 2:4], h, atol=.003, rtol=0)
        torch.testing.assert_close(out["agents"][:, 0, 4:6], measured[:, 1], atol=.004, rtol=0)
        for name in ("agent_mask", "lane_mask", "control_mask", "ego"):
            self.assertTrue(torch.equal(original[name], out[name]))
        for name in ("agents", "lanes", "controls"):
            self.assertTrue(torch.equal(original[name][:, -1], out[name][:, -1]))
        self.assertTrue(torch.equal(original["controls"][..., 2:], out["controls"][..., 2:]))
        self.assertTrue(torch.equal(original["agents"][..., 6:], out["agents"][..., 6:]))
        for name in inputs:
            self.assertTrue(torch.equal(inputs[name], original[name]))

    def test_only_straight_same_way_kinematically_feasible_available_scenes(self):
        from ado.brain.pass_bends import bend_scenes

        inputs, future = road(8, speed=6.)
        available = torch.ones(8, dtype=torch.bool)
        available[1] = False
        inputs["lane_mask"][2, 1:10:2] = False
        inputs["lanes"][3, 1:10:2] = inputs["lanes"][3, 1:10:2].flip(1)
        # A stop signal prevents both corridor certification and its substitution.
        inputs["controls"][4, 0, [0, 2, 6]] = torch.tensor([24., 1., 1.])
        inputs["control_mask"][4, 0] = True
        # Posted and observed speed are distinct. A fast logged path would
        # require excessive sideways acceleration at the synthetic radius.
        inputs["ego"][5, 0] = 24.
        future[5, :, 0] *= 4.
        future[6, 0, 0] = 6.  # impossible initial step at this observed speed
        inputs["route"][7, 3:, 1] = 2.
        before = available.clone()
        out, label, warped = bend_scenes(inputs, future, 1., available=available)
        self.assertEqual(warped.tolist(), [True] + [False] * 7)
        self.assertTrue(torch.equal(before, available))
        for name in inputs:
            self.assertTrue(torch.equal(inputs[name][~warped], out[name][~warped]))
        self.assertTrue(torch.equal(label[~warped], future[~warped]))
        # Already-bent roads get their native label and geometry in the caller.
        repeated, untouched, again = bend_scenes(out, label, 1., available=warped)
        self.assertFalse(again.any())
        self.assertIs(repeated, out)
        self.assertIs(untouched, label)

    def test_normal_coordinates_and_jacobian_are_regular_out_to_distant_map_points(self):
        from ado.brain.pass_bends import _warp

        x, y = torch.meshgrid(torch.linspace(-20., 80., 51, dtype=torch.float64),
                              torch.tensor([-100., -20., -6., -3.5, 0., 3.5, 6., 20., 100.],
                                           dtype=torch.float64), indexing="ij")
        grid = torch.stack((x, y), dim=-1)[None].expand(2, -1, -1, -1)
        cd = math.cos(.3)
        sd = math.sin(.3)
        forward = grid.new_tensor([[cd, sd], [cd, sd]])
        lateral = grid.new_tensor([-sd, cd])
        pts = x[..., None] * forward[:, None, None] + y[..., None] * lateral
        angle = grid.new_tensor([-.733, .733])
        basis = [v.expand_as(pts) for v in torch.eye(2, dtype=pts.dtype)]
        pos, columns = _warp(pts, forward, angle, vectors=basis)
        J = torch.stack(columns, dim=-1)
        self.assertGreater(float(torch.linalg.det(J).min()), .25)
        for vector, column in zip(basis, columns):
            plus = _warp(pts + .0001 * vector, forward, angle)[0]
            minus = _warp(pts - .0001 * vector, forward, angle)[0]
            torch.testing.assert_close((plus - minus) / .0002, column, rtol=0., atol=2e-8)
        for neighbour in (3, 5):
            separation = pos[:, :, neighbour] - pos[:, :, 4]
            torch.testing.assert_close(separation.norm(dim=-1), torch.full_like(separation[..., 0], 3.5))
            tangent = (J[:, :, 4] @ forward[:, None, :, None])[..., 0]
            torch.testing.assert_close((tangent * separation).sum(-1), torch.zeros_like(tangent[..., 0]))

    def test_quota_certifies_only_sampled_rows_and_splices_fresh_geometry(self):
        from ado.brain import pass_bends, pass_lanes

        inputs, future = road(64, speed=6.)
        inputs["controls"][:, 0, [0, 4, 6]] = torch.tensor([24., 1., 1.])
        inputs["control_mask"][:, 0] = True
        available = torch.arange(64) != 4
        quota = 3
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                baseline = pass_lanes.find_lanes(inputs, future, fallback=fallback)
                with (patch.object(pass_bends, "_bend_rows", wraps=pass_bends._bend_rows) as bend,
                      patch.object(pass_lanes, "find_lanes", wraps=pass_lanes.find_lanes) as certify):
                    out, label, warped, lanes = pass_bends.bend_proposals(inputs, future, available, quota, baseline)
                self.assertEqual(int(warped.sum()), quota)
                self.assertFalse(warped[4])
                self.assertEqual(bend.call_count, 1)
                self.assertEqual(len(bend.call_args.args[2]), quota)
                self.assertEqual([len(call.args[1]) for call in certify.call_args_list],
                                 [quota] * (3 if fallback else 1))
                self.assertEqual(lanes.fallback, fallback)
                self.assertIs(lanes.stations, baseline.stations)
                for name in inputs:
                    self.assertTrue(torch.equal(out[name][~warped], inputs[name][~warped]), name)
                self.assertTrue(torch.equal(label[~warped], future[~warped]))
                self.assertTrue(torch.equal(out["controls"][warped, 0, 1], label[warped, -1, 1]))
                self.assertTrue((out["controls"][warped, 0, 1] != 0).all())
                fresh = pass_lanes.find_lanes({name: value[warped] for name, value in out.items()},
                                              label[warped], fallback=fallback)
                for field, before, certified in zip(lanes[1:-1], baseline[1:-1], fresh[1:-1]):
                    self.assertTrue(torch.equal(field[~warped], before[~warped]))
                    torch.testing.assert_close(field[warped], certified)

    def test_quota_retries_after_rejecting_fallback_only_and_infeasible_sources(self):
        from ado.brain import pass_bends, pass_lanes

        inputs, future = road(64, speed=6.)
        # A 2.65 m separation is only accepted by the fallback width rule.
        inputs["lanes"][0, 1:10:2, :, 1] = 2.65
        future[1, 0, 0] = 6.
        baseline = pass_lanes.find_lanes(inputs, future, fallback=True)
        strict = pass_lanes.find_lanes(inputs, future)
        self.assertTrue(baseline.same_way[0].any())
        self.assertFalse(strict.same_way[0].any())
        available = torch.ones(64, dtype=torch.bool)
        with (patch.object(torch, "randperm", return_value=torch.arange(64)),
              patch.object(pass_bends, "_bend_rows", wraps=pass_bends._bend_rows) as bend,
              patch.object(pass_lanes, "find_lanes", wraps=pass_lanes.find_lanes) as certify):
            out, label, warped, lanes = pass_bends.bend_proposals(inputs, future, available, 2, baseline)
        self.assertEqual(warped.nonzero(as_tuple=True)[0].tolist(), [2, 3])
        self.assertEqual(bend.call_count, 2)
        attempted = torch.cat([call.args[2] for call in bend.call_args_list])
        self.assertLess(len(attempted), len(future))
        self.assertEqual(len(attempted.unique()), len(attempted))
        self.assertEqual([len(call.args[1]) for call in certify.call_args_list if call.kwargs.get("fallback")], [2])
        turn, _ = pass_bends._turn(out["route"][warped])
        self.assertTrue(((turn >= math.radians(20.)) & (turn <= math.radians(45.))).all())
        self.assertTrue(pass_bends._feasible(inputs["ego"][warped], label[warped]).all())
        self.assertTrue((strict.same_way[warped] & lanes.same_way[warped]).any(1).all())

    def test_constructed_labels_clear_a_visible_blocker_at_rolling_and_standing_starts(self):
        from ado.brain import pass_bends, pass_probes, pass_targets, scene

        for speed, distance in ((0., 10.), (4., 14.), (10., 28.)):
            inputs, future = road(8, speed=speed)
            mapped, recorded, warped = pass_bends.bend_scenes(inputs, future, 1.)
            self.assertTrue(warped.all() and pass_probes._bends(mapped["route"]).all())
            out, label, go, wait = pass_targets.design(mapped, recorded, 1., 0., 0.,
                                                       kind=0, distance=distance, pace=0.)
            self.assertTrue(go.all() and not wait.any())
            progress = label[:, -1].norm(dim=-1)
            self.assertTrue((progress > distance).all())
            t = torch.arange(0., 4.001, .05)
            gaps = pass_targets.label_box_gaps(label, t, out["agents"][:, -1:])
            self.assertGreater(float(gaps.min()), .15)
            steps = torch.nn.functional.pad(label, (0, 0, 1, 0)).diff(dim=1)
            if not speed:
                self.assertLessEqual(float(steps[:, 0].norm(dim=-1).max()), .21)
            acceleration = steps.diff(dim=1).norm(dim=-1) / scene.FUTURE_DT ** 2
            self.assertLess(float(acceleration.max()), 5.5)


if __name__ == "__main__":
    unittest.main()

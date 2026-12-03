"""Mid-pass imitation labels and clear-road recovery from synthetic map and traffic tensors."""
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import pass_continuation, pass_probes, pass_targets, scene
    from tests.test_brain_pass_targets import actor, road


@unittest.skipIf(torch is None, "requires PyTorch")
class PassContinuation(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(249)

    def design(self, n, speed=8., distance=30.):
        inputs, future = road(n, speed)
        inputs["agents"][:, 0] = actor(distance, 0.)
        inputs["agents"][:, 1] = actor(16., 12., vx=1.4)
        inputs["agents"][:, 1, 5] = .25
        inputs["agent_mask"][:, :2] = True
        inputs["controls"][:, 0, [0, 1, 4]] = torch.tensor([62., 10., 1.])
        inputs["control_mask"][:, 0] = True
        recorder, traces = pass_continuation.PassContinuations(), {}

        def capture(rows, poses, facing, travel, end, merged, lead):
            recorder(rows, poses, facing, travel, end, merged, lead)
            for j, row in enumerate(rows.tolist()):
                traces[row] = poses[j], facing[j], travel[j], end[j]

        out, target, passing, waiting = pass_targets.design(inputs, future, 1., 0., 0., continuation=capture)
        self.assertTrue(passing.all() and not waiting.any())
        return out, target, passing, traces, recorder

    def test_widest_and_turning_starts_replay_all_eight_original_points(self):
        inputs, future, passing, traces, recorder = self.design(12)
        out, target, mid = recorder.apply(inputs, future, passing, 1., generator=torch.Generator().manual_seed(12))
        self.assertTrue(mid.all())
        beside = turning = 0
        for row in range(len(mid)):
            # Recover the actual sampled pose using the stationary lead as a
            # world-frame anchor. Its original heading was exactly (1, 0).
            blocker = out["agents"][row, 0]
            c, neg_s = blocker[2:4]
            local_to_world = torch.stack((c, -neg_s, neg_s, c)).view(2, 2)
            origin = inputs["agents"][row, 0, :2] - blocker[:2] @ local_to_world
            poses, facing, travel, end = traces[row]
            cut = (poses - origin).norm(dim=-1).argmin()
            torch.testing.assert_close(poses[cut], origin, rtol=0., atol=1e-5)
            torch.testing.assert_close(facing[cut], local_to_world[0])
            ticks = cut + 4 * torch.arange(1, 1 + scene.FUTURE_STEPS)
            self.assertLessEqual(float(travel[ticks[-1]]), float(end))
            torch.testing.assert_close(target[row] @ local_to_world + origin, poses[ticks], rtol=0., atol=1e-5)
            torch.testing.assert_close(out["ego"][row, 0], (travel[cut+1] - travel[cut-1]) / .25)
            moving = inputs["agents"][row, 1]
            moved = out["agents"][row, 1]
            torch.testing.assert_close(moved[:2] @ local_to_world + origin, moving[:2] + cut * .125 * moving[4:6])
            torch.testing.assert_close(moved[2:4] @ local_to_world, moving[2:4])
            torch.testing.assert_close(moved[4:6] @ local_to_world, moving[4:6])
            torch.testing.assert_close(out["lanes"][row, :2] @ local_to_world + origin, inputs["lanes"][row, :2],
                                       rtol=0., atol=1e-5)
            torch.testing.assert_close(out["controls"][row, 0, :2] @ local_to_world + origin, inputs["controls"][row, 0, :2])
            world_route = out["route"][row] @ local_to_world + origin
            torch.testing.assert_close(world_route[:, 0] - origin[0], torch.arange(1, 21) * 3., atol=1e-5, rtol=0.)
            torch.testing.assert_close(world_route[:, 1], torch.zeros(20), atol=1e-5, rtol=0.)
            beside += int(abs(float(origin[0]) - 30.) < 1 and float(origin[1]) >= 3.48)
            turning += int(abs(float(facing[cut, 1])) > .03)
        self.assertGreaterEqual(beside, 6)
        self.assertGreater(turning, 0)

    def test_zero_share_preserves_rng_and_scenes_and_partial_share_counts_only_passes(self):
        inputs, future, passing, _, recorder = self.design(8)
        state = torch.get_rng_state()
        out, target, mid = recorder.apply(inputs, future, passing, 0.)
        self.assertIs(out, inputs)
        self.assertIs(target, future)
        self.assertFalse(mid.any())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        passing[:4] = False
        out, target, mid = recorder.apply(inputs, future, passing, .5)
        self.assertEqual(int(mid.sum()), 2)
        self.assertFalse(mid[:4].any())
        for name, values in inputs.items():
            self.assertTrue(torch.equal(out[name][~mid], values[~mid]))
        self.assertTrue(torch.equal(target[~mid], future[~mid]))

    def test_late_conflict_control_and_shortened_spline_reject_the_shifted_window(self):
        # The original four-second label ends near the blocker. The widest
        # start continues another four seconds including the return.
        inputs, future, passing, traces, recorder = self.design(1)
        _, clean, mid = recorder.apply(inputs, future, passing, 1.)
        self.assertTrue(mid.item())
        poses, _, _, _ = traces[0]
        cut = (poses - torch.tensor([30., 3.5])).norm(dim=-1).argmin()
        last = poses[cut + 32]
        self.assertGreater(float(last[0]), float(future[0, -1, 0]) + 15.)
        conflicted = dict(inputs, agents=inputs["agents"].clone(), agent_mask=inputs["agent_mask"].clone())
        conflicted["agents"][0, 2] = actor(last[0], last[1] - (cut + 32) * .125 * 2.)
        conflicted["agents"][0, 2, 5] = 2.
        conflicted["agent_mask"][0, 2] = True
        stopped = dict(inputs, controls=inputs["controls"].clone())
        stopped["controls"][0, 0] = torch.tensor([last[0], 0., 1., 0., 0., 0., 1.])
        for scene_inputs in (conflicted, stopped):
            out, target, rejected = recorder.apply(scene_inputs, future, passing, 1.)
            self.assertFalse(rejected.any())
            self.assertIs(target, future)
        shortened = pass_continuation.PassContinuations()
        trace = recorder._chunks[0]
        shortened(*trace._replace(end=trace.travel[:, 32]))
        _, target, mid = shortened.apply(inputs, future, passing, 1.)
        self.assertFalse(mid.item())
        self.assertIs(target, future)
        self.assertFalse(torch.equal(clean, target))

    def test_recovery_excludes_home_blocker_with_room_for_clear_controls(self):
        inputs, future = road(6, 5.)
        for row, (x, y, vx) in enumerate(((0., 0., 0.), (15., -.8, 0.), (-14., 0., 0.),
                                           (4., -6., 0.), (40., 0., 0.), (13., 0., 6.))):
            inputs["agents"][row, 0] = actor(x, y, vx)
        inputs["agent_mask"][:, 0] = True
        clear = pass_continuation.recovery_clear(inputs)
        self.assertEqual(clear.tolist(), [False, False, True, True, True, True])
        available = torch.ones_like(clear)
        stats = {}
        changed, target, selected = pass_probes.offset_rows(inputs, future, 1., protect_blockers=True,
                                                           available=available, stats=stats,
                                                           generator=torch.Generator().manual_seed(214))
        self.assertTrue(torch.equal(clear, selected))
        self.assertEqual(stats["checked"], 4)
        self.assertTrue(torch.equal(~selected, available))
        for name in inputs:
            self.assertTrue(torch.equal(inputs[name][~clear], changed[name][~clear]))
        self.assertTrue(torch.equal(future[~clear], target[~clear]))

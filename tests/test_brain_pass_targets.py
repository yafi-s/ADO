"""Physical and counterfactual checks for designed passes; synthetic CPU scenes."""
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tests.test_brain_train import passing_road


def road(count, speed=0.):
    inputs, future = passing_road(count, speed)
    inputs["lanes"][:, 8:10] = inputs["lanes"][:, :2]
    inputs["lanes"][:, 8:10, :, 0] -= 18
    inputs["lane_mask"][:, 8:10] = True
    return inputs, future


def actor(x, y, vx=0., length=4.6, width=2., *, vehicle=True):
    return torch.tensor([x, y, -1. if vx < 0 else 1., 0., vx, 0., length, width, float(vehicle), 0., 0.])


@unittest.skipIf(torch is None, "requires PyTorch")
class PassTargets(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(213)

    def test_observed_heading_mismatch_and_real_steering_or_traffic_obstructions(self):
        from ado.brain import pass_targets
        inputs, future = road(3, speed=9.)
        angle = torch.deg2rad(torch.tensor(4.))
        rotation = torch.stack((angle.cos(), angle.sin(), -angle.sin(), angle.cos())).reshape(2, 2)
        # The ego velocity is forward in its own frame. A slight difference
        # from the map's first tangent needs a gradual alignment.
        for key in ("route", "lanes"):
            inputs[key] = inputs[key] @ rotation
        inputs["agents"][:, 0] = actor(27., 0.)
        inputs["agents"][2, 0, 0] = 10.
        inputs["agents"][1, 1] = actor(27., 3.5)
        inputs["agent_mask"][:, 0] = True
        inputs["agent_mask"][1, 1] = True
        for start in (0, 2):
            inputs["agents"][..., start:start + 2] = inputs["agents"][..., start:start + 2] @ rotation
        out, target, go, wait = pass_targets.design(inputs, future, 1., 0., 0.)
        self.assertEqual(go.tolist(), [True, False, False])
        self.assertEqual(wait.tolist(), [False, True, False])
        torch.testing.assert_close(out["agents"], inputs["agents"])
        torch.testing.assert_close(target[2], future[2])
        gap = pass_targets.label_box_gaps(target[:1], torch.arange(0., 4.001, .025), inputs["agents"][:1, :1])
        self.assertGreater(float(gap.min()), .2)

    def test_steady_speed_pullout_has_ordinary_lateral_acceleration(self):
        from ado.brain import pass_targets
        inputs, future = road(1, speed=8.)
        inputs["ego"][:, 1:3] = torch.tensor([8., 1.])
        inputs["agents"][:, 0] = actor(30., 0.)
        inputs["agent_mask"][:, 0] = True
        timing = pass_targets._curve_travel
        def measure(line, speed, cruise, times, *, spline):
            dt = .025
            fine = torch.arange(0., 7.001, dt, dtype=torch.float64)
            _, xy, yaw, _ = timing(line.double(), speed.double(), cruise.double(), fine)
            velocity = xy.diff(dim=1) / dt
            accel = velocity.diff(dim=1) / dt
            normal = torch.stack((-yaw[:, 1:-1, 1], yaw[:, 1:-1, 0]), dim=-1)
            self.assertLess(float((accel * normal).sum(-1).abs().max()), 2.15)
            self.assertLessEqual(float(velocity.norm(dim=-1).max()), 8.001)
            torch.testing.assert_close(velocity[0, 0], velocity.new_tensor([8., 0.]), atol=.005, rtol=0)
            start = fine[xy[0, :, 1] >= .03][0]
            end = fine[xy[0, :, 1] >= 3.47][0]
            self.assertTrue(2. <= float(end - start) <= 4.)
            return timing(line, speed, cruise, times, spline=spline)
        with patch.object(pass_targets, "_curve_travel", side_effect=measure):
            _, _, go, wait = pass_targets.design(inputs, future, 1, 0, 0)
        self.assertTrue(go.all() and not wait.any())

    def test_close_pullaways_respect_vehicle_size_turning_space_and_launch_speed(self):
        from ado.brain import losses, pass_targets, train
        inputs, future = road(5)
        kinds = torch.tensor([2, 2, 0, 1, 0])
        station = torch.tensor([5., 6., 8., 9., 6.])
        offset = torch.tensor([.8, 0., 0., 1.5, 0.])
        available = torch.ones(5, dtype=torch.bool)
        out, target, passing, waiting = pass_targets.design(inputs, future, 1, 0, 0, available=available,
                                                            kind=kinds, distance=station, park=offset, pace=0.)
        self.assertEqual(passing.tolist(), [True, True, True, True, False])
        self.assertFalse(waiting.any(), "too little steering room cannot manufacture a traffic wait")
        self.assertTrue(torch.equal(available, ~passing))
        self.assertFalse(out["agent_mask"][-1].any())
        self.assertTrue(torch.equal(target[-1], future[-1]))
        self.assertTrue((target[passing, 0].norm(dim=-1) <= .21).all())
        self.assertTrue((target[passing, -1, 0] > 10.).all())
        centres = losses.ego_circle_centres(target[passing, None])
        collision = losses.collision_penalty(centres, out["agents"][passing], out["agent_mask"][passing])
        self.assertFalse((collision > .005).any())
        # Check all eight segments of the half-parked van pass more finely than the design sweep.
        times = torch.arange(0, 4.001, .025)
        gaps = pass_targets.label_box_gaps(target[3:4], times, out["agents"][3:4, -1:])
        self.assertGreaterEqual(float(gaps.min()), train.PASS_ROOM - .01)

    def test_real_oncoming_conflict_depends_on_arrival_through_reentry(self):
        from ado.brain.pass_targets import design
        inputs, future = road(4)
        for slot in (1, 3, 5, 7, 9):
            inputs["lanes"][:, slot] = inputs["lanes"][:, slot].flip(1)
        inputs["agents"][:, 1] = actor(6.5, 0., length=.6, width=.6, vehicle=False)
        inputs["agents"][:, 0] = actor(25., 3.5, vx=-6.)
        inputs["agents"][:, 0, 0] = torch.tensor([5., 25., 45., 75.])
        inputs["agent_mask"][:, :2] = True
        out, target, passing, waiting = design(inputs, future, 1, 0, 0, blocker_index=1)
        self.assertEqual(passing.tolist(), [True, False, False, True])
        self.assertEqual(waiting.tolist(), [False, True, True, False])
        self.assertTrue(torch.equal(out["agents"], inputs["agents"]))
        self.assertTrue(torch.equal(out["agent_mask"], inputs["agent_mask"]))
        self.assertTrue((target[waiting, -1, 0] < 1.).all())

    def test_six_metre_parked_compact_is_passed_with_its_recorded_size_and_real_clearance(self):
        from ado.brain import pass_targets, scene, train
        inputs, future = road(2)
        inputs["agents"][0, 4] = actor(6., -1.4, length=2.95, width=1.64)
        inputs["agents"][1, 4] = actor(6., -1.4, length=5.5, width=2.1)
        inputs["agent_mask"][:, 4] = True
        out, target, go, wait = pass_targets.design(inputs, future, 1, 0, 0)
        self.assertEqual(go.tolist(), [True, False])
        self.assertFalse(wait.any())
        self.assertTrue(torch.equal(out["agents"], inputs["agents"]))
        self.assertTrue(torch.equal(out["agent_mask"], inputs["agent_mask"]))
        overlap = scene.EGO_HALF_WIDTH + 1.64 / 2 - 1.4
        self.assertGreater(overlap, .4, "the compact obstructs the undisturbed ego footprint")
        self.assertGreater(float(target[0, -1, 0]) - scene.EGO_HALF_LENGTH, 6. + 2.95 / 2)
        times = torch.arange(0., 4.001, .025)
        gap = pass_targets.label_box_gaps(target[:1], times, inputs["agents"][:1, 4:5])[0, :, 0]
        self.assertGreater(float(gap.min()), .5)
        ticks = times / scene.FUTURE_DT
        start = ticks.long().clamp_max(scene.FUTURE_STEPS - 1)
        trace = torch.cat((torch.zeros(1), target[0, :, 0]))
        x = torch.lerp(trace[start], trace[start + 1], ticks - start)
        self.assertGreaterEqual(float(gap[(x - 6.).abs() <= 1.].min()), train.PASS_ROOM)

        torch.manual_seed(213)
        inputs, future = road(160)
        out, _, go, _ = pass_targets.design(inputs, future, 1, 0, 0)
        lead = out["agents"][:, -1]
        compact = go & (lead[:, 8] > 0) & (lead[:, 6] < 3.3)
        self.assertTrue((compact & (lead[:, 0] < 7)).any())
        self.assertTrue((go & (lead[:, 6] == 4.6)).any())
        self.assertTrue((go & (lead[:, 6] == 5.5)).any())

    def test_three_cone_taper_is_one_obstruction_and_preserves_all_recorded_actors(self):
        from ado.brain.pass_targets import design
        inputs, future = road(2, speed=6.)
        inputs["agents"][:, -1] = actor(52., -8., vx=5.)
        inputs["agent_mask"][:, -1] = True
        out, target, passing, waiting = design(inputs, future, 1, 0, 0, kind=2, distance=14, cone_taper=True)
        self.assertTrue(passing.all() and not waiting.any())
        self.assertTrue(torch.equal(out["agents"][:, -1], inputs["agents"][:, -1]))
        added = out["agent_mask"] & ~inputs["agent_mask"]
        self.assertEqual(added.sum(1).tolist(), [3, 3])
        self.assertTrue((out["agents"][added][:, 8:] == 0).all())
        x, _ = out["agents"][0, added[0], 0].sort()
        torch.testing.assert_close(x, torch.tensor([14., 16.5, 19.]))
        # Reusing those observations adds no synthetic traffic and produces the same pass.
        reused, replay, go, wait = design(out, future, 1, 0, 0)
        self.assertTrue(go.all() and not wait.any())
        self.assertTrue(torch.equal(out["agent_mask"], reused["agent_mask"]))
        self.assertTrue(torch.equal(out["agents"], reused["agents"]))
        torch.testing.assert_close(replay, target, atol=.01, rtol=0)

    def test_measured_town_taper_launches_from_both_close_distance_conventions(self):
        from ado.brain import pass_targets, losses, scene
        inputs, future = road(6)
        # First centre at 3m vs first near face 2–3m ahead of the ego bumper.
        first = torch.tensor([3., 4.875, 5.875, 3., 4.875, 5.875])
        for i in range(3):
            for j in (3, 4, 5):
                inputs["agents"][j, i] = actor(first[j] + 2.5 * i, (i - 1) * 3.5 * .45,
                                                length=.95, width=.95, vehicle=False)
        inputs["agent_mask"][3:, :3] = True
        timing = pass_targets._curve_travel
        def audit(line, speed, cruise, times, *, spline):
            # The four-second training labels end mid-pass. Measure acceleration
            # at 25ms through the full return, which occurs by 8s on this road.
            fine = torch.arange(0., 8.001, .025, dtype=torch.float64)
            _, position, heading, _ = timing(line.double(), speed.double(), cruise.double(), fine)
            torch.testing.assert_close(position[:, 0], torch.zeros_like(position[:, 0]))
            torch.testing.assert_close(heading[:, 0], heading.new_tensor([1., 0.]).expand_as(heading[:, 0]))
            self.assertTrue((position[:, 1, 0] > 0.).all())
            self.assertTrue((position[:, 1, 1].abs() < .00001).all())
            self.assertLess(float(position.diff(dim=1).diff(dim=1).norm(dim=-1).max()) / .025 ** 2, 4.)
            turn = torch.atan2(heading[..., 1], heading[..., 0]).diff(dim=1).abs()
            curvature = turn / position.diff(dim=1).norm(dim=-1).clamp_min(1e-8)
            self.assertLess(float(curvature.max()), 1. / 4.7)
            self.assertTrue((position[:, -1, 1].abs() < .01).all())
            return timing(line, speed, cruise, times, spline=spline)
        with patch.object(pass_targets, "_curve_travel", side_effect=audit):
            out, target, go, wait = pass_targets.design(inputs, future, 1., 0., 0., kind=2,
                                                        distance=first, pace=0., cone_taper=True)
        self.assertTrue(go.all() and not wait.any())
        torch.testing.assert_close(target[:3], target[3:])
        torch.testing.assert_close(inputs["agents"][3:], out["agents"][3:])
        torch.testing.assert_close(first[:3] - .475 - scene.EGO_HALF_LENGTH, torch.tensor([.125, 2., 3.]))
        for j in range(6):
            token = out["agents"][j, out["agent_mask"][j]]
            token = token[token[:, 0].argsort()]
            torch.testing.assert_close(token[:, :2], torch.stack((first[j] + 2.5 * torch.arange(3),
                                                                  (torch.arange(3) - 1) * 1.575), dim=1))
            self.assertTrue((token[:, 6:8] == .95).all())
            gaps = pass_targets.label_box_gaps(target[j:j+1], torch.arange(0., 4.001, .025), token[None])
            self.assertGreater(float(gaps.min()), .05)
        pos = torch.nn.functional.pad(target, (0, 0, 1, 0))
        velocity = pos.diff(dim=1) / scene.FUTURE_DT
        acceleration = torch.nn.functional.pad(velocity, (0, 0, 1, 0)).diff(dim=1) / scene.FUTURE_DT
        self.assertTrue((acceleration.norm(dim=-1) <= 4.).all())
        self.assertTrue((target[:, -1, 0] > 10.).all())
        self.assertGreater(float(losses.collision_penalty(losses.ego_circle_centres(target[:1, None]),
                                                           out["agents"][:1], out["agent_mask"][:1]).max()), 0.)
        v2_loss = losses.collision_penalty(losses.ego_circle_centres(target[:, None]), out["agents"],
                                          out["agent_mask"], pass_v2=True)
        self.assertEqual(float(v2_loss.max()), 0.)

        # Either a genuine obstruction of the initial turn or a cone occupying
        # the passing-lane centre defeats this manoeuvre.
        recorded = {name: value[3:5].clone() for name, value in inputs.items()}
        recorded["agents"][1] = recorded["agents"][0].clone()
        recorded["agents"][0, 0, 1] = 0.
        recorded["agents"][1, 2, 1] = 3.5
        _, _, go, wait = pass_targets.design(recorded, future[3:5], 1., 0., 0.)
        self.assertFalse(go.any())
        self.assertFalse(wait[0], "a failed pull-out alone is no reason to teach a traffic wait")

    def test_full_rows_reclaim_only_distant_nonconflicting_slots_for_the_entire_taper(self):
        from ado.brain import pass_targets
        inputs, future = road(2)
        inputs["agent_mask"][:] = True
        inputs["agents"][:] = actor(2., -14.)
        # Distance order differs from token order. The farthest actor approaches
        # the passing lane within the design horizon and must survive.
        for slot, x in [(2, 60.), (6, 55.), (11, 66.), (21, 71.)]:
            inputs["agents"][:, slot] = actor(x, -14.)
        inputs["agents"][:, 21] = torch.tensor([71., -14., -1., 0., -6., 1.5, .6, .6, 0., 1., 0.])
        # No slots are available on the other row: every box sits on a candidate lane.
        inputs["agents"][1, :, 1] = 3.5
        self.assertEqual(pass_targets.actor_slot(inputs).tolist(), [11, -1])
        protected = torch.zeros_like(inputs["agent_mask"])
        protected[:, 11] = True
        self.assertEqual(pass_targets.actor_slot(inputs, protected).tolist(), [2, -1])
        out, target, go, wait = pass_targets.design(inputs, future, 1, 0, 0, kind=2, distance=3.,
                                                    pace=0., cone_taper=True)
        self.assertEqual(go.tolist(), [True, False])
        self.assertFalse(wait.any())
        changed = (out["agents"] != inputs["agents"]).any(-1)
        self.assertEqual(changed[0].nonzero().flatten().tolist(), [2, 6, 11])
        self.assertFalse(changed[1].any())
        self.assertTrue(torch.equal(target[1], future[1]))
        self.assertTrue(torch.equal(out["agent_mask"], inputs["agent_mask"]))

    def test_full_real_oncoming_conflict_is_preserved_and_an_incomplete_taper_is_rolled_back(self):
        from ado.brain import pass_targets
        inputs, future = road(4)
        inputs["agents"][:] = actor(2., -14.)
        inputs["agent_mask"][:] = True
        for i in range(4):
            inputs["agents"][:, i, 0] = 14. + i
        for i, x in enumerate((25., 45., 75.)):
            inputs["agents"][i, -1] = actor(x, 3.5, -6.)
        # The last row has only two expendable actors, while a taper needs three.
        inputs["agents"][3, 2:] = actor(1., 3.5)
        output, target, go, wait = pass_targets.design(inputs, future, 1, 0, 0, kind=2,
                                                       distance=3., pace=0., cone_taper=True)
        self.assertEqual(go.tolist(), [False, False, True, False])
        self.assertEqual(wait.tolist(), [True, True, False, False])
        torch.testing.assert_close(output["agents"][:3, -1], inputs["agents"][:3, -1])
        changed = (output["agents"] != inputs["agents"]).any(-1)
        self.assertEqual(changed.sum(1).tolist(), [3, 3, 3, 0])
        torch.testing.assert_close(target[3], future[3])

    def test_fast_and_above_limit_approaches_need_feasible_steering_and_braking_room(self):
        from ado.brain import pass_targets, scene
        inputs, future = road(4)
        inputs["ego"][:, 0] = torch.tensor([16., 16., 10., 16.])
        inputs["ego"][:, 1] = torch.tensor([12., 20., 8., 12.])
        inputs["ego"][:, 2] = 1.
        for i, distance in enumerate([32., 36., 24., 10.]):
            inputs["agents"][i, 0] = actor(distance, 0.)
        inputs["agent_mask"][:, 0] = True
        out, target, go, wait = pass_targets.design(inputs, future, 1, 0, 0)
        self.assertEqual(go.tolist(), [True, True, True, False])
        self.assertFalse(wait.any())
        self.assertTrue(torch.equal(out["ego"], inputs["ego"]))
        self.assertTrue(torch.equal(target[3], future[3]))
        steps = torch.nn.functional.pad(target[go], (0, 0, 1, 0)).diff(dim=1)
        speed = steps.norm(dim=-1) / scene.FUTURE_DT
        initial = inputs["ego"][go, 0]
        self.assertTrue((speed[:, 0] >= initial - 3 * scene.FUTURE_DT / 2 - .02).all())
        self.assertTrue((speed[[0, 2], -1] <= inputs["ego"][[0, 2], 1] + .02).all())

    def test_signal_requires_nose_to_rejoin_before_it_and_modest_opposing_bend_can_clear(self):
        from ado.brain import pass_targets, train
        inputs, future = road(3, speed=7.)
        for i in range(3):
            def curve(z):
                return train._bent(z, torch.tensor(2.), torch.tensor(58.), torch.tensor(.18))[0]
            inputs["route"][i] = curve(inputs["route"][i])
            inputs["lanes"][i] = curve(inputs["lanes"][i])
            inputs["lanes"][i, 1:10:2] = inputs["lanes"][i, 1:10:2].flip(1)
            future[i] = curve(future[i])
        inputs["controls"][1:, 0, 4] = inputs["controls"][1:, 0, 6] = 1
        inputs["controls"][1:, 0, :2] = inputs["route"][[1, 2], [7, 15]]
        inputs["control_mask"][1:, 0] = True
        _, _, go, wait = pass_targets.design(inputs, future, 1, 0, 0, kind=0, distance=18., pace=0.)
        self.assertEqual(go.tolist(), [True, False, True])
        self.assertFalse(wait.any())

    def test_choose_other_mapped_side_and_exclude_pedestrians(self):
        from ado.brain.pass_targets import design
        inputs, future = road(3, speed=5.)
        inputs["lanes"][:, 10:15] = inputs["lanes"][:, 1:10:2]
        inputs["lanes"][:, 10:15, :, 1] *= -1
        inputs["lane_mask"][:, 10:15] = True
        inputs["agents"][:, 0] = actor(15., 0.)
        inputs["agents"][:, 1] = actor(15., 3.5)
        inputs["agent_mask"][:, :2] = True
        inputs["agents"][1, 2] = actor(15., -3.5)
        inputs["agents"][2, 2] = torch.tensor([8., -4., 0., 1., 0., 2., .6, .6, 0., 1., 0.])
        inputs["agent_mask"][1:, 2] = True
        out, target, passing, waiting = design(inputs, future, 1., 0., 0.)
        self.assertEqual(passing.tolist(), [True, False, False])
        self.assertEqual(waiting.tolist(), [False, True, False])
        self.assertLess(float(target[0, :, 1].min()), -3.)
        self.assertTrue(torch.equal(out["agents"], inputs["agents"]))
        self.assertTrue(torch.equal(target[2], future[2]))

    def test_long_pass_requires_a_measured_return_and_curved_moving_lead_is_preserved(self):
        from ado.brain import pass_targets, train
        inputs, future = road(2, speed=10.)
        inputs["lanes"][1, 5, :, 0].clamp_max_(40)
        inputs["lane_mask"][1, 7] = False
        _, _, passing, waiting = pass_targets.design(inputs, future, 1, 0, 0, kind=0, distance=28, pace=0)
        self.assertEqual(passing.tolist(), [True, False])
        self.assertFalse(waiting.any())

        inputs, future = road(2, speed=7.)
        def curve(values):
            return train._bent(values, torch.tensor(2.), torch.tensor(58.), torch.tensor(.65))
        inputs["lanes"] = curve(inputs["lanes"])[0]
        inputs["route"] = curve(inputs["route"])[0]
        future = curve(future)[0]
        inputs["agents"][:, 2] = actor(18, 0, vx=.7)
        xy, angle = curve(inputs["agents"][:, 2, :2])
        inputs["agents"][:, 2, :2] = xy
        inputs["agents"][:, 2, 2:4] = torch.stack((angle.cos(), angle.sin()), dim=-1)
        inputs["agents"][:, 2, 4:6] = .7 * inputs["agents"][:, 2, 2:4]
        inputs["agent_mask"][:, 2] = True
        for slot in (1, 3, 5, 7, 9):
            inputs["lanes"][1, slot] = inputs["lanes"][1, slot].flip(0)
        out, target, passing, waiting = pass_targets.design(inputs, future, 1, 0, 0)
        self.assertEqual(passing.tolist(), [True, False], "no crossing into an opposing lane on a bend")
        self.assertFalse(waiting.any(), "an empty opposing lane does not create a traffic wait")
        self.assertTrue(torch.equal(out["agents"], inputs["agents"]))
        self.assertTrue(torch.equal(out["agent_mask"], inputs["agent_mask"]))
        gaps = pass_targets.label_box_gaps(target[:1], torch.arange(0., 4.001, .05), out["agents"][:1, 2:3])
        self.assertGreater(float(gaps.min()), .15)


if __name__ == "__main__":
    unittest.main()

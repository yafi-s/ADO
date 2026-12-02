"""Physical recovery placement, pass eligibility and top-mode semantics on synthetic roads."""
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import pass_probes, train
    from tests.test_brain_train import passing_road


def road(count, *, bend=False):
    inputs, future = passing_road(count, speed=5.)
    # The fixture covers both the nose and the tail at the displaced starting pose.
    inputs["lanes"][:, 8:10] = inputs["lanes"][:, :2]
    inputs["lanes"][:, 8:10, :, 0] -= 18
    inputs["lane_mask"][:, 8:10] = True
    if bend:
        def curve(points):
            return train._bent(points, torch.tensor(2.), torch.tensor(58.), torch.tensor(.65))[0]
        inputs["route"] = curve(inputs["route"])
        inputs["lanes"] = curve(inputs["lanes"])
        future = curve(future)
    return inputs, future


@unittest.skipIf(torch is None, "requires PyTorch")
class PassProbes(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(1004)

    def test_recovery_has_two_start_speeds_and_a_physically_displaced_route(self):
        inputs, future = road(24)
        inputs["agents"][:, 0] = torch.tensor([50, -10, 0, 1, .5, .2, 4, 2, 1, 0, 0])
        inputs["agent_mask"][:, 0] = True
        inputs["controls"][:, 0] = torch.tensor([55, 2, 0, 0, 1, 0, 1])
        inputs["control_mask"][:, 0] = True
        original = {name: values.clone() for name, values in inputs.items()}
        available = torch.ones(24, dtype=torch.bool)
        available[::6] = False
        before = available.clone()
        out, target, selected = pass_probes.offset_rows(inputs, future, 1, available=available)
        self.assertGreater(int(selected.sum()), 12)
        self.assertFalse((selected & ~before).any())
        self.assertTrue(torch.equal(available, before & ~selected))
        for name, values in inputs.items():
            self.assertTrue(torch.equal(values, original[name]), name)
            self.assertTrue(torch.equal(out[name][~selected], values[~selected]), name)
        self.assertTrue(torch.equal(target[~selected], future[~selected]))
        route = out["route"][selected]
        displacement = route[:, 0, 1]
        self.assertTrue(((displacement.abs() >= 2) & (displacement.abs() <= 6)).all())
        self.assertTrue((displacement[:, None] == route[..., 1]).all())
        for name in ("agents", "controls"):
            torch.testing.assert_close(out[name][selected, 0, 1], inputs[name][selected, 0, 1] + displacement)
            torch.testing.assert_close(out[name][selected, :, 2:], inputs[name][selected, :, 2:])
        torch.testing.assert_close(out["lanes"][selected, 0, 0, 1], displacement)
        stopped = out["ego"][selected, 0] == 0
        self.assertTrue(stopped.any() and (~stopped).any())
        path = target[selected]
        self.assertTrue((path[:, -1, 0] > 8).all())
        self.assertTrue((path[:, 0, 1].abs() < .4).all())
        self.assertTrue(((path[:, -1, 1] - displacement).abs() < .3).all())
        self.assertTrue(((path[stopped, 0, 0] < .3) & (path[stopped, 0, 0] > 0.)).all())

    def test_missing_lanes_stop_control_start_collision_and_moving_conflict_are_rejected(self):
        inputs, future = road(5)
        inputs["lane_mask"][0, 1::2] = False
        inputs["controls"][1, 0] = torch.tensor([10, 0, 1, 0, 0, 0, 1])
        inputs["control_mask"][1, 0] = True
        inputs["agents"][2, 0] = torch.tensor([0, 3.5, 1, 0, 0, 0, 4.6, 2., 1, 0, 0])
        # A long barrier sweeps both lanes during the first second.
        inputs["agents"][3, 0] = torch.tensor([2, -6, 1, 0, 0, 12, 10, 2, 1, 0, 0])
        inputs["agent_mask"][2:4, 0] = True
        available = torch.ones(5, dtype=torch.bool)
        out, target, selected = pass_probes.offset_rows(inputs, future, 1., available=available)
        self.assertEqual(selected.tolist(), [False] * 4 + [True])
        self.assertTrue(torch.equal(available, ~selected))
        for name, values in inputs.items():
            self.assertTrue(torch.equal(out[name][:4], values[:4]), name)
        self.assertTrue(torch.equal(target[:4], future[:4]))

    def test_zero_share_is_an_rng_and_tensor_noop(self):
        inputs, future = road(2)
        state = torch.get_rng_state().clone()
        out, target, selected = pass_probes.offset_rows(inputs, future, 0.)
        self.assertIs(out, inputs)
        self.assertIs(target, future)
        self.assertFalse(selected.any())
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_recovery_uses_only_the_supplied_generator(self):
        inputs, future = road(24)
        state = torch.get_rng_state()
        generator = torch.Generator().manual_seed(271)
        out, target, selected = pass_probes.offset_rows(inputs, future, .25, generator=generator)
        self.assertEqual(int(selected.sum()), 6)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        torch.rand(3)
        repeated, repeated_target, repeated_selected = pass_probes.offset_rows(
            inputs, future, .25, generator=generator.manual_seed(271))
        self.assertTrue(torch.equal(selected, repeated_selected))
        self.assertTrue(torch.equal(out["route"], repeated["route"]))
        self.assertTrue(torch.equal(target, repeated_target))

    def test_pass_requires_route_progress_and_clearance_on_the_mapped_side(self):
        inputs, future = road(6)
        actor = torch.tensor([10, 0, 1, 0, 0, 0, .8, .8, 0, 0, 0]).expand(6, -1)
        inputs["agents"][:, 0] = actor
        inputs["agent_mask"][:, 0] = True
        x = torch.arange(1, 9) * 2.
        path = torch.zeros(6, 8, 2)
        path[..., 0] = x
        path[0, :, 1] = torch.tensor([.4, 1.2, 2.4, 3.4, 3.5, 3.5, 3.4, 2.6])
        path[1, :, 1] = -path[0, :, 1]        # offset to the undeclared side
        path[2, :, 1] = 0                      # drives through the cone
        path[3, :, 0] = .3                     # sideways movement alone
        path[3, :, 1] = 3.5
        path[4] = path[0]                       # pass the cone and hit another vehicle
        inputs["agents"][4, 1] = torch.tensor([16, 2.5, 1, 0, 0, 0, 4.6, 2., 1, 0, 0])
        inputs["agent_mask"][4, 1] = True
        inputs["lanes"][5, 10:15] = inputs["lanes"][5, 1:10:2]
        inputs["lanes"][5, 10:15, :, 1] *= -1
        inputs["lane_mask"][5, 10:15] = True
        path[5] = path[1]                       # right is a second clear, legal lane
        lanes = pass_probes.find_lanes(inputs, future)
        rear = actor[:, 0] + actor[:, 6] / 2
        success, _ = pass_probes._score_pass(inputs, path, actor, lanes, rear, .15)
        self.assertEqual(success.tolist(), [True, False, False, False, False, True])

    def test_bend_criterion_and_empty_probe_rates(self):
        straight, future = road(2)
        bend, _ = road(2, bend=True)
        self.assertFalse(pass_probes._bends(straight["route"]).any())
        self.assertTrue(pass_probes._bends(bend["route"]).all())
        straight["lane_mask"][:] = False
        state = torch.get_rng_state().clone()
        result = pass_probes.pass_probe(None, dict(straight, future=future), minimum=0)
        self.assertEqual(result["scanned_samples"], 2)
        for name in ("bend_pass", "close_pass", "from_rest_pass", "offroute_freeze"):
            self.assertEqual(result[name + "_samples"], 0)
            self.assertIsNone(result[name + "_rate"])
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_heldout_geometry_counts_and_rng_are_reproducible(self):
        class Stationary(torch.nn.Module):
            def forward(self, ego, **inputs):
                return ego.new_zeros((len(ego), 2, 8, 2)), ego.new_zeros((len(ego), 2))

        inputs, future = road(6, bend=True)
        data = dict(inputs, future=future)
        state = torch.get_rng_state().clone()
        result = pass_probes.pass_probe(Stationary(), data, limit=4)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        torch.rand(13)
        self.assertEqual(result, pass_probes.pass_probe(Stationary(), data, limit=4))
        for name in ("bend_pass", "close_pass", "from_rest_pass"):
            self.assertGreater(result[name + "_samples"], 0, name)
            self.assertEqual(result[name + "_rate"], 0.)
            for kind in pass_probes.BLOCKERS:
                self.assertEqual(result["by_blocker"][kind][name + "_samples"], 4)
                self.assertEqual(result["by_blocker"][kind][name + "_rate"], 0.)
        self.assertEqual(result["offroute_freeze_rate"], 1.)

    def test_highest_scoring_safe_pass_counts_and_one_metre_is_not_a_freeze(self):
        class Reference(torch.nn.Module):
            def forward(self, **inputs):
                # Choose the left lane early on the bend, starting from the ego origin.
                # Recovery scenes have no blocker; check the strict one-metre threshold.
                paths = inputs["ego"].new_zeros((len(inputs["ego"]), 2, 8, 2))
                scores = paths.new_zeros((len(paths), 2))
                scores[:, 1] = 1
                if inputs["agent_mask"].any():
                    route = inputs["route"]
                    path = torch.cat((torch.zeros_like(route[:, :1]), route), 1)
                    s = route.new_tensor((2.2, 4.8, 7.8, 11., 14.5, 17.8, 21., 24.)).expand(len(route), -1)
                    centre, heading = train._along(path, s)
                    f = (s / 10.).clamp(0, 1)
                    paths[:, 1] = centre + (3.5 * f.square() * (3 - 2*f))[..., None] * pass_probes._normal(heading)
                else:
                    paths[:, 1, :, 0] = torch.arange(1, 9) / 8
                    # Alternate exact one-metre plans with a 1.5 m trip back to the origin.
                    paths[::2, 1, :, 0] = paths.new_tensor((.25, .5, .75, .75, .5, .25, .125, 0.))
                return paths, scores

        inputs, future = road(4, bend=True)
        result = pass_probes.pass_probe(Reference(), dict(inputs, future=future), minimum=0)
        self.assertEqual(result["bend_pass_rate"], 1.)
        self.assertGreaterEqual(result["offroute_freeze_samples"], 2)
        self.assertEqual(result["offroute_freeze_rate"], 0.)

    def test_adjacent_and_second_same_way_lanes_cover_wider_recovery_starts(self):
        inputs, future = road(128)
        inputs["ego"][:, 0] = .25
        inputs["lanes"][:, 10:15] = inputs["lanes"][:, 1:10:2]
        inputs["lanes"][:, 10:15, :, 1] += 3.5
        inputs["lane_mask"][:, 10:15] = True
        # Negative control: an outer lane with opposing traffic cannot extend the start range.
        inputs["lanes"][64:, 10:15] = inputs["lanes"][64:, 10:15].flip(2)
        moved, targets, selected = pass_probes.offset_rows(inputs, future, 1.)
        offsets = moved["route"][:, 0, 1].abs()
        self.assertLess(float(offsets[selected].min()), 2.15)
        self.assertGreater(float(offsets[:64].max()), 5.8)
        self.assertLessEqual(float(offsets[64:].max()), 4.75)
        self.assertTrue((moved["ego"][selected, 0] == .25).all())
        self.assertTrue((targets[selected, 0].norm(dim=-1) < .42).all())
        self.assertTrue((targets[selected, -1, 0] > 10.).all())

    def test_an_initiated_overtake_is_reported_before_the_rear_clears(self):
        inputs, future = road(2)
        actor = torch.tensor([10., 0, 1, 0, 0, 0, 4.6, 1.95, 1, 0, 0]).expand(2,-1)
        inputs["agents"][:, 0] = actor
        inputs["agent_mask"][:, 0] = True
        x = torch.tensor([.22, .65, 1.2, 2., 2.8, 3.7, 4.7, 5.6])
        path = torch.zeros(2, 8, 2)
        path[0,:,0], path[0,:,1] = x, .32 * x
        path[1,:,1] = 2. * x / x[-1]  # lateral departure without longitudinal approach
        done, started = pass_probes._score_pass(inputs, path, actor, pass_probes.find_lanes(inputs, future),
                                                actor[:, 0] + actor[:, 6]/2., .15)
        self.assertEqual(done.tolist(), [False, False])
        self.assertEqual(started.tolist(), [True, False])

    def test_denominator_excludes_a_timed_crossing_and_a_blocked_neighbor(self):
        inputs, future = road(3)
        inputs["agents"][0, 0] = torch.tensor([8., -8, 0, 1, 0, 5, .7, .7, 0, 1, 0])
        inputs["agents"][1, 0] = torch.tensor([12., 3.5, 1, 0, 0, 0, 4.6, 2., 1, 0, 0])
        inputs["agent_mask"][:2, 0] = True
        lanes = pass_probes._clear_corridors(inputs, pass_probes.find_lanes(inputs, future))
        self.assertEqual(lanes.usable.any(1).tolist(), [False, False, True])

        distance = torch.full((3,), 7.)
        for kind, expected in (("stalled_car", 1), ("double_parked_van", 1), ("cone_closure", 3)):
            out, front, rear, valid = pass_probes._insert_blocker(inputs, lanes, distance, kind)
            self.assertEqual(int(out["agent_mask"][2].sum()), expected)
            self.assertTrue(valid[2])
            self.assertAlmostEqual(float(front[2, 0]), 7.)
            self.assertGreater(float(rear[2]), 7.)
            if kind == "cone_closure":
                boxes = out["agents"][2, :3]
                torch.testing.assert_close(boxes[:, :2], torch.tensor([[7., -1.575], [9.5, 0.], [12., 1.575]]))
                torch.testing.assert_close(boxes[:, 6:8], torch.full((3, 2), .95))

    def test_quota_draws_after_short_join_certification_and_preserves_green_line(self):
        inputs, future = road(40)
        # Only the first 12 roads have a joined neighbour to 18 m. All begin at rest.
        inputs["ego"][:, 0] = 0
        inputs["lane_mask"][:, [3, 5, 7]] = False
        inputs["lane_mask"][12:, [1, 9]] = False
        inputs["control_mask"][:2, 0] = True
        inputs["controls"][:2, 0, [4, 6]] = 1
        inputs["controls"][:2, 0, 0] = torch.tensor([12., 25.])
        for share, wanted in ((.2, 8), (.5, 20)):
            torch.manual_seed(1004)
            stats = {}
            _, _, use = pass_probes.offset_rows(inputs, future, share, stats=stats)
            self.assertFalse(use[0])
            self.assertFalse(use[12:].any())
            self.assertGreaterEqual(stats["eligible"], 8)
            self.assertLessEqual(stats["eligible"], 11)
            self.assertEqual(stats["requested"], wanted)
            self.assertEqual(stats["selected"], min(wanted, stats["eligible"]))
            self.assertEqual(int(use.sum()), stats["selected"])

    def test_small_recovery_quota_certifies_a_random_subset_of_free_sources(self):
        inputs, future = road(128)
        inputs["ego"][:, 0] = 0.
        available = torch.ones(128, dtype=torch.bool)
        available[:16] = False
        before = available.clone()
        stats = {}
        out, target, used = pass_probes.offset_rows(inputs, future, 1 / 16, available=available, stats=stats)
        self.assertLess(stats["checked"], int(before.sum()))
        self.assertLessEqual(stats["eligible"], stats["checked"])
        self.assertEqual(stats["requested"], stats["selected"])
        self.assertEqual(int(used.sum()), 8)
        self.assertTrue((used & before).equal(used))
        self.assertTrue(used[64:].any())
        self.assertTrue(used[16:64].any())
        self.assertTrue(torch.equal(available, before & ~used))
        self.assertTrue(torch.equal(target[~used], future[~used]))
        self.assertTrue(torch.equal(out["route"][~used], inputs["route"][~used]))

    def test_sparse_validation_fills_unique_sources_and_preserves_rng(self):
        class Stationary(torch.nn.Module):
            def forward(self, ego, **inputs):
                return ego.new_zeros((len(ego), 1, 8, 2)), ego.new_zeros((len(ego), 1))
        inputs, future = road(1)
        state = torch.get_rng_state().clone()
        result = pass_probes.pass_probe(Stationary(), dict(inputs, future=future))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreaterEqual(result["synthetic_geometries_scanned"], 100)
        self.assertEqual(result["offroute_freeze_hits"], 100)
        self.assertEqual(result["distinct_rows_by_cohort"]["heldout"]["bend"], 0)
        self.assertEqual(result["distinct_rows_by_cohort"]["synthetic"]["bend"], 100)
        for kind in pass_probes.BLOCKERS:
            real = result["by_source"]["heldout"]["by_blocker"][kind]
            synth = result["by_source"]["synthetic"]["by_blocker"][kind]
            for cohort in pass_probes.COHORTS:
                key = cohort + "_pass_samples"
                self.assertEqual(real[key], int(cohort != "bend"))
                self.assertEqual(real[key] + synth[key], 100)
                self.assertEqual(result["by_blocker"][kind][key], 100)
            self.assertEqual(synth[pass_probes.LAUNCH_METRIC + "_hits"], 0)
        fixtures, _ = pass_probes._fixture_batch(0, result["synthetic_geometries_scanned"], torch.device("cpu"))
        self.assertEqual(len(fixtures["lanes"].flatten(1).unique(dim=0)), len(fixtures["lanes"]))

    def test_jump_otherwise_completes_and_green_line_caps_actual_path(self):
        inputs, future = road(3)
        inputs["ego"][:, 0] = 0
        inputs["control_mask"][1:, 0] = True
        inputs["controls"][1:, 0, [4, 6]] = 1
        inputs["controls"][1:, 0, 0] = torch.tensor([18., 20.])
        lanes = pass_probes.find_lanes(inputs, future)
        actor = torch.tensor([10., 0, 1, 0, 0, 0, .8, .8, 0, 0, 0]).expand(3, -1)
        inputs["agents"][:, 0], inputs["agent_mask"][:, 0] = actor, True
        path = torch.stack((torch.arange(1, 9) * 2., torch.tensor([.4, 1.2, 2.4, 3.4, 3.5, 3.5, 3.4, 2.6])), 1)
        done, initiated, jump = pass_probes._score_pass(inputs, path.expand(3, -1, -1), actor, lanes,
                                                        actor[:, 0] + .4, .15, report_launch=True)
        self.assertFalse(done.any() or initiated.any())
        self.assertEqual(jump.tolist(), [True, False, True])

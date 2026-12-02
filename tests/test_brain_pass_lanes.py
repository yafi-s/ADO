import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tests.test_brain_train import passing_road


@unittest.skipIf(torch is None, "PyTorch is only installed where training runs")
class PassLanes(unittest.TestCase):
    def test_both_sides_preserve_direction_distance_and_recorded_actors(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        inputs["lanes"][:, 8:12] = inputs["lanes"][:, 1:8:2].flip(dims=(2,))
        inputs["lanes"][:, 8:12, :, 1] = -4.2
        inputs["lane_mask"][:, 8:12] = True
        inputs["agents"][:, :2, :2] = torch.tensor([[8.0, 3.5], [15.0, 0.0]])
        inputs["agent_mask"][:, :2] = True
        corridors = find_lanes(inputs, future)
        self.assertTrue(corridors.usable.all())
        self.assertEqual(corridors.same_way.tolist(), [[True, False]] * 2)
        torch.testing.assert_close(corridors.offsets[:, :, 10], torch.tensor([[3.5, -4.2]] * 2))
        torch.testing.assert_close(corridors.stations, torch.arange(0.0, 41.0, 2.0))
        inputs["lanes"][0, :8:2] = inputs["lanes"][0, :8:2].flip(dims=(1,))
        reversed_home = find_lanes(inputs, future)
        self.assertEqual(reversed_home.eligible.tolist(), [False, True])
        self.assertFalse(reversed_home.usable[0].any())

    def test_follows_both_bend_and_measured_change_in_lane_separation(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        for field in (inputs["route"], inputs["lanes"], future):
            station, lateral = field[..., 0].clone(), field[..., 1].clone()
            # A modest widening over 40 metres on a curve of radius 48 metres.
            lateral += torch.where(lateral > 0, 0.018 * station, 0.0)
            angle = station / 48.0
            field[..., 0] = (48.0 - lateral) * angle.sin()
            field[..., 1] = 48.0 - (48.0 - lateral) * angle.cos()
        corridors = find_lanes(inputs, future)
        self.assertTrue(corridors.usable[:, 0].all())
        self.assertFalse(corridors.usable[:, 1].any())
        expected = 3.5 + 0.018 * corridors.stations
        torch.testing.assert_close(corridors.offsets[0, 0], expected, rtol=0, atol=0.06)

    def test_gaps_junctions_discontinuous_joins_controls_and_route_end(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(10)
        inputs["lane_mask"][0, 1::2] = False
        inputs["lane_mask"][1, 3] = False
        inputs["lanes"][2, 3, :, 1] += 0.65  # adjacent pieces jump sideways at the same route station
        inputs["lanes"][3, 8, :, 0] = 15.0
        inputs["lanes"][3, 8, :, 1] = 2.0 * torch.arange(10) - 8.0
        inputs["lane_mask"][3, 8] = True
        inputs["lanes"][4, 8, :, 0] = 10.0 + 2.0 * torch.arange(10)
        inputs["lanes"][4, 8, :, 1] = 0.18 * torch.arange(10)  # shallow branch
        inputs["lane_mask"][4, 8] = True
        for row, channel in ((5, 2), (6, 3), (7, 5)):
            inputs["control_mask"][row, 0] = True
            inputs["controls"][row, 0, [0, channel, 6]] = torch.tensor([44.0, 1.0, 1.0])
        inputs["lane_mask"][8, 2] = False  # an extrapolated route without the home-lane pieces
        inputs["route"][9, 9:] = inputs["route"][9, 8]
        result = find_lanes(inputs, future)
        self.assertFalse(result.usable.any())
        self.assertTrue(result.eligible[:3].all(), "the home lane remains continuous")
        self.assertFalse(result.eligible[3:].any())
        self.assertEqual(result.single_lane.tolist(), [True] + [False] * 9)
        self.assertEqual(result.ordinary_road.tolist(), [True] * 3 + [False] * 2 + [True] * 3 + [False] * 2)

    def test_room_donation_keeps_real_actors_and_never_draws_a_missing_lane(self):
        from ado.brain.pass_lanes import find_lanes, make_passable

        inputs, future = passing_road(100)
        inputs["lane_mask"][:20, 1::2] = False
        inputs["agent_mask"][:, :2] = True
        inputs["agents"][:, :2, :2] = torch.tensor([[15.0, 0.0], [20.0, 3.5]])
        torch.manual_seed(5)
        out, changed = make_passable(inputs, future, 1.0, corridors=find_lanes(inputs, future))
        self.assertFalse(changed[:20].any())
        self.assertTrue(changed[20:].any())
        self.assertTrue((out["ego"][changed, 0] == 0).all())
        for field in inputs:
            if field != "ego":
                torch.testing.assert_close(out[field], inputs[field], atol=0, rtol=0)
        torch.testing.assert_close(out["ego"][~changed], inputs["ego"][~changed], atol=0, rtol=0)
        self.assertTrue((inputs["ego"][:, 0] == 10.0).all())

    def test_shallow_outer_fork_prevents_passing_on_either_side(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        inputs["lanes"][:, 8:12] = inputs["lanes"][:, 1:8:2]
        inputs["lanes"][:, 8:12, :, 1] = -3.5
        inputs["lane_mask"][:, 8:12] = True
        inputs["lanes"][0, 12, :, 0] = 18 + 2.0 * torch.arange(10)
        inputs["lanes"][0, 12, :, 1] = 3.5 + 0.13 * torch.arange(10)
        inputs["lane_mask"][0, 12] = True
        result = find_lanes(inputs, future)
        self.assertEqual(result.eligible.tolist(), [False, True])
        self.assertEqual(result.usable.tolist(), [[False, False], [True, True]])
        self.assertFalse(result.single_lane.any())
        self.assertFalse(result.ordinary_road[0])

    def test_already_passing_logged_future_is_eligible_from_an_on_lane_start(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        future[:, 2:, 1] = 3.5
        inputs["lanes"][1, 0::2, :, 1] += 1.5  # no mapped home lane beneath the ego
        result = find_lanes(inputs, future)
        self.assertEqual(result.eligible.tolist(), [True, False])

    def test_shared_piece_endpoint_at_either_coverage_boundary(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        inputs["lanes"][:, 8:10] = inputs["lanes"][:, :2]
        inputs["lanes"][:, 8:10, :, 0] -= 18.0
        inputs["lane_mask"][:, 8:10] = True
        inputs["lanes"][1, :, :, 0] += 4.0  # the next piece now starts at the 40 m boundary
        result = find_lanes(inputs, future)
        self.assertTrue(result.usable[:, 0].all())

    def test_extended_span_certifies_map_continuity_and_controls_to_rejoin(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(3)
        inputs["lane_mask"][0, 7] = False  # neighbour ends at 54 m
        inputs["controls"][1, 0, [0, 2, 6]] = torch.tensor([54.0, 1.0, 1.0])
        inputs["control_mask"][1, 0] = True
        self.assertTrue(find_lanes(inputs, future).usable[:, 0].all())
        result = find_lanes(inputs, future, span=56.0)
        self.assertEqual(result.usable[:, 0].tolist(), [False, False, True])
        torch.testing.assert_close(result.stations, torch.arange(0.0, 57.0, 2.0))
        self.assertEqual(result.offsets.shape, (3, 2, 29))

    def test_stop_controls_veto_both_lanes_and_nearest_on_route_green_caps_return(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(7)
        # Red, yellow, green, stop sign, off-route green, distant green, masked green.
        inputs["control_mask"][:6, 0] = True
        inputs["controls"][:, 0, 0] = 43.0
        inputs["controls"][:, 0, 6] = 1.0
        inputs["controls"][torch.arange(7), 0, [2, 3, 4, 5, 4, 4, 4]] = 1.0
        inputs["controls"][4, 0, [1, 6]] = torch.tensor([8.0, 0.0])
        inputs["controls"][5, 0, 0] = 55.0
        inputs["controls"][2, 1, [0, 4, 6]] = torch.tensor([39., 1., 1.])
        inputs["control_mask"][2, 1] = True
        short = find_lanes(inputs, future)
        long = find_lanes(inputs, future, span=56.0)
        for result in (short, long):
            self.assertEqual(result.eligible.tolist(), [False, False, True, False, True, True, True])
            self.assertEqual(result.usable[:, 0].tolist(), result.eligible.tolist())
            self.assertEqual(result.green_at.tolist(), [np.inf, np.inf, 39., np.inf, np.inf, 55., np.inf])
            self.assertEqual(result.stop_at[:, 0].tolist(), [43., np.inf, np.inf, 43., np.inf, np.inf, np.inf])
            self.assertTrue(result.ordinary_road.all())
            self.assertFalse(result.single_lane.any())

    def test_overlapping_packed_fragments_form_one_chain_only_on_the_same_lane(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(5)
        # The neighbour has no non-overlapping path across the admission span.
        inputs["lanes"][:, [1, 3, 5, 7], :, 0] -= torch.tensor([0., 7., 13., 19.])[:, None]
        inputs["lanes"][:, 8:10] = inputs["lanes"][:, :2]
        inputs["lanes"][:, 8:10, :, 0] += 3.25  # different start station and sampling phase
        inputs["lanes"][:, 8:10, :, 1] += .035
        inputs["lane_mask"][:, 8:10] = True
        inputs["lanes"][1, 9, :, 1] += .26  # distinct parallel trace
        inputs["lanes"][2, 9] = inputs["lanes"][2, 9].flip((0,))
        inputs["lanes"][3, 9, :, 1] += torch.linspace(0, 1.2, 10)  # fork through outer band
        inputs["lanes"][4, 3:, :, 0] += 22.
        inputs["lane_mask"][4, 8:10] = False
        for fallback in (False, True):
            result = find_lanes(inputs, future, fallback=fallback)
            self.assertEqual(result.usable[:, 0].tolist(), [True, False, False, False, False])
            self.assertTrue(result.same_way[0, 0])
            self.assertFalse(result.eligible[3])

    def test_fallback_traces_coarse_neighbour_and_abstains_on_partial_evidence(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(7)
        inputs["lanes"][:, 1::2, :, 0] *= 2  # four-metre spacing, beyond strict segment length
        inputs["lane_mask"][1, 3] = False
        inputs["lane_mask"][2, 1::2] = False
        inputs["lanes"][3, 8, :, 0] = 14.
        inputs["lanes"][3, 8, :, 1] = 2 * torch.arange(10) - 8.
        inputs["lane_mask"][3, 8] = True
        for row, channel in ((4, 2), (5, 4)):
            inputs["controls"][row, 0, [0, channel, 6]] = torch.tensor([44., 1., 1.])
            inputs["control_mask"][row, 0] = True
        inputs["lane_mask"][6] = False
        self.assertFalse(find_lanes(inputs, future).usable.any())
        traced = find_lanes(inputs, future, fallback=True)
        self.assertEqual(traced.usable[:, 0].tolist(), [True, False, False, False, False, False, False])
        self.assertEqual(traced.ambiguous.tolist(), [False, True, False, True, False, True, True])
        self.assertEqual(traced.single_lane.tolist(), [False, False, True, False, False, False, False])
        self.assertTrue(traced.same_way[0, 0])
        torch.testing.assert_close(traced.offsets[0, 0], torch.full_like(traced.stations, 3.5))

    def test_unknown_home_or_route_withholds_stop_even_if_a_control_or_junction_is_measured(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(13)
        inputs["lane_mask"][:, 1::2] = False   # measured single lane
        inputs["lane_mask"][1, :8:2] = False   # map wholly missing
        inputs["lane_mask"][2, 2] = False      # missing middle of the home lane
        inputs["route"][3, 6:] = inputs["route"][3, 5]  # route truncation
        inputs["route"][4, 4:, 0] += 8.        # unmeasured station jump
        inputs["lane_mask"][5, 1:8:2] = True
        inputs["lanes"][5, 1:8:2] = inputs["lanes"][5, 1:8:2].flip((1,))  # opposing only
        inputs["lane_mask"][6, 1] = True
        inputs["lanes"][6, 1, 2:] = inputs["lanes"][6, 1, 1]  # two-metre same-way fragment
        for row, channel in ((7, 2), (8, 3), (9, 4), (10, 5)):
            inputs["lane_mask"][row] = False
            inputs["control_mask"][row, 0] = True
            inputs["controls"][row, 0, [0, channel, 6]] = torch.tensor([40., 1., 1.])
        inputs["lane_mask"][11, 2] = False
        inputs["lane_mask"][11, 8] = True
        inputs["lanes"][11, 8, :, 0] = 13.
        inputs["lanes"][11, 8, :, 1] = 2 * torch.arange(10) - 8.  # actual crossing
        inputs["route"][12] = 0.
        result = find_lanes(inputs, future, fallback=True)
        self.assertEqual(result.ambiguous.tolist(), [False, True, True, True, True, False,
                                                     True, True, True, True, True, True, True])
        self.assertEqual(result.single_lane.tolist(), [True] + [False] * 12)
        self.assertFalse(torch.isfinite(result.stop_at).any())
        self.assertFalse(result.same_way.any())
        self.assertTrue(result.usable[5, 0])

    def test_sharp_turn_saturated_map_and_singleton_neighbour_do_not_prove_a_dead_end(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(5)
        inputs["lane_mask"][:, 1::2] = False
        for field in (inputs["route"], inputs["lanes"]):
            x, y = field[0, ..., 0].clone(), field[0, ..., 1].clone()
            field[0, ..., 0] = (26. - y) * (x / 26.).sin()
            field[0, ..., 1] = 26. - (26. - y) * (x / 26.).cos()
        inputs["lanes"][1, 8:] = inputs["lanes"][1, :1]
        inputs["lanes"][1, 1:8:2] = inputs["lanes"][1, :8:2]
        inputs["lane_mask"][1] = True
        inputs["lanes"][2, 1, :, 0] = 15.
        inputs["lane_mask"][2, 1] = True
        # A red line for a parallel lane is not a physical route stop, even
        # if stale auxiliary metadata still calls it on-route.
        inputs["controls"][3, 0, [0, 1, 2, 6]] = torch.tensor([15., 2.5, 1., 1.])
        inputs["control_mask"][3, 0] = True
        result = find_lanes(inputs, future, fallback=True)
        self.assertEqual(result.ordinary_road.tolist(), [False, True, True, True, True])
        self.assertEqual(result.single_lane.tolist(), [False, False, False, False, True])
        self.assertFalse(torch.isfinite(result.stop_at).any())
        # Editing a subset must use exactly the result of certifying its new
        # geometry while preserving the other rows and the admission policy.
        index = torch.tensor([0, 2])
        modified = result.with_rows(index, result.select(torch.tensor([3, 4])))
        self.assertEqual(modified.single_lane.tolist(), [False, False, True, False, True])

    def test_nearest_piece_cutoff_can_prove_coverage_on_a_full_single_lane_map(self):
        from ado.brain.pass_lanes import find_lanes

        inputs, future = passing_road(2)
        maps = inputs["lanes"]
        # Both rows have complete observed home geometry. In the first row
        # the furthest admitted piece starts outside the whole manoeuvre.
        # In the second, the nearest-48 clip falls inside it.
        maps[:, 1:8:2] = maps[:, :8:2].clone()
        maps[:, 8:] = maps[:, :1].clone()
        maps[0, 8:, :, 0] += 60.
        maps[0, 8:, :, 1] = 14.
        maps[1, 8:, :, 0] += 12.
        maps[1, 8:, :, 1] = 14.
        # Keep the home chain to 40 m, without an unintended 54 m cutoff.
        maps[1, 6:8] = maps[1, 2:4]
        for row in maps:
            row.copy_(row[row.norm(dim=-1).amin(1).argsort(stable=True)])
        inputs["lane_mask"][:] = True
        result = find_lanes(inputs, future, fallback=True)
        self.assertTrue(result.ordinary_road.all())
        self.assertEqual(result.single_lane.tolist(), [True, False])

    def test_extended_return_preserves_fallback_policy_and_control_veto(self):
        from ado.brain.pass_lanes import find_lanes
        from ado.brain.pass_targets import _extend_lanes

        inputs, future = passing_road(2)
        inputs["lanes"][:, 5, :, 0] = torch.tensor([36., 38., 40., 42., 44., 46., 50., 54., 58., 62.])
        inputs["lane_mask"][:, 7] = False
        inputs["control_mask"][1, 0] = True
        inputs["controls"][1, 0, [0, 2, 6]] = torch.tensor([51., 1., 1.])
        for fallback, expected in ((False, [40., 40.]), (True, [56., 40.])):
            lanes = find_lanes(inputs, future, fallback=fallback).select(slice(None))
            self.assertTrue(lanes.usable[:, 0].all())
            _, coverage = _extend_lanes(inputs, future, lanes, torch.tensor([53., 53.]), lanes.usable[:, 0])
            self.assertEqual(coverage[:, 0].tolist(), expected)


class PassMapUnion(unittest.TestCase):
    def test_partial_curved_overlays_union_but_forks_opposite_and_gaps_survive(self):
        from ado.brain import scene

        def line(stations, offset=0.):
            angle = np.asarray(stations) / 75.
            return np.column_stack(((75. - offset) * np.sin(angle), 75. - (75. - offset) * np.cos(angle)))

        first = line(np.arange(0., 31., 2.))
        second = line(np.arange(11.5, 49., 2.))
        nested = line(np.arange(5., 12.))
        outer = line(np.arange(0., 31., 2.), .65)
        fork = line(np.arange(4., 23., 2.), np.sin(np.linspace(0., np.pi, 10)) * .85)
        disjoint = line(np.arange(51., 70., 2.))
        for order in ((first, second, nested), (nested, second, first)):
            lines = [*order, outer, fork, first[::-1], disjoint]
            mapped = {i: (points, ()) for i, points in enumerate(lines)}
            merged = scene.lane_pieces(mapped, pass_v2=True)
            self.assertLess(len(merged), len(scene.lane_pieces(mapped)))
            joined = scene._union_lanes(lines)
            self.assertEqual(len(joined), 5)
            self.assertTrue(any(np.allclose(l[0], first[0]) and np.allclose(l[-1], second[-1]) for l in joined))
            for keep in (outer, fork, first[::-1], disjoint):
                self.assertTrue(any(np.array_equal(l, keep) for l in joined))

    def test_union_recovers_neighbour_before_48_slot_clip(self):
        from ado.brain import scene

        x = np.arange(10) * 2.
        home = np.column_stack((x, x * 0.))
        lanes = {i: (home, ()) for i in range(55)}
        lanes[55] = (home + [0., 3.5], ())
        frame = scene.Frame(0., 0., 0.)
        packed, mask = scene.pack_lanes(scene.lane_pieces(lanes), frame)
        self.assertEqual(mask.sum(), 48)
        self.assertTrue((packed[mask, :, 1] == 0.).all())
        packed, mask = scene.pack_lanes(scene.lane_pieces(lanes, pass_v2=True), frame)
        self.assertEqual(mask.sum(), 2)
        self.assertEqual(packed.shape, scene.ARRAYS["lanes"][0])
        self.assertEqual(set(packed[mask, 0, 1]), {0., 3.5})

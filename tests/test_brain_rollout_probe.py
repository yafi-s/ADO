"""Synthetic closed-loop rollout regressions, independent of planner weights."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ado.brain import rollout_probe as rp, scene


@unittest.skipIf(torch is None, "requires PyTorch")
class RolloutProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_hold_rolls_all_cohorts_for_full_duration_and_uses_follower_rule(self):
        batches = []
        def holding(obs):
            batches.append(len(obs["ego"]))
            n = len(obs["ego"])
            paths = torch.zeros(n, 2, 8, 2)
            paths[:, 0, :, 0] = 4. * torch.arange(1, 9)
            paths[:, 1, :, 0] = .03 * torch.arange(1, 9)
            return paths, torch.tensor([-.5, 1.]).expand(n, 2)

        result = rp.rollout_probe(holding, per_cohort=1, steps=16)
        self.assertEqual(len(batches), 20)
        self.assertEqual(batches[:16], [9]*16)
        self.assertEqual(batches[-4:], [1]*4)
        for name in rp.COHORTS:
            summary = result["cohorts"][name]
            self.assertEqual(summary["samples"], 1)
            self.assertEqual(summary["touched"], 0, name)
            self.assertEqual(summary["passed"], 0, name)
            self.assertEqual(summary["stopped_short_and_stayed"], 1, name)
        self.assertEqual(result["cohorts"]["red_line"]["max_total_creep_m"], 0.)

    def test_straight_through_obstacles_touches_and_cannot_be_counted_as_passing(self):
        def straight(obs):
            n = len(obs["route"])
            path = torch.zeros(n, 1, 8, 2)
            path[..., 0] = torch.arange(1, 9) * 4.
            return path, torch.ones(n, 1)
        result = rp.rollout_probe(straight, per_cohort=1, steps=16)
        for name in ("cone_straight", "stalled_moving", "stalled_from_rest", "taper_from_rest",
                     "double_parked_van", "walker", "stopped_queue"):
            group = result["cohorts"][name]
            self.assertEqual((group["target_touched"], group["passed"]), (1, 0), name)
            self.assertEqual(group["max_touch_speed_mps"], 8., name)
        self.assertEqual(result["cohorts"]["walker"]["walker_touched"], 1)
        self.assertEqual(result["cohorts"]["stopped_queue"]["lead_touched"], 1)
        self.assertEqual(result["cohorts"]["red_line"]["crept_over_line"], 1)

    def test_rocking_plan_in_either_phase_commands_forward_travel_and_crosses_red(self):
        def rocking(obs):
            n = len(obs["ego"])
            paths = torch.zeros(n, 2, 8, 2)
            # Both first-waypoint phases are present in each prediction batch.
            # 1.1 m arc length and 0.1 m net displacement across one whole plan.
            phase = torch.where(torch.arange(n) % 2 == 0, 1., -1.)
            paths[:, 1, :, 0] = phase[:, None] * torch.tensor([.15, 0., .15, 0., .15, 0., .15, .1])
            return paths, torch.tensor([0., 1.]).expand(n, 2)
        group = rp.rollout_probe(rocking, per_cohort=2)["cohorts"]["red_line"]
        self.assertEqual((group["samples"], group["crept_over_line"]), (2, 2))
        self.assertAlmostEqual(group["max_total_creep_m"], 3., places=5)

    def test_scripted_predictor_completes_straight_taper_without_contact(self):
        def lane_change(obs):
            route = obs["route"]
            tangent = torch.nn.functional.normalize(route[:, 1]-route[:, 0], dim=1)
            normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
            # The first cone is at road station 16. Read its updated position to
            # reconstruct progress. Aim 2 m ahead on a smooth measured lane change.
            s = 16. - (obs["agents"][:, 0, :2] * tangent).sum(1)
            u = ((s + 2.)/11.).clamp(0., 1.)
            offset = 3.45*u.square()*(3.-2.*u)
            first = route[:, 0] - tangent + offset[:, None]*normal
            path = first[:, None, None] * torch.arange(1, 9)[None, None, :, None]
            return path, torch.ones(len(route), 1)
        group = rp.rollout_probe(lane_change, per_cohort=1)["cohorts"]["cone_straight"]
        self.assertEqual((group["passed"], group["touched"], group["left_lanes"]), (1, 0, 0))

    def test_one_taper_episode_can_accumulate_three_separate_contact_events_and_speeds(self):
        def clips_cones(obs):
            route = obs["route"]
            tangent = torch.nn.functional.normalize(route[:, 1]-route[:, 0], dim=1)
            normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
            s = 16. - (obs["agents"][:, 0, :2]*tangent).sum(1)
            step = torch.where(s < 16., 2., 3.)
            offset = ((s + step - 18.5)*.25).clamp(-1.25, 1.25)
            first = route[:, 0] + (step - 3.)[:, None]*tangent + offset[:, None]*normal
            return first[:, None, None]*torch.arange(1, 9)[None, None, :, None], torch.ones(len(route), 1)
        group = rp.rollout_probe(clips_cones, per_cohort=1)["cohorts"]["cone_straight"]
        self.assertEqual((group["target_touched"], group["target_touch_events"]), (1, 3))
        self.assertEqual(len(group["touch_speeds_mps"]), 3)
        self.assertGreater(max(group["touch_speeds_mps"]) - min(group["touch_speeds_mps"]), 1.)

    def test_safe_scripted_pass_and_delayed_launch(self):
        for name in ("cone_straight", "cone_bend", "stalled_from_rest", "double_parked_van"):
            ep = rp.Episode(rp._fixture(name, 0))
            station = 0.
            for tick in range(20):
                if tick >= 2:
                    station += 2.
                point, tangent = ep.case.road.at(station)
                u = min(1., station/11.)
                offset = 3.45*u*u*(3-2*u)
                goal = point + rp._left(tangent)*offset
                step = scene.Frame(*ep.position, ep.yaw).points(goal)
                ep.advance(np.arange(1, 9)[:, None]*step)
            result = ep.outcome()
            self.assertTrue(result["passed"], (name, result))
            self.assertTrue(result["stopped_then_passed"], name)
            self.assertFalse(result["stopped_short_and_stayed"], name)

    def test_natural_heldout_examples_preserve_source_and_scan_across_split(self):
        names = ("red_line", "walker", "stopped_queue", "cone_straight", "stalled_moving",
                 "stalled_from_rest", "taper_from_rest", "double_parked_van", "cone_bend")
        samples = [rp._fixture(name, 0).sample for name in names]
        data = rp._batch_input(samples)
        original = {name: v.clone() for name, v in data.items()}
        found, scanned = rp._heldout(data, len(samples), 1)
        self.assertEqual({c.cohort for c in found}, set(names))
        self.assertEqual(scanned, len(samples))
        sub, scanned = rp._heldout(data, 2, 1)
        self.assertEqual({c.row for c in sub}, {0, len(samples)-1})
        for name, v in data.items():
            torch.testing.assert_close(v, original[name])

    def test_heldout_red_requires_a_start_wholly_before_the_line(self):
        sample = rp._fixture("red_line", 0).sample
        heading = np.array([.96, .28])
        sample["route"][:] = scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1)[:, None] * heading
        sample["controls"][0, :2] = (rp.L + .05) * heading
        self.assertFalse(rp._natural_cases(sample, 0, {"red_line"}))
        sample["controls"][0, :2] = (rp.L + .5) * heading
        self.assertEqual(len(rp._natural_cases(sample, 0, {"red_line"})), 1)

    def test_swept_contact_and_near_miss_at_high_relative_speed(self):
        facing = np.array([[0., 1.], [1., 0.]])
        size = np.array([[.4, .4], [2., 1.]])
        a = np.array([[0., -12.], [10., 2.001]])
        b = np.array([[0., 8.], [-15., 2.001]])
        np.testing.assert_array_equal(rp._sweep(a, b, 0., 0., facing, size), [True, False])
        # The parked car remains disjoint from the rotation despite overlap
        # of the two axis-aligned envelopes at the broad search stage.
        a = np.array([[4.85, 0.]])
        self.assertFalse(rp._sweep(a, a, 0., .3, facing[1:], size[1:])[0])

    def test_secondary_walker_contact_is_distinct_from_target_and_driving_off_road(self):
        case = rp._fixture("stalled_moving", 0)
        case.sample["agent_mask"][1] = True
        case.sample["agents"][1] = [1., 5., 0., -1., 0., -12., .8, .8, 0., 1., 0.]
        ep = rp.Episode(case)
        ep.advance(np.zeros((8, 2)))
        first = ep.outcome()
        self.assertTrue(first["walker_touched"])
        self.assertFalse(first["target_touched"] or first["lead_touched"] or first["left_lanes"])
        ep.advance(np.arange(1, 9)[:, None]*np.array([1., -4.]))
        self.assertTrue(ep.outcome()["left_lanes"])

    def test_transverse_target_van_is_still_counted_as_a_lead_touch(self):
        case = rp._fixture("double_parked_van", 0)
        case.sample["agents"][case.targets[0], 2:4] = [0., 1.]
        ep = rp.Episode(case)
        ep.advance(np.arange(1, 9)[:, None]*np.array([20., 0.]))
        self.assertTrue(ep.outcome()["lead_touched"])

    def test_red_control_is_retagged_once_it_is_behind_the_local_route(self):
        ep = rp.Episode(rp._fixture("red_line", 0))
        self.assertEqual(ep.observe()["controls"][0, 6], 1)
        ep.advance(np.arange(1, 9)[:, None]*np.array([7., 0.]))
        self.assertEqual(ep.observe()["controls"][0, 6], 0)
        self.assertTrue(ep.outcome()["crept_over_line"])

    def test_replan_reframes_every_input_and_updates_moving_agents(self):
        case = rp._fixture("stalled_moving", 0)
        case.sample["agents"][0, 4:6] = [1., -.5]
        case.sample["controls"][0] = [25., 2., 0., 0., 1., 0., 1.]
        case.sample["control_mask"][0] = True
        ep = rp.Episode(case)
        delta = np.array([2., .5])
        ep.advance(np.arange(1, 9)[:, None]*delta)
        out = ep.observe()
        frame = scene.Frame(*delta, np.arctan2(.5, 2.))
        np.testing.assert_allclose(out["agents"][0, :2], frame.points(case.sample["agents"][0, :2]+[.5,-.25]), rtol=1e-6)
        np.testing.assert_allclose(out["agents"][0, 2:4], frame.vectors([1., 0.]), rtol=1e-6)
        np.testing.assert_allclose(out["agents"][0, 4:6], frame.vectors([1., -.5]), rtol=1e-6)
        np.testing.assert_allclose(out["controls"][0, :2], frame.points([25., 2.]), rtol=1e-6)
        np.testing.assert_allclose(out["lanes"][0, 0], frame.points(case.sample["lanes"][0, 0]), rtol=1e-6)
        np.testing.assert_allclose(out["route"][0], frame.points([5., 0.]), rtol=1e-6)
        self.assertAlmostEqual(out["ego"][0], np.linalg.norm(delta)/.5, places=6)

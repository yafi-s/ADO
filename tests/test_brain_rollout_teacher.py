"""State-conditioned teacher regressions on measured synthetic lane geometry."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ado.brain import rollout_probe as probe, rollout_teacher as teacher, scene


@unittest.skipIf(torch is None, "requires PyTorch")
class RolloutTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_mid_pass_target_reanchors_to_measured_offset_yaw_speed_and_keeps_actors(self):
        episode = probe.Episode(probe._fixture("stalled_moving", 0))
        policy = teacher.RolloutTeacher()
        for _ in range(3):
            episode.advance(policy.label(episode).path)
        on_course = policy.label(episode)
        self.assertEqual(on_course.kind, "continuation")
        self.assertGreater(episode.position[1], 1.)
        episode.position[1] -= .3
        episode.yaw -= .07
        episode.speed -= .3
        observation = episode.observe()
        snapshot = {key: array.copy() for key, array in observation.items()}
        adjusted = policy.label(episode, observation)
        self.assertEqual(adjusted.kind, "continuation")
        self.assertGreater(adjusted.path[0, 1] - on_course.path[0, 1], .2)
        np.testing.assert_array_equal(
            observation["agents"][episode.active, :2],
            scene.Frame(*episode.position, episode.yaw).points(episode.centres).astype(np.float32))
        for key in snapshot:
            np.testing.assert_array_equal(snapshot[key], observation[key])
        for _ in range(13):
            episode.advance(policy.label(episode).path)
        self.assertTrue(episode.outcome()["passed"])

    def test_delayed_pullout_brakes_to_certified_launch_or_physical_stand(self):
        for cohort in ("cone_straight", "stalled_moving", "double_parked_van"):
            with self.subTest(cohort=cohort):
                episode = probe.Episode(probe._fixture(cohort, 0))
                policy = teacher.RolloutTeacher()
                policy.prepare(episode)
                straight = np.zeros((scene.FUTURE_STEPS, 2))
                straight[:, 0] = 2.5 * np.arange(1, scene.FUTURE_STEPS + 1)
                for _ in range(3):
                    episode.advance(straight)
                self.assertAlmostEqual(episode.position[0], 7.5)
                labels = []
                for _ in range(20):
                    label = policy.label(episode)
                    self.assertIsNotNone(label)
                    labels.append(label.kind)
                    episode.advance(label.path)
                self.assertEqual(labels[0], "brake")
                self.assertIn("stand", labels)
                self.assertFalse(episode.contacts)
                self.assertFalse(episode.left)
                if cohort == "cone_straight":
                    self.assertTrue(episode.outcome()["stopped_then_passed"])
                else:
                    self.assertTrue(episode.outcome()["stopped_short_and_stayed"])
                    self.assertEqual(episode.speed, 0.)

    def test_refused_fast_approach_rechecks_after_measured_stop(self):
        case = probe._fixture("cone_straight", 0)
        case.sample["ego"][0] = 12.
        case.sample["agents"][:3, 0] -= 4.
        episode = probe.Episode(case)
        policy = teacher.RolloutTeacher()
        hold = np.zeros((scene.FUTURE_STEPS, 2))
        self.assertIsNone(policy.label(episode))
        for _ in range(3):
            episode.advance(hold)
        self.assertEqual(episode.speed, 0.)
        self.assertAlmostEqual(episode.position[0], 9.)
        self.assertEqual(policy.label(episode).kind, "pass")

    def test_conflict_wait_releases_when_observed_vehicle_has_moved(self):
        case = probe._fixture("stalled_from_rest", 0)
        case.sample["agents"][1] = [-12., 3.45, 1., 0., 5., 0., 4.6, 2., 1., 0., 0.]
        case.sample["agent_mask"][1] = True
        episode = probe.Episode(case)
        policy = teacher.RolloutTeacher()
        kinds = []
        for _ in range(24):
            label = policy.label(episode)
            self.assertIsNotNone(label)
            kinds.append(label.kind)
            if label.kind == "wait":
                self.assertEqual(np.count_nonzero(label.path), 0)
            episode.advance(label.path)
        self.assertEqual(kinds[0], "wait")
        self.assertIn("pass", kinds)
        self.assertTrue(episode.outcome()["passed"])

    def test_actual_red_and_walker_stand_and_a_cleared_signal_releases(self):
        for cohort in ("walker", "red_line"):
            episode = probe.Episode(probe._fixture(cohort, 1))
            policy = teacher.RolloutTeacher()
            for _ in range(4):
                label = policy.label(episode)
                self.assertEqual(label.kind, "stand")
                self.assertEqual(np.count_nonzero(label.path), 0)
                episode.advance(label.path)
            self.assertEqual(episode.travel, 0.)
            if cohort == "red_line":
                episode.case.sample["controls"][0, 2] = 0.
                episode.case.sample["controls"][0, 4] = 1.
                label = policy.label(episode)
                self.assertEqual(label.kind, "cruise")
                self.assertGreater(probe.follower_step(label.path, episode.speed).distance, 0.)

    def test_newly_observed_red_interrupts_a_prepared_pass(self):
        case = probe._fixture("stalled_moving", 0)
        episode = probe.Episode(case)
        policy = teacher.RolloutTeacher()
        self.assertEqual(policy.label(episode).kind, "pass")
        case.sample["controls"][0] = [12., 0., 1., 0., 0., 0., 1.]
        case.sample["control_mask"][0] = True
        label = policy.label(episode)
        self.assertEqual(label.kind, "brake")
        self.assertLess(probe.follower_step(label.path, episode.speed).speed, episode.speed)
        for _ in range(10):
            episode.advance(policy.label(episode).path)
        self.assertEqual(episode.speed, 0.)
        self.assertLess(episode.position[0] + probe.L, 12.)

    def test_unknown_junction_and_impossible_braking_skip_without_rng_change(self):
        case = probe._fixture("stalled_moving", 0)
        index = case.sample["lane_mask"].sum()
        case.sample["lanes"][index] = np.column_stack((np.full(10, 13.), np.arange(-9, 10, 2)))
        case.sample["lane_mask"][index] = True
        episode = probe.Episode(case)
        red = probe.Episode(probe._fixture("red_line", 0))
        red.speed = 8.
        before = torch.get_rng_state().clone()
        labels = teacher.RolloutTeacher().label_batch([episode, red])
        self.assertEqual(labels, [None, None])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

"""Check which ordinary training placements are eligible as rollout starts."""
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class RolloutSources(unittest.TestCase):
    def test_collection_comparison_uses_the_selected_follower(self):
        from ado.brain import rollout_probe as probe
        from ado.brain.rollout_collection import RolloutCollector, _Start
        from ado.brain.rollout_buffer import RolloutReplayBuffer

        case = probe._fixture("red_line", 0, red_gap=.23, width=3.61)
        case.source = "train_random"
        visited = []
        def leap(obs):
            visited.append(float(obs["ego"][0, 0]))
            paths = torch.zeros((1, 1, 8, 2))
            paths[..., 0] = torch.arange(1, 9) * 6.
            return paths, torch.ones(1, 1)

        # Use the unblocked road so both policies receive a second observation.
        case.sample["control_mask"][:] = False
        case.line = -1
        for legacy, expected in ((False, 2.), (True, 12.)):
            visited.clear()
            collector = RolloutCollector(4, scenes=1, steps=2, legacy_dynamics=legacy)
            with patch.object(collector, "_starts", return_value=[_Start(case, "random")]):
                collector.collect(leap, RolloutReplayBuffer(4))
            self.assertEqual(visited, [0., expected])

    def test_pass_exit_tracks_a_crawling_training_lead(self):
        from ado.brain import rollout_probe as probe

        case = probe._fixture("stalled_moving", 0, speed=5., approach=9., width=3.6)
        case.sample["agents"][0, 4] = 2.
        ep = probe.Episode(case)
        ep.position[1] = 3.6   # Already travelling on the clear neighbouring lane.
        path = np.zeros((8, 2))
        path[:, 0] = 2.5 * np.arange(1, 9)
        for _ in range(6):
            ep.advance(path)
        self.assertGreater(ep.position[0] - probe.L, 9. + 2.3)
        self.assertFalse(ep.clear)
        for _ in range(5):
            ep.advance(path)
        self.assertTrue(ep.clear)
        self.assertFalse(ep.contacts or ep.left)

    def test_stored_precontact_advice_actually_clears_a_missed_taper(self):
        from ado.brain import rollout_probe as probe
        from ado.brain.rollout_collection import RolloutCollector, _Start
        from ado.brain.rollout_teacher import RolloutTeacher

        case = probe._fixture("cone_straight", 0, width=3.65, approach=12.2, speed=5.,
                              cone_lean=.42, cone_spacing=2.5)
        case.source = "train_random"
        straight = np.zeros((8, 2), dtype=np.float32)
        straight[:, 0] = 2.5 * np.arange(1, 9)

        def pupil(inputs):
            n = len(inputs["ego"])
            return torch.from_numpy(straight).expand(n, 1, 8, 2), torch.ones(n, 1)

        rows = []
        class Storage:
            def add(self, frame, future, **tags):
                rows.append((frame, future, tags))

        collector = RolloutCollector(84, scenes=1, steps=20)
        with patch.object(collector, "_starts", return_value=[_Start(case, "generated")]):
            event = collector.collect(pupil, Storage())
        self.assertEqual(event["first_contacts_by_cohort"], {"cone_straight": 1})

        # Follow the pupil for 1.5 s. This is the last recoverable half-second
        # frame before its front hits a cone about 0.87 s later.
        teacher, ep = RolloutTeacher(), probe.Episode(case)
        for _ in range(3):
            teacher.label(ep)
            ep.advance(straight)
        reached = ep.observe()
        saved, = [label for obs, label, tags in rows
                  if tags["pre_contact"] and np.array_equal(obs["agents"], reached["agents"])]
        np.testing.assert_array_equal(saved, teacher.label(ep).path)
        ep.advance(saved)
        while ep.time < 10. and not ep.clear:
            label = teacher.label(ep)
            self.assertIsNotNone(label)
            ep.advance(label.path)
        self.assertTrue(ep.clear)
        self.assertFalse(ep.contacts or ep.left or ep.bad_side)

    def test_capture_all_staged_cones_only_on_committed_rows(self):
        from ado.brain import pass_targets
        from tests.test_brain_pass_targets import actor, road

        inputs, future = road(4, speed=6.)
        inputs["agents"][:, 3] = actor(45., -8.)
        inputs["agent_mask"][:, 3] = True
        allowed = torch.tensor([True, True, True, False])
        options = dict(distance=torch.tensor([8., 12., 16., 8.]), kind=2, pace=0.,
                       cone_taper=True, stop_short=True)
        with torch.random.fork_rng(devices=[]):
            result = []
            targets = torch.ones_like(inputs["agent_mask"])
            for capture in (None, targets):
                torch.manual_seed(917)
                marks = {}
                data, label, go, wait = pass_targets.design(
                    inputs, future, 1., 0., 0., available=allowed.clone(), target_mask=capture,
                    outcomes=marks, **options)
                result.append((data, label, go, wait, marks, torch.get_rng_state()))
            torch.testing.assert_close(result[0], result[1], rtol=0, atol=0)
        self.assertTrue(go.any() and marks["stop_short"].any())
        made = go | wait | marks["stop_short"]
        self.assertTrue(torch.equal(targets.sum(1), 3 * made.long()))
        self.assertFalse(targets[:, 3].any() or targets[~allowed].any())
        self.assertTrue(data["agent_mask"][targets].all())
        torch.testing.assert_close(data["agents"][targets][:, 6:8], torch.full_like(data["agents"][targets][:, 6:8], .95))

    def test_obstacle_only_recipe_marks_the_same_staged_vehicle_slot(self):
        from ado.brain import train
        from tests.test_brain_pass_probes import road

        inputs, future = road(64, bend=True)
        args = train.training_parser().parse_args(["--data", ".", "--out", ".", "--pass-v2", "--obstacles", "1",
                                                   "--route-offsets", "0", "--no-augment", "--rollout-rows", ".3"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(441)
            marks = {}
            data, _, _ = train.training_examples(inputs, future, args, outcomes=marks)
        go = marks["pass"]
        self.assertTrue(go.any() and marks["stop"].any())
        rows = go.nonzero().flatten()
        self.assertTrue(marks["rollout_targets"][rows, marks["stop_slot"][go]].all())
        self.assertTrue((data["agent_mask"] | ~marks["rollout_targets"]).all())
        # A generic pedestrian stop on this road has no pass-generator certificate.
        self.assertFalse(marks["rollout_targets"][marks["stop"]].any())

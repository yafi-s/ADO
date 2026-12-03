"""Synthetic collection, provenance, and first-contact window regressions."""
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ado.brain import rollout_collection as rc, rollout_probe as rp


def fingerprint(sample):
    digest = hashlib.sha256()
    for key in sorted(sample):
        digest.update(sample[key].tobytes())
    return digest.digest()


class Log:
    def __init__(self):
        self.rows = []

    def add(self, obs, future, **meta):
        self.rows.append((obs, future, meta))


@unittest.skipIf(torch is None, "requires PyTorch")
class Collection(unittest.TestCase):
    def test_random_stream_has_no_fixed_probe_starts_and_is_seeded(self):
        fixed = {fingerprint(rp._fixture(name, i).sample) for name in rp.COHORTS for i in range(12)}
        builders = [rc.RolloutCollector(seed, scenes=54) for seed in (17, 17, 18)]
        with patch.object(rp, "_heldout", side_effect=AssertionError("evaluation split accessed")):
            cases = [[s.case for s in builder._starts()] for builder in builders]
        draws = [[fingerprint(c.sample) for c in group] for group in cases]
        self.assertEqual(draws[0], draws[1])
        self.assertTrue(set(draws[0]).isdisjoint(draws[2]))
        self.assertTrue(set(draws[0]).isdisjoint(fixed))
        self.assertEqual(len(set(draws[0])), 54)
        self.assertEqual(set(c.cohort for c in cases[0]), set(rp.COHORTS))
        self.assertTrue(all(c.source == "train_random" for c in cases[0]))
        tapers = [c for c in cases[0] if c.cohort in ("cone_straight", "cone_bend", "taper_from_rest")]
        signs = {np.sign(np.diff(c.road.project(c.sample["agents"][[0, 2], :2])[1])[0]) * c.sides[0]
                 for c in tapers}
        self.assertEqual(signs, {-1, 1})
        approaches = [c.road.project(c.sample["agents"][c.targets[0], :2])[0] for c in cases[0]
                      if c.cohort in ("cone_straight", "cone_bend", "stalled_moving", "double_parked_van")]
        self.assertLess(min(approaches), 12.)
        self.assertGreater(max(approaches), 20.)

    def test_pool_requires_committed_exact_visible_blockers_and_owns_its_copy(self):
        collector = rc.RolloutCollector(23, scenes=4, pool_capacity=4)
        cases = [rp._fixture("cone_bend", 0, approach=18.12) for _ in range(6)]
        cases[4] = rp._fixture("stalled_moving", 0, approach=14.09)
        for case in cases:
            # An unrelated actor is nearer than the marked taper in every row.
            case.sample["agents"][8] = [2., 10., 1., 0., 0., 0., 4., 2., 1., 0., 0.]
            case.sample["agent_mask"][8] = True
        batch = rp._batch_input([c.sample for c in cases])
        targets = torch.zeros_like(batch["agent_mask"])
        targets[:4, :3] = True
        targets[4, 0] = True
        batch["agent_mask"][1, 1] = False
        flags = dict(rollout_targets=targets,
                     mid_pass=torch.tensor([False, False, True, False, False, False]),
                     stop_slot=torch.tensor([-1, -1, -1, -1, 0, 8]),
                     **{"pass": torch.tensor([True, True, True, False, False, False]),
                        "stop": torch.tensor([False, False, False, False, True, True])})
        ids = torch.arange(200, 206)
        with patch.object(rp, "_heldout", side_effect=AssertionError("evaluation split accessed")):
            collector.observe_training(batch, flags, row_ids=ids)
            batch["agents"].fill_(100.)
            starts = collector._starts()
        source = {s.case.row: s for s in starts if s.case.source == "train_augmented"}
        self.assertEqual(set(source), {200, 204})
        self.assertEqual(source[200].case.targets, (0, 1, 2))
        self.assertEqual(source[204].case.targets, (0,))
        self.assertEqual(source[200].identifier, "train:200:draw:0")
        np.testing.assert_array_equal(source[200].case.sample["agents"], cases[0].sample["agents"])
        self.assertEqual(collector.admissions["excluded_mid_pass"], 1)
        self.assertEqual(collector.admissions["missing_blockers"], 2)

    def test_reservoir_bounded_reproducible_and_independent_of_scene_rng(self):
        n = 24
        case = rp._fixture("stalled_moving", 0, approach=17.29)
        batch = rp._batch_input([case.sample] * n)
        flags = {"pass": torch.ones(n, dtype=torch.bool), "rollout_targets": batch["agent_mask"]}
        ids = torch.arange(800, 800+n)
        first = rc.RolloutCollector(7, pool_capacity=3)
        second = rc.RolloutCollector(7, pool_capacity=3)
        # Synthesizing random starts between batches must leave reservoir membership unchanged.
        first._starts()
        for i in range(4):
            for collector in (first, second):
                collector.observe_training(batch, flags, row_ids=ids)
            first._starts()
        members = lambda c: sorted(x[2].identifier for x in c.pool)
        self.assertEqual(members(first), members(second))
        self.assertEqual(len(first.pool), 3)
        self.assertEqual(first.training_seen, 96)
        self.assertTrue(any(entry[1] >= n for entry in first.pool))

    def test_only_measured_certified_side_can_license_opposing_lane(self):
        case = rp._fixture("stalled_moving", 0, side=-1, approach=17.01)
        case.sample["lanes"][11:22] = case.sample["lanes"][11:22, ::-1].copy()
        batch = rp._batch_input([case.sample] * 3)
        paths = batch["route"][:, :8].clone()
        paths[0, :, 1] = -3.5
        paths[1, :, 1] = 3.5  # the opposite of the measured lane
        collector = rc.RolloutCollector(4)
        flags = {"pass": torch.ones(3, dtype=torch.bool), "rollout_targets": batch["agent_mask"]}
        collector.observe_training(batch, flags, row_ids=[8, 9, 10], future=paths)
        self.assertEqual(len(collector.pool), 1)
        case = collector.pool[0][2].case
        self.assertEqual((case.row, case.sides), (8, (-1,)))
        self.assertEqual(collector.admissions["uncertified_pass_side"], 2)

    def test_rear_clear_aligned_pose_is_labelled_and_finite_maps_end(self):
        passed = rp._fixture("stalled_moving", 0, speed=6., approach=10., stalled_offset=3.8)
        recorded = rp._fixture("stopped_queue", 0, speed=6., approach=30.)
        recorded.source = "train_augmented"
        recorded.road = rp.Road([[0., 0.], [12., 0.]])
        starts = [rc._Start(passed, "pass"), rc._Start(recorded, "finite")]
        collector = rc.RolloutCollector(4, steps=16)
        def predictor(obs):
            path = torch.zeros(len(obs["ego"]), 1, 8, 2)
            path[..., 0] = 3. * torch.arange(1, 9)
            return path, torch.ones(len(obs["ego"]), 1)
        def label(teacher, episodes, observations):
            return [SimpleNamespace(kind="cruise" if rc._returned_home(ep) else "pass",
                                    path=np.zeros((8, 2), np.float32)) for ep in episodes]
        with patch.object(collector, "_starts", return_value=starts), patch(
                "ado.brain.rollout_teacher.RolloutTeacher.label_batch", label):
            result = collector.collect(predictor, Log())
        self.assertEqual(result["exits"], {"rear_clear_and_home": 1, "end_of_recorded_route": 1})
        self.assertEqual(result["labelled_by_kind"]["cruise"], 1)
        self.assertLess(result["visited"], 15)

    def test_motion_is_policy_chosen_and_all_labelled_precontact_states_get_priority_once(self):
        car = rp._fixture("stalled_moving", 0, speed=6., approach=21.1)
        red = rp._fixture("red_line", 0, red_gap=.4)
        for case in [car, red]:
            case.source = "train_random"
        collector = rc.RolloutCollector(12, scenes=2, steps=10)
        starts = [rc._Start(car, "random:1"), rc._Start(red, "random:2")]
        moving = torch.zeros(8, 2)
        moving[:, 0] = 3. * torch.arange(1, 9)
        predicted_batches = []

        def predictor(obs):
            self.assertFalse(torch.is_grad_enabled())
            n = len(obs["ego"])
            predicted_batches.append(n)
            paths = torch.zeros(n, 2, 8, 2)
            paths[:, 1] = moving
            scores = torch.stack((obs["control_mask"].any(1), ~obs["control_mask"].any(1)), 1).float()
            return paths, scores

        def label(teacher, episodes, observations):
            # Deliberate disagreement: labels on the car say hold, model drives into it.
            # One unlabelable state near impact must not be stored as a correction.
            return [None if ep.case is car and ep.time == 2. else
                    SimpleNamespace(kind="stand", path=np.zeros((8, 2), np.float32)) for ep in episodes]

        expected = rp.Episode(car)
        times = []
        while not expected.contacts:
            times.append(expected.time)
            expected.advance(moving.numpy())
        self.assertGreater(expected.first_contact_time, 2.)
        log = Log()
        with patch.object(collector, "_starts", return_value=starts), patch(
                "ado.brain.rollout_teacher.RolloutTeacher.label_batch", label):
            counts = collector.collect(predictor, log)
        self.assertEqual(counts["first_contacts_by_cohort"], {"stalled_moving": 1})
        self.assertEqual(counts["exits"], {"contact": 1, "horizon": 1})
        self.assertEqual(counts["visited"], len(times) + 10)
        self.assertEqual(counts["skipped"], 1)
        self.assertEqual(counts["labelled"], len(log.rows))
        self.assertEqual(sum(counts["transitions"].values()), counts["visited"] - 2)
        cars = [r for r in log.rows if r[2]["cohort"] == "stalled_moving"]
        labelled_times = [t for t in times if t != 2.]
        self.assertEqual(len(cars), len(labelled_times))
        self.assertEqual([m["pre_contact"] for _, _, m in cars],
                         [0. < expected.first_contact_time-t <= 1. + 1.e-8 for t in labelled_times])
        self.assertTrue(all(np.all(path == 0.) for _, path, _ in cars))
        self.assertLess(cars[-1][0]["agents"][0, 0], cars[0][0]["agents"][0, 0])
        self.assertEqual(predicted_batches[0], 2)
        self.assertEqual(predicted_batches[-1], 1)
        self.assertEqual(len([r for r in log.rows if r[2]["cohort"] == "red_line"]), 10)
        json.dumps(counts)

    def test_actual_teacher_from_reached_quiet_states_preserves_global_training_rng(self):
        collector = rc.RolloutCollector(19, scenes=1, steps=3)
        case = rp._fixture("red_line", 0, red_gap=.6)
        case.source = "train_random"
        state = torch.get_rng_state()
        np_state = np.random.get_state()
        log = Log()
        def hold(obs):
            return torch.zeros(len(obs["ego"]), 1, 8, 2), torch.ones(len(obs["ego"]), 1)
        with patch.object(collector, "_starts", return_value=[rc._Start(case, "random:1")]):
            result = collector.collect(hold, log)
        self.assertEqual(result["labelled"], 3)
        self.assertEqual(result["pre_contact"], 0)
        self.assertEqual(result["visited"], 3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_equal(np_state, np.random.get_state())

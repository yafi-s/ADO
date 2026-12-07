"""Fixed start coverage and physical outcome checks for synthetic rollout labels."""
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ado.brain import pass_targets, scene, teacher_check as check
    from ado.brain.rollout_probe import PASSING, _fixture
    from ado.brain.rollout_teacher import RolloutTeacher


def fixture(group='stalled_from_rest', index=0):
    return check.Start(f'{group}/{index}', group, _fixture(group, index), 'probe', True)


class Policy:
    def __init__(self, reply):
        self.reply = reply

    def label(self, ep):
        value = self.reply(ep)
        return None if value is None else SimpleNamespace(path=value, kind='test')


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TeacherCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_historical_inputs_admissions_and_materialized_cones(self):
        # Regenerate the full earlier design from ordinary, empty scene inputs.
        # This catches drift in both the frozen admission and the physical boxes.
        counts = Counter()
        for group in check.SWEEP:
            grid, inputs, future, distances = check._sweep_inputs(group)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(check.SEED)
                metrics = {}
                staged, _, passed, waited = pass_targets.design(
                    inputs, future, 1., 0., 0., distance=distances, kind=2, pace=0., cone_taper=True,
                    stop_short=True, outcomes=metrics)
            starts = list(check._sweep_starts(group))
            self.assertEqual(len(starts), len(grid))
            self.assertFalse(waited.any())
            for i, start in enumerate(starts):
                label = ('pass' if passed[i] else 'stop_short' if metrics['stop_short'][i] else
                         'home_lane_stop_hit' if metrics['stop_short_impossible'][i] else 'other_rejection')
                self.assertEqual(start.prior, label, start.key)
                self.assertEqual(start.required, bool(passed[i] or metrics['stop_short'][i]), start.key)
                counts[label] += 1
                sample = start.case.sample
                self.assertEqual(sample['agent_mask'].sum(), 3, start.key)
                if start.required:
                    np.testing.assert_array_equal(sample['agents'], staged['agents'][i].numpy(), err_msg=start.key)
                    np.testing.assert_array_equal(sample['agent_mask'], staged['agent_mask'][i].numpy())
        self.assertEqual(counts, {'pass': 68, 'stop_short': 54, 'home_lane_stop_hit': 3, 'other_rejection': 19})

    def test_default_serials_and_required_denominator(self):
        starts = list(check.starts())
        self.assertEqual(len({s.key for s in starts}), 240)
        self.assertEqual(sum(s.required for s in starts), 218)
        self.assertEqual(Counter(s.group for s in starts if s.prior == 'probe'), {group: 16 for group in PASSING})

    def test_initial_and_post_clearance_skips_fail(self):
        start = fixture('stalled_moving')
        row = check.replay(start, Policy(lambda ep: None))
        self.assertEqual((row['status'], row['ticks'], row['required']), ('skipped', 1, True))
        actual = RolloutTeacher()

        class SkipAfterClearing:
            def label(self, ep):
                return None if ep.clear else actual.label(ep)

        row = check.replay(start, SkipAfterClearing())
        self.assertEqual(row['status'], 'skipped')
        self.assertIsNotNone(row['first_rear_clear_seconds'])

    def test_stationary_stop_must_persist_and_unprotected_motion_hits(self):
        hold = Policy(lambda ep: np.zeros((scene.FUTURE_STEPS, 2)))
        row = check.replay(fixture(), hold, steps=3)
        self.assertEqual(row['status'], 'unresolved')
        row = check.replay(fixture(), hold, steps=check.STEPS)
        self.assertEqual((row['status'], row['final_hold_ticks']), ('stopped', check.STEPS))
        self.assertGreater(row['final_box_gap_m'], 0.)
        row = check.replay(fixture('stalled_moving'), Policy(lambda ep: np.column_stack((
            5*scene.FUTURE_DT*np.arange(1, scene.FUTURE_STEPS+1), np.zeros(scene.FUTURE_STEPS)))))
        self.assertEqual((row['status'], row['reason'], row['touches']), ('unsafe', 'actor_contact', 1))
        self.assertGreater(row['first_contact_seconds'], 0.)
        off_map = Policy(lambda ep: scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)[:, None] * [3., -3.])
        row = check.replay(fixture('stalled_moving'), off_map)
        self.assertEqual((row['status'], row['left_lanes'], row['touches']), ('unsafe', True, 0))

    def test_real_teacher_replans_at_every_reached_state(self):
        source = next(check._sweep_starts('left_bend_radius_98_m'))
        teacher = RolloutTeacher()
        reached = []

        class RecordPose:
            def label(self, ep):
                reached.append((ep.time, *ep.position))
                return teacher.label(ep)

        row = check.replay(source, RecordPose())
        self.assertEqual((row['status'], row['touches'], row['left_lanes']), ('cleared', 0, False))
        self.assertEqual([r[0] for r in reached], [scene.FUTURE_DT * i for i in range(check.STEPS)])
        self.assertGreater(reached[1][1], reached[0][1])

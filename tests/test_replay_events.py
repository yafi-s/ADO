"""Synthetic endpoint metrics, attribution, masks and release-boundary evidence."""

from unittest import TestCase

import numpy as np

from ado.brain.replay.contact_geometry import box, distance
from tests.test_replay_scoring import Drive, actor, pose


def release(d, ego=None, details=True):
    state = d.ego if ego is None else d._batch(ego)
    return d.scorer.reset(np.arange(len(d.ids)), d.ids, d.ids + d.tick, state, d.station, details=details)


class TestContactEvidence(TestCase):
    def test_ego_faces_kinds_and_speeds(self):
        for kind, name, x, y, side in ((1, 'vehicle', 4., 0., 'front'), (2, 'pedestrian', -4., 0., 'rear'),
                                       (3, 'cyclist', 0., -3., 'left'), (4, 'object', 0., 3., 'right')):
            with self.subTest(side=side):
                d = Drive()
                for t in (0, 1):
                    d.put(t, 1, actor(x, y), kind, 19)
                terms = d.step(pose(x * .75, y * .75, vx=3., vy=4.), details=True)
                self.assertEqual(terms['contacts'][0], 1)
                self.assertEqual(d.scorer.last_events, {0: [dict(type='contact', tick=1, actor_id=19,
                    anonymous_key=None, actor_kind=name, ego_speed_mps=5., other_speed_mps=0., ego_side=side,
                    scored=True, reason=None)]})

    def test_passive_recontact_keeps_key_gap_no_persistent_events(self):
        d = Drive(ticks=7)
        for tick, x in enumerate((-3., -1.8, -.8, 15., 15.5, 15.5, 15.5)):
            # Use a known ID on reappearance after an anonymous flank/rear hit.
            d.put(tick, tick % 2, actor(x, vx=10. if tick < 3 else 0.), ident=-1 if tick < 4 else 18)
        d.step(pose(vx=1.), details=True)
        event = d.scorer.last_events[0][0]
        self.assertEqual((event['reason'], event['ego_side'], event['other_speed_mps']), ('passive', 'rear', 10.))
        self.assertIsNone(event['actor_id'])
        self.assertLess(event['anonymous_key'], -1)
        d.step(pose(), details=True)
        self.assertEqual(d.scorer.last_events, {})
        self.assertEqual(d.scorer.last_gap_m.item(), 0.)
        # A physically unmatchable jump creates a distinct observable identity.
        d.step(pose(), details=True)
        self.assertAlmostEqual(d.scorer.last_gap_m.item(), 13.)
        self.assertEqual(d.scorer.last_events, {})
        d.step(pose(), details=True)
        self.assertEqual(d.step(pose(14., vx=4.), details=True)['contacts'].item(), 1)
        self.assertEqual(d.scorer.last_events[0][0]['actor_id'], 18)

    def test_anonymous_scrape_and_suppressed_reentry(self):
        d = Drive(ticks=43, width=2)
        for t in range(43):
            x = min(-2.5 + t, 4.)
            if t != 3:
                d.put(t, t % 2, actor(x, vx=10. if x < 4. else 0.), ident=-1)
        d.step(pose(.2, vx=2.), details=True)
        first = d.scorer.last_events[0][0]
        for _ in range(33):
            d.step(pose(), details=True)
        d.step(pose(2.5, vx=5.), details=True)
        last = d.scorer.last_events[0][0]
        self.assertEqual((last['reason'], last['anonymous_key']), ('passive', first['anonymous_key']))
        self.assertFalse(last['scored'])
        self.assertEqual(d.scorer.last_gap_m[0], 0.)

    def test_disappearing_ignored_actor_cannot_claim_continuous_known_neighbor(self):
        d = Drive(ticks=6, width=2)
        for tick in range(6):
            if tick < 5:
                d.put(tick, 0, actor(-2.5 + tick, vx=10.), ident=-1)
            d.put(tick, 1, actor(2.3), ident=75)
        for _ in range(4):
            d.step(pose(), details=True)
        terms = d.step(pose(.5, vx=5.), details=True)
        self.assertEqual(terms['contacts'][0], 1)
        self.assertEqual(d.scorer.last_events[0][0]['actor_id'], 75)
        self.assertIsNone(d.scorer.last_events[0][0]['reason'])

    def test_unknown_prior_ambiguous_and_cooldown(self):
        d = Drive(ticks=6)
        for t in range(6):
            d.put(t, 0, actor(4.), ident=99)
        d.put(1, 2, actor(3., 0.), kind=4, ident=-1)
        d.step(pose(3., vx=3.), details=True)
        self.assertEqual([e['reason'] for e in d.scorer.last_events[0]], [None, 'no_previous_observation'])
        d.step(pose(), details=True)
        d.step(pose(3., vx=3.), details=True)
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'cooldown')
        d.step(pose(3., vx=3.), details=True)
        self.assertEqual(d.scorer.last_events, {})
        d = Drive()
        d.put(0, 1, actor(0., 1.3, vy=-2.))
        d.put(1, 1, actor(0., 1.1, vy=-2.))
        d.step(pose(y=.2, vy=2.), details=True)
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'ambiguous')
        self.assertEqual(d.scorer.last_events[0][0]['ego_side'], 'right')

    def test_simultaneous_ego_front_and_actor_flank_corner_is_ambiguous(self):
        d = Drive()
        d.put(0, 0, actor(2.2, 1.3, vy=-6.))
        d.put(1, 0, actor(2.2, .7, vy=-6.))
        terms = d.step(pose(.4, vx=4.), details=True)
        self.assertEqual(terms['ambiguous_contacts'][0], 1)
        self.assertEqual(terms['contacts'][0], 0)
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'ambiguous')

    def test_scrape_requires_strictly_more_than_three_seconds(self):
        for elapsed in (30, 31):
            d = Drive(ticks=34)
            d.scene.actors[:, 0] = actor(3.5)
            d.scene.actor_kind[:, 0] = 1
            d.scene.actor_id[:, 0] = 7
            d.step(pose(2., vx=3.), details=True)
            for _ in range(elapsed - 1):
                d.step(pose())
            terms = d.step(pose(2., vx=3.), details=True)
            self.assertEqual(terms['contacts'][0], int(elapsed == 31))
            self.assertEqual(d.scorer.last_events[0][0]['reason'], 'cooldown' if elapsed == 30 else None)

    def test_report_mode_matches_fast_terms_and_anonymous_identity(self):
        drives = [Drive(ticks=40, batch=8) for _ in range(2)]
        for d in drives:
            for t in range(40):
                x = min(-2.5 + t, 4.)
                if t != 4:
                    d.put(t, t % 2, actor(x, vx=10. if x < 4. else 0.), ident=44 if t % 3 == 0 else -1)
                d.put(t, 1 - t % 2, actor(8.), kind=4, ident=-1)
        for tick in range(1, 39):
            states = [pose(.2, vx=2.) if tick == 1 else pose() for _ in range(8)]
            if tick >= 35:
                states = [pose(2.5 if i % 2 else 6.5, vx=4.) for i in range(8)]
            fast = drives[0].step(states)
            rich = drives[1].step(states, details=True)
            for name in fast:
                np.testing.assert_array_equal(fast[name], rich[name], err_msg=name)
            for field in ('keys', 'last', 'ignore'):
                np.testing.assert_array_equal(getattr(drives[0].scorer.contacts, field),
                                              getattr(drives[1].scorer.contacts, field))

    def test_release_overlap_and_sparse_partial_reset(self):
        d = Drive(batch=3, ticks=4)
        for t in range(4):
            d.put(t, 1, actor(1.5, vx=1.), ident=-1)
        rows = np.array([2, 0])
        events, gap = d.scorer.reset(rows, d.ids[rows], d.ids[rows], d._batch(pose())[rows], d.station[rows], details=True)
        self.assertEqual(set(events), {2, 0})
        self.assertEqual([events[i][0]['reason'] for i in rows], ['starts_overlapped'] * 2)
        np.testing.assert_array_equal(gap, [0., 0.])
        d.step(pose(x=.3, vx=3.), active=[True, False, True], details=True)
        self.assertEqual(d.scorer.last_events, {})

    def test_multiple_known_anon_identity_transitions_keep_original_suppression(self):
        d = Drive(ticks=40)
        for tick in range(40):
            x = min(4., -2.5 + tick)
            ident = 50 if tick in (0, 2, 3, 6, 38) else -1
            if tick != 4:
                d.put(tick, tick % 2, actor(x, vx=10. if x < 4. else 0.), ident=ident)
        d.step(pose(.2, vx=2.), details=True)
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'passive')
        for _ in range(36):
            d.step(pose(), details=True)
        terms = d.step(pose(2.5, vx=3.), details=True)
        self.assertEqual(terms['contacts'][0], 0)
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'passive')
        self.assertEqual(d.scorer.last_events[0][0]['actor_id'], 50)

    def test_warm_entry_clears_histories_even_when_starting_inside_traffic(self):
        d = Drive(batch=2)
        for tick in (0, 1):
            d.put(tick, 0, actor(1.5, vx=2.), ident=-1)
        release(d)
        self.assertEqual(d.scorer.contacts.count.tolist(), [1, 1])
        rows = np.arange(2)
        events, gap = d.scorer.reset(rows, d.ids, d.ids, d.ego, d.station, details=True, seed=False)
        self.assertEqual(events, {})
        np.testing.assert_array_equal(gap, [0., 0.])
        np.testing.assert_array_equal(d.scorer.contacts.count, [0, 0])
        d.step(pose(), active=[False, False], details=True)
        np.testing.assert_array_equal(d.scorer.contacts.count, [0, 0])
        self.assertEqual(d.scorer.last_events, {})

    def test_mixed_active_and_cut_have_no_history_or_terms(self):
        d = Drive(ticks=5, batch=3)
        for t in range(5):
            d.put(t, 0, actor(3.5))
        terms = d.step([pose(2., vx=4.), pose(2., vx=4.), pose(50., vx=4.)], [2, 2, 50],
                       active=[True, False, True], details=True)
        for k in terms:
            self.assertEqual(terms[k][1], 0, k)
            if k != 'out_of_recording':
                self.assertEqual(terms[k][2], 0, k)
        self.assertEqual(terms['out_of_recording'][2], 1)
        np.testing.assert_array_equal(d.scorer.contacts.count, [1, 0, 0])
        np.testing.assert_array_equal(d.scorer.last_gap_m, [0., 0., np.inf])
        self.assertEqual(set(d.scorer.last_events), {0})
        d.step(pose(), active=[True, False, False], details=True)
        terms = d.step(pose(2., vx=3.), active=[True, True, True], details=True)
        np.testing.assert_array_equal(terms['contacts'], [0, 1, 1])
        self.assertEqual(d.scorer.last_events[0][0]['reason'], 'cooldown')


class TestPhysicalGap(TestCase):
    def test_raw_diagonal_other_kinds_and_contact_margin(self):
        d = Drive(ticks=3, margin=.25)
        for t in range(3):
            d.put(t, 0, actor(4., 2.), kind=4)
            d.put(t, 1, actor(9., yaw=90., offset=(0., -1.)), kind=1, ident=11)
        events, gap = release(d)
        self.assertEqual(events, {})
        self.assertAlmostEqual(gap[0], np.hypot(2., 1.))
        d.step(pose(2.0, .9, vx=3.), details=True)
        self.assertEqual(d.scorer.last_events[0][0]['scored'], True)
        self.assertAlmostEqual(d.scorer.last_gap_m.item(), .1)
        d = Drive(width=0)
        self.assertTrue(np.isinf(release(d)[1]).all())
        d.step(pose(), details=True)
        self.assertTrue(np.isinf(d.scorer.last_gap_m).all())

    def test_rotated_offset_boxes_and_nearest_pruning(self):
        rng = np.random.default_rng(17)
        d = Drive(batch=57, width=41, half=(2., .65), offset=(.85, -.2), margin=2.)
        a = d.scene.actors[0]
        a[:, :2] = rng.uniform(-18., 18., (len(a), 2))
        a[:, 2] = rng.uniform(-180., 180., len(a))
        a[:, 5:7] = rng.uniform(.1, 2.3, (len(a), 2))
        a[:, 7:9] = rng.uniform(-2., 2., (len(a), 2))
        d.scene.actor_kind[0] = rng.integers(0, 5, len(a))
        ego = d.ego.copy()
        ego[:, :2] = rng.uniform(-12., 12., (len(ego), 2))
        ego[:, 2] = rng.uniform(-180., 180., len(ego))
        _, gaps = release(d, ego)
        valid = d.scene.actor_kind[0] != 0
        a = a[valid]
        for e, gap in zip(ego, gaps):
            many = np.broadcast_to(e, (len(a), 5))
            eb = box(many, np.broadcast_to(d.scene.ego_offset, (len(a), 2)),
                     np.broadcast_to(d.scene.ego_half, (len(a), 2)))
            ab = box(a, a[:, 7:9], a[:, 5:7])
            self.assertAlmostEqual(gap, min(distance(eb, ab)), places=7)
        # Swap sign convention, corner distances or physical centre offsets,
        # and this analytic 90-degree fixture changes.
        d = Drive(half=(1., .5), offset=(.5, 0.))
        d.put(0, 0, actor(5., 4., yaw=90., half=(1., .25), offset=(1., -.5)))
        self.assertAlmostEqual(release(d)[1][0], np.hypot(3.75, 3.5))


class TestSignalEvidence(TestCase):
    def test_four_visits_same_stop_xy_use_independent_station_and_phase(self):
        square = [(0., 0.), (10., 0.), (10., 10.), (0., 10.)]
        d = Drive(ticks=64, route=square * 4 + [(0., 0.)],
                  signals=[(s, 5., 0.) for s in (85., 5., 125., 45.)], separate_light_seen=True)
        expected = ('red', 'clear', 'missing', 'red')
        for visit, station in enumerate((5., 45., 85., 125.)):
            tick = 16 * visit
            crossing = tick + 15
            d.reset(pose(x=1., vx=4.), station - 4., tick=tick)
            d.scene.lights[tick, 0] = [5., 0.]
            d.scene.light_seen[tick, 0] = 1
            d.scene.lights[crossing, 0] = [5., 0.]
            state = (1, 3, 0, 1)[visit]
            d.scene.light_state[crossing, 0] = state
            # The camera's phase at the crossing cannot override the crossing's true state.
            d.scene.light_seen[crossing, 0] = 3 if state == 1 else 1
            for step in range(1, 16):
                x = 1. + .4 * step
                d.step(pose(x=x, vx=4.), station - 5. + x, details=(step == 15))
            self.assertEqual(d.scorer.last_events[0], [dict(type='signal', tick=crossing,
                stop_station_m=station, state=state, outcome=expected[visit])])

    def test_warning_for_first_pass_does_not_qualify_next_pass_at_same_stop(self):
        square = [(0., 0.), (10., 0.), (10., 10.), (0., 10.)]
        d = Drive(ticks=56, route=square * 2 + [(0., 0.)], signals=[(5., 5., 0.), (45., 5., 0.)],
                  separate_light_seen=True)
        d.scene.lights[[0, 15, 55], 0] = [5., 0.]
        d.scene.light_seen[0, 0] = 1
        d.scene.light_state[[15, 55], 0] = 1
        d.reset(pose(x=1., vx=4.), 1.)
        for step in range(1, 16):
            x = 1. + .4 * step
            terms = d.step(pose(x=x, vx=4.), x)
        self.assertEqual(terms['red_lights'][0], 1)
        for station in range(8, 48):
            xy, yaw = d.scorer.routes[0].at(station)
            angle = np.radians(yaw)
            terms = d.step(pose(*xy, yaw, 10. * np.cos(angle), 10. * np.sin(angle)), station, details=(station == 47))
        self.assertEqual(terms['red_lights'][0], 0)
        self.assertEqual(terms['unseen_red'][0], 1)
        self.assertEqual(d.scorer.last_events[0], [dict(type='signal', tick=55,
            stop_station_m=45., state=1, outcome='unseen_red')])

    def test_right_turn_allowed_event_and_warm_history_boundary(self):
        d = Drive(ticks=4, route=[(0., 0.), (12., 0.), (12., 50.)], signals=[(10., 10., 0.)])
        d.scene.lights[:, 0] = [10., 0.]
        d.scene.light_state[:, 0] = 1
        d.reset(pose(10., vx=1.), 10.)
        d.step(pose(11., vx=5.), 11., active=[False], details=True)
        self.assertEqual(d.scorer.last_events, {})
        release(d)
        terms = d.step(pose(12., vx=5.), 12., details=True)
        self.assertEqual(terms['right_on_red'][0], 0)
        self.assertEqual(terms['red_lights'][0], 0)
        self.assertEqual(terms['unseen_red'][0], 1)
        self.assertEqual(d.scorer.last_events[0][0]['outcome'], 'unseen_red')
        d.reset(pose(11., vx=1.), 11.)
        terms = d.step(pose(12., vx=5.), 12., details=True)
        self.assertEqual(terms['right_on_red'][0], 1)
        self.assertEqual(terms['unseen_red'][0], 0)
        self.assertEqual(d.scorer.last_events[0][0]['outcome'], 'allowed_right')

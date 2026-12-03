"""Synthetic box, stop-line and map parity checks for replay scoring."""

from pathlib import Path
import unittest

import numpy as np

from ado.brain.replay.data import MapPack, Scenario, ScenarioBank
from ado.brain.replay.routes import RouteGeometry
from ado.brain.replay.scoring import ReplayScorer, combine_reward


def pose(x=0., y=0., yaw=0., vx=0., vy=0.):
    return [x, y, yaw, vx, vy]


def actor(x, y=0., *, yaw=0., vx=0., vy=0., half=(1., 0.5), offset=(0., 0.)):
    return [x, y, yaw, vx, vy, *half, *offset]


class Drive:
    def __init__(self, ticks=4, width=3, batch=1, route=None, signals=(), half=(1., 0.5), offset=(0., 0.),
                 margin=0., separate_light_seen=False):
        t, a = ticks, width
        if route is None:
            route = [(0., 0.), (100., 0.)]
        route = np.asarray(route, np.float32)
        self.scene = Scenario(
            path=Path("synthetic.npz"), meta={}, hazards=[], recorded={}, route_xy=route,
            ego_offset=np.array(offset), ego_half=np.array(half), ego=np.zeros((t, 5), np.float32),
            station=np.zeros(t, np.float32), limit_kmh=np.full(t, 36., np.float32),
            controls=np.zeros((t, 3), np.float32), chosen=np.zeros(t, np.int8), tick_ok=np.ones(t, bool),
            actors=np.zeros((t, a, 9), np.float32), actor_kind=np.zeros((t, a), np.int8),
            actor_id=np.full((t, a), -1, np.int32), lights=np.zeros((t, 3, 2), np.float32),
            light_state=np.zeros((t, 3), np.int8), light_id=np.full((t, 3), -1, np.int32),
            light_seen=np.zeros((t, 3), np.int8) if separate_light_seen else None,
            route_signals=np.asarray(signals, np.float32).reshape(-1, 3))
        p = np.empty((0, 10, 2), np.float32)
        self.map = MapPack(p, p, np.array([-8., -8.]), 0.25, np.zeros((64, 128), np.uint8),
                           np.full((64, 128), np.nan, np.float32), np.zeros((64, 128), bool))
        self.bank = ScenarioBank([self.scene])
        self.ids = np.zeros(batch, int)
        self.scorer = ReplayScorer(self.bank, self.map, [RouteGeometry(route)], batch, margin)
        self.reset()

    def put(self, tick, slot, geometry, kind=1, ident=10):
        self.scene.actors[tick, slot] = geometry
        self.scene.actor_kind[tick, slot] = kind
        self.scene.actor_id[tick, slot] = ident

    def reset(self, ego=None, station=0., *, tick=0):
        self.tick = tick
        self.ego = self._batch(pose() if ego is None else ego)
        self.station = np.broadcast_to(station, self.ids.shape).astype(float)
        self.scorer.reset(np.arange(len(self.ids)), self.ids, self.ids + tick, self.ego, self.station)

    def _batch(self, ego):
        return np.broadcast_to(ego, (len(self.ids), 5)).astype(float)

    def step(self, ego, station=0., **options):
        new_ego = self._batch(ego)
        new_station = np.broadcast_to(station, self.ids.shape).astype(float)
        prev = self.bank.gather(self.ids, self.ids + self.tick)
        self.tick += 1
        new = self.bank.gather(self.ids, self.ids + self.tick)
        terms = self.scorer.step(self.ids, self.ids + self.tick, self.ego, new_ego, self.station, new_station, prev, new, **options)
        self.ego, self.station = new_ego, new_station
        return terms


class TestContacts(unittest.TestCase):
    def test_parked_cycle_cone_physical_boxes_and_partial_rearm(self):
        d = Drive(ticks=40, half=(1., .5), offset=(.25, 0.))
        for tick in range(40):
            # Actor offsets are longitudinal in each actor's yaw frame.
            d.put(tick, 0, actor(5.1, -.3, yaw=90., half=(.7, .5), offset=(.3, .4)), kind=3, ident=2)
            d.put(tick, 1, actor(4.2, half=(.15, .15)), kind=4, ident=3)
            d.put(tick, 2, actor(5.3, yaw=180., offset=(.4, 0.)), kind=1, ident=4)
        result = d.step(pose(3., vx=3.), 3.)
        self.assertEqual(result["contacts"].item(), 3)
        for key in ("cyclist_contacts", "object_contacts", "vehicle_contacts"):
            self.assertEqual(result[key].item(), 1)
        self.assertEqual(d.step(pose(3., vx=1.))["contacts"].item(), 0)
        d.step(pose())
        self.assertEqual(d.step(pose(3., vx=3.))["contacts"].item(), 0)
        for _ in range(30):
            d.step(pose())
        self.assertEqual(d.step(pose(3., vx=3.))["contacts"].item(), 3)

    def test_moving_and_stopped_follower_remain_ignored_after_passing(self):
        for ego_v, ego_x in ((2., .2), (0., 0.)):
            with self.subTest(speed=ego_v):
                d = Drive(ticks=42)
                for tick in range(42):
                    x = (-2.5, -1.70, 0., 2., 4.)[min(tick, 4)]
                    d.put(tick, 0, actor(x, vx=10.))
                self.assertEqual(d.step(pose(ego_x, vx=ego_v))["contacts"].item(), 0)
                for _ in range(34):
                    d.step(pose(ego_x))
                self.assertEqual(d.step(pose(2.8, vx=5.))["contacts"].item(), 0)

    def test_side_intrusion_vs_ego_sideswipe(self):
        d = Drive(batch=2)
        d.put(0, 0, actor(0., 1.3, vy=-4.))
        d.put(1, 0, actor(.2, .9, vx=2., vy=-4.))
        d.reset([pose(vx=2.), pose(y=-.3, vx=2.)])
        result = d.step([pose(.2, vx=2.), pose(.2, .35, vx=2., vy=6.5)])
        np.testing.assert_array_equal(result["contacts"], [0, 1])

    def test_unidentified_follower_swaps_slots_disappears_and_different_car_scores(self):
        d = Drive(ticks=45, width=2)
        for tick in range(45):
            follower = min(4., -2.5 + tick * 1.)
            first = tick % 2
            if tick != 3:
                d.put(tick, first, actor(follower, vx=10. if follower < 4. else 0.), ident=-1)
            d.put(tick, 1-first, actor(8.), ident=-1)
        d.step(pose(.2, vx=2.))
        for _ in range(34):
            d.step(pose())
        self.assertEqual(d.step(pose(2.8, vx=5.))["contacts"].item(), 0)
        self.assertEqual(d.step(pose(6.1, vx=5.))["contacts"].item(), 1)

    def test_margin_yaw_stationary_threshold_and_initial_overlap(self):
        for margin, expected in ((0., 0), (.2, 1)):
            d = Drive(margin=margin)
            for t in range(4):
                d.put(t, 0, actor(4., .95, half=(.3, .3)), kind=2)
            self.assertEqual(d.step(pose(3., vx=4.))["pedestrian_contacts"].item(), expected)
        d = Drive()
        for t in range(4):
            d.put(t, 0, actor(3.))
        self.assertEqual(d.step(pose(1.1, vx=.5))["contacts"].item(), 0)
        d.reset(pose(1.5, vx=2.))
        self.assertEqual(d.step(pose(1.6, vx=2.))["contacts"].item(), 0)


    def test_ambiguous_flank_and_unseen_moving_actor(self):
        d = Drive()
        d.put(0, 0, actor(0., 1.30, vy=-2.), ident=4)
        d.put(1, 0, actor(0., 1.10, vy=-2.), ident=4)
        d.put(1, 1, actor(1.5, vx=4.), ident=-1)
        terms = d.step(pose(y=.2, vy=2.))
        self.assertEqual(terms["contacts"].item(), 0)
        self.assertEqual(terms["ambiguous_contacts"].item(), 2)

    def test_new_stationary_cone_has_no_attributable_impact(self):
        d = Drive(ticks=40)
        for tick in range(1, 40):
            d.put(tick, 0, actor(2.8, .35, half=(.25, .25)), kind=4, ident=17)
        for tick in range(40):
            d.put(tick, 1, actor(2.8, -.35, half=(.25, .25)), kind=4, ident=-1)
        terms = d.step(pose(1.7, vx=3.))
        self.assertEqual(terms["object_contacts"].item(), 1)
        self.assertEqual(terms["ambiguous_contacts"].item(), 1)
        for _ in range(34):
            d.step(pose())
        terms = d.step(pose(1.7, vx=3.))
        self.assertEqual(terms["contacts"].item(), 1)

    def test_reset_inside_parked_box_separation_and_per_slot_reset(self):
        d = Drive(batch=2, ticks=50)
        for tick in range(50):
            d.put(tick, 0, actor(2.8), ident=-1)
        d.reset(pose(1.3, vx=2.))
        d.step(pose(0.))
        self.assertEqual(d.step(pose(1.2, vx=2.))["contacts"].sum(), 0)
        d.step(pose(0.))
        # Start a fresh episode in just slot one. Slot zero retains its cooldown.
        d.scorer.reset(np.array([1]), np.array([0]), np.array([d.tick]), d.ego[1:], d.station[1:])
        np.testing.assert_array_equal(d.step(pose(1.2, vx=2.))["contacts"], [0, 1])

    def test_reset_inside_moving_actor_suppresses_it_after_separation(self):
        d = Drive(ticks=40)
        for tick in range(40):
            d.put(tick, 0, actor(min(4., .1 + .3*tick), vx=3. if tick < 13 else 0.), ident=-1)
        d.reset(pose())
        for _ in range(36):
            d.step(pose())
        self.assertEqual(d.step(pose(2.1, vx=2.))["contacts"].item(), 0)


class TestTrafficAndMap(unittest.TestCase):
    @staticmethod
    def approach_10m_stop(d):
        # From station 2 at tick 0, the nose crosses the scoring line at tick 20.
        for x in np.arange(2.5, 12., .5):
            d.step(pose(x, vx=5.), x)

    def test_signal_crossing_red_green_other_stop_and_conflicting_tie(self):
        crossing = 20
        d = Drive(ticks=crossing + 1, signals=[(10., 10., 0.)])
        d.scene.lights[1:crossing, 2] = (10., 0.)
        d.scene.light_state[1:crossing, 2] = 1
        for state, xy, expected, unknown in ((1, (10., 0.), 1, 0), (3, (10., 0.), 0, 0),
                                               (1, (10., 2.), 0, 1), (0, (10., 0.), 0, 1)):
            d.reset(pose(2., vx=5.), 2.)
            d.scene.lights[crossing, 2] = xy
            d.scene.light_state[crossing, 2] = state
            self.approach_10m_stop(d)
            result = d.step(pose(12., vx=5.), 12.)
            self.assertEqual(result["red_lights"].item(), expected)
            self.assertEqual(result["unknown_light_crossings"].item(), unknown)
        d.scene.light_state[crossing] = (1, 3, 0)
        d.scene.lights[crossing, :2] = (10., 0.)
        d.scene.light_id[crossing, :2] = (7, 8)
        d.reset(pose(2., vx=5.), 2.)
        self.approach_10m_stop(d)
        result = d.step(pose(12., vx=5.), 12.)
        self.assertEqual(result["unknown_light_crossings"].item(), 1)
        self.assertEqual(result["red_lights"].item(), 0)

    def test_warning_lead_window(self):
        crossing = 70
        # Cruise at 3 m/s, then accelerate for the last second. Both the
        # 9- and 10-tick yellow pulses leave enough room to stop.
        t = np.arange(crossing + 1) / 10.
        accelerating = np.maximum(t - 6., 0.)
        station = 3. * t + 3. * accelerating**2
        speed = 3. + 6. * accelerating
        for age, phase, persistent, expected in (
            (30, 1, True, 1), (5, 1, True, 0),           # Red stays listed after the first sighting.
            (9, 2, False, 0), (10, 2, False, 1),         # Single yellow tick at the lead boundary.
            (60, 2, False, 1), (61, 2, False, 0),
        ):
            with self.subTest(age=age):
                d = Drive(ticks=crossing + 1, signals=[(22., 22., 0.)], separate_light_seen=True)
                d.scene.ego[:, 0] = d.scene.station[:] = station
                d.scene.lights[:, 0] = (22., 0.)
                d.scene.light_state[:, 0] = 1
                first = crossing - age
                d.scene.light_seen[first:crossing + 1 if persistent else first + 1, 0] = phase
                for tick in range(1, crossing + 1):
                    terms = d.step(pose(station[tick], vx=speed[tick]), station[tick], details=(tick == crossing))
                self.assertEqual(terms["red_lights"].item(), expected)
                self.assertEqual(terms["unseen_red"].item(), 1 - expected)
                self.assertEqual(terms["unknown_light_crossings"].item(), 0)
                event = d.scorer.last_events[0][0]
                self.assertEqual((event["state"], event["outcome"]), (1, "red" if expected else "unseen_red"))

    def test_stopping_room_boundary_uses_speed_and_nose_on_warning_tick(self):
        d = Drive(ticks=21, batch=2, route=[(0., 0.), (0., 50.)], signals=[(30., 0., 30.)],
                  half=(2., 1.), separate_light_seen=True)
        d.scene.lights[:, 0] = (0., 30.)
        d.scene.light_state[:, 0] = 1
        d.scene.light_seen[0, 0] = 2
        # At 6 m/s the nose needs exactly 5.5 m. The second car is 1 mm nearer.
        start = np.array([22.5, 22.501])
        d.reset([pose(y=s, yaw=90., vy=6.) for s in start], start)
        for tick in range(1, 21):
            t = tick / 10.
            station = start + 6. * t - .875 * t**2
            vel = 6. - 1.75 * t
            terms = d.step([pose(y=s, yaw=90., vy=vel) for s in station], station)
        np.testing.assert_array_equal(terms["red_lights"], [1, 0])
        np.testing.assert_array_equal(terms["unseen_red"], [0, 1])

    def test_fast_car_needs_an_earlier_read_while_slow_car_can_use_the_late_one(self):
        t = np.arange(21) / 10.
        for slow, early, expected in ((False, False, 0), (False, True, 1), (True, False, 1)):
            with self.subTest(slow=slow, early=early):
                d = Drive(ticks=21, signals=[(20., 20., 0.)], separate_light_seen=True)
                d.scene.lights[:, 0] = (20., 0.)
                d.scene.light_state[:, 0] = 1
                d.scene.light_seen[10, 0] = 1
                if early:
                    d.scene.light_seen[0, 0] = 1
                if slow:
                    # Two metres of room at 2.5 m/s, then accelerate through the stop.
                    elapsed = np.maximum(t - 1., 0.)
                    station = 14.5 + 2.5 * t + 2.5 * elapsed**2
                    speed = 2.5 + 5. * elapsed
                else:
                    # At 8 m/s the early read leaves 13 m, the late read only 5 m.
                    station = 6. + 8. * t
                    speed = np.full_like(t, 8.)
                d.reset(pose(station[0], vx=speed[0]), station[0])
                for s, v in zip(station[1:], speed[1:]):
                    terms = d.step(pose(s, vx=v), s)
                self.assertEqual(terms["red_lights"].item(), expected)
                self.assertEqual(terms["unseen_red"].item(), 1 - expected)

    def test_warning_matches_nearest_occupied_stop_observation(self):
        crossing = 20
        for readings, world_state, expected in (
            (((0., 0), (.25, 2)), 0, 1),
            (((0., 0), (.25, 2)), 1, 0),
            (((0., 0), (.75, 1)), 0, 0),
            (((0., 3), (.25, 1)), 0, 0),
            (((0., 1), (0., 3)), 0, 0),
        ):
            with self.subTest(readings=readings, world_state=world_state):
                d = Drive(ticks=crossing + 1, signals=[(10., 10., 0.)], separate_light_seen=True)
                d.scene.lights[crossing, 2] = (10., 0.)
                d.scene.light_state[crossing, 2] = 1
                for slot, (dy, state) in enumerate(readings):
                    d.scene.lights[1, slot] = (10., dy)
                    d.scene.light_seen[1, slot] = state
                d.scene.light_state[1, 0] = world_state
                d.reset(pose(2., vx=5.), 2.)
                self.approach_10m_stop(d)
                terms = d.step(pose(12., vx=5.), 12.)
                self.assertEqual(terms["red_lights"].item(), expected)
                self.assertEqual(terms["unseen_red"].item(), 1 - expected)
                self.assertEqual(terms["unknown_light_crossings"].item(), 0)

    def test_right_on_red_requires_walking_pace_in_episode_and_right_turn(self):
        for turn, expected in ((30., [1, 0, 0]), (-30., [0, 0, 0])):
            d = Drive(ticks=21, batch=3, route=[(0., 0.), (12., 0.), (12., turn)], signals=[(10., 10., 0.)])
            d.scene.lights[:, 0] = (10., 0.)
            d.scene.light_state[:, 0] = 1
            d.reset([pose(2., vx=v) for v in (1., 2., 6.)], 2.)
            self.approach_10m_stop(d)
            terms = d.step(pose(12., vx=3.), 12.)
            np.testing.assert_array_equal(terms["right_on_red"], expected)
            np.testing.assert_array_equal(terms["red_lights"], 1 - np.array(expected))
            d.reset(pose(2., vx=6.), 2.)
            self.approach_10m_stop(d)
            np.testing.assert_array_equal(d.step(pose(12., vx=6.), 12.)["red_lights"], [1, 1, 1])

    def test_recorded_reset_recovers_only_same_valid_preceding_approach(self):
        d = Drive(ticks=15, route=[(0., 0.), (32., 0.), (32., 50.)], signals=[(30., 30., 0.)])
        station = np.array([18., 19., 22., 25., 30., 32.2, 24., 25., 25.5, 27., 29., 30., 16., 19., 20.])
        speed = np.array([4., 4., 1., 4., 4., 4., 4., 1., 4., 4., 4., 1., 4., 4., 4.])
        d.scene.station[:] = station
        d.scene.ego[:, 0] = station
        d.scene.ego[:, 3] = speed
        d.scene.tick_ok[8] = False
        d.scene.lights[:, 0] = (30., 0.)
        d.scene.light_state[:, 0] = 1
        # Query late first. Earlier resets must ignore cached future stops.
        # Tick 5 crossed the stop, tick 8 is missing, tick 12 left the approach.
        for tick, legal in ((11, 1), (13, 0), (9, 0), (6, 0), (3, 1), (1, 0), (4, 1)):
            with self.subTest(tick=tick):
                d.reset(d.scene.ego[tick], float(d.scene.station[tick]), tick=tick)
                terms = d.step(pose(32.2, vx=4.), 32.2)
                self.assertEqual(terms["right_on_red"].item(), legal)
                # Only the slowdown can come from before the episode.
                self.assertEqual(terms["unseen_red"].item(), 1 - legal)
                self.assertEqual(terms["red_lights"].item(), 0)
        for custom, at in ((pose(26., vx=4.), 25.), (pose(25., vx=4.), 25.1), (pose(25., vx=3.), 25.)):
            d.reset(custom, at, tick=3)
            terms = d.step(pose(32.2, vx=4.), 32.2)
            self.assertEqual(terms["right_on_red"].item(), 0)
            self.assertEqual(terms["unseen_red"].item(), 1)

    def test_raster_origin_wrap_threshold_junction_offroad_and_cut(self):
        d = Drive(batch=8, offset=(8., 0.))
        # Put markers at the exact CARLA vehicle origins. A box-centre query
        # would sample other cells, as would swapping the row and column.
        for x, y, kind, yaw, junction in ((1., 2., 1, -170., False), (2., 1., 1, 0., False),
                                           (3., 1., 1, 0., True), (4., 3., 2, np.nan, False),
                                           (5., 3., 3, np.nan, False)):
            i, j = np.floor((np.array([x, y]) - d.map.origin) / d.map.cell).astype(int)
            d.map.lane_type[j, i], d.map.lane_yaw_deg[j, i], d.map.junction[j, i] = kind, yaw, junction
        egos = [pose(1., 2., 170.), pose(2., 1., 121.), pose(3., 1., 180.), pose(4., 3.),
                pose(5., 3.), pose(1., 2.5), pose(45.), pose(45.001)]
        terms = d.step(egos, np.array([e[0] for e in egos]))
        np.testing.assert_array_equal(terms["oncoming"], [0, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(terms["offroad"], [0, 0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(terms["out_of_recording"], [0, 0, 0, 0, 0, 0, 0, 1])
        for key, value in terms.items():
            if key != "out_of_recording":
                self.assertEqual(value[-1], 0, key)

    def test_explicit_weights_compose_and_coverage_cuts_have_zero_reward(self):
        d = Drive()
        for tick in range(4):
            d.put(tick, 0, actor(3.), kind=4)
        terms = d.step(pose(1.5, vx=2.), 1.5)
        self.assertEqual(combine_reward(terms, {}).item(), 0)
        self.assertEqual(combine_reward(terms, {"progress_m": 2, "object_contacts": -1}).item(), 2.)
        self.assertEqual(combine_reward(terms, {"out_of_recording": -100, "right_on_red": 10}).item(), 0.)
        self.assertEqual(combine_reward(terms, {"contacts": -1, "object_contacts": -2}).item(), -3.)
        cut = dict(terms, out_of_recording=np.array([True]))
        self.assertEqual(combine_reward(cut, {"contacts": -1, "out_of_recording": -100}).item(), 0.)
        with self.assertRaises(ValueError):
            combine_reward(terms, {"crashes": -1})


if __name__ == "__main__":
    unittest.main()

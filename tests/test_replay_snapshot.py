"""Synthetic exact-resume tests using only replay's public state interface."""
from dataclasses import fields, replace
from pathlib import Path
import unittest

import numpy as np

from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ado.brain.replay.dynamics import TableResponse


def fixture():
    # Logged ego stays safely behind three objects. The live policy advances
    # into all three, growing the scorer's initially two-column contact table.
    n = 30
    ego = np.zeros((n, 5), np.float32)
    ego[:, 3] = 6.
    actors = np.zeros((n, 3, 9), np.float32)
    actors[..., 0] = 3.4
    actors[..., 1] = [-.2, 0, .2]
    actors[..., 5:7] = [1., .4]
    lights = np.zeros((n, 1, 2), np.float32)
    lights[..., 0] = 3.
    scenario = Scenario(
        path=Path("test-road.npz"), meta=dict(map="road", seed=13, scope_actors="world", scope_lights="world"),
        hazards=[], recorded={}, route_xy=np.array([[0, 0], [90, 0]], np.float32),
        ego_offset=np.zeros(2, np.float32), ego_half=np.array([2., .8], np.float32),
        ego=ego, station=np.zeros(n, np.float32), limit_kmh=np.full(n, 36., np.float32),
        controls=np.zeros((n, 3), np.float32), chosen=np.zeros(n, np.int8), tick_ok=np.ones(n, bool),
        actors=actors, actor_kind=np.tile(np.array([1, 3, 4], np.int8), (n, 1)),
        actor_id=np.tile(np.array([11, -1, 13], np.int32), (n, 1)),
        lights=lights, light_state=np.ones((n, 1), np.int8), light_id=np.ones((n, 1), np.int32),
        route_signals=np.array([[3., 3., 0.]], np.float32))
    pieces = np.empty((0, 10, 2), np.float32)
    town = MapPack(pieces, pieces, np.array([-10., -8.]), .25, np.ones((64, 128), np.uint8),
                   np.zeros((64, 128), np.float32), np.zeros((64, 128), bool))
    return ScenarioBank([scenario]), town


def pure_sampler(pool, count, rng):
    return pool.sample(count, rng)


class Cursor:
    def __init__(self, offset=3):
        self.offset = offset
        self.cursor = 0

    def __call__(self, pool, count, rng):
        ticks = pool.starts[0]
        result = [(0, ticks[(self.cursor + self.offset + n) % len(ticks)]) for n in range(count)]
        self.cursor += count
        return result

    def snapshot_key(self):
        return self.offset

    def snapshot(self):
        return self.cursor

    def restore(self, state):
        self.cursor = state


class ReplaySnapshotTests(unittest.TestCase):
    def setUp(self):
        self.bank, self.town = fixture()
        self.paths = np.broadcast_to(np.column_stack((np.arange(1, 9) * 1.5, np.arange(1, 9) * .01)), (2, 8, 2))

    def environment(self, **options):
        defaults = dict(episode_ticks=6, warmup_ticks=2, sampler="uniform", details=True)
        defaults.update(options)
        return ReplayEnv(self.bank, self.town, 2, **defaults)

    def assertSame(self, left, right):
        if isinstance(left, np.ndarray):
            self.assertEqual(left.dtype, right.dtype)
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertSame(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assertSame(a, b)
        else:
            self.assertEqual(left, right)

    def compare_steps(self, first, other, count):
        for _ in range(count):
            self.assertSame(first.observe(), other.observe())
            a, b = first.step(self.paths), other.step(self.paths)
            for f in fields(a):
                self.assertSame(getattr(a, f.name), getattr(b, f.name))
            self.assertSame(first.terminal_observation(a), other.terminal_observation(b))
        self.assertSame(first.snapshot(), other.snapshot())

    def test_warmup_and_scored_slots_with_active_contact_and_signal_history(self):
        source = self.environment()
        source.step(self.paths)
        warm = source.snapshot()
        other = self.environment(seed=90)
        other.restore(warm)
        self.compare_steps(source, other, 17)

        source = self.environment()
        source.step(self.paths)
        source.step(self.paths)
        self.assertTrue((source.step(self.paths).terms["contacts"] == 3).all())
        source.reset((0, 4), slots=[1])
        mixed = source.snapshot()
        self.assertSame(mixed["slots"]["warmup_remaining"], np.array([0, 2], dtype=np.intp))
        self.assertEqual(mixed["contacts"]["count"].tolist(), [3, 0])
        self.assertGreater(mixed["contacts"]["keys"].shape[1], 2)
        self.assertTrue(mixed["recorded_approaches"])
        self.assertTrue(mixed["last_events"])
        self.assertEqual(warm["slots"]["warmup_remaining"].tolist(), [1, 1])
        other.restore(mixed)
        self.assertSame(other.snapshot(), mixed)
        self.compare_steps(source, other, 17)
        # A consumer can retain, reuse or mutate its copy without changing the live env.
        other.restore(mixed)
        mixed["tracks"]["pose"].fill(-100.)
        self.assertFalse((other.snapshot()["tracks"]["pose"] == -100.).any())

    def test_separated_contact_reentry_remains_in_cooldown(self):
        scene = self.bank.scenarios[0]
        actors = scene.actors.copy()
        actors[7, 0, 0] = 4.5
        self.bank = ScenarioBank([replace(scene, actors=actors)])
        options = dict(warmup_ticks=0, sampler=None)
        source = self.environment(**options)
        source.reset([(0, 5), (0, 5)])
        self.assertEqual(source.step(self.paths).terms["contacts"].tolist(), [3, 3])
        source.step(self.paths)  # The vehicle and ego separate for one tick.
        other = self.environment(**options)
        other.restore(source.snapshot())
        first, restored = source.step(self.paths), other.step(self.paths)
        self.assertEqual(first.events[0][0]["reason"], "cooldown")
        self.assertEqual(first.terms["contacts"].tolist(), [0, 0])
        self.assertSame(first.events, restored.events)
        self.assertSame(first.terms, restored.terms)

    def test_warmup_warning_survives_release_and_restore_but_clears_on_episode_reset(self):
        scene = self.bank.scenarios[0]
        seen = np.zeros_like(scene.light_state)
        seen[0, 0] = 2  # The only warning is the first warm-up observation.
        ego = scene.ego.copy()
        ego[:, 0] = .6 * np.arange(len(ego))  # Warm-up follows the recorded 6 m/s approach.
        lights = scene.lights.copy()
        lights[:, 0, 0] = 10.
        self.bank = ScenarioBank([replace(scene, ego=ego, station=ego[:, 0], lights=lights, light_seen=seen,
                                          route_signals=np.array([[10., 10., 0.]], np.float32),
                                          actor_kind=np.zeros_like(scene.actor_kind))])
        options = dict(sampler=None, warmup_ticks=12, episode_ticks=12)
        live = self.environment(**options)
        obs = live.reset([(0, 12)] * 2)
        np.testing.assert_array_equal(obs["controls"][:, 0, 3], [1, 1])
        live.step(self.paths)
        live.reset((0, 13), slots=[1])  # This new episode starts at tick 1 and misses the warning.
        for _ in range(13):
            live.step(self.paths)
        self.assertTrue((live.elapsed_ticks > 0).all())
        self.assertTrue((live.station + scene.ego_half[0] < 13.).all())  # Still short of the crossing.
        state = live.snapshot()
        restored, legacy = self.environment(**options), self.environment(**options)
        restored.restore(state)
        legacy.restore(dict(state, version=2))  # Old sightings had no braking-room qualification.
        self.assertFalse(legacy.snapshot()["seen_history"].any())
        old = dict(state, version=1)
        del old["seen_history"]
        legacy.restore(old)
        totals = np.zeros((3, 2), int)
        while True:
            original, copy, old_copy = (env.step(self.paths) for env in (live, restored, legacy))
            self.assertSame(original.terms, copy.terms)
            self.assertSame(original.events, copy.events)
            totals += [copy.terms["red_lights"], copy.terms["unseen_red"], old_copy.terms["unseen_red"]]
            if original.done.any():
                break
        np.testing.assert_array_equal(totals, [[1, 0], [0, 1], [1, 1]])

    def test_release_overlap_and_prior_slow_are_visible_after_restore(self):
        scene = self.bank.scenarios[0]
        ego = scene.ego.copy()
        ego[4, 3] = 0.
        route = np.array([[0., 0.], [7., 0.], [7., 60.]], np.float32)
        self.bank = ScenarioBank([replace(scene, ego=ego, route_xy=route)])
        options = dict(warmup_ticks=0, episode_ticks=12, sampler=None, margin=.5)
        source = self.environment(**options)
        source.reset([(0, 6), (0, 7)])
        self.assertEqual(len(source.release_events[0]), 3)
        state = source.snapshot()
        self.assertEqual(state["slow_tick"][:, 0].tolist(), [6, 7])
        other = self.environment(**options)
        other.restore(state)
        self.assertSame(source.release_events, other.release_events)
        self.assertSame(source.nearest_gap_m, other.nearest_gap_m)
        allowed = np.zeros(2, int)
        for _ in range(11):
            a, b = source.step(self.paths), other.step(self.paths)
            self.assertSame(a.terms, b.terms)
            self.assertSame(a.events, b.events)
            allowed += a.terms["right_on_red"]
        self.assertEqual(allowed.tolist(), [1, 1])

    def test_empty_and_partial_fixed_start_snapshots(self):
        first, other = self.environment(sampler=None), self.environment(sampler=None)
        empty = first.snapshot()
        first.reset((0, 10), slots=[1])
        partial = first.snapshot()
        other.restore(partial)
        with self.assertRaises(RuntimeError):
            other.observe()
        first.reset((0, 12), slots=[0])
        other.reset((0, 12), slots=[0])
        self.compare_steps(first, other, 9)
        other.restore(empty)
        self.assertSame(other.snapshot(), empty)

    def test_rejects_changed_inputs_settings_and_invalid_counters_before_mutation(self):
        state = self.environment().snapshot()
        for key, value in (("episode_ticks", 5), ("warmup_ticks", 0), ("pass_v2", True),
                           ("response", TableResponse()), ("margin", .1), ("sampler", None),
                           ("details", False), ("profile", True)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.environment(**{key: value}).restore(state)
        other = self.environment()
        other.step(self.paths)
        prior = other.snapshot()
        with self.assertRaisesRegex(ValueError, "fields"):
            other.restore(dict(state, unexpected=0))
        with self.assertRaisesRegex(ValueError, "fields"):
            other.restore(dict(state, slots=dict(state["slots"], unknown_array=state["slots"]["ego"])))
        state["slots"]["warmup_remaining"][0] = 7
        with self.assertRaisesRegex(ValueError, "counters"):
            other.restore(state)
        self.assertSame(prior, other.snapshot())
        changed = self.bank.scenarios[0].controls.copy()
        changed[0, 0] += .2
        self.bank = ScenarioBank([replace(self.bank.scenarios[0], controls=changed)])
        with self.assertRaisesRegex(ValueError, "bank"):
            self.environment().restore(prior)
        self.bank, self.town = fixture()
        self.town = replace(self.town, origin=self.town.origin + 1.)
        with self.assertRaisesRegex(ValueError, "map"):
            self.environment().restore(prior)

    def test_sampler_cursor_and_pure_sampler_resume_across_autoresets(self):
        for sampler in (Cursor, lambda: pure_sampler):
            first = self.environment(sampler=sampler())
            first.reset(slots=[1])
            other = self.environment(sampler=sampler())
            other.restore(first.snapshot())
            self.compare_steps(first, other, 19)
        state = self.environment(sampler=Cursor()).snapshot()
        with self.assertRaisesRegex(ValueError, "sampler"):
            self.environment(sampler=Cursor(9)).restore(state)

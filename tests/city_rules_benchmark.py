"""Offline City.step benchmark with reproducible observations from a native CARLA map.

From the repo root, with ADO_MAP_XODR set and NumPy's thread count set to one:
    python -m tests.city_rules_benchmark
    python -m tests.city_rules_benchmark --compare native
    python -m tests.city_rules_benchmark --engine native

Actor and controller callbacks are local. Commands are recorded without changing the
prescribed trajectories, so independent City instances see the very same inputs.
"""

import argparse
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from functools import partial
import math
import os
from pathlib import Path
import random
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import carla
import numpy as np

from ado.brain import roam


DT = 0.1
JUNCTION_189 = (-48.0, 20.0)
RULES = ("_people", "_yield", "_crossing_waits", "_look", "_closures", "_bends", "_guard", "_gaps",
         "_nudge", "_keep_walking")
NATIVE_QUERIES = ("map.", "waypoint.", "junction.")


def load_map(path=None):
    source = Path(path or os.environ.get("ADO_MAP_XODR") or ".local/maps/Town10HD_Opt.xodr")
    return carla.Map("Town10HD_Opt", source.read_text(encoding="utf-8"))


def coordinates(at):
    return at.x, at.y, at.z


def lane_key(wp):
    return wp.road_id, wp.section_id, wp.lane_id


def spread(pool, count, rng):
    """Place actors across the pool with a deterministic seeded first choice."""
    if not 0 <= count <= len(pool):
        raise ValueError(f"cannot place {count} vehicles on {len(pool)} sampled waypoints")
    if not count:
        return []
    xy = np.array([coordinates(w.transform.location)[:2] for w in pool])
    centre = xy.mean(axis=0)
    close = np.argsort(np.square(xy - centre).sum(axis=1), kind="stable")[:12]
    current = int(rng.choice(close))
    distances = np.full(len(pool), np.inf)
    result = []
    for _ in range(count):
        result.append(pool[current])
        distances = np.minimum(distances, np.square(xy - xy[current]).sum(axis=1))
        distances[current] = -1.0
        current = int(distances.argmax())
    return result


class Actor:
    def __init__(self, ident, type_id, events, reads, extent=(2.4, 0.9)):
        self.id, self.type_id, self.is_alive = ident, type_id, True
        self.events, self.reads = events, reads
        self.bounding_box = carla.BoundingBox(carla.Location(z=0.75), carla.Vector3D(*extent, 0.75))
        self.transform = carla.Transform()
        self.velocity = self.angular_velocity = carla.Vector3D()
        self.red = False
        self.action = ("LaneFollow", None)

    def _read(self, name, value):
        if self.reads is not None:
            self.reads[name] += 1
        return value

    def get_transform(self):
        return self._read("actor.get_transform", self.transform)

    def get_location(self):
        return self._read("actor.get_location", self.transform.location)

    def get_velocity(self):
        return self._read("actor.get_velocity", self.velocity)

    def get_angular_velocity(self):
        return self._read("actor.get_angular_velocity", self.angular_velocity)

    def is_at_traffic_light(self):
        return self._read("actor.is_at_traffic_light", self.red)

    def get_traffic_light(self):
        return self._read("actor.get_traffic_light", None)

    def get_traffic_light_state(self):
        return self._read("actor.get_traffic_light_state", carla.TrafficLightState.Red)

    def go_to_location(self, at):
        self.events.append(("go_to_location", self.id, coordinates(at)))

    def set_max_speed(self, pace):
        self.events.append(("set_max_speed", self.id, pace))


class TrafficManager:
    def __init__(self, events, profiler):
        self.events, self.profiler = events, profiler

    @staticmethod
    def _action(actor):
        return actor.action

    def get_next_action(self, actor):
        if self.profiler is None or not self.profiler.queries:
            return self._action(actor)
        action, wp = self.profiler.query("TM stub get_next_action", self._action, actor)
        return action, self.profiler.waypoint(wp)

    def set_desired_speed(self, actor, kmh):
        self.events.append(("set_desired_speed", actor.id, kmh))

    def vehicle_percentage_speed_difference(self, actor, pace):
        self.events.append(("vehicle_percentage_speed_difference", actor.id, pace))

    def force_lane_change(self, actor, right):
        self.events.append(("force_lane_change", actor.id, right))

    def auto_lane_change(self, actor, enabled):
        self.events.append(("auto_lane_change", actor.id, enabled))


class World:
    def __init__(self, road_map, reads):
        self.map, self.reads = road_map, reads
        self.actors, self.navigation = {}, []
        self.nav_cursor = 0

    def get_map(self):
        return self.map

    def get_settings(self):
        return SimpleNamespace(fixed_delta_seconds=DT)

    def get_actors(self):
        if self.reads is not None:
            self.reads["world.get_actors"] += 1
        return self

    def filter(self, pattern):
        return [actor for actor in self.actors.values() if fnmatchcase(actor.type_id, pattern)]

    def get_actor(self, ident):
        if self.reads is not None:
            self.reads["world.get_actor"] += 1
        return self.actors.get(ident)

    def get_random_location_from_navigation(self):
        if self.reads is not None:
            self.reads["world navigation stub"] += 1
        if not self.navigation:
            return None
        at = self.navigation[self.nav_cursor % len(self.navigation)]
        self.nav_cursor += 1
        return at


def vehicle_track(start, speed, frames, rng, classify, with_target):
    route = [start]
    for _ in range(frames + 55):
        options = sorted(route[-1].next(max(speed, 5.0) * DT), key=lane_key)
        route.append(rng.choice(options) if options else route[-1])
    result = []
    for frame in range(frames):
        # A stopped car keeps its approach and turn plan. A creeping one moves on the same lane.
        station = int(frame * min(speed / 5.0, 1.0))
        wp = route[station]
        pose = wp.transform
        moved = speed if len(route) > station + 1 and route[station + 1] is not wp else 0.0
        angle = math.radians(pose.rotation.yaw)
        velocity = carla.Vector3D(moved * math.cos(angle), moved * math.sin(angle), 0.0)
        previous = route[max(station - 1, 0)].transform.rotation.yaw
        turn = (pose.rotation.yaw - previous + 180.0) % 360.0 - 180.0
        angular = carla.Vector3D(0.0, 0.0, turn / DT if moved else 0.0)
        connector = next((way for way in route[station:station + 50] if way.is_junction), None)
        action = classify(connector) if connector is not None else "LaneFollow"
        result.append((pose, velocity, angular, (action, connector if with_target else None)))
    return result


def walker_track(road_map, wp, mode, frames, crossings, phase):
    """Pick an actual road edge and prescribe toward-kerb, across-road, or pavement motion."""
    at = wp.transform.location
    heading = math.radians(wp.transform.rotation.yaw)
    fx, fy = math.cos(heading), math.sin(heading)

    def offset(along, across):
        return carla.Location(at.x + along * fx - across * fy, at.y + along * fy + across * fx, at.z + 0.05)

    def in_road(point):
        return (road_map.get_waypoint(point, project_to_road=False, lane_type=carla.LaneType.Driving) is not None
                or any(roam._inside(polygon, point.x, point.y) for polygon in crossings))

    sign = -1 if phase % 2 else 1
    edge = next((s / 4.0 for s in range(4, 61) if not in_road(offset(0.0, sign * s / 4.0))), 15.0)
    pavement = offset(0.0, sign * (edge + 0.65))
    if mode == "crossing":
        track = [offset(0.14 * i * DT, sign * max(-edge, -0.9 + 0.72 * i * DT)) for i in range(frames)]
    elif mode == "standing":
        track = [offset(0.0, 0.3)] * frames
    elif mode == "kerb":
        track = [offset(0.0, sign * (edge + 1.6 - min(1.12, 0.88 * max(i * DT - (phase % 7) * 0.1, 0.0))))
                 for i in range(frames)]
    else:
        track = [offset(0.84 * i * DT, sign * (edge + 1.4)) for i in range(frames)]
    target = offset(2.0 if phase % 11 == 0 else 15.0, sign * (edge + 1.4))
    return track, target, pavement if not in_road(pavement) else None


class Scene:
    def __init__(self, city, vehicle_tracks, walker_tracks, staged, events, reads):
        self.city, self.vehicle_tracks, self.walker_tracks = city, vehicle_tracks, walker_tracks
        self.staged, self.events, self.reads = staged, events, reads
        self.frame = None

    def advance(self, frame):
        self.frame = frame
        self.events.clear()
        if self.reads is not None:
            self.reads.clear()
        for actor, samples in self.vehicle_tracks:
            actor.transform, actor.velocity, actor.angular_velocity, actor.action = samples[frame]
        for actor, samples in self.walker_tracks:
            actor.transform = carla.Transform(samples[frame])

    def step(self, frame):
        if self.frame != frame:
            self.advance(frame)
        self.city.step(frame * DT, staged=self.staged)

    def snapshot(self):
        city = self.city
        return dict(commands=tuple(self.events), why=dict(city.why), held=dict(city.held), last_cmd=dict(city.last_cmd),
                    out_now=frozenset(city._out_now), paused=dict(city.paused), released=dict(city.released),
                    waiting=dict(city.waiting), waited=dict(city.waited), stats=dict(city.stats),
                    goals={wid: (brain.id, coordinates(at), pace) for wid, (brain, at, pace) in city.goal.items()},
                    guarded=dict(city._guarded), waiting_gap=dict(city._waiting_gap), giving_way=dict(city._giving_way),
                    junction_entry=dict(city._junction_entry), trail=dict(city.trail), still=dict(city.still),
                    nudged=dict(city.nudged), merging=dict(city.merging), sent_off=dict(city.sent_off),
                    on_road_since=dict(city.on_road_since), refused=frozenset(city.refused))


def make_scene(road_map, name="spread", seed=0, vehicles=35, walkers=50, *, city_type=roam.City, profiler=None,
               frames=100):
    rng = random.Random(seed)
    waypoints = sorted(road_map.generate_waypoints(2.0), key=lambda wp: (*lane_key(wp), wp.s))
    if name == "spread":
        pool = [wp for wp in waypoints if not wp.is_junction]
    elif name == "busy":
        pool = [wp for wp in waypoints if math.dist(coordinates(wp.transform.location)[:2], JUNCTION_189) <= 42.0]
    else:
        raise ValueError(f"unknown scene {name!r}")
    starts = spread(pool, vehicles, rng)
    junctions = {}

    def classify(wp):
        jid = wp.junction_id
        if jid not in junctions:
            junctions[jid] = {lane_key(start): (start, end) for start, end in
                              wp.get_junction().get_waypoints(carla.LaneType.Driving)}
        start, end = junctions[jid].get(lane_key(wp), (wp, wp))
        angle = (end.transform.rotation.yaw - start.transform.rotation.yaw + 180.0) % 360.0 - 180.0
        return "Left" if angle < -30.0 else "Right" if angle > 30.0 else "Straight"

    events, reads = [], Counter() if profiler is not None and profiler.queries else None
    world = World(profiler.map(road_map) if reads is not None else road_map, reads)
    city = city_type(world, TrafficManager(events, profiler), rng, seed, rules=roam.CITY)
    cars, people = [], []
    for i, start in enumerate(starts):
        extent = (2.7, 1.0) if i % 9 == 0 else (2.15, 0.88) if i % 3 == 0 else (2.4, 0.95)
        car = Actor(1 + i, "vehicle.fixture", events, reads, extent)
        speed = (0.7 if i % 8 == 0 else 0.0) if i % 2 == 0 else 5.0 + 1.05 * (i % 5)
        car.red = speed == 0.0 and i % 7 == 0
        cars.append((car, vehicle_track(start, speed, frames, rng, classify, with_target=i % 3 == 0)))
        city.vehicles.append(car)
        city.pace[car.id] = rng.uniform(-10.0, 15.0)
        world.actors[car.id] = car

    anchors = list(starts or spread(pool, min(walkers, 20), rng))
    rng.shuffle(anchors)
    for i in range(walkers):
        walker = Actor(1001 + i, "walker.pedestrian.fixture", events, reads)
        brain = Actor(2001 + i, "controller.ai.walker", events, reads)
        anchor = anchors[i % len(anchors)]
        ahead = sorted(anchor.next(4.0 + 2.0 * (i % 5)), key=lane_key)
        mode = ("crossing", "pavement", "kerb", "pavement", "kerb", "standing", "pavement")[i % 7]
        track, target, pavement = walker_track(road_map, rng.choice(ahead) if ahead else anchor, mode, frames,
                                               city.crossings, i)
        if pavement is not None:
            world.navigation.append(pavement)
        city.walkers.append(walker)
        city.walker_of[walker.id] = walker
        city.pairs.append((brain, walker))
        city.goal[walker.id] = (brain, target, 0.9 + 0.2 * (i % 5))
        if mode == "standing" and i == 5:
            city.on_road_since[walker.id] = (-4.0, track[0].x, track[0].y)
        people.append((walker, track))
        world.actors[walker.id] = walker
        world.actors[brain.id] = brain

    staged = ()
    plain = [wp for start in starts for wp in start.next(16.0) if not wp.is_junction and not start.is_junction]
    if plain:
        wp = plain[0]
        cone = Actor(3001, "static.prop.trafficcone", events, reads)
        cone.transform = wp.transform
        staged = (SimpleNamespace(kind="cones", actors=[cone], wp=profiler.waypoint(wp) if reads is not None else wp,
                                  beside=None),)
        world.actors[cone.id] = cone
    if profiler is not None:
        profiler.install(city)
    return Scene(city, cars, people, staged, events, reads)


class WaypointQueries:
    def __init__(self, target, profile):
        self.target, self.profile = target, profile

    def __getattr__(self, name):
        return getattr(self.target, name)

    def next(self, metres):
        return [self.profile.waypoint(wp) for wp in self.profile.query("waypoint.next", self.target.next, metres)]

    def previous(self, metres):
        return [self.profile.waypoint(wp) for wp in self.profile.query("waypoint.previous", self.target.previous, metres)]

    def get_junction(self):
        junction = self.profile.query("waypoint.get_junction", self.target.get_junction)
        return JunctionQueries(junction, self.profile)


class JunctionQueries:
    def __init__(self, target, profile):
        self.target, self.profile = target, profile

    def get_waypoints(self, lane_type):
        pairs = self.profile.query("junction.get_waypoints", self.target.get_waypoints, lane_type)
        return [(self.profile.waypoint(start), self.profile.waypoint(end)) for start, end in pairs]


class MapQueries:
    def __init__(self, target, profile):
        self.target, self.profile = target, profile

    def get_waypoint(self, *args, **kwargs):
        point = self.profile.query("map.get_waypoint", self.target.get_waypoint, *args, **kwargs)
        return self.profile.waypoint(point)

    def get_crosswalks(self):
        return self.profile.query("map.get_crosswalks", self.target.get_crosswalks)


class Profile:
    def __init__(self, queries=False):
        self.queries = queries
        self.phase = "step"
        self.calls = Counter()
        self.query_ns = Counter()
        self.rules = defaultdict(list)

    def clear(self):
        self.calls.clear()
        self.query_ns.clear()
        self.rules.clear()

    def install(self, city):
        def timed(name, method):
            def run(*args, **kwargs):
                previous = self.phase
                self.phase = "_guard_cached" if name == "_guard" and city._tick % 2 == 0 else name
                start = perf_counter_ns()
                try:
                    return method(*args, **kwargs)
                finally:
                    self.rules[self.phase].append(perf_counter_ns() - start)
                    self.phase = previous
            return run

        for name in RULES:
            setattr(city, name, timed(name, getattr(city, name)))

    def query(self, name, callback, *args, **kwargs):
        start = perf_counter_ns()
        result = callback(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        key = self.phase, name
        self.calls[key] += 1
        self.query_ns[key] += elapsed
        return result

    def waypoint(self, wp):
        return WaypointQueries(wp, self) if wp is not None else None

    def map(self, road_map):
        return MapQueries(road_map, self)


def median_p95(samples):
    return tuple(float(ms) for ms in np.percentile(samples, (50, 95)) / 1e6)


def run_benchmark(road_map, name, seed, ticks, warmup, city_types, *, profiling=True):
    """Build independent instances and alternate their execution order on each timed frame."""
    frames = ticks + warmup
    engines = [(label, make_scene(road_map, name, seed, city_type=city_type, frames=frames))
               for label, city_type in city_types.items()]
    print(f"{name}, seed {seed}, {ticks} measured ticks after {warmup} warmup", flush=True)
    elapsed, commands = defaultdict(list), defaultdict(Counter)
    for frame in range(frames):
        for label, scene in engines if frame % 2 == 0 else reversed(engines):
            scene.advance(frame)
            start = perf_counter_ns()
            scene.step(frame)
            duration = perf_counter_ns() - start
            if frame >= warmup:
                elapsed[label].append(duration)
                commands[label].update(event[0] for event in scene.events)
    for label, scene in engines:
        print(f"  {label} unwrapped median/p95 ms {median_p95(elapsed[label])}; commands {dict(commands[label])}", flush=True)
        print(f"    stats {scene.city.stats}", flush=True)
        if scene.city.stats.get("lost_commands"):
            raise RuntimeError("fixture dropped a city step")
    if len(engines) == 2:
        reference, candidate = (elapsed[label] for label, _ in engines)
        print(f"  paired median reference/candidate ratio {np.median(np.array(reference) / candidate):.3f}x", flush=True)
    if not profiling:
        return dict(elapsed)

    reports = []
    inside = roam._inside
    for queries in (False, True):
        profile = Profile(queries)
        scene = make_scene(road_map, name, seed, city_type=next(iter(city_types.values())), profiler=profile, frames=frames)
        setup = [(key, profile.calls[key], ns) for key, ns in profile.query_ns.items()]
        durations, callbacks = [], Counter()

        def crosswalk(polygon, x, y):
            return profile.query("crosswalk.contains (Python)", inside, polygon, x, y)

        with patch.object(roam, "_inside", crosswalk if queries else inside):
            for frame in range(frames):
                if frame == warmup:
                    profile.clear()
                scene.advance(frame)
                start = perf_counter_ns()
                scene.step(frame)
                duration = perf_counter_ns() - start
                if frame >= warmup:
                    durations.append(duration)
                    if queries:
                        callbacks.update(scene.reads)
        reports.append((profile, setup, durations, callbacks))
    (bare, _, bare_ticks, _), (wrapped, setup, wrapped_ticks, callbacks) = reports
    print(f"  function timers only median/p95 ms {median_p95(bare_ticks)}", flush=True)
    print(f"  query-proxy median/p95 ms {median_p95(wrapped_ticks)}; actor/world read callbacks {dict(callbacks)}", flush=True)
    print(f"  setup query counts and elapsed ms {[(query, n, round(ns / 1e6, 4)) for (_, query), n, ns in setup]}")
    totals, counts = Counter(), Counter()
    for (phase, query), ns in wrapped.query_ns.items():
        totals[query] += ns
        counts[query] += wrapped.calls[phase, query]
    native_total = sum(ns for query, ns in totals.items() if query.startswith(NATIVE_QUERIES))
    print(f"  mean native map ms/tick {native_total / ticks / 1e6:.3f}; "
          f"share of function-timed whole step {native_total / sum(bare_ticks):.1%}")
    print(f"  all queries calls / total ms {[(q, counts[q], round(ns / 1e6, 3)) for q, ns in totals.items()]}")
    for name, calls in bare.rules.items():
        query_times = {query: ns for (phase, query), ns in wrapped.query_ns.items() if phase == name}
        native = sum(ns for query, ns in query_times.items() if query.startswith(NATIVE_QUERIES))
        all_queries = sum(query_times.values())
        print(f"    {name}: {len(calls)}/{ticks} calls, median/p95 ms {median_p95(calls)}, "
              f"mean native ms/call {native / len(calls) / 1e6:.4f}, map share {native / max(sum(calls), 1):.1%}, "
              f"mean remaining ms/call {(sum(calls) - all_queries) / len(calls) / 1e6:.4f}")
        if query_times:
            print(f"      query calls / total ms {[(q, wrapped.calls[name, q], round(ns / 1e6, 3)) for q, ns in query_times.items()]}")
    return dict(elapsed)


def verify_benchmark(road_map, name, seed, frames):
    from tests.test_city_native import CAP_TOLERANCE, assert_decisions

    expected = make_scene(road_map, name, seed, city_type=partial(roam.City, rules_engine="python"), frames=frames)
    actual = make_scene(road_map, name, seed, city_type=partial(roam.City, rules_engine="native"), frames=frames)
    check = TestCase()
    for frame in range(frames):
        expected.step(frame)
        actual.step(frame)
        assert_decisions(check, expected.snapshot(), actual.snapshot(), f"{name} frame {frame}")
    print(f"  commands and state matched on all {frames} frames at {CAP_TOLERANCE:g} absolute tolerance", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--scene", choices=("spread", "busy", "both"), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--engine", choices=("python", "native"), default="python", help="first engine (default: python)")
    parser.add_argument("--compare", choices=("python", "native"), help="interleave and verify an independent second engine")
    parser.add_argument("--no-profile", action="store_true", help="omit the two instrumented reference passes")
    args = parser.parse_args()
    if args.ticks < 10 or args.warmup < 1:
        parser.error("use at least ten timed frames and one warmup frame")
    if args.compare == args.engine:
        parser.error("--compare must select the other engine")
    city_types = {name: partial(roam.City, rules_engine=name) for name in (args.engine, args.compare) if name is not None}
    road_map = load_map(args.map)
    print(f"{roam.CITY_VERSION}, offline Town10HD", flush=True)
    for name in ("spread", "busy") if args.scene == "both" else (args.scene,):
        run_benchmark(road_map, name, args.seed, args.ticks, args.warmup, city_types,
                      profiling=not args.no_profile and args.engine == "python" and args.compare is None)
        if args.compare is not None:
            verify_benchmark(road_map, name, args.seed, args.ticks + args.warmup)


if __name__ == "__main__":
    main()

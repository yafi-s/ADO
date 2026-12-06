"""Differential checks on Town10HD OpenDRIVE geometry without a simulator.

Run with ADO_MAP_XODR pointing to Town10HD_Opt.xodr and the city-rules library built.
Each randomized case has its own seed and starts with fresh City state.
"""
import math
import os
import random
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ado.brain import roam

HL, HW = 2.3, 0.95
MOVER_HL, MOVER_HW = 2.4, 0.95
MOVER_MPS, MOVER_S = 7.3, 3.0
SCENES = 2048
FIRST_SEED = 72301
CAP_TOLERANCE = 1e-9

# Fixed geometry from the round-six mapbar. Kept here so the complete fixture
# runs directly from the checkout with a local Town10HD OpenDRIVE file.
def _outline(x, y, yaw, half_len, half_wide, step=0.5):
    """Points round a vehicle's box no more than `step` apart (the bar's own: it leans on nothing in the rule)."""
    along = np.linspace(-half_len, half_len, int(math.ceil(2 * half_len / step)) + 1)
    across = np.linspace(-half_wide, half_wide, int(math.ceil(2 * half_wide / step)) + 1)
    local = np.concatenate([np.column_stack([along, np.full_like(along, -half_wide)]),
                            np.column_stack([along, np.full_like(along, half_wide)]),
                            np.column_stack([np.full_like(across, -half_len), across]),
                            np.column_stack([np.full_like(across, half_len), across])])
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.column_stack([x + local[:, 0] * cos - local[:, 1] * sin, y + local[:, 0] * sin + local[:, 1] * cos])


# ---------------------------------------------------------------------------------------------------------------
# Scenes (fixed)
def connectors(road_map):
    """Every way through every junction: dict(junction, key, entry, turn, xy (n, 2) every metre, yaw (n,), half,
    start waypoint)."""
    seen, ways = set(), []
    carla = roam._carla()
    for wp in road_map.generate_waypoints(2.0):
        if not wp.is_junction or wp.junction_id in seen:
            continue
        seen.add(wp.junction_id)
        for start, end in wp.get_junction().get_waypoints(carla.LaneType.Driving):
            walk = [start] + list(start.next_until_lane_end(1.0))
            before = start.previous(1.0)
            if len(walk) < 6 or len(before) != 1:
                continue
            xy = np.array([(w.transform.location.x, w.transform.location.y) for w in walk])
            yaw = np.array([w.transform.rotation.yaw for w in walk])
            turned = (yaw[-1] - yaw[0] + 180.0) % 360.0 - 180.0
            ways.append(dict(junction=wp.junction_id, key=(start.road_id, start.lane_id),
                             entry=(before[0].road_id, before[0].lane_id), xy=xy, yaw=yaw,
                             half=0.5 * start.lane_width, start=start,
                             turn="Left" if turned < -30.0 else "Right" if turned > 30.0 else "Straight"))
    return ways


def crossing(a, b):
    """(index on a, index on b, angle) where way b crosses way a, or None."""
    d = np.hypot(a["xy"][:, None, 0] - b["xy"][None, :, 0], a["xy"][:, None, 1] - b["xy"][None, :, 1])
    i, j = np.unravel_index(np.argmin(d), d.shape)
    if d[i, j] > 0.8:
        return None
    angle = abs((a["yaw"][i] - b["yaw"][j] + 180.0) % 360.0 - 180.0)
    return (int(i), int(j), float(angle)) if 30.0 <= angle <= 150.0 else None


def upstream(way, j, metres):
    """Pose (x, y, yaw) `metres` back along a way from its point j, running back into the lane it comes from."""
    if j - metres >= 0:
        k = int(round(j - metres))
        return float(way["xy"][k, 0]), float(way["xy"][k, 1]), float(way["yaw"][k])
    back = way["start"].previous(metres - j)
    if not back:
        return None
    t = back[0].transform
    return t.location.x, t.location.y, t.rotation.yaw


def clear_of(points, way):
    return float(np.min(np.hypot(points[:, None, 0] - way["xy"][None, :, 0],
                                 points[:, None, 1] - way["xy"][None, :, 1]))) > way["half"]


def fixed_scenes(road_map):
    ways = connectors(road_map)
    out = dict(H=[], O=[], O2=[])
    for a in ways:
        for b in ways:
            if b["junction"] != a["junction"] or b is a or b["entry"] == a["entry"]:
                continue
            hit = crossing(a, b)
            if hit is None:
                continue
            i, j, angle = hit
            mover_b = upstream(b, j, MOVER_MPS * MOVER_S)
            if mover_b is None:
                continue
            back = HL + b["half"] / max(math.sin(math.radians(angle)), 0.5) + 1.0     # nose 1 m short of b's edge
            k = i - int(round(back))
            if k >= 0:
                pose = (float(a["xy"][k, 0]), float(a["xy"][k, 1]), float(a["yaw"][k]))
                if clear_of(_outline(*pose, HL, HW), b):
                    out["H"].append(dict(a=a, b=b, pose=pose, movers=[(b, mover_b)]))
            pose = (float(a["xy"][i, 0]), float(a["xy"][i, 1]), float(a["yaw"][i]))        # standing across b
            out["O"].append(dict(a=a, b=b, pose=pose, movers=[(b, mover_b)]))
            for c in ways:
                if c["junction"] != a["junction"] or c is a or c is b or c["entry"] in (a["entry"], b["entry"]):
                    continue
                further = crossing(a, c)
                if further is None or further[0] < i + HL + c["half"] + 1.0:
                    continue                                    # c must cross a beyond the vehicle's nose
                mover_c = upstream(c, further[1], MOVER_MPS * MOVER_S)
                if mover_c is None:
                    continue
                if not clear_of(_outline(*pose, HL, HW), c):
                    continue
                out["O2"].append(dict(a=a, b=b, c=c, pose=pose, movers=[(b, mover_b), (c, mover_c)]))
                break
    return out


def offset(pose, along, side):
    x, y, yaw = pose
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return x + along * cos - side * sin, y + along * sin + side * cos, yaw


class Vehicle:
    is_alive = True

    def __init__(self, vid, pose, speed, half_length=HL, half_width=HW, turn="LaneFollow",
                 rate=0.0, red=False):
        x, y, yaw = pose
        self.id, self.type_id, self.action = vid, f"vehicle.test{vid}", (turn, None)
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y), rotation=SimpleNamespace(yaw=yaw))
        angle = math.radians(yaw)
        self.velocity = SimpleNamespace(x=speed * math.cos(angle), y=speed * math.sin(angle), z=0.0)
        self.bounding_box = SimpleNamespace(extent=SimpleNamespace(x=half_length, y=half_width))
        self.rate, self.red = rate, red
        self.row = (self, x, y, yaw, speed, half_length, half_width)

    def get_transform(self):
        return self.transform

    def get_location(self):
        return roam._carla().Location(self.row[1], self.row[2], 0.0)

    def get_velocity(self):
        return self.velocity

    def get_angular_velocity(self):
        return SimpleNamespace(z=self.rate)

    def is_at_traffic_light(self):
        return self.red

    def get_traffic_light(self):
        return None

    def get_traffic_light_state(self):
        return roam._carla().TrafficLightState.Red if self.red else None


def make_city(engine, road_map, vehicles, seed, overrides=None, *, preset=roam.CITY):
    from tests.city_rules_benchmark import TrafficManager, World
    commands = []
    world = World(road_map, reads=None)
    world.actors = {v.id: v for v in vehicles}
    rules = dict(preset, rules_engine=engine, **(overrides or {}))
    city = roam.City(world, TrafficManager(commands, profiler=None), random.Random(seed), seed, rules)
    assert (city._native is not None) == (engine == "native")
    city.vehicles = list(vehicles)
    return city, commands


def fixed_vehicles(scene, coming):
    vehicles = [Vehicle(1, scene["pose"], 0.0, turn=scene["a"]["turn"])]
    if coming:
        for vid, (way, pose) in enumerate(scene["movers"], start=2):
            vehicles.append(Vehicle(vid, pose, MOVER_MPS, MOVER_HL, MOVER_HW, way["turn"]))
    return vehicles


def fixed_gap(engine, road_map, scene, coming):
    vehicles = fixed_vehicles(scene, coming)
    city, _ = make_city(engine, road_map, vehicles, 0)
    city._hero = None
    city._junction_entry[1] = scene["a"]["entry"]
    want = {}
    city._gaps([v.row for v in vehicles], {1}, want)
    return (want, city.why, city._out_now, city.stats, city._waiting_gap, city._junction_entry)


def waypoint_pose(wp):
    at, yaw = wp.transform.location, wp.transform.rotation.yaw
    return at.x, at.y, yaw


class LightReplay:
    """City.step with real Town10 waypoints and boxes; actors expose the recorded light association locally."""

    def __init__(self, test, road, engine, preset=roam.CITY):
        from tests.city_rules_benchmark import Actor
        self.test, self.carla = test, roam._carla()
        self.stop = road.get_waypoint(self.carla.Location(77.68, 24.90))
        test.assertEqual((self.stop.road_id, self.stop.lane_id), (21, -1))
        self.lamp = self.light(11, self.stop)
        self.car = Actor(778, "vehicle.ambulance.ford", [], reads=None)
        # The trace gives the physical front 3.18 m ahead of the origin. Its split between
        # half length and box offset was not logged. Exercise a nonzero offset with this same front.
        self.car.bounding_box = self.carla.BoundingBox(self.carla.Location(x=0.23, z=1.0),
                                                      self.carla.Vector3D(2.95, 1.0, 1.0))
        self.pose(76.57, 24.90, 1.18)
        self.city, self.commands = make_city(engine, road, [self.car], 22, dict(
            yield_to_walkers=False, walkers_look=False, merge_at_closures=False,
            keep_walking=False, curve_speed=False, keep_clear=False, gap_acceptance=False), preset=preset)
        self.city.pace[self.car.id] = 13.0   # observable restoration of this car's own cruising pace

    def light(self, ident, stop):
        # Put a parallel lane's stop first, upstream enough to give the opposite clearance decision.
        wrong, = stop.get_right_lane().previous(8.0)
        return Mock(spec=self.carla.TrafficLight, id=ident, is_alive=True, get_stop_waypoints=lambda: [wrong, stop],
                    get_state=Mock(return_value=self.carla.TrafficLightState.Red))

    @staticmethod
    def associate(car, lamp):
        car.is_at_traffic_light = lambda: lamp is not None
        car.get_traffic_light = lambda: lamp
        car.get_traffic_light_state = lambda: lamp.get_state() if lamp is not None else None

    def pose(self, x, y, speed):
        rotation = self.carla.Rotation(yaw=0.1)
        self.car.transform = self.carla.Transform(self.carla.Location(x, y), rotation)
        self.car.velocity = rotation.get_forward_vector() * speed

    def tick(self, now, lamp=None, hero=None):
        self.associate(self.car, lamp)
        self.commands.clear()
        self.city.step(now, hero=hero)
        self.test.assertEqual(self.city.stats.get("lost_commands", 0), 0)
        return list(self.commands)


def seed22_light(test, road, engine, entry_phase):
    replay = LightReplay(test, road, engine)
    # Prescribed positions and speeds at 10 Hz from 66.8 to 70.2. The original ambulance
    # followed this trajectory without a City hold. Positions stay fixed across both command replays.
    track = [(74.29, 5.23), (74.79, 4.83), (75.24, 4.21), (75.62, 3.60), (75.95, 2.99),
             (76.21, 2.38), (76.42, 1.78), (76.57, 1.18), (76.65, .59), (76.71, .59),
             (76.77, .62), (76.84, .68), (76.91, .79), (77.00, .97), (77.11, 1.14),
             (77.23, 1.31), (77.37, 1.49), (77.53, 1.66), (77.71, 1.83), (77.90, 2.00),
             (78.11, 2.18), (78.34, 2.35), (78.58, 2.52), (78.84, 2.70), (79.13, 2.91),
             (79.43, 3.16), (79.76, 3.45), (80.13, 3.77), (80.52, 4.14), (80.95, 4.41),
             (81.39, 4.40), (81.83, 4.30), (82.25, 4.28), (82.68, 4.20), (83.10, 4.21)]
    result = []
    for tenth, (x, speed) in enumerate(track, start=668):
        y = 24.89 if tenth == 668 else 24.90 if tenth <= 694 else 24.91
        replay.pose(x, y, speed)
        # The logged red entry is the origin's first outside-to-inside junction transition.
        wp = road.get_waypoint(replay.car.get_location())
        test.assertEqual(wp.is_junction, tenth == 702)
        if tenth == 702:
            replay.lamp.get_state.return_value = getattr(replay.carla.TrafficLightState, entry_phase)
        commands = replay.tick(tenth / 10, replay.lamp if tenth <= 675 else None)
        expected = []
        if tenth == 668:      # front bumper is already at the stop line on Red/Yellow
            expected = [("set_desired_speed", 778, 0.0)]
        elif tenth == 702:    # holds until actual junction entry rather than releasing at fixed +5 m
            expected = [("vehicle_percentage_speed_difference", 778, 13.0)]
        test.assertEqual(commands, expected, (engine, tenth))
        reason = replay.city.why.get(778)
        test.assertEqual(reason, "traffic light 11" if 668 <= tenth < 702 else None, (engine, tenth))
        test.assertEqual(len(replay.city.red_entries), int(tenth == 702 and entry_phase == "Red"))
        result.append((commands, reason))
    test.assertEqual(replay.tick(70.3), [])
    expected = [dict(t=70.2, vehicle_id=778, vehicle_type="vehicle.ambulance.ford",
                     vehicle_mps=4.21, light_id=11)] if entry_phase == "Red" else []
    test.assertEqual(replay.city.red_entries, expected)  # no repeat inside the junction
    return result, replay.city.red_entries.copy()


def light_associations(test, road, engine):
    from tests.city_rules_benchmark import Actor
    replay = LightReplay(test, road, engine)
    carla = replay.carla
    other = Actor(779, "vehicle.test", [], reads=None)
    other.transform = replay.car.get_transform()
    second_lamp = replay.light(12, replay.stop)
    replay.associate(other, second_lamp)
    hero = Actor(780, "vehicle.test", [], reads=None)
    hero.transform = replay.car.get_transform()
    hero.get_traffic_light = hero.is_at_traffic_light = Mock(side_effect=AssertionError("read light from hero"))
    replay.city.vehicles.append(other)
    replay.city.world.actors.update({other.id: other, hero.id: hero})
    replay.city.pace[other.id] = 7.0
    result = []

    def tick(now, lamp, expected):
        commands = replay.tick(now, lamp, hero=hero)
        test.assertEqual(commands, expected, (engine, now))
        test.assertNotIn(hero.id, replay.city.why)
        result.append((commands, dict(replay.city.why)))

    red, yellow, green = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow, carla.TrafficLightState.Green)
    # Acquire from far enough back that the adjacent lane's upstream stop is closer (and upstream of the stop line).
    replay.pose(70.0, 24.88, 0.0)
    tick(1.0, replay.lamp, [("set_desired_speed", 779, 0.0)])
    replay.pose(76.65, 24.90, 0.0)
    replay.associate(other, None)
    second_lamp.get_state.return_value = yellow
    tick(1.1, None, [("set_desired_speed", 778, 0.0)])
    replay.lamp.get_state.return_value = green
    tick(1.2, None, [("vehicle_percentage_speed_difference", 778, 13.0)])
    test.assertEqual(replay.city.why[779], "traffic light 12")
    # A new Red association at the stop line keeps 779 held immediately rather than letting TM creep into Red.
    replay.lamp.get_state.return_value = red
    replay.pose(80.52, 24.91, 0.0)
    replay.associate(other, replay.lamp)
    tick(1.3, None, [])
    second_lamp.get_state.return_value = green
    replay.associate(other, None)
    replay.pose(83.10, 24.91, 4.21)  # 778 last saw green before the light returned to red
    tick(1.4, None, [])
    test.assertEqual(replay.city.red_entries, [])
    replay.lamp.get_state.return_value = green
    tick(1.5, None, [("vehicle_percentage_speed_difference", 779, 7.0)])
    return result


def invalid_light_handles(test, road, engine):
    replay = LightReplay(test, road, engine)
    city, vid = replay.city, replay.car.id
    red, green = replay.carla.TrafficLightState.Red, replay.carla.TrafficLightState.Green
    plain = Mock(spec=replay.carla.Actor, id=11, is_alive=True)
    duck = Mock(spec=replay.carla.Actor, id=11, is_alive=True, get_state=Mock(return_value=red))
    missing_state = replay.light(11, replay.stop)
    del missing_state.get_state
    noncallable = replay.light(11, replay.stop)
    noncallable.get_state = red
    dead = replay.light(11, replay.stop)
    dead.is_alive = False
    destroyed = replay.light(11, replay.stop)
    destroyed.get_state.side_effect = RuntimeError("trying to operate on a destroyed actor")
    bad_binding = replay.light(11, replay.stop)
    bad_binding.get_state.side_effect = TypeError("unusable traffic-light binding")

    test.assertEqual(replay.tick(1.0), [])
    test.assertEqual(city.stats["invalid_light_handles"], 0)
    bad = (plain, duck, missing_state, noncallable, dead, destroyed, bad_binding)
    for count, lamp in enumerate(bad, start=1):
        test.assertEqual(replay.tick(1.0 + count / 10, lamp), [])
        test.assertEqual(city.stats["invalid_light_handles"], count)
        test.assertNotIn(vid, city._lights.reads)
        test.assertNotIn(vid, city.held)
        test.assertNotIn(vid, city.why)
    duck.get_state.assert_not_called()
    dead.get_state.assert_not_called()

    hold = [("set_desired_speed", vid, 0.0)]
    release = [("vehicle_percentage_speed_difference", vid, 13.0)]
    # Associated right at the stop line on Red holds immediately and survives an invalid handle on the next tick.
    test.assertEqual(replay.tick(2.0, replay.lamp), hold)
    test.assertEqual(replay.tick(2.1, plain), [])
    test.assertEqual(city.stats["invalid_light_handles"], len(bad) + 1)
    test.assertEqual(city._lights.reads[vid].seen, 2.0)
    test.assertIs(city._lights.reads[vid].light, replay.lamp)
    replay.lamp.get_state.return_value = green
    test.assertEqual(replay.tick(2.2), release)

    replay.lamp.get_state.return_value = red
    test.assertEqual(replay.tick(2.3, replay.lamp), hold)
    test.assertEqual(replay.tick(2.4), [])
    city._lights.reads[vid].light = plain
    test.assertEqual(replay.tick(2.5), release)
    test.assertNotIn(vid, city._lights.reads)
    test.assertNotIn(vid, city.held)
    test.assertNotIn(vid, city.why)
    test.assertEqual(city.stats["invalid_light_handles"], len(bad) + 2)

    replay.pose(83.10, 24.91, 4.21)
    test.assertEqual(replay.tick(2.6, plain), [])
    test.assertEqual(replay.tick(2.7), [])
    test.assertEqual(city.red_entries, [])
    test.assertEqual(city.stats["invalid_light_handles"], len(bad) + 3)


def stationary_light(test, road, engine):
    replay = LightReplay(test, road, engine)
    # At the 67.5 association the ambulance is already at the stop line (+2.15 m), so it holds immediately.
    hold = [("set_desired_speed", 778, 0.0)]
    release = [("vehicle_percentage_speed_difference", 778, 13.0)]
    test.assertEqual(replay.tick(67.5, replay.lamp), hold)
    replay.pose(76.65, 24.90, 0.59)
    test.assertEqual(replay.tick(67.6), [])
    replay.pose(76.90, 24.90, 0.0)
    for now in (68.0, 70.2, 73.8):
        test.assertEqual(replay.tick(now), [])
        test.assertEqual(replay.city.why.get(778), "traffic light 11")
    replay.lamp.get_state.return_value = replay.carla.TrafficLightState.Green   # first green sample for light 11
    test.assertEqual(replay.tick(73.9), release)
    test.assertEqual(replay.city.red_entries, [])

    # A separate red cycle lasts longer than the memory. Losing the association never renews it.
    replay.lamp.get_state.return_value = replay.carla.TrafficLightState.Red
    test.assertEqual(replay.tick(80.0, replay.lamp), hold)
    test.assertEqual(replay.tick(80.1), [])
    test.assertEqual(replay.tick(199.9), [])
    test.assertEqual(replay.city.why.get(778), "traffic light 11")
    test.assertEqual(replay.tick(200.0), release)
    test.assertNotIn(778, replay.city.why)
    replay.pose(83.10, 24.91, 4.21)
    test.assertEqual(replay.tick(200.1), [])
    test.assertEqual(replay.city.red_entries, [])

    # Held all the way to actual junction entry (83.10 m); reversing back cannot re-arm a cleared stop.
    replay.pose(76.57, 24.90, 0.0)
    test.assertEqual(replay.tick(210.0, replay.lamp), hold)
    replay.pose(79.52, 24.90, 0.0)
    test.assertEqual(replay.tick(210.1), [])      # still upstream of junction -> stays held
    replay.pose(83.10, 24.91, 0.0)
    test.assertEqual(replay.tick(210.2), release)  # entered junction -> released
    replay.pose(76.90, 24.90, 0.0)
    test.assertEqual(replay.tick(210.3), [])  # reversing behind the junction cannot re-arm a cleared stop


def stop_corner_clearance(car, path, stop, edge):
    """Signed distance of the closest physical box corner to the approach side of the paint."""
    deltas = np.diff(path, axis=0)
    distances = np.r_[0., np.cumsum(np.linalg.norm(deltas, axis=1))]
    i = np.searchsorted(distances, stop, side="right") - 1
    forward = deltas[i] / (distances[i + 1] - distances[i])
    x, y = path[i] + (stop - distances[i]) * forward
    return corner_clearance(car, (x, y, math.degrees(math.atan2(forward[1], forward[0]))), edge)


def corner_clearance(car, pose, edge):
    carla = roam._carla()
    x, y, yaw = pose
    transform = carla.Transform(carla.Location(x, y), carla.Rotation(yaw=yaw))
    corners = np.array([(p.x, p.y) for p in car.bounding_box.get_world_vertices(transform)])
    a, b = edge
    tangent = (b - a) / np.linalg.norm(b - a)
    outward = np.array([tangent[1], -tangent[0]])
    projected = (corners - a) @ outward
    # These approaches face the long near edge. Verify the closest perpendicular lies on its finite segment.
    along = (corners[np.argmin(projected)] - a) @ tangent
    assert 0. <= along <= np.linalg.norm(b - a), "corner projects beyond the painted edge"
    return projected.min()


def impala_approach(test, road, engine):
    """Check the stop station against both bumper corners on road 268's turning approach."""
    carla = roam._carla()
    contact = road.get_waypoint(carla.Location(-52.69, 34.48), lane_type=carla.LaneType.Driving)
    test.assertEqual((contact.road_id, contact.lane_id), (268, -1))
    walker = (SimpleNamespace(id=2), -49.2, 37.8, -1.2, 0.0, True)

    def at(upstream_m, speed):
        wp, = contact.previous(upstream_m)
        test.assertEqual((wp.road_id, wp.lane_id), (268, -1))
        x, y, yaw = waypoint_pose(wp)
        car = Vehicle(1, (x, y, yaw), speed, half_length=2.42, half_width=0.96)
        car.transform = carla.Transform(carla.Location(x, y), carla.Rotation(yaw=yaw))
        car.bounding_box = carla.BoundingBox(carla.Location(z=0.75), carla.Vector3D(*car.row[5:], 0.75))
        return car

    results = []
    for upstream_m, speed, later_speed in ((8.0, 2.2, 3.4), (10.0, 4.0, 4.75), (12.0, 5.2, 5.85)):
        car = at(upstream_m, speed)
        x, y, yaw = car.row[1:4]
        city, _ = make_city(engine, road, [car], 0)
        poly = np.array(city.crossings[4])
        # The recorded walker is just outside the painted far edge; its body still overlaps it.
        far = poly[2] - poly[1]
        normal = np.array([-far[1], far[0]]) / np.linalg.norm(far)
        test.assertAlmostEqual((np.array(walker[1:3]) - poly[1]) @ normal, 0.168, delta=0.003)
        near_edge = poly[[0, 3]]
        reach = car.row[5] + speed * 1.5 + speed ** 2 / 7.0 + 8.0
        path = city._path(car, x, y, yaw, reach)
        segments = np.diff(path, axis=0)
        length = np.linalg.norm(segments, axis=1)
        stations = np.r_[0.0, np.cumsum(length)]

        # The older rule stopped short of the point occupied by the walker. On this oblique
        # approach a front corner would already have passed the near edge at that stop.
        t = np.clip(((np.array(walker[1:3]) - path[:-1]) * segments).sum(axis=1) / length**2, 0, 1)
        i = np.linalg.norm(path[:-1] + t[:, None] * segments - walker[1:3], axis=1).argmin()
        old_stop = stations[i] + t[i] * length[i] - car.row[5] - 2.5
        test.assertLess(stop_corner_clearance(car, path, old_stop, near_edge), -0.5)
        want = {}
        city._yield([car.row], {car.id}, [walker], want)
        test.assertEqual(city.why.get(car.id), "pedestrian 2")
        stop = want[car.id] ** 2 / 7.0
        test.assertGreater(stop, 0.0)
        test.assertGreaterEqual(stop, speed ** 2 / 7.0)  # achievable at 3.5 m/s²
        test.assertAlmostEqual(stop_corner_clearance(car, path, stop, near_edge), 3.0, delta=0.015)
        # Revisit the closer, faster poses from the earlier crosswalk-four regression. At
        # first sight the buffered stop is now too late; a driver already committed retains it.
        later = at(upstream_m - 2., later_speed)
        fresh, _ = make_city(engine, road, [later], 0)
        first, held = {}, {}
        fresh._yield([later.row], {later.id}, [walker], first)
        test.assertEqual(first, {})
        city._paths.clear()
        city._yield([later.row], {later.id}, [walker], held)
        test.assertEqual(city.why[later.id], "pedestrian 2")
        test.assertEqual(held[later.id] == 0., upstream_m == 8.)
        later_path = city._path(later, *later.row[1:4], later.row[5] + 1.5 * later_speed + later_speed ** 2 / 7. + 8.)
        test.assertGreaterEqual(stop_corner_clearance(later, later_path, held[later.id] ** 2 / 7., near_edge), 2.)
        results.append((want[car.id], held[later.id]))
    return results


def sprinter_side(test, road, engine):
    """The stationary Sprinter must let a walker clear its rear flank before setting off."""
    carla = roam._carla()
    pose = carla.Transform(carla.Location(-101.04, 106.05), carla.Rotation(yaw=-116.0))
    car = Vehicle(31, (-101.04, 106.05, -116.), 0.0, 2.958, .994)
    car.transform = pose
    bounds = carla.BoundingBox(carla.Location(z=.8), carla.Vector3D(2.958, .994, .8))
    car.bounding_box = bounds
    # A second car at the same pose is observable but belongs to another driver.
    hero = Vehicle(85, car.row[1:4], 0., *car.row[5:])
    city, commands = make_city(engine, road, [car, hero], 31, dict.fromkeys(
        ("walkers_look", "merge_at_closures", "keep_walking", "curve_speed", "keep_clear", "gap_acceptance"), False))
    city.vehicles = [car]
    city.on_road = lambda at: True
    city._path = lambda v, x, y, yaw, reach: city._arc(v, x, y, yaw, 0., reach)
    walker = SimpleNamespace(id=74, is_alive=True, type_id="walker.pedestrian.test")
    walker.get_location = lambda: at
    staged = (SimpleNamespace(kind="bystander", actors=[walker]),)
    car.get_transform = Mock(return_value=pose)
    city.last_cmd[31] = .1   # a small earlier cap still requires an actual zero command
    trace = []
    for i, (gap, speed, z, holds) in enumerate(((.1, 0., 0., True), (.6, 0., 0., False),
                                                (.1, .30, 0., False), (.1, .29, 0., True),
                                                (.1, 0., 3., False))):
        with test.subTest(engine=engine, gap=gap, speed=speed, z=z):
            # Staged and city-owned walkers use the same observed coordinates.
            city.walkers = [walker] if i >= 2 else []
            car.velocity.x, car.velocity.y = speed, 0.
            at = pose.transform(carla.Location(-2., .994 + gap, z))
            city._step(i / 10, hero, () if city.walkers else staged, False)
            if holds:
                test.assertEqual(city.why, {31: "pedestrian 74"})
                test.assertEqual(city.waiting, {31: (i / 10, 74)})
                test.assertEqual(city.last_cmd, {31: 0.0})
            else:
                test.assertFalse(city.waiting or city.last_cmd or city.why)
            trace.append((list(commands), dict(city.waiting), dict(city.last_cmd)))
    test.assertEqual(car.get_transform.call_count, 5)
    test.assertEqual([c[:2] for c in commands], [("set_desired_speed", 31),
                     ("vehicle_percentage_speed_difference", 31)] * 2)

    # Local centre/yaw change the side that is close. These two points give opposite
    # answers for a rectangle centred and oriented at the actor origin.
    bounds.location, bounds.rotation = carla.Location(.2, 1.2, .8), carla.Rotation(yaw=-18.)
    local = carla.Transform(bounds.location, bounds.rotation)
    for i, (side, likely) in enumerate(((1., True), (-1., False))):
        at = pose.transform(local.transform(carla.Location(-2., side * (.994 + (.1 if likely else .6)), 0.)))
        city._step(0.5 + i / 10, hero, (), False)
        test.assertEqual(31 in city.waiting, likely)
        trace.append((list(commands), dict(city.waiting), dict(city.last_cmd)))
    # After a continuous city-owned wait, the usual nudge reaches its controller.
    at = pose.transform(local.transform(carla.Location(-2., .994 + .1, 0.)))
    brain = Mock(is_alive=True)
    city.walker_of[74], city.goal[74] = walker, (brain, at, 1.5)
    city.on_road = lambda at: False
    city._pavement_point = lambda: at
    city._step(1., hero, (), False)
    city._step(1. + roam.NUDGE_S + .1, hero, (), False)
    brain.set_max_speed.assert_called_once_with(1.5)
    test.assertEqual(city.stats["nudges"], 1)
    test.assertNotIn(hero.id, city.held)
    return trace


def mini_approach(test, road, engine):
    """Replay Mini 46 and walker 141 on Town10HD's turn onto crosswalk 11."""
    carla = roam._carla()
    city, _ = make_city(engine, road, [], 1)
    edge = np.asarray(city.crossings[11])[[0, 3]]
    # Seed 1, half-second samples. Angular rate and walker velocity are backward differences
    # of the recorded headings and positions. All these walker samples are on the carriageway.
    # time, Mini x/y/yaw/speed/yaw rate, walker x/y/vx/vy
    frames = [
        (214.5, -101.194, 33.656, -64.56, 3.82, 16.78, -93.15, 28.67, .16, -1.02),
        (215.0, -100.211, 32.296, -57.19, 3.31, 14.74, -93.02, 28.18, .26, -.98),
        (215.5, -99.065, 31.105, -49.56, 3.31, 15.26, -92.89, 27.76, .26, -.84),
        (216.0, -97.789, 30.088, -42.03, 2.90, 15.06, -92.74, 27.37, .30, -.78),
        (216.5, -97.197, 29.708, -38.72, .01, 6.62, -92.57, 26.99, .34, -.76),
        (217.0, -97.196, 29.707, -38.72, 0., 0., -92.38, 26.61, .38, -.76),
        (217.5, -97.022, 29.607, -37.69, 1.01, 2.06, -92.17, 26.24, .42, -.74),
        (218.0, -96.356, 29.251, -34.05, 1.98, 7.28, -91.97, 25.89, .40, -.70),
    ]
    box = carla.BoundingBox(carla.Location(-.034, 0.), carla.Vector3D(2.276, 1.048, 1.))
    walker = SimpleNamespace(id=141)

    def observe(driver, sample):
        now, x, y, yaw, speed, rate, px, py, vx, vy = sample
        car = Vehicle(46, (x, y, yaw), speed, 2.276, 1.048, turn="Right", rate=rate)
        car.transform = carla.Transform(carla.Location(x, y), carla.Rotation(yaw=yaw))
        car.bounding_box = box
        driver.now = now
        driver._paths.clear()
        driver.why.clear()
        want = {}
        driver._yield([car.row], {46}, [(walker, px, py, vx, vy, True)], want)
        return car, want, dict(driver.why)

    trace = []
    for sample in frames:
        car, want, why = observe(city, sample)
        trace.append((want, why))
        if sample[0] in (214.5, 215.0):
            # The commitment happens one observation before the cap first limits the moving car.
            selected = any(vid == 46 and wid == 141 and mark is city._markings[11]
                           for vid, _, wid, mark in city._crossing_stops)
            test.assertEqual(selected, sample[0] == 215.0)
            test.assertEqual(want, {})
        if sample[0] == 215.5:
            test.assertEqual(why, {46: "pedestrian 141"})
            test.assertGreater(want[46], 0.)
            reach = 2.276 + sample[4] * 1.5 + sample[4] ** 2 / 7. + 8.
            lane = city._path(car, *sample[1:4], reach)
            arc = city._arc(car, *sample[1:5], reach)
            for path in (lane, arc):
                test.assertGreaterEqual(stop_corner_clearance(car, path, want[46] ** 2 / 7., edge), 2.)
        if sample[0] == 216.0:
            # Starting here at the recorded speed is too late for the buffered stop. A driver
            # who saw the same pedestrian approaching the paint earlier has already chosen it.
            fresh, _ = make_city(engine, road, [], 1)
            _, first, _ = observe(fresh, sample)
            unmarked = SimpleNamespace(get_crosswalks=lambda: [], get_waypoint=road.get_waypoint)
            control, _ = make_city(engine, unmarked, [], 1)
            test.assertEqual(first, observe(control, sample)[1])
            test.assertLess(want[46], first[46] - .25)
            test.assertEqual(why, {46: "pedestrian 141"})
            travel = want[46] ** 2 / 7.
            # Use the observed motion toward the next pose, independently of either rule's path.
            start, end = np.array(sample[1:4]), np.array(frames[4][1:4])
            fraction = travel / np.linalg.norm(end[:2] - start[:2])
            test.assertGreaterEqual(fraction, 0.)
            test.assertLess(fraction, 1.)
            test.assertGreaterEqual(corner_clearance(car, start + fraction * (end - start), edge), 2.)
        if sample[0] >= 216.5:
            test.assertEqual((want, why), ({46: 0.}, {46: "pedestrian 141"}), sample[0])

    # At the subsequent observed resting pose the x gap to the marking's bounding box
    # was 0.23 m. The physical gap to the local oblique edge was 0.81 m.
    resting = (-95.383, 28.815, -29.11)
    pose = carla.Transform(carla.Location(*resting[:2]), carla.Rotation(yaw=resting[2]))
    east_corner = max(p.x for p in box.get_world_vertices(pose))
    test.assertAlmostEqual(edge[:, 0].min() - east_corner, .232, delta=.002)
    test.assertAlmostEqual(corner_clearance(car, resting, edge), .813, delta=.002)
    # Once the walker leaves, the previous hold must release.
    clear = (*frames[-1][:6], -82., 10., 0., 0.)
    test.assertEqual(observe(city, clear)[1], {})
    return trace


def mini_nudge(test, road, engine, boxed):
    """Translate the probe Mini to put walker 75 exactly 0.8 m from its right side on Town10HD."""
    from tests.city_rules_benchmark import Actor
    carla = roam._carla()
    at = carla.Location(-91.7, 26.5, 1.0)
    xy, yaw = np.array([at.x, at.y]), -29.11
    hl, hw, box_x = 2.276, 1.048, -0.034
    forward = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    right = np.array([-forward[1], forward[0]])
    to_walker = (2.05 + box_x) * forward + (hw + 0.8) * right
    vehicles = []
    for sign in ((1, -1) if boxed else (1,)):
        cx, cy = xy - sign * to_walker
        heading = yaw if sign == 1 else yaw + 180
        v = Vehicle(len(vehicles) + 1, (cx, cy, heading), 0.0, hl, hw)
        v.transform = carla.Transform(carla.Location(cx, cy, 0.026), carla.Rotation(yaw=heading))
        v.bounding_box = carla.BoundingBox(carla.Location(box_x, 0.0, 0.75), carla.Vector3D(hl, hw, 0.75))
        vehicles.append(v)
    rows = [v.row for v in vehicles]
    city, commands = make_city(engine, road, vehicles, 1)
    walker = Actor(75, "walker.pedestrian.test", commands, None)
    walker.transform = carla.Transform(at)
    brain = Actor(76, "controller.ai.walker", commands, None)
    city.walkers, city.walker_of[75] = [walker], walker
    old = city.goal[75] = (brain, at, 1.4)
    city.waiting[1], city.waited[1] = (0.0, 75), 0.0
    city.still[75] = city.on_road_since[75] = (-100.0, at.x, at.y)
    city._pavement_point = Mock(side_effect=AssertionError("random pavement"))
    city.world.get_random_location_from_navigation = Mock(side_effect=AssertionError("random walk-off"))
    now = roam.NUDGE_S + 1
    city._nudge(rows, now, [])
    test.assertEqual(city.waiting[1], (now, 75))
    test.assertEqual(city.waited[1], 0.0)
    test.assertEqual(city.nudged[75], now)
    city._keep_walking(now + 0.1)
    if boxed:
        test.assertIs(city.goal[75], old)
        retry = now + roam.NUDGE_S + 0.1
        city._nudge(rows, now + roam.NUDGE_S, [])   # still in cooldown
        test.assertEqual(city.stats["nudges"], 1)
        city._keep_walking(retry)                  # a driver is still waiting
        city._nudge(rows, retry, [])
        test.assertEqual(city.stats["nudges"], 2)
        city.waiting.clear()
        city._keep_walking(retry + 0.1)            # wait ended, cooldown still applies
        test.assertEqual(commands, [("set_max_speed", 76, 1.4)] * 2)
        test.assertIs(city.goal[75], old)
        city._walk_off = Mock()
        city._keep_walking(retry + roam.NUDGE_S + 0.1)
        city._walk_off.assert_called_once()
    else:
        goal = city.goal[75][1]
        test.assertEqual(commands, [("go_to_location", 76, (goal.x, goal.y, goal.z)), ("set_max_speed", 76, 1.4)])
        test.assertFalse(city.on_road(goal))
        test.assertTrue(city._standing_room(goal))
        delta = np.array([goal.x - at.x, goal.y - at.y, goal.z - at.z])
        # The side face is closest at the start. A positive outward derivative proves the convex
        # box distance grows strictly, and the side-plane gap bounds it below along the whole chord.
        rate = delta[:2] @ right / np.linalg.norm(delta)
        test.assertGreater(rate, 0.0)
        test.assertGreaterEqual(0.8 + rate, 1.0)
    return commands


def impala_nudge(test, road, engine, other_vehicle=False):
    """Replay the stopped Impala and check the entire controller-requested walk on the real map."""
    from tests.city_rules_benchmark import Actor
    carla = roam._carla()
    x, y, yaw = -52.69, 34.48, 61.7
    car = Vehicle(1, (x, y, yaw), 0.0, half_length=2.42, half_width=0.96)
    car.type_id = "vehicle.chevrolet.impala"
    cars = [car]
    if other_vehicle:
        cars.append(Vehicle(4, (-40.0, 39.4, 0.0), 0.0, half_length=2.3, half_width=0.96))
    for actor in cars:
        _, cx, cy, heading, _, hl, hw = actor.row
        actor.transform = carla.Transform(carla.Location(cx, cy, 0), carla.Rotation(yaw=heading))
        # Reconstructed sedan dimensions and an offset to exercise the actual transformed boxes.
        actor.bounding_box = carla.BoundingBox(carla.Location(0.15, 0.0, 0.75), carla.Vector3D(hl, hw, 0.75))
    city, commands = make_city(engine, road, cars, 0)
    walker, brain = Actor(2, "walker.pedestrian.test", commands, None), Actor(3, "controller.ai.walker", commands, None)
    at, pace = carla.Location(-49.2, 38.25, 1.0), 1.4
    walker.transform = carla.Transform(at)
    city.walkers.append(walker)
    city.goal[walker.id] = (brain, carla.Location(-66, 29, 0), pace)
    city.walker_of[walker.id] = walker
    city.why[car.id] = f"pedestrian {walker.id}"
    rows, caps = [actor.row for actor in cars], {car.id: 0.0}
    city._crossing_waits(rows, {car.id}, caps, 0.0)
    now = max(roam.TURN_S, roam.NUDGE_S) + 0.1
    city.still[walker.id] = city.on_road_since[walker.id] = (now - 30., at.x, at.y)
    priority = city._crossing_waits(rows, {car.id}, caps, now)
    city._pavement_point = Mock(side_effect=AssertionError("a usable local pavement is present"))
    test.assertTrue(city.on_road(at))
    city._nudge(rows, now, priority)
    city.world.navigation = [city.goal[walker.id][1]]  # a premature walk-off could issue another valid command
    city._keep_walking(now + 0.1)
    _, goal, _ = city.goal[walker.id]
    test.assertEqual(commands, [("go_to_location", brain.id, (goal.x, goal.y, goal.z)), ("set_max_speed", brain.id, pace)])
    test.assertEqual(city.waiting[car.id], (now, walker.id))
    test.assertEqual(city.waited[car.id], 0.0)
    test.assertIsNotNone(road.get_waypoint(goal, project_to_road=False, lane_type=carla.LaneType.Sidewalk))
    test.assertFalse(city.on_road(goal))
    test.assertTrue(city._standing_room(goal))

    start, end = np.array([at.x, at.y]), np.array([goal.x, goal.y])
    length = np.linalg.norm(end - start)
    test.assertGreater(length, 0.0)
    test.assertLessEqual(length, 15.0)  # a safe pavement is available within 15 m of this position
    if other_vehicle:
        # Two metres short of this alternate goal is still in the road, inside the usual arrival radius.
        near = end - 2.0 * (end - start) / length
        walker.transform = carla.Transform(carla.Location(*near, at.z))
        test.assertTrue(city.on_road(walker.get_location()))
        city._keep_walking(now + roam.WALK_OFF_CHECK_S + 0.1)
        test.assertEqual(len(commands), 2)
    # Probe every 2 cm. Distance to a closed set changes by at most the distance walked,
    # so subtracting half a step bounds the minimum over the continuous chord.
    count = math.ceil(length / 0.02)
    chord = np.linspace(start, end, count + 1)
    error = 0.5 * length / count
    for actor in cars:
        _, cx, cy, heading, _, hl, hw = actor.row
        forward = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
        right = np.array([-forward[1], forward[0]])
        relative = chord - [cx, cy]
        box_xy = np.column_stack([relative @ forward - actor.bounding_box.location.x, relative @ right])
        gap = np.linalg.norm(np.maximum(np.abs(box_xy) - [hl, hw], 0), axis=1)
        test.assertGreaterEqual(gap.min() - error, 1.0)
    for path in (city._path(car, x, y, yaw, 30), city._arc(car, x, y, yaw, 0, 30)):
        # The walk must stay on the same side of both the mapped bend and current heading.
        for a, b in zip(path[:-1], path[1:]):
            direction = b - a
            square = direction @ direction
            if square:
                t = np.clip((chord - a) @ direction / square, 0.0, 1.0)
                distances = np.linalg.norm(chord - a - t[:, None] * direction, axis=1)
                test.assertGreater(distances.min() - error, 0.0)
    return commands


def adjacent(wp, side):
    return wp.get_left_lane() if side == "left" else wp.get_right_lane()


def closure_sites(road_map):
    """Find same-direction lane pairs with 32 m of uninterrupted approach on real roads."""
    sites = {"left": [], "right": []}
    seen = set()
    for wp in sorted(road_map.generate_waypoints(4.0), key=lambda w: (w.road_id, w.lane_id, w.s)):
        if wp.is_junction:
            continue
        for side in sites:
            key = (wp.road_id, wp.lane_id, side)
            if key in seen or len(sites[side]) == 8:
                continue
            here = wp
            for _ in range(16):
                previous = here.previous(2.0)
                if len(previous) != 1:
                    break
                here = previous[0]
                other = adjacent(here, side)
                if (here.road_id != wp.road_id or here.is_junction or other is None
                        or other.lane_type != roam._carla().LaneType.Driving or not roam.same_way(here, other)
                        or abs((here.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > 5):
                    break
            else:
                sites[side].append(wp)
                seen.add(key)
        if all(len(rows) == 8 for rows in sites.values()):
            break
    return sites


def staged_closure(wp, side, ident=901, kind="cones"):
    from tests.city_rules_benchmark import Actor
    prop = Actor(ident, "static.prop.trafficcone", [], reads=None)
    prop.transform = wp.transform
    return SimpleNamespace(kind=kind, wp=wp, beside=side, actors=[prop])


def closure_step(city, now, staged, log):
    log.clear()
    city.step(now, staged=staged)
    assert city.stats.get("lost_commands", 0) == 0
    return dict(commands=list(log), caps=dict(city.last_cmd), holds=dict(city.held),
                reasons=dict(city.why), merging=dict(city.merging), stats=dict(city.stats))


class Seed33Closure:
    """Command replay on the Town10 bend. The recorded Audi disappeared from its original lane at 131.3 s."""

    def __init__(self, test, road, engine):
        from tests.city_rules_benchmark import Actor
        self.test, self.road = test, road
        self.audi = Actor(767, "vehicle.ue4.audi.tt", [], None, extent=(2.09, 1.00))
        self.mini = Actor(917, "vehicle.mini.cooper", [], None, extent=(2.28, 1.05))
        self.hero = Actor(744, "vehicle.lincoln.mkz", [], None, extent=(2.45, 0.92))
        self.pose(self.hero, (-21.32, -64.70, -179.0))
        self.pose(self.audi, (-45.16, -40.21, -89.6))
        self.settled = (-96.73, -54.49, 134.9)
        self.pose(self.mini, self.settled)
        self.site = road.get_waypoint(self.mini.get_location())
        test.assertEqual((self.site.road_id, self.site.lane_id, self.site.get_right_lane().lane_id), (6, 1, 2))
        self.hazard = SimpleNamespace(kind="stalled", actors=[self.mini], wp=self.site,
                                      beside=roam.lane_beside(self.site))
        test.assertEqual(self.hazard.beside, "right")
        self.city, self.commands = make_city(engine, road, [self.audi, self.hero, self.mini], 33)
        self.city.vehicles = [self.audi]
        self.staged = [self.hazard]
        self.trace = []

    @staticmethod
    def pose(actor, pose, speed=0.0):
        carla = roam._carla()
        x, y, yaw = pose
        rotation = carla.Rotation(yaw=yaw)
        actor.transform = carla.Transform(carla.Location(x, y), rotation)
        actor.velocity = rotation.get_forward_vector() * speed

    def tick(self, now):
        self.commands.clear()
        self.city.step(now, hero=self.hero, staged=self.staged)
        self.test.assertEqual(self.city.stats.get("lost_commands", 0), 0)
        self.test.assertTrue(all(row[1] == self.audi.id for row in self.commands))
        self.trace.append((now, list(self.commands), dict(self.city.last_cmd), dict(self.city.why),
                           dict(self.city.merging), dict(self.city.stats)))
        return list(self.commands)


def seed33_vehicle_merge(test, road, engine):
    replay = Seed33Closure(test, road, engine)
    # Inject a cold first actor read. The recording's first visible Mini pose (16.1 s) is already settled.
    replay.pose(replay.mini, (0, 0, 0))
    replay.tick(16.0)
    replay.pose(replay.mini, replay.settled)
    replay.tick(16.1)
    out = ("force_lane_change", 767, True)
    back = ("force_lane_change", 767, False)
    replay.pose(replay.audi, (-67.51, -66.43, -179.6), 7.65)
    test.assertNotIn(out, replay.tick(36.7))
    replay.pose(replay.audi, (-68.28, -66.41, 179.4), 7.66)   # first safe command, 30.85 m centre to centre
    test.assertIn(out, replay.tick(36.8))
    test.assertNotEqual(replay.city.last_cmd.get(767), 0.0)
    # The subsequent poses are prescribed. The live Audi never made it around the Mini.
    replay.pose(replay.audi, waypoint_pose(replay.site.get_right_lane()), 2.0)
    test.assertNotIn(back, replay.tick(40.0))
    test.assertNotIn(back, replay.tick(53.0))   # time alone cannot permit a return beside its body
    test.assertNotEqual(replay.city.last_cmd.get(767), 0.0)
    just_past, = replay.site.next(10.0)
    replay.pose(replay.audi, waypoint_pose(just_past.get_right_lane()), 4.0)
    test.assertNotIn(back, replay.tick(54.0))   # centre past the Mini, rear still inside its return margin
    clear, = replay.site.next(20.0)
    replay.pose(replay.audi, waypoint_pose(clear.get_right_lane()), 4.0)
    replay.pose(replay.hero, waypoint_pose(clear))   # original lane is occupied
    test.assertNotIn(back, replay.tick(56.0))
    rear, = clear.previous(10.0)
    replay.pose(replay.hero, waypoint_pose(rear), 9.0)   # fast rear approach in the original lane
    test.assertNotIn(back, replay.tick(56.1))
    replay.pose(replay.hero, (-21.32, -64.70, -179.0))
    test.assertIn(back, replay.tick(56.2))
    replay.pose(replay.audi, waypoint_pose(clear), 4.0)
    commands = replay.tick(56.3)
    test.assertNotIn(out, commands)
    test.assertNotIn(back, commands)
    return replay.trace


def seed33_double_parked_van(test, road, engine):
    from tests.city_rules_benchmark import Actor
    # Seed 33's second vehicle closure stood against the other kerb. Use a prescribed follower
    # on this road to exercise the opposite pair of Traffic Manager lane-change directions.
    van = Actor(921, "vehicle.sprinter.mercedes", [], None, extent=(2.96, 0.99))
    Seed33Closure.pose(van, (-115.0, 88.79, 81.0))
    site = road.get_waypoint(van.get_location())
    test.assertEqual((site.road_id, site.lane_id, roam.lane_beside(site)), (5, 2, "left"))
    hazard = SimpleNamespace(kind="double-parked", actors=[van], wp=site, beside="left")
    car = Actor(1, "vehicle.test", [], None)
    city, log = make_city(engine, road, [car, van], 33)
    city.vehicles = [car]
    before, = site.previous(22.0)
    Seed33Closure.pose(car, waypoint_pose(before), 7.0)
    test.assertIn(("force_lane_change", 1, False), closure_step(city, 1.0, [hazard], log)["commands"])
    Seed33Closure.pose(car, waypoint_pose(site.get_left_lane()), 3.0)
    test.assertNotIn(("force_lane_change", 1, True), closure_step(city, 6.0, [hazard], log)["commands"])
    past, = site.next(20.0)
    Seed33Closure.pose(car, waypoint_pose(past.get_left_lane()), 4.0)
    # Even if it is towed during the pass, the driver can finish returning to its original lane.
    van.is_alive = False
    test.assertIn(("force_lane_change", 1, True), closure_step(city, 10.0, [], log)["commands"])


def seed33_vehicle_waits(test, road, engine):
    replay = Seed33Closure(test, road, engine)
    # Put the hero in the destination lane alongside the Audi. These two Audi poses are real.
    replay.pose(replay.audi, (-81.83, -64.03, 163.5), 7.65)
    here = road.get_waypoint(replay.audi.get_location())
    replay.pose(replay.hero, waypoint_pose(here.get_right_lane()))
    commands = replay.tick(38.6)
    test.assertFalse(any(name == "force_lane_change" for name, *_ in commands))
    test.assertLess(replay.city.last_cmd[767], 7.65)
    replay.pose(replay.hero, (-21.32, -64.70, -179.0))
    test.assertIn(("force_lane_change", 767, True), replay.tick(38.7))
    # Stop the Audi at its recorded 39.5 s position, where it still has room to change lanes.
    # Opening the gap must release an actual zero-speed command on the same tick as the force.
    replay = Seed33Closure(test, road, engine)
    replay.pose(replay.audi, (-86.97, -61.93, 155.2))
    here = road.get_waypoint(replay.audi.get_location())
    replay.pose(replay.hero, waypoint_pose(here.get_right_lane()))
    test.assertIn(("set_desired_speed", 767, 0.0), replay.tick(39.5))
    replay.pose(replay.hero, (-21.32, -64.70, -179.0))
    release = replay.tick(39.6)
    test.assertIn(("force_lane_change", 767, True), release)
    test.assertIn(("vehicle_percentage_speed_difference", 767, 0.0), release)
    test.assertNotIn(767, replay.city.held)

    replay = Seed33Closure(test, road, engine)
    # Half a body over the marking into the passing lane: the adjacent waypoint still exists,
    # but it is not a clear lane past the car.
    at = replay.site.transform.location + 1.4 * replay.site.transform.get_right_vector()
    replay.pose(replay.mini, (at.x, at.y, replay.settled[2]))
    replay.pose(replay.audi, (-77.39, -65.23, 168.9), 7.67)
    test.assertFalse(any(cmd[0] == "force_lane_change" for cmd in replay.tick(38.0)))
    test.assertEqual(replay.city.why[767], "closure stalled")
    replay.pose(replay.mini, replay.settled)
    test.assertIn(("force_lane_change", 767, True), replay.tick(38.1))
    # At 120 s the real hero stood 8.46 m behind the stationary Audi. The Audi's bumper was
    # too near the Mini for a safe forced change, even with the adjacent lane empty.
    replay = Seed33Closure(test, road, engine)
    replay.pose(replay.hero, (-83.67, -62.66, 167.5))
    replay.pose(replay.audi, (-91.34, -59.10, 145.3))
    commands = replay.tick(120.0)
    test.assertFalse(any(name == "force_lane_change" for name, *_ in commands))
    test.assertEqual(replay.city.last_cmd[767], 0.0)

    single = Seed33Closure(test, road, engine)
    site = road.get_waypoint(roam._carla().Location(69.98, 66.34))
    test.assertEqual((site.road_id, site.lane_id, roam.lane_beside(site)), (11, -1, "oncoming"))
    single.hazard.wp, single.hazard.beside = site, roam.lane_beside(site)
    single.pose(single.mini, waypoint_pose(site))
    before, = site.previous(12.0)
    single.pose(single.audi, waypoint_pose(before), 6.0)
    commands = single.tick(1.0)
    test.assertFalse(any(name == "force_lane_change" for name, *_ in commands))
    test.assertEqual(single.city.last_cmd[767], 0.0)


def seed33_merge_keeps_obstacle_stops(test, road, engine):
    from tests.city_rules_benchmark import Actor
    for kind, reason in (("hero", "keeping clear of vehicle.lincoln.mkz"), ("walker", "pedestrian 901"),
                         ("prop", "keeping clear of static.prop.trafficcone01")):
        with test.subTest(engine=engine, blocker=kind):
            replay = Seed33Closure(test, road, engine)
            replay.pose(replay.audi, (-77.39, -65.23, 168.9), 7.67)
            test.assertIn(("force_lane_change", 767, True), replay.tick(38.0))
            ahead = offset((-77.39, -65.23, 168.9), 4.2, 0.0)
            if kind == "hero":
                replay.pose(replay.hero, ahead)
            else:
                type_id = "walker.pedestrian.0001" if kind == "walker" else "static.prop.trafficcone01"
                actor = Actor(901, type_id, [], None)
                replay.pose(actor, ahead)
                site = road.get_waypoint(actor.get_location())
                replay.staged.append(SimpleNamespace(kind="jaywalker" if kind == "walker" else "cones",
                                                     wp=site, beside=roam.lane_beside(site), actors=[actor]))
            replay.tick(38.1)
            replay.tick(38.2)   # the guard samples on alternating ticks
            test.assertEqual(replay.city.last_cmd[767], 0.0)
            test.assertEqual(replay.city.why[767], reason)


def kerb_approach(city, vehicle, pace):
    """Find a non-road point one stride from real carriageway, within the look rule's reach."""
    _, x, y, yaw, *_ = vehicle.row
    for sign in (-1, 1):
        for i in range(2, 33):
            side = sign * i * 0.25
            at = roam._carla().Location(*offset((x, y, yaw), 0, side)[:2], 0.0)
            vx, vy, _ = offset((0, 0, yaw), 0, -sign * pace)
            ahead = roam._carla().Location(at.x + 1.2 * vx, at.y + 1.2 * vy, 0.0)
            if not city.on_road(at) and city.on_road(ahead):
                return at, vx, vy
    return None


def town10_kerb_wait(test, road, engine, seed=None):
    """Replay the Mustang's wait while walker 435 continues across the enclosed patch."""
    from tests.city_rules_benchmark import Actor
    carla = roam._carla()
    rng = random.Random(seed)
    x, y = -28.65, 66.01
    px, py = -32.46, 67.62
    half_width, pace = 1.89 / 2, 1.4
    if seed is not None:
        x, y = x + rng.uniform(-0.1, 0.1), y + rng.uniform(-0.02, 0.08)
        px, py = px + rng.uniform(-0.12, 0.12), py + rng.uniform(-0.02, 0.01)
        half_width, pace = rng.uniform(0.98, 1.18), rng.uniform(0.8, 1.9)
    # The reported positions and catalog width are known. Reconstruct heading from road 939's
    # westbound tangent and use a representative half-length since the report omitted both.
    wp = road.get_waypoint(carla.Location(x, y), lane_type=carla.LaneType.Driving)
    test.assertEqual((wp.road_id, wp.lane_id), (939, -1))
    yaw, half_length = wp.transform.rotation.yaw, 2.4
    car = Vehicle(377, (x, y, yaw), 0.0, half_length, half_width)
    car.type_id = "vehicle.ue4.ford.mustang"
    city, log = make_city(engine, road, [car], seed or 0)
    if engine == "native" and seed is None:
        city._native = Mock(wraps=city._native)
    walker = Actor(435, "walker.pedestrian.0028", log, None)
    brain = Actor(436, "controller.ai.walker", log, None)
    brain.stop = Mock(side_effect=AssertionError("the crossing Town10HD walker was retired"))
    city.walkers.append(walker)
    city.walker_of[435] = walker
    city.world.actors.update({435: walker, 436: brain})
    city.goal[435] = (brain, carla.Location(px, py + 12), pace)
    at = carla.Location(px, py - 0.07)
    walker.transform = carla.Transform(at)
    reach = half_length + 8.0
    paths = (city._path(car, x, y, yaw, reach), city._arc(car, x, y, yaw, 0.0, reach))
    if seed is None:
        test.assertAlmostEqual(yaw, 184.06, places=2)
        for path, expected in zip(paths, (2.100, 1.876)):
            test.assertAlmostEqual(city._along(path, px, py)[1], expected, delta=0.001)
    test.assertFalse(city.on_road(at))
    test.assertTrue(city.on_road(carla.Location(px, py + 0.84)))
    crossing_frame = round(roam.TURN_S / city.dt) + 1
    entered_road = False
    trace = []
    for frame in range(300):
        now = round(frame * city.dt, 6)
        if frame == crossing_frame:
            # The log shows 435 approaching from smaller y. The 10 Hz stride is reconstructed.
            test.assertEqual(city.waiting[377], (0.0, 435))
            at = carla.Location(px, py)
            test.assertFalse(city.on_road(at))
        elif frame > crossing_frame:
            at = carla.Location(px, at.y + pace * city.dt)
        walker.transform = carla.Transform(at)
        entered_road |= city.on_road(at)
        stop_station = half_length + roam.YIELD_SHORT_M + 1.0 / (2.0 * roam.YIELD_DECEL)
        unsafe = any(half_length * 0.5 < station < stop_station and off < half_width + roam.SIDE_ROOM
                     for station, off in (city._along(path, at.x, at.y) for path in paths))
        log.clear()
        city.step(now)
        test.assertNotIn("lost_commands", city.stats)
        test.assertNotIn(435, city.paused)
        test.assertNotIn(435, city.kerb_waits)
        for command, ident, value in log:
            if ident == brain.id:
                test.assertEqual((command, value), ("set_max_speed", pace))
        if unsafe:
            test.assertEqual(city.waiting.get(377, (None, None))[1], 435, (seed, frame, at))
            test.assertEqual(city.last_cmd.get(377), 0.0, (seed, frame, at))
            test.assertFalse(any(ident == 377 and (cmd == "vehicle_percentage_speed_difference"
                                 or cmd == "set_desired_speed" and value > 0) for cmd, ident, value in log))
        if log:
            trace.append((frame, list(log)))
        if entered_road and 377 not in city.held and 377 not in city.waiting:
            test.assertFalse(unsafe)
            test.assertTrue(walker.is_alive and brain.is_alive)
            test.assertLess(now, 30.0)
            if engine == "native" and seed is None:
                test.assertTrue(city._native.kerb.called)
            return trace, (frame, at.x, at.y)
    test.fail(f"{engine} seed={seed} failed to clear the kerb wait within 30 s; commands={trace}")


def randomized_scene(road_map, fixed, seed, engine, overrides=None):
    """Perturb real crossing scenes and add same-lane obstacles and pedestrians in the drivers' paths."""
    from tests.city_rules_benchmark import Actor
    rng = random.Random(seed)
    kind = rng.choice(("H", "H", "O", "O2"))
    scene = rng.choice(fixed[kind])
    pose = offset(scene["pose"], rng.uniform(-2.5, 2.5), rng.uniform(-0.8, 0.8))
    x, y, yaw = pose
    pose = (x, y, yaw + rng.uniform(-4.0, 4.0))
    speed = rng.choice((0.0, rng.uniform(0.05, 1.95), 2.0, rng.uniform(3.0, 13.0)))
    vehicles = [Vehicle(1, pose, speed, rng.uniform(1.9, 3.5), rng.uniform(0.8, 1.2),
                        scene["a"]["turn"], rng.uniform(-20, 20), red=(seed % 23 == 0))]
    for vid, (way, start) in enumerate(scene["movers"], 2):
        speed = rng.choice((2.0, 2.0 + 1e-8, rng.uniform(4, 12), MOVER_MPS))
        vehicles.append(Vehicle(vid, offset(start, rng.uniform(-3, 5), rng.uniform(-0.6, 0.6)), speed,
                                rng.uniform(1.9, 3.0), rng.uniform(0.8, 1.3), way["turn"], rng.uniform(-14, 14)))
    if seed % 3:
        at = offset(pose, rng.uniform(2.5, 17), rng.uniform(-1.6, 1.6))
        vehicles.append(Vehicle(11, at, rng.choice((0.0, rng.uniform(0.5, 4.5))), turn=scene["a"]["turn"]))
    if seed % 4 == 0:
        vehicles.reverse()
    city, commands = make_city(engine, road_map, vehicles, seed, overrides)
    city._junction_entry[1] = scene["a"]["entry"]
    # This mover appears in the world and can be an obstacle, even when City does not own it.
    hero = next(v for v in vehicles if v.id == 2) if seed % 3 else None
    city.vehicles = [v for v in vehicles if v is not hero]
    for index in range(1 + seed % 3):
        wid = 101 + index
        along = rng.uniform(1.0, 16.0)
        side = rng.uniform(-4.5, 4.5)
        at = roam._carla().Location(*offset(pose, along, side)[:2], 0.0)
        pace = rng.uniform(0.7, 1.8)
        vx, vy, _ = offset((0, 0, yaw), 0, -math.copysign(pace, side))
        if index == 0 and seed % 16 == 1:
            kerb = kerb_approach(city, next(v for v in vehicles if v.id == 2), pace)
            if kerb:
                at, vx, vy = kerb
        walker = Actor(wid, "walker.pedestrian.test", commands, reads=None)
        walker.transform = roam._carla().Transform(at)
        brain = Actor(wid + 1000, "controller.ai.walker", commands, reads=None)
        city.walker_of[wid] = walker
        city.walkers.append(walker)
        city.goal[wid] = (brain, at, pace)
        if index == 0 and seed % 5 == 0:
            vx, vy = 0, 0
        city.trail[wid] = at.x - vx * city.dt, at.y - vy * city.dt
        if seed % 7 == 0:
            city.still[wid] = (0, at.x, at.y)
        if index == 0 and seed % 8 == 0:
            city.paused[wid] = (9.7, vx, vy)
    return city, hero, commands


RULES = {"_yield": "yield_to_walkers", "_bends": "curve_speed", "_guard": "keep_clear", "_gaps": "gap_acceptance"}
STATE = ("why", "stats", "held", "last_cmd", "_out_now", "_guarded", "_waiting_gap", "_giving_way",
         "_junction_entry", "paused", "released", "waiting", "waited", "trail", "still", "nudged")


def step_decisions(city, hero, commands):
    """Snapshot each rule before the next rule can overwrite its cap or reason."""
    decisions = {}
    for name in RULES:
        method = getattr(city, name)

        def observed(*args, method=method, name=name, **kwargs):
            method(*args, **kwargs)
            decisions[name] = (dict(args[-1]), dict(city.why), dict(city.stats))

        setattr(city, name, observed)
    city.step(10.0, hero=hero)
    assert city.stats.get("lost_commands", 0) == 0, "an exception was swallowed by City.step"
    return decisions, {key: getattr(city, key) for key in STATE}, commands


def assert_decisions(test, expected, actual, where="output"):
    """Compare discrete decisions exactly, including stop versus a tiny positive cap."""
    if isinstance(expected, dict):
        test.assertEqual(expected.keys(), actual.keys(), where)
        for key in expected:
            if key == "rules_engine":
                test.assertEqual((expected[key], actual[key]), ("python", "native"), where)
            else:
                assert_decisions(test, expected[key], actual[key], f"{where}.{key}")
    elif isinstance(expected, (tuple, list)):
        test.assertEqual(len(expected), len(actual), where)
        for i, (a, b) in enumerate(zip(expected, actual)):
            assert_decisions(test, a, b, f"{where}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        test.assertEqual(expected == 0, actual == 0, where)
        test.assertAlmostEqual(expected, actual, delta=CAP_TOLERANCE, msg=where)
    else:
        test.assertEqual(expected, actual, where)


class EngineSelection(unittest.TestCase):
    def test_preset_and_explicit_engine_selection_before_simulator_use(self):
        from ado.brain import city_native, world_audit
        world = Mock()
        world.get_map.return_value.get_crosswalks.return_value = []
        world.get_settings.return_value.fixed_delta_seconds = 0.1
        preset = dict(roam.CITY, rules_engine="native")
        with patch.object(city_native, "load", side_effect=FileNotFoundError("city_rules.dll missing")), \
                patch.dict(roam.PRESETS, {"native-test": preset}):
            for rules, override in ((None, None), (preset, "python")):
                city = roam.City(world, None, None, 1, rules, rules_engine=override)
                self.assertIsNone(city._native)
                self.assertEqual(city.stats["rules_engine"], "python")
            with self.assertRaises(FileNotFoundError):
                roam.City(world, None, None, 1, preset)
            with self.assertRaises(FileNotFoundError):
                world_audit.run(SimpleNamespace(preset="native-test", rules_engine=None))
            for run in (roam.batch, roam.run):
                with self.assertRaises(FileNotFoundError):
                    run(SimpleNamespace(rules_engine="native"))


class CityNativeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        binary = root / "ado/brain/city_rules/city_rules.dll"
        if not binary.is_file():
            raise unittest.SkipTest(f"city-rules library is absent: {binary}")
        from ado.brain import city_native
        cls.native = city_native.load()  # broken present libraries must fail
        local = root / ".local/maps/Town10HD_Opt.xodr"
        configured = os.environ.get("ADO_MAP_XODR")
        candidates = (Path(configured), local) if configured else (local,)
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise unittest.SkipTest(f"Town10HD OpenDRIVE is absent; set ADO_MAP_XODR or supply {local}")
        from tests.city_rules_benchmark import load_map
        cls.road = load_map(path)
        cls.fixed = fixed_scenes(cls.road)
        cls.closure_sites = closure_sites(cls.road)

    def test_remembered_light_commands_and_release_ticks(self):
        for phase in ("Red", "Yellow"):
            with self.subTest(phase=phase), patch.object(roam.sim, "STOP_AT_JUNCTION", True):
                expected = seed22_light(self, self.road, "python", phase)
                self.assertEqual(seed22_light(self, self.road, "native", phase), expected)
        expected = light_associations(self, self.road, "python")
        self.assertEqual(light_associations(self, self.road, "native"), expected)
        stationary_light(self, self.road, "native")

    def test_invalid_current_and_remembered_light_handles(self):
        for engine in ("python", "native"):
            with self.subTest(engine=engine):
                invalid_light_handles(self, self.road, engine)

    def test_every_fixed_mapbar_placement(self):
        counts = {}
        self.assertEqual({kind: len(scenes) for kind, scenes in self.fixed.items()}, {"H": 148, "O": 176, "O2": 67})
        for kind, coming in (("H", True), ("H", False), ("O", True), ("O2", True)):
            scenes = self.fixed[kind]
            self.assertTrue(scenes, kind)
            held = 0
            for index, scene in enumerate(scenes):
                python = fixed_gap("python", self.road, scene, coming)
                native = fixed_gap("native", self.road, scene, coming)
                assert_decisions(self, python, native, f"{kind}[{index}] coming={coming}")
                held += python[0].get(1) == 0.0
            counts[kind, coming] = held
        # q exceeds the mapbar pass thresholds. Pin its observed counts to catch shared regressions.
        self.assertEqual(counts, {("H", True): 148, ("H", False): 0, ("O", True): 3, ("O2", True): 2})
        if os.environ.get("ADO_CITY_PARITY_REPORT"):
            print("Mapbar holds (held/total):", ", ".join(
                f"{kind} coming={coming} {held}/{len(self.fixed[kind])}" for (kind, coming), held in counts.items()))

    def test_randomized_real_map_decisions(self):
        hits = Counter()
        for idx in range(SCENES):
            seed = FIRST_SEED + idx
            isolated = list(RULES)[idx % len(RULES)]
            # Also run an isolated rule with no preceding speed cap on this scene.
            only = {flag: name == isolated for name, flag in RULES.items()}
            for overrides in (None, only):
                python = step_decisions(*randomized_scene(self.road, self.fixed, seed, "python", overrides))
                native = step_decisions(*randomized_scene(self.road, self.fixed, seed, "native", overrides))
                label = "all" if overrides is None else isolated
                assert_decisions(self, python, native, f"seed={seed} {label}")
                if overrides:
                    hits[isolated] += bool(python[0][isolated][0])
                else:
                    hits["walker_stop"] += any(cmd[0] == "set_max_speed" and cmd[2] == 0 for cmd in python[2])
                    hits["walker_resume"] += any(cmd[0] == "set_max_speed" and cmd[2] > 0 for cmd in python[2])
                    hits["gap_out"] += bool(python[1]["_out_now"])
        for key in (*RULES, "walker_stop", "walker_resume", "gap_out"):
            self.assertGreaterEqual(hits[key], 5, f"too few independent scenes exercised {key}: {hits}")
        if os.environ.get("ADO_CITY_PARITY_REPORT"):
            print(f"{SCENES} real-map seeds {FIRST_SEED}..{FIRST_SEED + SCENES - 1}; "
                  f"isolated-rule, walker-command and occupied-lane scene counts {dict(hits)}")

    def test_yield_projection_and_thresholds(self):
        # Three traversals of the same section tie in distance but have different stations.
        # Also exercise endpoint clipping, a repeated vertex, and a very short segment.
        paths = ([(0, 0), (9, 0), (9, 0), (3, 0), (9, 0), (9, 9)],
                 [(0, 0), (1e-7, 0), (4, 0), (10, 0), (10, 9)])
        car = Vehicle(1, (0, 0, 0), 9.0, half_length=2.0, half_width=1.0)
        for points in paths:
            path = np.array(points, dtype=np.float64)
            queries = np.array([[-2, 0], [8, 1], [3, -2], [9, 0], [7, 4], [12, 11]], dtype=np.float64)
            for wanted, got in zip(roam.City._along_many(path, queries), self.native.along_many(path, queries)):
                np.testing.assert_allclose(got, wanted, atol=CAP_TOLERANCE, rtol=0.0)
            for x, y, vx, vy, in_road in (
                    (1.0, 0.0, 0.0, 0.0, True), (1.0 + 1e-10, 0.0, 0.0, 0.0, True),
                    (6.0, 0.0, 0.0, 0.0, True), (6.0, 2.0, 0.0, 0.0, False),
                    (6.0, 2.0 - 1e-10, 0.0, 0.0, False), (6.0, 2.5, 0.0, 0.0, True),
                    (5.0, 2.2, 0.0, -0.3, False), (5.0, 2.2, 0.0, -0.300000001, True),
                    (6.5, 4.5, 0.0, -2.0, False), (12.0, 11.0, 0.0, 0.0, False)):
                outputs = []
                for engine in ("python", "native"):
                    city, _ = make_city(engine, self.road, [car], 0)
                    city._path = city._arc = lambda *args: path
                    city.now = 15.0
                    # Tied walker targets must retain the first reason, even with descending actor IDs.
                    people = [(SimpleNamespace(id=wid), x, y, vx, vy, in_road) for wid in (19, 12)]
                    want = {}
                    city._yield([car.row], {1}, people, want)
                    outputs.append((want, city.why, city.stats))
                assert_decisions(self, *outputs, where=f"yield {points} {(x, y, vx, vy, in_road)}")
                if (x, y) == (6.0, 0.0):
                    self.assertEqual(outputs[0][1][1], "pedestrian 19")
                    self.assertEqual(outputs[0][2]["yield_ticks"], 4)
                    self.assertAlmostEqual(outputs[0][0][1], math.sqrt(10.5))

    def test_sprinter_waits_for_a_walker_beside_its_rear_half(self):
        assert_decisions(self, sprinter_side(self, self.road, "python"), sprinter_side(self, self.road, "native"))

    def test_impala_nudge_uses_the_same_clear_local_walk_in_both_engines(self):
        commands = []
        for blocked in (False, True):
            python = impala_nudge(self, self.road, "python", blocked)
            native = impala_nudge(self, self.road, "native", blocked)
            assert_decisions(self, python, native)
            commands.append(python)
        self.assertNotEqual(commands[0][0], commands[1][0])  # the extra car blocks the original direct walk

    def test_mini_nudge_uses_the_same_escape_or_keeps_the_same_goal_in_both_engines(self):
        for boxed in (False, True):
            with self.subTest(boxed=boxed):
                self.assertEqual(mini_nudge(self, self.road, "python", boxed),
                                 mini_nudge(self, self.road, "native", boxed))

    def test_both_engines_stop_the_impala_before_crosswalk_four(self):
        assert_decisions(self, impala_approach(self, self.road, "python"), impala_approach(self, self.road, "native"))

    def test_both_engines_hold_the_mini_clear_of_crosswalk_eleven(self):
        assert_decisions(self, mini_approach(self, self.road, "python"), mini_approach(self, self.road, "native"))

    def test_randomized_first_sight_and_retained_stops_on_road_268(self):
        carla = roam._carla()
        contact = self.road.get_waypoint(carla.Location(-52.69, 34.48), lane_type=carla.LaneType.Driving)
        # Remove only the paint for the paired person-relative control; road and turn geometry stay real.
        unmarked = SimpleNamespace(get_crosswalks=lambda: [], get_waypoint=self.road.get_waypoint)
        for seed in range(10268, 10292):
            rng = random.Random(seed)
            early, late = (waypoint_pose(contact.previous(rng.uniform(lo, hi))[0])
                           for lo, hi in ((12., 13.), (10., 11.)))
            half_length, half_width = rng.uniform(2.25, 2.55), rng.uniform(0.91, 1.04)
            pedestrian = (SimpleNamespace(id=2), rng.uniform(-49.65, -49.35), rng.uniform(37.45, 37.85),
                          rng.uniform(-1.8, -1.55), 0., True)
            high_speed = rng.uniform(8., 9.)

            def observe(city, pose, speed):
                actor = Vehicle(1, pose, speed, half_length=half_length, half_width=half_width)
                actor.transform = carla.Transform(carla.Location(*pose[:2]), carla.Rotation(yaw=pose[2]))
                actor.bounding_box = carla.BoundingBox(carla.Location(), carla.Vector3D(half_length, half_width, 1.))
                city._paths.clear()  # every world step starts with a fresh lane path at the current pose
                want = {}
                city._yield([actor.row], {1}, [pedestrian], want)
                return actor, want

            def fresh(engine, road=self.road):
                return make_city(engine, road, [], seed)[0]

            with self.subTest(seed=seed):
                pairs = []
                for engine in ("python", "native"):
                    city = fresh(engine)
                    self.assertEqual(observe(city, early, 4.8)[1], {})
                    actor, want = observe(city, late, high_speed)
                    retained = want[1]
                    path = city._path(actor, *late, half_length + 1.5 * high_speed + high_speed ** 2 / 7. + 8.)
                    near_edge = np.array(city.crossings[4])[[0, 3]]
                    self.assertGreaterEqual(stop_corner_clearance(actor, path, retained ** 2 / 7., near_edge), 2.)
                    _, first = observe(fresh(engine), late, high_speed)
                    _, control = observe(fresh(engine, unmarked), late, high_speed)
                    self.assertEqual(first, control)
                    self.assertGreater(first.get(1, math.inf), retained + 0.5)
                    # The identical pose with a comfortably attainable first-sight speed must choose
                    # the same marked stop as the driver who had already seen the crossing.
                    _, reachable_caps = observe(fresh(engine), late, retained - 0.1)
                    reachable = reachable_caps[1]
                    self.assertAlmostEqual(reachable, retained, delta=1e-9)
                    pairs.append((retained, first, reachable))
                assert_decisions(self, *pairs, where=f"road 268 seed={seed}")

    def test_marked_crossing_caps_and_fallbacks_match_both_engines(self):
        from tests.test_roam_world import marked_crossing_caps
        assert_decisions(self, marked_crossing_caps(self, "python"), marked_crossing_caps(self, "native"))

    def test_both_engines_retain_a_previously_selected_crossing_stop(self):
        from tests.test_roam_world import tracked_crossing_stop
        assert_decisions(self, tracked_crossing_stop(self, "python"), tracked_crossing_stop(self, "native"))

    def test_crossing_rooms_follow_the_right_car_path_and_person_in_a_batch(self):
        from tests.test_roam_world import two_marked_crossings
        assert_decisions(self, two_marked_crossings(self, "python"), two_marked_crossings(self, "native"))

    def test_stop_uses_the_offset_and_rotation_of_the_vehicles_box(self):
        carla = roam._carla()
        road = SimpleNamespace(get_crosswalks=lambda: [carla.Location(x, y) for x, y in
                               [(10, -4), (16, -4), (16, 4), (10, 4), (10, -4)]])
        car = Vehicle(1, (0, 0, 0), 5.35, half_length=2., half_width=1.)
        car.transform = carla.Transform()
        car.bounding_box = carla.BoundingBox(carla.Location(0.6, -0.2, 0.75), carla.Vector3D(2., 1., 0.75))
        car.bounding_box.rotation = carla.Rotation(yaw=30.)
        front = 0.6 + 2.0 * math.cos(math.radians(30.)) + math.sin(math.radians(30.))
        expected = math.sqrt(7.0 * (10.0 - front - 3.0))
        for engine in ("python", "native"):
            with self.subTest(engine=engine):
                city, _ = make_city(engine, road, [car], 0)
                city._path = city._arc = lambda *args: np.array([[0., 0.], [25., 0.]])
                want = {}
                city._yield([car.row], {1}, [(SimpleNamespace(id=2), 15., 0., 0., 0., True)], want)
                self.assertAlmostEqual(want[1], expected, delta=1e-6)

    def test_kerb_distance_speed_and_priority_edges(self):
        delta = 1e-10
        for speed in (roam.KERB_DANGER_MPS - delta, roam.KERB_DANGER_MPS, roam.KERB_DANGER_MPS + delta):
            cars = [Vehicle(1, (0, 0, 0), speed).row]
            for distance in (roam.KERB_REACH_M - delta, roam.KERB_REACH_M, roam.KERB_REACH_M + delta):
                expected = roam.City._danger(cars, distance, 0.0)
                self.assertEqual(self.native.danger(cars, distance, 0.0), expected, (speed, distance))
                self.assertEqual(expected, speed > roam.KERB_DANGER_MPS and distance <= roam.KERB_REACH_M)
        priority = [(0.0, 0.0, 0.0)]
        for x in (-delta, 0.0, delta, 18.0 - delta, 18.0, 18.0 + delta):
            for y in (0, -8.0, 8.0 - delta, 8.0, 8.0 + delta):
                self.assertEqual(self.native.their_turn(priority, x, y), roam.City._their_turn(priority, x, y), (x, y))

    def test_moving_traffic_holds_the_town10_sidewalk_and_leaves_the_island_open(self):
        from tests.city_rules_benchmark import Actor

        carla = roam._carla()
        for x, y, should_hold in ((-104.97, 37.44, False), (111.50, 38.81, True)):
            with self.subTest(x=x, y=y):
                at = carla.Location(x, y)
                lane = self.road.get_waypoint(at, lane_type=carla.LaneType.Driving)
                px, py, yaw = waypoint_pose(lane)
                pace = 1.5
                gap = math.hypot(px - at.x, py - at.y)
                vx, vy = (px - at.x) * pace / gap, (py - at.y) * pace / gap
                ahead = carla.Location(at.x + vx * 1.2, at.y + vy * 1.2)
                car = Vehicle(1, (px, py, yaw), 4.0)
                results = []
                for engine in ("python", "native"):
                    city, log = make_city(engine, self.road, [car], 0)
                    walker = Actor(2, "walker.pedestrian.test", log, None)
                    brain = Actor(3, "controller.ai.walker", log, None)
                    walker.transform = carla.Transform(at)
                    city.goal[2] = (brain, ahead, pace)
                    self.assertFalse(city.on_road(at))
                    self.assertTrue(city.on_road(ahead))
                    city._look([car.row], [(walker, at.x, at.y, vx, vy, False)], 0.0)
                    self.assertEqual(2 in city.paused, should_hold)
                    self.assertEqual(log, [("set_max_speed", 3, 0.0)] if should_hold else [])
                    results.append((city.paused, log, city.stats))
                assert_decisions(self, *results, where=f"moving traffic at {x}, {y}")

    def test_town10_enclosed_mustang_approach_and_observed_clearance(self):
        for seed in (None, *range(45001, 45065)):
            with self.subTest(seed=seed):
                python = town10_kerb_wait(self, self.road, "python", seed)
                native = town10_kerb_wait(self, self.road, "native", seed)
                assert_decisions(self, python, native, where=f"Mustang crossing seed={seed}")

    def test_drive_five_pavement_allows_a_retreat_for_a_waiting_car(self):
        from tests.city_rules_benchmark import Actor

        carla = roam._carla()
        at = carla.Location(111.50, 38.81)
        lane = self.road.get_waypoint(at, lane_type=carla.LaneType.Driving)
        # A hypothetical stopped car on the real lane, with the recorded kerb point inside its side room.
        car = Vehicle(1, waypoint_pose(lane.previous(4.0)[0]), 0.0, 2.4, 1.05)
        results = []
        for engine in ("python", "native"):
            city, log = make_city(engine, self.road, [car], 5)
            walker = Actor(2, "walker.pedestrian.test", log, None)
            brain = Actor(3, "controller.ai.walker", log, None)
            walker.transform = carla.Transform(at)
            city.walker_of[2], city.walkers = walker, [walker]
            city.goal[2], city.paused[2] = (brain, lane.transform.location, 1.5), (0.0, -1.5, 0.0)
            city.step(0.1)
            self.assertEqual(city.last_cmd[1], 0.0)        # a destination command alone cannot release the driver
            self.assertEqual(city.stats["kerb_retreats"], 1)
            self.assertNotIn(2, city.paused)
            self.assertFalse(city.on_road(city.goal[2][1]))
            results.append((log, city.stats, city.why, city.last_cmd))
        assert_decisions(self, *results, where="real pavement with a waiting car")

    def test_seed_ten_seam_releases_a_stale_pause_and_keeps_yielding(self):
        from tests.city_rules_benchmark import Actor

        def replay(engine):
            carla = roam._carla()
            van = Vehicle(732, (106.06, 44.13, -89.6), 0.0, 2.96, 0.99, turn="Straight")
            van.type_id = "vehicle.sprinter.mercedes"
            # Keep passing traffic and the observed walker body in place throughout the previous deadline.
            passing = Vehicle(10, (102.0, 39.0, 0.0), 4.0)
            city, log = make_city(engine, self.road, [van, passing], 10,
                                  {"gap_acceptance": False, "keep_clear": False, "curve_speed": False})
            city.vehicles = [van]
            walker = Actor(710, "walker.pedestrian.test", log, None)
            brain = Actor(711, "controller.ai.walker", log, None)
            at = carla.Location(104.346, 38.808, 0.0)
            walker.transform = carla.Transform(at)
            city.walker_of[710], city.walkers = walker, [walker]
            city.goal[710] = (brain, carla.Location(106.0, 39.0), 1.5)
            city.paused[710] = (0.0, 1.5, 0.0)
            city.kerb_waits[710] = (0.0, 0.0)
            city.waiting[732], city.waited[732] = (0.0, 710), 0.0
            brain.stop = Mock(side_effect=AssertionError("the crossing Town10HD walker was retired"))
            self.assertFalse(city.on_road(at))
            for frame in range(round(roam.KERB_CLEAR_S / city.dt), 300):
                city.step(frame * city.dt)
                self.assertEqual(city.last_cmd.get(732), 0.0)
                self.assertEqual(city.waiting[732], (0.0, 710))
                self.assertNotIn(710, city.paused)
                self.assertNotIn(710, city.kerb_waits)
            self.assertTrue(walker.is_alive and brain.is_alive)
            self.assertEqual([event for event in log if event[1] == brain.id], [("set_max_speed", brain.id, 1.5)])
            self.assertNotIn("kerb_retirements", city.stats)
            return log, city.stats

        assert_decisions(self, replay("python"), replay("native"), where="released seed 10 seam")

    def test_ragged_kerb_refuges_respect_every_lane_and_arc(self):
        cities = [make_city(engine, self.road, [], 0)[0] for engine in ("python", "native")]
        # A point outside the lane still fails if within the turning arc. Include empty walker groups,
        # no candidates, multiple valid candidates, repeated vertices and a closest point between vertices.
        lane = np.array([(0, 0), (5, 0), (5, 0), (10, 0)], dtype=float)
        arc = np.array([(0, 2), (10, 2)], dtype=float)
        candidates = [[], [(3, 2.0), (3, -1.0 - 1e-8), (3, 3.1)], [(3, 1e-8)], [(0, 0)],
                      [(3, -1.0 + 1e-8), (3, -1.0), (3, -1.0 - 1e-8)]]
        blockers = [[], [(lane, 1.0), (arc, 1.0)], [(lane, 1.0)], [], [(lane, 1.0)]]
        for city in cities:
            self.assertEqual(list(city._kerb_refuges([], [])), [])
            self.assertEqual(list(city._kerb_refuges(candidates, blockers)), [-1, 1, -1, 0, 1])
        rng = np.random.default_rng(70432)
        counts = Counter()
        for batch in range(128):
            candidates, blockers, expected = [], [], []
            for _ in range(rng.integers(1, 12)):
                points = rng.uniform(-4, 4, (rng.integers(0, 7), 2))
                envelopes = [(np.cumsum(rng.normal(size=(rng.integers(2, 12), 2)), axis=0),
                              rng.uniform(0.2, 3.0)) for _ in range(rng.integers(0, 6))]
                candidates.append(points)
                blockers.append(envelopes)
                selected = next((i for i, (x, y) in enumerate(points)
                                 if all(roam.City._along(path, x, y)[1] >= room for path, room in envelopes)), -1)
                expected.append(selected)
                counts["none" if selected < 0 else "first" if selected == 0 else "later"] += 1
            for city in cities:
                self.assertEqual(list(city._kerb_refuges(candidates, blockers)), expected, f"batch={batch}")
        for key in ("first", "later", "none"):
            self.assertGreater(counts[key], 40)

    def test_bend_angle_wrap_and_repeated_points(self):
        car = Vehicle(1, (0, 0, 179), 14.0)
        for degrees in ((179, -179, -161, -145, -145, -145),
                        (0, 0, 0, 0, 0, 0),
                        (-179, 179, 160, 145, 125, 110)):
            angle = np.radians(degrees)
            segments = 2 * np.stack((np.cos(angle), np.sin(angle)), axis=1)
            path = np.vstack(([[0, 0], [0, 0]], np.cumsum(segments, axis=0)))
            path = np.insert(path, 4, path[3], axis=0)
            results = []
            for engine in ("python", "native"):
                city, _ = make_city(engine, self.road, [car], 0)
                city._path = lambda *args: path
                want = {}
                city._bends([car.row], {1}, want)
                results.append((want, city.why, city.stats))
            assert_decisions(self, *results, where=f"bend headings {degrees}")
            self.assertEqual(bool(results[0][0]), any(degrees))

    def test_guard_first_equal_obstacle_and_cached_tick(self):
        me = Vehicle(1, (0, 0, 0), 8.0)
        path = np.array([(0.0, 0.0), (0.0, 0.0), (8.0, 0.0), (20.0, 0.0)])
        for ids in ((7, 3), (3, 7)):
            obstacles = [Vehicle(vid, (7, 0, 0), 0.0) for vid in ids]
            outputs = []
            for engine in ("python", "native"):
                city, _ = make_city(engine, self.road, [me, *obstacles], 0)
                city._path = city._arc = lambda *args: path
                city._tick, city._hero = 1, None
                want = {}
                city._guard([me.row, *(o.row for o in obstacles)], {1}, (), want)
                first = (dict(want), dict(city.why), dict(city.stats), dict(city._guarded))
                city._tick = 2
                want = {}
                city._guard([me.row], {1}, (), want)
                outputs.append((first, want, city.why, city.stats))
            assert_decisions(self, *outputs, where=f"equal obstacles {ids}")
            self.assertEqual(outputs[0][1], {1: 0.0})
            self.assertEqual(outputs[0][2], {1: f"keeping clear of vehicle.test{ids[0]}"})
            self.assertEqual(outputs[0][3]["guard_ticks"], 1)

    def test_gap_first_equal_mover_and_arrival_counters(self):
        # Stand short of an actual crossing and vary the order of two equally valid conflicting movers.
        scene = next(s for s in self.fixed["H"] if fixed_gap("python", self.road, s, True)[0].get(1) == 0.0)
        way, pose = scene["movers"][0]
        for ids in ((7, 3), (3, 7)):
            outputs = []
            for engine in ("python", "native"):
                own = fixed_vehicles(scene, False)[0]
                vehicles = [own, *(Vehicle(vid, pose, MOVER_MPS, MOVER_HL, MOVER_HW, way["turn"]) for vid in ids)]
                city, _ = make_city(engine, self.road, vehicles, 0)
                city._junction_entry[1] = scene["a"]["entry"]
                city._hero = 7
                trace = []
                for now in (0.0, 2.0, 4.000000001):
                    city.now = now
                    want = {}
                    city._gaps([v.row for v in vehicles], {1}, want)
                    trace.append((want, dict(city.why), dict(city.stats), dict(city._waiting_gap)))
                outputs.append(trace)
            assert_decisions(self, *outputs, where=f"gap first mover {ids}")
            stat = "waited_for_gap_to_car" if ids[0] == 7 else "waited_for_gap"
            self.assertEqual([item[2][stat] for item in outputs[0]], [1, 1, 2])
            self.assertEqual(outputs[0][0][1][1], f"waiting for a gap (vehicle.test{ids[0]})")

    def test_gap_lost_later_path_after_occupied_or_clear_first_mover(self):
        for kind in ("H", "O"):
            # Choose a confirmed hold or occupied-body case. The second mover's map read will fail.
            scene = next(s for s in self.fixed[kind] if (
                1 in fixed_gap("python", self.road, s, True)[0 if kind == "H" else 2]))
            outputs = []
            for engine in ("python", "native"):
                vehicles = fixed_vehicles(scene, True)
                way, pose = scene["movers"][0]
                vehicles.append(Vehicle(9, pose, MOVER_MPS, MOVER_HL, MOVER_HW, way["turn"]))
                city, _ = make_city(engine, self.road, vehicles, 0)
                city._junction_entry[1], city._hero = scene["a"]["entry"], None
                original = city._gap_ways

                def read_path(car, lane, junctions):
                    if car[0].id == 9:
                        raise RuntimeError("later mover disappeared")
                    return original(car, lane, junctions)

                city._gap_ways = read_path
                want, error = {}, None
                try:
                    city._gaps([v.row for v in vehicles], {1}, want)
                except RuntimeError as exc:
                    error = str(exc)
                outputs.append((error, want, city._out_now, city.why, city.stats))
            assert_decisions(self, *outputs, where=f"{kind} followed by missing mover")
            self.assertEqual(outputs[0][0], "later mover disappeared" if kind == "H" else None)
            self.assertEqual(outputs[0][2], set() if kind == "H" else {1})

    def test_multitick_world_commands_and_state(self):
        from tests.city_rules_benchmark import make_scene

        spies = []
        kernels = ("bends", "closures", "gaps", "guard", "kerb", "yield_targets")

        def factory(engine):
            def make(*args, rules):
                city = roam.City(*args, rules=dict(rules, rules_engine=engine))
                if engine == "native":
                    city._native = Mock(wraps=city._native)
                    spies.append(city._native)
                return city
            return make

        walker_commands = set()
        for name in ("spread", "busy"):
            python, native = [make_scene(self.road, name, seed=17, vehicles=18, walkers=27, frames=32,
                                         city_type=factory(engine)) for engine in ("python", "native")]
            for frame in range(32):
                python.step(frame)
                native.step(frame)
                expected = python.snapshot()
                self.assertNotIn("lost_commands", expected["stats"])
                assert_decisions(self, expected, native.snapshot(), f"{name} frame={frame}")
                walker_commands.update(c[0] for c in expected["commands"])
        self.assertIn("set_max_speed", walker_commands)
        self.assertIn("go_to_location", walker_commands)
        for name in kernels:
            self.assertTrue(any(getattr(spy, name).called for spy in spies), f"City.step did not call native {name}")

    def test_seed33_stalled_mini_merge_and_safe_return(self):
        results = [seed33_vehicle_merge(self, self.road, engine) for engine in ("python", "native")]
        assert_decisions(self, *results, where="seed 33 lane changes")
        for engine in ("python", "native"):
            with self.subTest(engine=engine):
                seed33_double_parked_van(self, self.road, engine)

    def test_seed33_vehicle_closure_blocked_lane_and_independent_holds(self):
        for engine in ("python", "native"):
            with self.subTest(engine=engine):
                seed33_vehicle_waits(self, self.road, engine)
                seed33_merge_keeps_obstacle_stops(self, self.road, engine)

    def test_closure_commands_cooldown_and_expiry(self):
        # Isolate closure commands inside City.step. A stationary fixture actor can be observed
        # again at the exact 4 s merge cooldown and 12 s expiry boundaries.
        overrides = dict.fromkeys(RULES.values(), False)
        overrides.update(merge_at_closures=True, auto_lane_change=None)
        for side in ("left", "right"):
            wp = self.closure_sites[side][0]
            closed = wp.previous(16.0)[0]
            open_way = adjacent(closed, side)
            for blocker in ("clear", "alongside", "rear", "ahead", "boxed"):
                runs = []
                for engine in ("python", "native"):
                    car = Vehicle(1, waypoint_pose(closed), 10)
                    vehicles = [car]
                    if blocker != "clear":
                        lane, ahead = {"alongside": (open_way, 0), "rear": (open_way, -6),
                                       "ahead": (open_way, 6), "boxed": (closed, 6)}[blocker]
                        vehicles.append(Vehicle(2, offset(waypoint_pose(lane), ahead, 0), 5))
                    city, log = make_city(engine, self.road, vehicles, 17, overrides)
                    city.vehicles = [car]
                    hazard = staged_closure(wp, side)
                    first = closure_step(city, 1.0, [hazard], log)
                    if blocker == "clear":
                        # The adjacent lane becomes blocked after the command. Let the in-flight merge finish.
                        other = Vehicle(9, waypoint_pose(open_way), 1)
                        city.world.actors[other.id] = other
                    cooldown = closure_step(city, 4.99999999, [hazard], log)
                    elapsed = closure_step(city, 5.0, [hazard], log)
                    expiry = closure_step(city, 13.0, [], log)
                    expired = closure_step(city, 13.00000001, [], log)
                    runs.append((first, cooldown, elapsed, expiry, expired))
                assert_decisions(self, *runs, where=f"closure {side} {blocker}")
                first, cooldown, elapsed, expiry, expired = runs[0]
                if blocker == "clear":
                    self.assertEqual(first["commands"], [("auto_lane_change", 1, False),
                                                         ("force_lane_change", 1, side == "right")])
                    self.assertEqual(first["merging"], {1: ("merge", 1.0)})
                    self.assertEqual(cooldown["commands"], [])
                    self.assertEqual(elapsed["reasons"], {1: "closure cones"})
                    self.assertIn(1, expiry["merging"])
                    self.assertEqual(expired["commands"], [("auto_lane_change", 1, True)])
                    self.assertEqual(expired["merging"], {})
                else:
                    self.assertEqual(first["merging"], {})
                    self.assertEqual(first["reasons"], {1: "closure cones"})
                    self.assertEqual(first["stats"]["closure_holds"], 1)
                    self.assertGreater(first["caps"][1], 0)

    def test_multiple_closures_and_subject_membership(self):
        wp = self.closure_sites["left"][0]
        closed = wp.previous(10.0)[0]
        open_way = adjacent(closed, "left")
        for engine_order in (("cones", "double-parked"), ("double-parked", "cones")):
            runs = []
            for engine in ("python", "native"):
                own = Vehicle(1, waypoint_pose(closed), 6)
                open_car = Vehicle(2, waypoint_pose(open_way), 1)
                staged_car = Vehicle(3, offset(waypoint_pose(open_way), -4.0, 0.0), 6)
                cars = [own, open_car, staged_car]
                city, log = make_city(engine, self.road, cars, 11)
                city.vehicles = cars[:2]  # the final car is external
                hazards = [staged_closure(wp, "left", i + 901, kind) for i, kind in enumerate(engine_order)]
                ignored = staged_closure(wp, "left", 905)
                ignored.actors[0].is_alive = False
                inactive = (ignored, SimpleNamespace(kind="stalled", actors=[]),
                            staged_closure(wp, None, 906, "pedestrian"))
                # Active closures can deny the same cap and must preserve the first reason.
                want = {}
                city._closures([v.row for v in cars], {1, 2}, (*inactive, *hazards), want, 1.0)
                first = (dict(want), dict(city.why), dict(city.merging), dict(city.stats), list(log))
                # A stalled vehicle can still be passed in the commanded set to the standalone rule.
                # It is never asked to merge around its own body.
                log.clear()
                stalled = SimpleNamespace(kind="stalled", wp=wp, beside="left", actors=[staged_car])
                city._closures([v.row for v in cars], {3}, [stalled], {}, 2.0)
                runs.append((first, dict(city.merging), dict(city.stats), list(log)))
            assert_decisions(self, *runs, where=f"ordered closures {engine_order}")
            first, merging, stats, commands = runs[0]
            self.assertEqual(first[0], {1: 0.0})
            self.assertEqual(first[1], {1: f"closure {engine_order[0]}"})
            self.assertEqual(merging, {2: ("open", 1.0)})
            self.assertEqual(stats["closure_holds"], 2)
            self.assertEqual(first[4].count(("auto_lane_change", 2, False)), 1)
            self.assertEqual(commands, [])

    def test_randomized_real_map_closure_steps(self):
        hits = Counter()
        for seed in range(192):
            rng = random.Random(91000 + seed)
            side = rng.choice(("left", "right"))
            wp = rng.choice(self.closure_sites[side])
            closed = wp.previous(rng.uniform(6.0, 29.0))[0]
            open_way = adjacent(closed, side)
            pose = offset(waypoint_pose(closed), 0, rng.uniform(-0.65, 0.65))
            speed = rng.uniform(4, 13)
            other_pose = offset(waypoint_pose(open_way), rng.uniform(-12, 12), rng.uniform(-0.5, 0.5))
            other_speed = rng.uniform(0, 14)
            runs = []
            for engine in ("python", "native"):
                vehicles = [Vehicle(1, pose, speed)]
                if seed % 3:
                    vehicles.append(Vehicle(2, other_pose, other_speed))
                city, log = make_city(engine, self.road, vehicles, seed)
                runs.append(closure_step(city, 3.0, [staged_closure(wp, side)], log))
            assert_decisions(self, *runs, where=f"real-map closure seed={91000 + seed}")
            hits["force"] += runs[0]["stats"]["merges"] > 0
            hits["hold"] += runs[0]["stats"]["closure_holds"] > 0
            hits["open"] += runs[0]["merging"].get(2) == ("open", 3.0)
        for key in ("force", "hold", "open"):
            self.assertGreater(hits[key], 10, str(hits))
        if os.environ.get("ADO_CITY_PARITY_REPORT"):
            print(f"192 real-map closure seeds 91000..91191; scene counts {dict(hits)}")

    def test_ordered_merge_then_second_closure(self):
        wp = self.closure_sites["right"][0]
        pose = waypoint_pose(wp.previous(16.0)[0])
        for merge_first in (True, False):
            runs = []
            for engine in ("python", "native"):
                car = Vehicle(1, pose, 10)
                city, log = make_city(engine, self.road, [car], 13)
                merge = staged_closure(wp, "right")
                blocked = staged_closure(wp, None, 903, "double-parked")
                hazards = (merge, blocked) if merge_first else (blocked, merge)
                want = {}
                city._closures([car.row], {1}, hazards, want, 2.0)
                runs.append((want, dict(city.why), dict(city.stats), dict(city.merging), list(log)))
            assert_decisions(self, *runs, where=f"ordered merge before second closure={merge_first}")
            want, why, stats, merging, _ = runs[0]
            self.assertEqual(merging, {1: ("merge", 2.0)})
            self.assertEqual((stats["merges"], stats["closure_holds"]), (1, int(not merge_first)))
            self.assertEqual(bool(want), not merge_first)
            self.assertEqual(why, {} if merge_first else {1: "closure double-parked"})


if __name__ == "__main__":
    unittest.main()

"""Free-roam city drive: a long route through any town, in traffic, with staged hazards.

    python -m ado.brain.roam drive --model <brain.onnx> --town Town10HD_Opt --seed 1 --out <folder>
    python -m ado.brain.roam batch --model <brain.onnx> --town Town10HD_Opt --seeds 1 2 3 4 --out <folder>

Nothing here is a course. The route is a seeded walk through the town's own
lanes, the other cars and the walkers are the simulator's Traffic Manager and
walker controllers, and a handful of hazards are placed at seeded points along
the route: a stalled car, a double-parked van, cones closing the lane, a slow
vehicle, a pedestrian who steps out, and one who only stands at the kerb.

The city is minded tick by tick (City): the Traffic Manager's cars slow for pedestrians on or stepping onto
their path and through bends, merge out of a lane closed ahead, and walkers keep to the pavement and cross at
crossings, so that the only accidents in a drive are the planner's or the ones staged. `python -m
ado.brain.world_audit` measures that city with no planner in it.

A drive is scored on what a rider would notice: how far it got, what it hit,
red lights run, and how much time it gave away (speed against the posted limit
on open road, corner speed, time lost at each hazard, slowing for a pedestrian
who was never in the way). `batch` runs several simulators side by side.

The simulator runs without rendering unless a reader that needs sensors is
passed to `drive()`; see ado.eyes for that.
"""
import argparse
import gzip
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np

from . import sim
from .contacts import DriveContacts

PORTS = (2568, 2608, 2648, 2728, 2768)     # 40 apart: each simulator also takes port+1, +2 and +20
STEP = 2.0                       # m between route points
HAZARDS = ("stalled", "double-parked", "cones", "slow-lead", "jaywalker", "bystander")
PASSING = ("stalled", "double-parked", "cones", "slow-lead")        # hazards the car should get past, not wait behind
RIGHT_TURN_DEG, RIGHT_ON_RED_STOP_WITHIN, RIGHT_ON_RED_PACE = 45.0, 15.0, 2.0   # deg, m before the line, m/s it must have slowed to
RED_PAST = 3.0                   # m the nose must be past a red light's stop point to count as running it
PENALTY = dict(pedestrian=0.5, vehicle=0.6, cyclist=0.6, object=0.65, red_light=0.7, towed=0.65)      # as CARLA's leaderboard + tow penalty


MEMORY_LIMIT_GB = 6.0            # a drive whose process has committed more than this is stopped: one ran away to 85 GB


committed_gb = sim.committed_gb


def _carla():
    import carla
    return carla


def _live_actors(actors):
    """CARLA lists and retained handles can overlap. Read each surviving actor once."""
    seen = set()
    for actor in actors:
        if actor.is_alive and actor.id not in seen:
            seen.add(actor.id)
            yield actor


def _destroyed_actor_error(error):
    return "destroyed actor" in str(error).lower() or "actor is already destroyed" in str(error).lower()


def _live_locations(actors):
    for actor in _live_actors(actors):
        try:
            at = actor.get_location()
        except RuntimeError as error:
            if _destroyed_actor_error(error):
                continue
            raise
        yield actor, at


def same_way(a, b):
    return a is not None and b is not None and a.lane_id * b.lane_id > 0


def choose_route(road_map, rng, length, start=None, *, prefer_new=True):
    """A seeded walk along the town's lanes: follows the lane, picks a branch at each junction.
    When prefer_new=True, prefers unvisited road/lane branches so city drives explore distinct streets
    instead of circling the same block."""
    spawns = sorted(road_map.get_spawn_points(), key=lambda p: (round(p.location.x, 1), round(p.location.y, 1)))
    best_wps = None
    best_unique = -1
    attempts = 200 if start is None else 1
    for _ in range(attempts):
        wps = [road_map.get_waypoint((start or rng.choice(spawns)).location)]
        visited = {(wps[0].road_id, wps[0].lane_id)}
        while (len(wps) - 1) * STEP < length:
            options = wps[-1].next(STEP)
            if not options:
                break
            ordered = sorted(options, key=lambda w: (w.road_id, w.lane_id))
            if prefer_new and len(ordered) > 1:
                unseen = [w for w in ordered if (w.road_id, w.lane_id) not in visited]
                if unseen:
                    ordered = unseen
            pick = rng.choice(ordered)
            wps.append(pick)
            visited.add((pick.road_id, pick.lane_id))
        if start is None and any(wp.is_junction for wp in wps[:25]):
            continue                    # a spawn point just past a stop line leaves the car in the junction's mouth
        if (len(wps) - 1) * STEP >= length or start is not None:
            if not prefer_new or start is not None:
                return wps
            # Check how many distinct road segments this walk explores; pick a high-variety route quickly.
            unique_roads = len({w.road_id for w in wps if not w.is_junction})
            if unique_roads > best_unique:
                best_unique, best_wps = unique_roads, wps
            if unique_roads >= max(6, int(length / 180.0)):
                return wps
    if best_wps is not None:
        return best_wps
    raise RuntimeError("No route of the asked length from any spawn point tried.")


def lane_beside(wp):
    """'left' or 'right' when a lane the same way lies beside this one, 'oncoming' when only the other way, else None."""
    carla = _carla()
    left, right = wp.get_left_lane(), wp.get_right_lane()
    for name, other in (("left", left), ("right", right)):
        if other is not None and other.lane_type == carla.LaneType.Driving and same_way(wp, other):
            return name
    if left is not None and left.lane_type == carla.LaneType.Driving:
        return "oncoming"
    return None


def route_turns(wps):
    """The turn a route takes at each junction it crosses, as the Traffic Manager's set_route takes them: 'Left',
    'Right' or 'Straight' (CARLA yaw grows clockwise, so a right turn is positive)."""
    turns, i = [], 0
    while i < len(wps):
        if not wps[i].is_junction:
            i += 1
            continue
        j = i
        while j < len(wps) and wps[j].is_junction:
            j += 1
        before, after = wps[max(i - 1, 0)].transform.rotation.yaw, wps[min(j, len(wps) - 1)].transform.rotation.yaw
        turn = (after - before + 180.0) % 360.0 - 180.0
        turns.append("Right" if turn > 35.0 else "Left" if turn < -35.0 else "Straight")
        i = j
    return turns


SLOW_SET_DOWN_M = 150.0         # the slow van is set down this far ahead of the car: beyond what it can see
SLOW_LEAD_KMH = 18.0            # a delivery van or street sweeper's pace
JAY_KERB_EXTENSION_M, JAY_CLEARANCE_M, JAY_MOVING_MPS = 2.0, 3.0, 0.5
JAY_OCCUPIED_M, JAY_STEP_CLEARANCE_M = 0.5, 0.4
JAY_DEPART_LOOK_S, JAY_WALK_LOOK_S, JAY_TRAFFIC_CLEAR_M = 4.0, 1.0, 1.0
SET_DOWN_CLEAR_M, SET_DOWN_LOOK_S = 1.0, 3.0
# Fallback half-spans about the actor origin when no live copy supplies its blueprint's box.
# These include the recorded Sprinter's (-0.011, 0.004) m and the Mini's (-0.034, 0) m box offsets.
SET_DOWN_VEHICLE_HALF = {
    "vehicle.sprinter.mercedes": (3.0, 1.0), "vehicle.mini.cooper": (2.35, 1.10),
    "vehicle.mercedes.sprinter": (3.2, 1.2),
    "vehicle.ford.ambulance": (4.5, 1.6), "vehicle.volkswagen.t2": (3.2, 1.3),
    "vehicle.carlamotors.carlacola": (6.0, 2.0),
}


def _box_near_segment(vehicle, segment, clearance, *, escape_m=0.0, pose=None):
    """Test a chord against the oriented, offset box, optionally allowing an initially close point to escape."""
    box = vehicle.bounding_box
    inverse = (np.asarray(_carla().Transform(box.location, box.rotation).get_inverse_matrix())
               @ np.asarray((vehicle.get_transform() if pose is None else pose).get_inverse_matrix()))
    start, end = segment @ inverse[:3, :3].T + inverse[:3, 3]
    extent = np.array((box.extent.x, box.extent.y, box.extent.z))
    if np.any((np.minimum(start, end) > extent + clearance) | (np.maximum(start, end) < -extent - clearance)):
        return False
    delta = end - start
    if escape_m:
        offset = start - np.clip(start, -extent, extent)
        if offset @ offset <= clearance ** 2:
            # Squared distance to a convex box along a line is convex. It increases strictly
            # from the start if its initial derivative is positive, or if it is zero and the
            # initial quadratic curves up (including departure from a corner).
            rate = offset @ delta
            active = (offset != 0) | ((np.abs(start) == extent) & (start * delta > 0))
            if rate < 0 or (rate == 0 and not np.any(active & (delta != 0))):
                return True
            length = np.linalg.norm(delta)
            first = start + delta * min(1.0, escape_m / length)
            gap = first - np.clip(first, -extent, extent)
            return gap @ gap <= clearance ** 2   # every later point is farther from this box
    moving = delta != 0
    cuts = np.unique(np.clip(np.r_[0., 1., (-extent[moving] - start[moving]) / delta[moving],
                                   (extent[moving] - start[moving]) / delta[moving]], 0., 1.))
    # Between consecutive box faces the squared distance is a quadratic, including at the segment ends.
    for lo, hi in zip(cuts, cuts[1:]):
        mid = (lo + hi) / 2
        point = start + mid * delta
        offset = point - np.clip(point, -extent, extent)
        slope = np.where(offset != 0, delta, 0.)
        rate = slope @ slope
        if rate:
            offset += np.clip(-(offset @ slope) / rate, lo - mid, hi - mid) * slope
        if offset @ offset <= clearance ** 2:
            return True
    return False


def _footprint_on_segment(vehicle, segment):
    """In plan view even the foremost bumper counts. Test the separating axes of the footprint and line."""
    corners = np.array([(p.x, p.y) for p in vehicle.bounding_box.get_world_vertices(vehicle.get_transform())])
    line = segment[:, :2]
    edges = np.vstack((line[1] - line[0], corners[[1, 2, 4]] - corners[0]))   # the three box edges from vertex zero
    axes = np.column_stack((-edges[:, 1], edges[:, 0]))
    body, crossing = corners @ axes.T, line @ axes.T
    return bool(np.all((body.max(axis=0) >= crossing.min(axis=0)) & (crossing.max(axis=0) >= body.min(axis=0))))


def _footprint_gap(spot, body, travel):
    """Plan-view distance from a finite segment or box to the convex sweep of a translated box."""
    swept = np.vstack((body, body + travel)) if np.any(travel) else body
    # The swept footprint is the convex hull of the start and end corners. A closest pair lies
    # across a face normal or between two vertices. Project onto both kinds of axis so the
    # metre is measured around corners as well as across faces.
    spot_edges = spot[1:] - spot[0] if len(spot) == 2 else spot[[1, 2, 4]] - spot[0]
    edges = np.vstack((spot_edges, body[[1, 2, 4]] - body[0], travel))
    axes = np.vstack((_side(edges), (spot[:, None] - swept).reshape(-1, 2)))
    a, b = spot @ axes.T, swept @ axes.T
    gap = np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0))
    length = np.linalg.norm(axes, axis=1)
    return max(0.0, np.divide(gap, length, out=np.zeros_like(length), where=length > 0.0).max())


def hazard_sites(wps, rng, count, kinds=HAZARDS, first=120.0, spacing=110.0):
    """Seeded stations along the route for hazards: off junctions, apart from each other, kind suited to the lanes."""
    stations = [i * STEP for i in range(len(wps))]
    clear = []
    for i, wp in enumerate(wps):
        near = wps[max(i - 15, 0):i + 20]                  # 30 m before and 40 m after must be plain road
        if stations[i] >= first and stations[i] <= stations[-1] - 160 and not any(w.is_junction for w in near):
            clear.append(i)
    rng.shuffle(clear)
    chosen = []
    for i in clear:
        if len(chosen) >= count:
            break
        if all(abs(stations[i] - stations[j]) >= spacing for j, _ in chosen):
            beside = lane_beside(wps[i])
            fits = [k for k in kinds if k in ("jaywalker", "bystander") or beside in ("left", "right")
                    or (k == "double-parked" and beside == "oncoming")]
            if fits:
                used = [k for _, k in chosen]
                fits.sort(key=lambda k: (used.count(k), rng.random()))      # spread the kinds round
                chosen.append((i, fits[0]))
    return sorted(chosen)


class Hazard:
    """One staged hazard at a distance along the route, and what happened there."""

    def __init__(self, world, tm, wps, index, kind, rng, fixed=True, *, staged=(), ego=None):
        """fixed: the hazard as put right on 30 November 2026 (see the jaywalker, the cone taper and the slow
        vehicle); False stages it as before, for the world audit's legacy city."""
        carla = _carla()
        self.world, self.tm, self.kind, self.station, self.fixed = world, tm, kind, index * STEP, fixed
        self.wp, self.beside, self.actors, self.rng = wps[index], lane_beside(wps[index]), [], rng
        self._staged = staged
        self._pending_walker = None
        self.entered = self.passed = self.triggered = None
        self._gate_wait, self.gated_s, self.gate_expired = None, 0.0, False
        self.walk_held_s = 0.0
        self.closest, self.slowest, self.approach = float("inf"), float("inf"), None
        self.stopped_s, self.towed, self.broke_down = 0.0, False, False
        library = world.get_blueprint_library()
        pose = self.wp.transform
        right = pose.get_right_vector()
        if kind in ("stalled", "double-parked", "cones"):
            pass                                            # set down when the car is near: see _set_down
        elif kind in ("jaywalker", "bystander"):
            walkers = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
            bp = rng.choice(walkers)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "true")
            # The walker starts on the pavement itself: the lane of that type to the right of the car's, whatever
            # lies between (more lanes, a parking strip, a verge). No pavement there, no walker.
            lane, pavement = self.wp.get_right_lane(), None
            for _ in range(6):
                if lane is None:
                    break
                if lane.lane_type == carla.LaneType.Sidewalk:
                    pavement = lane
                    break
                lane = lane.get_right_lane()
            self.across = (-right.x, -right.y)                  # the way over the road, from the kerb
            if pavement is not None:
                at = pavement.transform.location
                off = math.hypot(at.x - pose.location.x, at.y - pose.location.y)
                if off > self.wp.lane_width / 2 + 1.0:
                    # Out across the car's lane to 4 m past it, as ever. Then on over to the far pavement (until
                    # 30 November 2026 the walker stopped there, in the road, for the rest of the drive, and the
                    # traffic behind stood or ran into it), or back to this kerb if the far side has none.
                    self.walked, self.cross = 0.0, off + self.wp.lane_width / 2 + 4.0
                    edge, far = self._far_side() if fixed or kind == "jaywalker" else (None, None)
                    if kind == "jaywalker":
                        axis = np.array((-right.x, -right.y, -right.z))
                        origin = np.array((at.x, at.y, at.z))
                        far_at = edge.transform.location
                        span = (np.array((far_at.x, far_at.y, far_at.z)) - origin) @ axis
                        far_half = edge.lane_width / 2
                        far_kerb = span - far_half if edge.lane_type == carla.LaneType.Sidewalk else span + far_half
                        self.crossing_line = origin + np.outer(
                            (pavement.lane_width / 2 - JAY_KERB_EXTENSION_M, far_kerb + JAY_KERB_EXTENSION_M), axis)
                    there = None if not fixed or far is None else (far.transform.location.x - at.x) * self.across[0] + (
                        far.transform.location.y - at.y) * self.across[1]
                    self.onward = (there + 0.6 - self.cross) if there is not None and there > self.cross else None
                    self.back = (self.cross if self.onward is None else 0.0) if fixed else 0.0
                    spot = carla.Transform(at + carla.Location(z=1.0), carla.Rotation(yaw=pose.rotation.yaw - 90.0))
                    self._pending_walker = (bp, spot)
                    self._place_walker(ego)
        self.ready = bool(self.actors)                      # the passing kinds become ready when they are set down
        self.wps, self.index, self.gone = wps, index, False
        self.missing_at = None

    def _place_walker(self, ego):
        bp, spot = self._pending_walker
        # The recorded walkers extend at most 0.5 m in either direction from their yaw-only spawn pose.
        if self._spots_clear(bp, [spot], (0.6, 0.6), ego):
            actor = self.world.try_spawn_actor(bp, spot)
            if actor is not None:
                self.actors.append(actor)
                self._pending_walker = None
                self.ready = True

    def check_actors(self, now):
        if self.actors:
            self.actors = list(_live_actors(self.actors))
            if not self.actors:
                self.gone = True
                self.missing_at = now

    def _slow_lead(self, now, ahead, ego):
        """A slow delivery van on the route, already rolling when the car first has it in view: it is set down
        SLOW_SET_DOWN_M ahead of the car (out of sight), at SLOW_LEAD_KMH, told to follow the route's own turns,
        and the hazard's place moves on with it. It stops only for what the Traffic Manager stops for.

        Until 30 November 2026 it was set down standing 90 m ahead, in view, at 9 km/h, which the Traffic Manager
        never got the van moving at: the car came up on a parked van (fixed=False keeps that)."""
        carla = _carla()
        if self.triggered is None and ahead < 90.0:
            self.triggered, self.ready = now, False         # never a free spot out of sight: not staged on this drive
        if self.triggered is None and ahead < SLOW_SET_DOWN_M + 20.0:
            pose = self.wp.transform                        # wait for its spot to be free of traffic
            busy = any(v.id != ego and v.get_location().distance(pose.location) < 20.0
                       for v in _live_actors(self.world.get_actors().filter("vehicle.*")))
            actor = None if busy else self._spawn(self.world.get_blueprint_library(), ("vehicle.sprinter.mercedes",),
                                                  carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation), ego)
            if actor is not None:
                self.triggered, self.ready = now, True
                actor.set_autopilot(True, self.tm.get_port())
                self.tm.auto_lane_change(actor, False)
                self.tm.set_desired_speed(actor, SLOW_LEAD_KMH)
                self.tm.ignore_lights_percentage(actor, 0.0)
                self.tm.set_route(actor, route_turns(self.wps[self.index:]))
                self.along = self.index
        if self.actors and self.actors[0].is_alive:
            v = self.actors[0].get_velocity()
            speed = math.hypot(v.x, v.y)
            self.lead_top = max(getattr(self, "lead_top", 0.0), speed)
            at = self.actors[0].get_location()       # the hazard is where the van is now, along the route
            window = self.wps[self.along:self.along + 60]
            if window:
                best = min(range(len(window)), key=lambda k: window[k].transform.location.distance(at))
                if window[best].transform.location.distance(at) < 4.0:
                    self.along += best
                    self.station = self.along * STEP
            return speed
        return 0.0

    def _far_side(self):
        """Outer lane for the gate, plus the sidewalk within the original eight-lane walking search."""
        carla = _carla()
        edge, lane, count = self.wp, self.wp.get_left_lane(), 0
        while lane is not None:
            edge, count = lane, count + 1
            if lane.lane_type == carla.LaneType.Sidewalk:
                return edge, lane if count <= 8 else None
            lane = lane.get_right_lane() if lane.lane_id * self.wp.lane_id < 0 else lane.get_left_lane()
        return edge, None

    def _jay_blocked(self, vehicles, line, *, ego, step=None):
        departing = step is None
        horizon = JAY_DEPART_LOOK_S if departing else JAY_WALK_LOOK_S
        midpoint = (line[0] + line[1]) * 0.5
        reach = math.dist(line[0], midpoint) + (JAY_CLEARANCE_M if departing else JAY_TRAFFIC_CLEAR_M)
        for vehicle in _live_actors(vehicles):
            if departing and vehicle.id == ego:
                continue
            try:
                pose, box = vehicle.get_transform(), vehicle.bounding_box
                if vehicle.id == ego:
                    if _box_near_segment(vehicle, step, JAY_STEP_CLEARANCE_M, pose=pose):
                        return True
                    continue
                at, v = pose.location, vehicle.get_velocity()
                radius = box.location.length() + box.extent.length()
                speed = math.hypot(v.x, v.y, v.z)
                if math.dist(midpoint, (at.x, at.y, at.z)) > reach + radius + speed * horizon:
                    continue
                if departing:
                    clearance = JAY_CLEARANCE_M if speed > JAY_MOVING_MPS else JAY_OCCUPIED_M
                    if _box_near_segment(vehicle, line, clearance, pose=pose):
                        return True
                travel = np.array((v.x, v.y, v.z)) * horizon
                body = np.array([(p.x, p.y, p.z) for p in box.get_world_vertices(pose)])
                # Separate road levels using the full vertical range of the translated box.
                low, high = body[:, 2].min() + min(0., travel[2]), body[:, 2].max() + max(0., travel[2])
                dz = max(0., low - line[:, 2].max(), line[:, 2].min() - high)
                if dz > JAY_TRAFFIC_CLEAR_M:
                    continue
                gap = _footprint_gap(line[:, :2], body[:, :2], travel[:2])
                if math.hypot(gap, dz) <= JAY_TRAFFIC_CLEAR_M:
                    return True
            except RuntimeError as error:
                if not _destroyed_actor_error(error):
                    raise
        return False

    def _can_step_off(self, now, station, ego, vehicles):
        # Keep the kerb endpoints, accounting for any sideways drift of the walker before this departure.
        line = self.crossing_line.copy()
        at = self.actors[0].get_location()
        normal = np.array((-self.across[1], self.across[0]))
        line[:, :2] += normal * ((np.array((at.x, at.y)) - line[0, :2]) @ normal) / (normal @ normal)
        blocked = self._jay_blocked(vehicles, line, ego=ego)
        if not blocked and self._gate_wait is None:
            return True                         # the usual trigger, on exactly the usual tick
        if self._gate_wait is None:
            self._gate_wait = (now, station)     # keep the original trigger point even if the hero slows down
        since, trigger_station = self._gate_wait
        hero = self.world.get_actor(ego) if ego is not None else None
        self.gate_expired = station >= self.station or (hero is not None and hero.is_alive and (
            station - trigger_station > 2 * hero.bounding_box.extent.x
            or _footprint_on_segment(hero, line)))
        if blocked and not self.gate_expired:
            return False
        self.gated_s += now - since
        self._gate_wait = None
        return not self.gate_expired

    def jaywalk_result(self, now):
        if self.kind != "jaywalker":
            return {}
        end = now if self.missing_at is None else self.missing_at
        wait = self.gated_s + (end - self._gate_wait[0] if self._gate_wait is not None else 0.0)
        return dict(triggered=self.triggered is not None, gated_s=round(wait, 2), gate_expired=self.gate_expired,
                    walk_held_s=round(self.walk_held_s, 2))

    @property
    def in_encounter(self):
        return (self.entered is not None and self.passed is None and self.missing_at is None
                and (self.kind != "jaywalker" or self.triggered is not None))

    def _clear(self, ego, station):
        """True when no vehicle is on the route between the car and a little past the spot: its lane ahead is empty."""
        line = [(w.transform.location.x, w.transform.location.y)
                for w in self.wps[int(station / STEP) + 4:self.index + 8]]
        for actor in _live_actors(self.world.get_actors().filter("vehicle.*")):
            at = actor.get_location()
            if actor.id != ego and any(math.hypot(at.x - x, at.y - y) < 3.2 for x, y in line):
                return False
        return True

    def _spots_clear(self, blueprint, poses, half_size, ego):
        """Check the reserved spawn footprints against current bodies and three seconds of vehicle travel."""
        carla = _carla()
        actors = self.world.get_actors()
        # CARLA exposes the local box on an actor, not on its blueprint.
        try:
            envelope = next((a.bounding_box for a in _live_actors(actors.filter(blueprint.id))), None)
        except RuntimeError as error:
            if not _destroyed_actor_error(error):
                raise
            return False                          # take a fresh snapshot on the next attempt
        if envelope is None:
            # The height allowance also covers the roof's horizontal projection on grades.
            hl, hw = half_size
            envelope = carla.BoundingBox(carla.Location(), carla.Vector3D(hl, hw, max(2.0, hl)))
        sites = []
        for pose in poses:
            corners = np.array([(p.x, p.y) for p in envelope.get_world_vertices(pose)])
            sites.append((corners, corners.min(axis=0), corners.max(axis=0)))
        for actor in _live_actors([*actors.filter("vehicle.*"), *actors.filter("walker.*")]):
            try:
                dx = dy = 0.0                     # only vehicles are projected forward
                if actor.type_id.startswith("vehicle."):
                    v = actor.get_velocity()
                    dx, dy = v.x * SET_DOWN_LOOK_S, v.y * SET_DOWN_LOOK_S
                if actor.id == ego and dx == dy == 0.0:
                    continue                      # the hero's present occupancy is exempt
                pose, box = actor.get_transform(), actor.bounding_box
                x, y = pose.location.x, pose.location.y
                r = box.location.length() + box.extent.length() + SET_DOWN_CLEAR_M
                body = None
                for site, (xmin, ymin), (xmax, ymax) in sites:
                    if (max(x, x + dx) + r < xmin or min(x, x + dx) - r > xmax
                            or max(y, y + dy) + r < ymin or min(y, y + dy) - r > ymax):
                        continue
                    if body is None:
                        body = np.array([(p.x, p.y) for p in box.get_world_vertices(pose)])
                    if _footprint_gap(site, body, (dx, dy)) <= SET_DOWN_CLEAR_M + 1e-9:
                        return False
            except RuntimeError as error:
                if not _destroyed_actor_error(error):
                    raise
        return True

    def _lead(self, ego, station):
        """An unclaimed vehicle 18 to 45 m ahead in the car's lane, on plain road with a lane beside it."""
        # Hazards can spawn or claim actors earlier in this same tick.
        excluded = {a.id for hazard in self._staged for a in _live_actors(hazard.actors)}
        excluded.add(ego)
        line = [(w.transform.location.x, w.transform.location.y) for w in self.wps[int(station / STEP) + 9:int(station / STEP) + 23]]
        road_map = self.world.get_map()
        for x, y in line:
            for actor in _live_actors(self.world.get_actors().filter("vehicle.*")):
                if actor.id in excluded:
                    continue
                at = actor.get_location()
                if math.hypot(at.x - x, at.y - y) > 2.0:
                    continue
                wp = road_map.get_waypoint(at)
                clear_of_junctions = not any(w.is_junction for step in (10.0, 20.0, 30.0) for w in wp.next(step)) and not wp.is_junction
                if clear_of_junctions and lane_beside(wp) in ("left", "right") and int(actor.attributes.get("number_of_wheels", 4)) == 4:
                    return actor
                return None
        return None

    def _set_down(self, ego=None):
        carla = _carla()
        library, pose = self.world.get_blueprint_library(), self.wp.transform
        right = pose.get_right_vector()
        if self.kind in ("stalled", "double-parked"):
            names = ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.mini.cooper") if self.kind == "stalled" else (
                "vehicle.mercedes.sprinter", "vehicle.sprinter.mercedes", "vehicle.ford.ambulance", "vehicle.audi.a2")
            spot = carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation)
            if self.kind == "double-parked":
                spot.location += right * 1.35               # half out of the lane, against the kerb side
            actor = self._spawn(library, names, spot, ego)
            if actor is not None:
                actor.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            return actor is not None
        cone = next(iter(library.filter("static.prop.trafficcone01")), None) or next(
            iter(library.filter("static.prop.*cone*")), None)
        if cone is None:
            return False
        half = 0.75 if cone.id == "static.prop.trafficcone01" else 1.0
        width = self.wp.lane_width
        # Check the whole taper before the first cone is spawned, including on a curved lane.
        lean = -1.0 if self.beside == "right" and self.fixed else 1.0
        spots = []
        for along, across in ((0.0, 0.45 * lean), (2.5, 0.0), (5.0, -0.45 * lean)):
            at = self.wp.next(along)[0].transform if along else pose
            point = at.location + at.get_right_vector() * (across * width) + carla.Location(z=0.2)
            spots.append(carla.Transform(point, at.rotation))
        if not self._spots_clear(cone, spots, (half, half), ego):
            return False
        try:
            for spot in spots:
                actor = self.world.try_spawn_actor(cone, spot)
                if actor is None:
                    return False
                self.actors.append(actor)
            return True
        finally:
            if len(self.actors) < len(spots):
                self.destroy()                    # a refused or interrupted taper leaves no partial placement

    def _spawn(self, library, names, spot, ego):
        for name in names:
            found = library.filter(name)
            if len(found):
                half = SET_DOWN_VEHICLE_HALF.get(found[0].id, (2.6, 1.2))  # compact car fallbacks
                if not self._spots_clear(found[0], [spot], half, ego):
                    return None
                actor = self.world.try_spawn_actor(found[0], spot)
                if actor is not None:
                    self.actors.append(actor)
                    return actor
        return None

    def step(self, now, station, speed, dt, ego=None, *, jay_repeat_s=None):
        try:
            self._step(now, station, speed, dt, ego, jay_repeat_s)
        except RuntimeError as error:
            if not _destroyed_actor_error(error):
                raise
            self.check_actors(now)       # the actor can disappear between is_alive and the RPC

    def _step(self, now, station, speed, dt, ego, jay_repeat_s=None):
        self.check_actors(now)
        if self.missing_at is not None:
            return
        carla = _carla()
        ahead = self.station - station
        approach_m, jay_trigger_m = 40.0, max(speed, 2.5) * 4.5
        if self._pending_walker is not None:
            # A walker should already be visible when approach scoring or its crossing trigger begins.
            if ahead <= (max(approach_m, jay_trigger_m) if self.kind == "jaywalker" else approach_m):
                self._pending_walker = None
            else:
                self._place_walker(ego)
        if self.kind in ("stalled", "double-parked", "cones"):
            # A car left standing in a lane jams the Traffic Manager's cars behind it for good. So the obstacle
            # is set down when the car is 45 to 110 m short of it and nothing drives between them, and is taken
            # away once the car is 60 m past.
            lead = self._lead(ego, station) if self.kind == "stalled" and self.triggered is None and ahead < 110.0 else None
            if lead is not None and lead.is_alive:
                # The car ahead breaks down where it is: no queue of Traffic Manager cars between it and the car.
                self.triggered = now
                lead.set_autopilot(False, self.tm.get_port())
                lead.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                at = lead.get_location()
                self.station = station + math.hypot(at.x - self.ego_at[0], at.y - self.ego_at[1])
                self.wp = self.world.get_map().get_waypoint(at)
                self.beside = lane_beside(self.wp)
                self.actors, self.broke_down, self.ready = [lead], True, True
                ahead = self.station - station
            elif self.triggered is None and 45.0 < ahead < 130.0 and self._clear(ego, station):
                if self._set_down(ego):
                    self.triggered, self.ready = now, True
            elif self.triggered is None and ahead <= 45.0:
                self.triggered, self.ready = now, False     # never a clear moment: not staged on this drive
            if self.actors and ahead < -60.0:
                self.destroy()
        if self.kind == "slow-lead" and self.fixed:
            van_speed = self._slow_lead(now, ahead, ego)
        elif self.kind == "slow-lead" and self.triggered is None and ahead <= approach_m:
            self.triggered, self.ready = now, False
        elif self.kind == "slow-lead" and self.triggered is None and ahead < 90.0 and self._clear(ego, station):
            library = self.world.get_blueprint_library()
            pose = self.wp.transform
            # (Until 30 November 2026 none of the names asked for here was in this simulator's library, so the slow
            # vehicle never appeared. The delivery van is the nearest road-legal one it has.)
            names = ("vehicle.carlamotors.carlacola", "vehicle.volkswagen.t2", "vehicle.audi.a2")
            actor = self._spawn(library, names, carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation), ego)
            if actor is not None:
                self.triggered, self.ready = now, True
                actor.set_autopilot(True, self.tm.get_port())
                self.tm.auto_lane_change(actor, False)
                self.tm.set_desired_speed(actor, 9.0)
                self.tm.ignore_lights_percentage(actor, 0.0)
        self.check_actors(now)
        if self.missing_at is not None:
            return
        if self.kind == "jaywalker" and self.actors:
            walker = self.actors[0]
            onward, back = getattr(self, "onward", None) or 0.0, getattr(self, "back", 0.0)
            first = self.triggered is None and (jay_repeat_s is not None or 0.0 < ahead < jay_trigger_m)
            repeat = (jay_repeat_s is not None and self.triggered is not None and self.walked >= self.cross + onward + back
                      and now - self.triggered > jay_repeat_s)
            departing = not self.gate_expired and (first or repeat or self._gate_wait is not None)
            walking = self.triggered is not None and self.walked < self.cross + onward + back
            vehicles = self.world.get_actors().filter("vehicle.*") if departing or walking else ()
            if departing and self._can_step_off(now, station, ego, vehicles):
                if self.triggered is not None and onward:        # soak departure from the opposite kerb
                    self.across = (-self.across[0], -self.across[1])
                self.triggered, self.walked = now, 0.0
            if self.triggered is None and (self._gate_wait is not None or self.gate_expired):
                self.entered = self.passed = self.approach = None   # a walker still at the kerb is not an encounter
                self.slowest, self.stopped_s = float("inf"), 0.0
                return
            if self.triggered is not None and self.walked < self.cross + onward + back:
                turn = self.cross + onward
                sign = 1.0 if self.walked < turn else -1.0
                direction = carla.Vector3D(sign * self.across[0], sign * self.across[1], 0.0)
                pace = 1.5
                stride = pace * dt
                at = walker.get_location()
                start = np.array((at.x, at.y, at.z))
                axis = np.array((direction.x, direction.y, direction.z))
                step = np.stack((start, start + stride * axis))
                ahead_m = pace * JAY_WALK_LOOK_S
                # The walker finishes each leg at its normal pace, on the first tick past its end.
                leg_end = turn if sign > 0.0 else turn + back
                far = min(ahead_m, math.ceil((leg_end - self.walked) / stride) * stride)
                # Both legs are collinear. Include any return past the present point within the horizon.
                returning = 0.0
                if sign > 0.0 and back and far < ahead_m:
                    to_finish = math.ceil((turn + back - self.walked) / stride) * stride
                    returning = min(ahead_m, to_finish) - far
                near = min(0., far - returning)
                line = start + np.outer((near, far), axis)
                if self._jay_blocked(vehicles, line, ego=ego, step=step):
                    pace = 0.0
                    self.walk_held_s += dt
                walker.apply_control(carla.WalkerControl(direction, pace, False))
                self.walked += pace * dt
            elif self.triggered is not None:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(), 0.0, False))
        poses = [actor.get_transform() for actor in _live_actors(self.actors)]
        if self.actors and not poses:
            self.check_actors(now)
            return
        lead = poses[0] if self.kind == "slow-lead" and poses else None
        if lead is not None:
            self.lead_station = lead.location
        if self.entered is None and ahead < approach_m and self.ready:
            self.entered, self.approach = now, speed
        if self.entered is not None and self.passed is None:
            self.slowest = min(self.slowest, speed)
            standing = speed < 0.3
            if lead is not None and self.fixed:
                standing &= van_speed > 1.0                      # held up while the van itself rolls on
            self.stopped_s += dt if standing else 0.0
            if lead is not None:
                forward = lead.get_forward_vector()
                ego = self.ego_at
                lead_ahead = (lead.location.x - ego[0]) * forward.x + (lead.location.y - ego[1]) * forward.y
                if lead_ahead < -8.0:
                    self.passed = now
            elif ahead < -12.0:
                self.passed = now
        for pose in poses:
            at = pose.location
            self.closest = min(self.closest, math.hypot(at.x - self.ego_at[0], at.y - self.ego_at[1]))

    def summary(self, now, free_speed):
        self.check_actors(now)
        end = self.passed if self.passed is not None else self.missing_at
        took = None if self.entered is None else round((now if end is None else end) - self.entered, 1)
        row = dict(kind=self.kind, station_m=round(self.station, 1), lane_beside=self.beside, placed=self.ready,
                   reached=self.entered is not None, passed=self.passed is not None, took_s=took,
                   closest_m=None if math.isinf(self.closest) else round(self.closest, 2),
                   slowest_mps=None if math.isinf(self.slowest) else round(self.slowest, 2),
                   approach_mps=None if self.approach is None else round(self.approach, 2),
                   stopped_s=round(self.stopped_s, 1), towed=self.towed, broke_down=self.broke_down,
                   entered_s=None if self.entered is None else round(self.entered, 1),
                   passed_s=None if self.passed is None else round(self.passed, 1),
                   actor_missing_at_s=None if self.missing_at is None else round(self.missing_at, 1))
        if self.kind == "slow-lead" and self.fixed:
            row["lead_top_kmh"] = round(3.6 * getattr(self, "lead_top", 0.0), 1)
        row.update(self.jaywalk_result(now))
        if took is not None and self.kind != "slow-lead":
            row["lost_s"] = round(took - 52.0 / max(free_speed, 1.0), 1)      # against 52 m at the car's open-road pace
        return row

    def destroy(self):
        for actor in self.actors:
            if actor.is_alive:
                actor.destroy()
        self.actors = []


# The city the car drives in: who is in it and how they behave.
#
# Until 30 November 2026 the city was the Traffic Manager's cars and the simulator's walkers left to themselves
# (LEGACY, kept so ado.brain.world_audit can measure it against CITY). Audited with no planner in it, that city ran
# its pedestrians down at about a hundred contacts an hour, mostly cars turning across a crossing; its trucks, wider
# than any road-legal vehicle, swiped the next lane and the map's parked cars; walkers sent to a point in the road
# stood there; and traffic ploughed through a coned-off lane. None of that is a test unless we staged it. CITY keeps
# the traffic target at 35 and leaves out two-wheelers that fell or stalled in junctions. See world_audit for the numbers.
WIDEST_VEHICLE_M = 2.6          # the widest road-legal vehicle in the United States, mirrors aside
# Measured in this simulator (Town10HD, CARLA 1.0): the three models wider than that. A 3.16 m bus in a 3.5 m lane
# has 0.17 m to spare on each side.
TOO_WIDE = {"vehicle.fuso.mitsubishi": 3.16, "vehicle.carlacola.actors": 2.91, "vehicle.firetruck.actors": 2.90}
# Relative draw weights for eligible vehicles by blueprint base_type.
MIX = dict(car=1.0, van=1.5, truck=0.8, bus=0.8, motorcycle=0.35, bicycle=0.25)
LEGACY = dict(name="legacy", fleet="all", rules_engine="python", follow_m=2.0, speed_spread=(-15.0, 20.0), cross_factor=0.05,
              auto_lane_change=None, wide_turns=None, walkers_on_pavement=False, keep_walking=False,
              yield_to_walkers=False, walkers_look=False, merge_at_closures=False, clear_parked=False, curve_speed=False,
              remember_lights=False)
# The Traffic Manager's own lane changes are off: they check too little before they swing over. Over the audits they
# were the cause of most traffic-on-traffic contacts left (round 2, seeds 1-6, 1 h each: 1 contact with them on,
# 0 with them off, at the same gridlock and 0.5 km/h less mean speed). Merges out of a closed lane are still made.
CITY = dict(name="city", fleet="city", rules_engine="python", follow_m=2.5, speed_spread=(-10.0, 15.0), cross_factor=0.0,
            auto_lane_change=False, wide_turns=None, walkers_on_pavement=True, keep_walking=True,
            yield_to_walkers=True, walkers_look=True, merge_at_closures=True, clear_parked=True, curve_speed=True,
            keep_clear=True, gap_acceptance=True, remember_lights=True)
# The same city with the Traffic Manager's own lane changes off (merges at a closure are still made): for the
# audit to weigh, since its lane changes check too little before they swing over.
CALM = dict(CITY, name="city-calm", auto_lane_change=False)      # the default since round 2; kept by name
LANE_CHANGES = dict(CITY, name="city-lane-changes", auto_lane_change=None)      # the Traffic Manager's own lane changes on
# The city with some of the simulator's oversize lorries and bus (2.9-3.2 m wide) back in, at a small share and a
# slower pace, for the owner to weigh against the plain city: see the world audit for what they cost.
LARGE = dict(CITY, name="city-large", oversize=0.4)
OVERSIZE_PACE = 20.0            # % under the limit at least, for an oversize vehicle
PRESETS = dict(legacy=LEGACY, city=CITY, **{"city-calm": CALM, "city-large": LARGE, "city-lane-changes": LANE_CHANGES})
DEFAULT_PRESET = "city"
CITY_VERSION = "2026-12-05 a"   # changes with the city's behaviour; the world audit records it
LIGHT_CLEAR_M, LIGHT_MEMORY_S = 5.0, 120.0
YIELD_DECEL = 3.5               # m/s^2 a driver slowing for a pedestrian plans on: firm, not an emergency stop
YIELD_SHORT_M = 2.5             # stops this far short of the pedestrian
CROSSING_SHORT_M = 3.0          # planned box-to-paint clearance, including a metre for stopping late
GUARD_DECEL, GUARD_GAP, GUARD_SIDE = 3.0, 3.0, 0.35     # m/s^2, m short, m beside the path: room kept to what stands
MERGE_ROOM_M = 8.0              # a forced merge needs this much clear road ahead in the vehicle's own lane
PASS_CLOSE = 2.0                # m/s past someone standing near the edge of the vehicle's path
SIDE_ROOM = 1.0                 # m a vehicle keeps between its side and a pedestrian it passes
YIELD_WIDTH = 0.9               # m: minimum vehicle half-width used for yielding
ROAD_STAND_S = 8.0              # a walker standing this long in the carriageway walks off it
WALK_OFF_CHECK_S = 10.0         # a walker sent off the road that has not moved in this long was refused
WALK_OFF_TRIES = 40             # places on the walkable mesh drawn to find the nearest bit of pavement
STUCK_WALKER_S = 20.0           # a walker who has not moved a metre in this long is given somewhere else to go
WAVED_ON_S = 6.0                # a pedestrian who has stood this long at the edge of a car's path lets it creep by
PAUSE_MAX_S = 8.0               # after waiting this long at the kerb, look for another place on the pavement
KERB_CLEAR_S = 24.0             # allow room inside 30 s for the next snapshot and normal speed-command release
WALK_PACE_MAX = 1.8             # m/s: the fastest pace assigned to the city's walkers
KERB_DANGER_MPS = 0.5           # m/s: moving vehicles faster than this hold walkers at the kerb
KERB_REACH_M = 9.0              # m: seed 11's walker was 7.8 m from a moving car just before stepping off
KERB_GRID_M, KERB_WINDOW_M = 0.25, 15.0   # standing-room grid spacing and horizontal search radius
GAP_S = 4.0                     # s: a vehicle setting off leaves this much time before anything on the move reaches it
GAP_SLOW, GAP_MOVING = 2.0, 2.0  # m/s: below this a vehicle is setting off; above this one is coming
GAP_REACH_M, GAP_AHEAD_M, GAP_SIDE = 70.0, 15.0, 0.8
GAP_OUTLINE_M = 1.0             # m between the points a vehicle's outline is sampled at
GAP_OWN_LANE_M = 1.5            # m to one side: a vehicle behind within this is in the standing one's own lane
GAP_SAME_WAY_DEG = 30.0         # a vehicle heading within this of the standing one's way is followed, not given way to
TURN_S = 10.0                   # a vehicle that has waited this long for pedestrians gets its turn at the crossing
NUDGE_S = 10.0                  # a car stood this long for a pedestrian who does not move: the pedestrian is sent on
# Through a bend no faster than this sideways pull. The Traffic Manager takes junction turns at up to 8 m/s and
# runs wide out of them: a lone car on Town10HD strayed over its lane line on 24% of samples (a Tesla), 8% (the
# Lincoln); 30% slower, 5% and 2%. Run wide, cars side-swipe the oncoming lane and clip the map's parked cars.
CURVE_PULL = 1.2                # m/s^2: keeps TM vehicles inside inner bend lanes (e.g. Town10HD Road 6)
CURVE_DECEL = 2.5               # m/s^2 to slow for a bend ahead
CLOSURE_REACH_M = 60.0          # how far before a lane closure drivers in that lane start to merge out
# A lane change takes room: begun closer than this to the obstruction, the car clips it on the way out, so a driver
# who could not merge sooner waits this far back (the soak audit saw 1.5 m/s scrapes when cars waited 4 m short).
CLOSURE_MERGE_M, CLOSURE_WAIT_M = 7.0, 9.0
PARKED_CLEARANCE_M = 0.30       # minimum gap between a map vehicle's box and a driving lane
PARKED_OUTLINE_M = 0.25         # distance between box samples, including along the sides on bends
PARKED_MOUTH_M, PARKED_NEAR_M = 6.0, 0.6        # more room near a junction, where turning cars run wide
PARKED = (("Car", "vehicle"), ("Truck", "vehicle"), ("Bus", "vehicle"), ("Motorcycle", "vehicle"), ("Bicycle", "cyclist"))
_PARKED_BY_WORLD = WeakKeyDictionary()
HIDDEN_PARKED = set()           # current city's disabled IDs, also read by the sensor tape recorder


def parked_in_lane(world, depth=None, mouth=PARKED_MOUTH_M, near=PARKED_NEAR_M, *, clearance=PARKED_CLEARANCE_M):
    """Map vehicles with insufficient clearance from a driving lane, as {id: why}.

    The Traffic Manager cannot see these static objects. Measure to the nearest driving lane along all four edges
    of each oriented box. A lane near a junction still gets the larger clearance for turning traffic.
    Callers can supply `depth` to measure against the previous penetration threshold.
    """
    carla = _carla()
    road_map, found = world.get_map(), {}
    for name, _ in PARKED:
        label = getattr(carla.CityObjectLabel, name, None)
        for thing in (world.get_environment_objects(label) if label is not None else ()):
            box = thing.bounding_box
            if thing.id in found or box.extent.x < 0.3:
                continue
            gap, lanes = float("inf"), []
            for x, y in _outline(box.location.x, box.location.y, box.rotation.yaw,
                                 box.extent.x, box.extent.y, step=PARKED_OUTLINE_M):
                at = carla.Location(x, y, box.location.z)
                wp = road_map.get_waypoint(at, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp is None:
                    continue
                centre = wp.transform.location
                dx, dy = at.x - centre.x, at.y - centre.y
                if math.hypot(dx, dy) > wp.lane_width + 2.0:
                    continue                    # the nearest lane is not beside it
                right = wp.transform.get_right_vector()
                gap = min(gap, abs(dx * right.x + dy * right.y) - wp.lane_width / 2)
                lanes.append(wp)
            too_close = gap < -depth if depth is not None else gap <= clearance + 1e-6
            if too_close:                       # include the new clearance boundary despite float32 coordinates
                found[thing.id] = f"{-gap:.2f} m into a lane" if gap < 0 else f"{gap:.2f} m from a lane"
            elif gap + 1e-6 < near and any(_near_parked_junction(wp, mouth) for wp in lanes):
                found[thing.id] = f"{gap:.2f} m from a lane at a junction"
    return found


def _near_parked_junction(wp, mouth):
    return wp.is_junction or any(w.is_junction for distance in (2.0, 4.0, mouth)
                                 for w in wp.next(distance) + wp.previous(distance))


def hidden_parked(world):
    """Environment objects this process has disabled in the world's current episode."""
    episode, hidden = _PARKED_BY_WORLD.get(world, (None, frozenset()))
    return hidden if hidden and episode == world.id else frozenset()


def _set_parked_visibility(world, clear):
    hidden = hidden_parked(world)
    HIDDEN_PARKED.clear()
    HIDDEN_PARKED.update(hidden)
    if clear:
        selected = hidden or frozenset(parked_in_lane(world))
        if selected:
            world.enable_environment_objects(sorted(selected), False)
            _PARKED_BY_WORLD[world] = (world.id, selected)
            HIDDEN_PARKED.update(selected)
            return len(selected)
    elif hidden:
        world.enable_environment_objects(sorted(hidden), True)
        del _PARKED_BY_WORLD[world]
        HIDDEN_PARKED.clear()
    return 0


def _yaw_vectors(yaw):
    yaw = math.radians(yaw)
    return math.cos(yaw), math.sin(yaw)


def _outline(x, y, yaw, half_len, half_wide, step=None):
    """Points round a vehicle's box, no more than `step` (GAP_OUTLINE_M) apart, corners included: (n, 2)."""
    step = GAP_OUTLINE_M if step is None else step
    along = np.linspace(-half_len, half_len, max(2, int(math.ceil(2 * half_len / step)) + 1))
    across = np.linspace(-half_wide, half_wide, max(2, int(math.ceil(2 * half_wide / step)) + 1))
    local = np.concatenate([np.column_stack([along, np.full_like(along, -half_wide)]),
                            np.column_stack([along, np.full_like(along, half_wide)]),
                            np.column_stack([np.full_like(across[1:-1], -half_len), across[1:-1]]),
                            np.column_stack([np.full_like(across[1:-1], half_len), across[1:-1]])])
    cos, sin = _yaw_vectors(yaw)
    return np.column_stack([x + local[:, 0] * cos - local[:, 1] * sin, y + local[:, 0] * sin + local[:, 1] * cos])


def crossing_polygons(road_map):
    """The map's marked crossings as polygons [(x, y), ...]: one run of points, each polygon closed on itself."""
    polygons, current = [], []
    for point in road_map.get_crosswalks():
        current.append((point.x, point.y))
        if len(current) > 2 and math.hypot(point.x - current[0][0], point.y - current[0][1]) < 1e-3:
            polygons.append(current[:-1])
            current = []
    return polygons


def _inside(polygon, x, y):
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            hit = not hit
    return hit


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _side(vector):
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


class _MarkedCrossing:
    """Static marking edges used to identify a walker's crossing and the room before it."""

    def __init__(self, polygon):
        self.polygon = polygon
        self.a = np.asarray(polygon, dtype=float)
        self.b = np.roll(self.a, -1, axis=0)
        self.edge = self.b - self.a
        self.square = np.maximum((self.edge * self.edge).sum(axis=1), 1e-20)
        self.xmin, self.ymin = self.a.min(axis=0)
        self.xmax, self.ymax = self.a.max(axis=0)

    def _edge_distance2(self, point):
        offset = point - self.a
        t = np.clip((offset * self.edge).sum(axis=1) / self.square, 0., 1.)
        return ((offset - t[:, None] * self.edge) ** 2).sum(axis=1).min()

    def _enters(self, path):
        """A finite piece of the centreline must be inside. Touching a vertex or following an edge is insufficient."""
        for a, b in zip(path[:-1], path[1:]):
            if (max(a[0], b[0]) < self.xmin or min(a[0], b[0]) > self.xmax
                    or max(a[1], b[1]) < self.ymin or min(a[1], b[1]) > self.ymax):
                continue
            step = b - a
            denom = _cross2(step, self.edge)
            moving = np.abs(denom) > 1e-12
            offset = self.a[moving] - a
            t = _cross2(offset, self.edge[moving]) / denom[moving]
            u = _cross2(offset, step) / denom[moving]
            cuts = np.unique(np.r_[0., t[(t > 0.) & (t < 1.) & (u >= 0.) & (u <= 1.)], 1.])
            for left, right in zip(cuts[:-1], cuts[1:]):
                mid = a + (0.5 * (left + right)) * step
                if _inside(self.polygon, *mid) and self._edge_distance2(mid) > 1e-16:
                    return True
        return False

    def used_by(self, person):
        _, x, y, vx, vy, in_road = person
        ex, ey = x + 1.2 * vx, y + 1.2 * vy     # the same next stride as the kerb look
        # A walker already crossing the road can walk alongside the paint, as at crossing 11.
        margin = 1.0 if in_road else 0.35
        if (max(x, ex) < self.xmin - margin or min(x, ex) > self.xmax + margin
                or max(y, ey) < self.ymin - margin or min(y, ey) > self.ymax + margin):
            return False
        if _inside(self.polygon, x, y) or self._edge_distance2(np.array((x, y))) <= margin ** 2:
            return True
        return math.hypot(vx, vy) > 0.3 and self._enters(np.array(((x, y), (ex, ey))))

    def _touch(self, origin, forward, distance, footprint, clearance=0.0):
        """Earliest travel on one straight piece until the box reaches a marking edge's clearance."""
        corners, body_axes, radius = footprint
        radius += clearance
        end = origin + distance * forward
        if (max(origin[0], end[0]) + radius < self.xmin or min(origin[0], end[0]) - radius > self.xmax
                or max(origin[1], end[1]) + radius < self.ymin or min(origin[1], end[1]) - radius > self.ymax):
            return math.inf
        basis = np.column_stack((forward, _side(forward)))
        a, b = (self.a - origin) @ basis, (self.b - origin) @ basis
        # Project the box and each finite edge onto their separating axes. Widen each projection
        # by the physical clearance along its normal. This is conservative at a pointed corner.
        axes = np.vstack((body_axes, _side(b - a)))
        pa, pb, body = a @ axes.T, b @ axes.T, corners @ axes.T
        pad = clearance * np.linalg.norm(axes, axis=1) if clearance else 0.0
        lo = np.minimum(pa, pb) - body.max(axis=0) - pad
        hi = np.maximum(pa, pb) - body.min(axis=0) + pad
        rate = axes[:, 0]
        parallel = np.abs(rate) < 1e-12
        apart = (parallel & ((lo > 1e-9) | (hi < -1e-9))).any(axis=1)
        scale = np.where(parallel, 1., rate)
        left, right = lo / scale, hi / scale
        first = np.maximum(0., np.where(parallel, -np.inf, np.minimum(left, right)).max(axis=1))
        last = np.minimum(distance, np.where(parallel, np.inf, np.maximum(left, right)).min(axis=1))
        return float(np.min(first[~apart & (first <= last + 1e-9)], initial=np.inf))

    def room(self, path, yaw, footprint):
        at = path[0]
        heading = np.array(_yaw_vectors(yaw))
        fx, fy = footprint[0][0]
        corner = at + fx * heading + fy * _side(heading)
        if _inside(self.polygon, *corner) or self._touch(at, heading, 0., footprint) <= 1e-9:
            return -math.inf                # the current body already occupies the marking
        if not self._enters(path):
            return math.inf
        if self._touch(at, heading, 0., footprint, CROSSING_SHORT_M) <= 1e-9:
            return 0.0                      # already within the buffer in the observed orientation
        station = 0.0
        for start, delta in zip(path[:-1], np.diff(path, axis=0)):
            length = math.hypot(*delta)
            if length:
                touch = self._touch(start, delta / length, length, footprint, CROSSING_SHORT_M)
                if math.isfinite(touch):
                    return station + touch
                station += length
        return math.inf


def _crossing_footprint(vehicle, x, y, yaw, half_len, half_wide):
    """The car's projected box, in heading coordinates so it follows the lane or current turn."""
    box = vehicle.bounding_box
    if hasattr(box, "get_world_vertices"):
        vertices = box.get_world_vertices(vehicle.get_transform())
        forward = np.array(_yaw_vectors(yaw))
        corners = (np.array([(p.x, p.y) for p in vertices]) - (x, y)) @ np.column_stack((forward, _side(forward)))
        axes = _side(corners[[1, 2, 4]] - corners[0])
    else:                                   # snapshots that supply just the two half-extents
        corners = np.array([(-half_len, -half_wide), (half_len, -half_wide),
                            (half_len, half_wide), (-half_len, half_wide)])
        axes = np.eye(2)
    return corners, axes, np.linalg.norm(corners, axis=1).max()


def beside_of(closure, back):
    """True when the closure's open lane runs beside the closed one at this distance before the obstruction."""
    line = closure["open"]
    return line is not None and len(line) and float(np.abs(line[:, 2] - back).min()) <= 2.0


class KerbRecoveryError(Exception):
    """The simulator could not remove a physically blocking walker by the safety deadline."""


@dataclass
class _ReadLight:
    light: object
    light_id: int
    seen: float
    stop: object = None
    junction_m: float | None = None
    lane_key: tuple | None = None
    cleared: bool = False
    held: bool = False
    awaiting_entry: bool | None = None   # None until we have seen a mapped approach or junction


class _CityLights:
    """Keep the last associated signal through the short gap between its trigger and the junction."""

    def __init__(self, road_map, stats):
        self.map, self.stats = road_map, stats
        self.reads, self.stops, self.previous_poses = {}, {}, {}
        self.unavailable_stops = set()
        self.entries = []

    @staticmethod
    def _junction_distance(wp):
        """Metres from a stop waypoint to its junction entry along the lane (None if unavailable)."""
        if getattr(wp, "is_junction", False):
            return 0.0
        step, total, cur = 0.5, 0.0, wp
        for _ in range(24):
            nxt = getattr(cur, "next", None)
            if not callable(nxt):
                return None
            try:
                follow = nxt(step)
            except (AttributeError, TypeError, RuntimeError):
                return None
            if not follow:
                return None
            cur = follow[0]
            total += step
            if getattr(cur, "is_junction", False):
                return total
        return None

    def _stop(self, read, lane_key, pose):
        stops = self.stops.get(read.light_id)
        if stops is None:
            if read.light_id in self.unavailable_stops:
                return read.stop, read.junction_m
            try:
                stops = read.light.get_stop_waypoints()
            except (AttributeError, TypeError, RuntimeError):
                stops = ()
            if not stops:
                self.unavailable_stops.add(read.light_id)  # retry next tick, once per signal
                return read.stop, read.junction_m
            self.stops[read.light_id] = stops
        same_way = [wp for wp in stops if abs(
            (wp.transform.rotation.yaw - pose.rotation.yaw + 180.0) % 360.0 - 180.0) < 90.0]
        options = [wp for wp in same_way if (wp.road_id, wp.lane_id) == lane_key]
        if not options:
            if read.stop is not None:
                return read.stop, read.junction_m          # a connector past the stop can have another road ID
            options = same_way
        if options:
            # Use the light's actual stop line. The planner display can move its own stop target.
            chosen = min(options, key=lambda wp: wp.transform.location.distance(pose.location))
            return chosen.transform, self._junction_distance(chosen)
        return None, None

    def _resolve_stop(self, read, associated, lane, pose):
        key = (lane.road_id, lane.lane_id) if lane is not None else None
        if not associated and read.lane_key is not None:
            key = read.lane_key                     # retry missing stop geometry on the last observed approach
        if read.stop is None or (associated and key is not None and read.lane_key != key):
            read.stop, read.junction_m = self._stop(read, key, pose)
            read.lane_key = key

    def _entered(self, read, lane, associated, previous_pose):
        if lane is None:
            return False
        if not lane.is_junction:
            if associated or read.awaiting_entry is None:
                read.awaiting_entry = True
            return False
        outside = read.awaiting_entry
        read.awaiting_entry = False                 # consume the first entry for this approach
        if outside is None and previous_pose is not None:
            previous = self.map.get_waypoint(previous_pose.location, project_to_road=False,
                                             lane_type=_carla().LaneType.Driving)
            return previous is not None and not previous.is_junction
        return bool(outside)

    def _hold(self, read, associated, phase, lane, v, pose, speed):
        if read.cleared and not associated:
            read.held = False
            return False                            # only a new reading can arm a cleared stop
        if read.stop is None:
            read.held = False
            return False
        at = read.stop.location
        fx, fy = _yaw_vectors(read.stop.rotation.yaw)
        past = max((p.x - at.x) * fx + (p.y - at.y) * fy for p in v.bounding_box.get_world_vertices(pose))
        cutoff = read.junction_m if read.junction_m is not None else LIGHT_CLEAR_M
        if lane is not None:
            if lane.is_junction:
                read.cleared = True
        else:
            origin_past = (pose.location.x - at.x) * fx + (pose.location.y - at.y) * fy
            if origin_past > cutoff:
                read.cleared = True
        if read.cleared:
            read.held = False
            return False
        if associated and past < -0.5:
            # Still approaching upstream of the stop line: let Traffic Manager roll up cleanly to the line.
            read.held = False
            return False
        states = _carla().TrafficLightState
        if phase == states.Red:
            read.held = True
            return True
        if phase == states.Yellow:
            room = max(cutoff - past, 0.0)
            stoppable = speed < 2.0 or speed * speed / (2.0 * YIELD_DECEL) <= room
            should = (not associated) or read.held or stoppable
            read.held = should
            return should
        read.held = False
        return False

    def _sample(self, light, light_type, phases):
        if light is None:
            return None
        try:
            # A vehicle's association can return a plain CARLA Actor.
            if isinstance(light, light_type) and light.is_alive and callable(get_state := light.get_state):
                light_id = light.id
                if light_id not in phases:
                    phases[light_id] = get_state()
                return light_id, phases[light_id]
        except (AttributeError, TypeError, RuntimeError):
            # The handle or its native binding can disappear during these reads.
            pass
        self.stats["invalid_light_handles"] += 1
        return None

    def update(self, cars, poses, lanes, now, hero, control):
        previous, self.reads = self.reads, {}
        before, self.previous_poses = self.previous_poses, poses
        self.unavailable_stops.clear()
        phases, holds = {}, {}
        carla = _carla()
        for v, _, _, _, speed, _, _ in cars:
            if v.id not in poses or not v.is_alive:
                continue
            try:
                current = v.get_traffic_light()
                read = previous.get(v.id)
                if read is not None and now - read.seen >= LIGHT_MEMORY_S:
                    read = None
                if current is None and read is None:
                    continue
                sample = self._sample(current, carla.TrafficLight, phases)
                associated = sample is not None
                if not associated and read is not None and read.light is not current:
                    sample = self._sample(read.light, carla.TrafficLight, phases)
                if sample is None:
                    continue
                light_id, phase = sample
                if phase == carla.TrafficLightState.Green:
                    continue
                pose = poses[v.id]
                lane = lanes[v.id] if v.id in lanes else self.map.get_waypoint(
                    pose.location, project_to_road=False, lane_type=carla.LaneType.Driving)
                if associated:
                    if read is None or light_id != read.light_id:
                        read = _ReadLight(current, light_id, now)
                    else:
                        read.light, read.seen = current, now
                self._resolve_stop(read, associated, lane, pose)
                # Discard opposing-direction trigger-volume bleed: stops exist for this light, none match our direction.
                if read.stop is None and read.light_id not in self.unavailable_stops:
                    continue
                if self._entered(read, lane, associated, before.get(v.id)):
                    if phase == carla.TrafficLightState.Red and v.id != hero:
                        self.entries.append(dict(t=round(now, 2), vehicle_id=v.id, vehicle_type=v.type_id,
                                                 vehicle_mps=round(speed, 2), light_id=light_id))
                if control and self._hold(read, associated, phase, lane, v, pose, speed):
                    holds[v.id] = light_id
                # Past the junction entry only a new reading can arm this light again.
                if read.cleared and not associated:
                    read.stop = read.lane_key = read.junction_m = None
                if associated or read.awaiting_entry is not False or (control and not read.cleared):
                    self.reads[v.id] = read
            except RuntimeError as error:
                if not _destroyed_actor_error(error):
                    raise
        return holds


class City:
    """The Traffic Manager's vehicles and the walkers, placed and then minded tick by tick.

    The Traffic Manager drives well in a lane but has blind spots: it brakes for a pedestrian only once the
    pedestrian is inside the box it sweeps straight ahead, so a car turning across a crossing finds the people on
    it too late; and it cannot see props, so it drives into cones. `step` covers those as a driver would: it slows
    a vehicle whose path a pedestrian is on or about to step onto, holds a pedestrian at the kerb while a nearby
    vehicle is faster than walking pace, and merges vehicles out of a closed lane when the lane beside has room.
    It does this through the Traffic Manager and walker controllers, without moving anything by hand.

    The car under test (`hero`) is never commanded unless `command_hero` is set (the world audit's stand-in)."""

    _native = None
    _native_frame = None
    _lights = None                       # standalone rule probes can construct City without a world

    def __init__(self, world, tm, rng, seed, rules=None, *, rules_engine=None):
        self.world, self.tm, self.rng, self.seed = world, tm, rng, seed
        self.rules = dict(PRESETS[DEFAULT_PRESET] if rules is None else rules)
        rules_engine, self._native = _preflight_rules_engine(rules_engine, self.rules)
        self.rules["rules_engine"] = rules_engine
        self.map = world.get_map()
        self.vehicles, self.walkers, self.brains, self.pairs = [], [], [], []
        self.pace, self.held, self.last_cmd, self.merging = {}, {}, {}, {}
        self.goal, self.paused, self.trail, self.still = {}, {}, {}, {}
        self.kerb_waits = {}            # walker id -> (start of the stand-off, next retreat attempt)
        self._standing_cells, self._standing_queries = {}, {}   # static geometry, scoped to this City's map
        self.why = {}                   # vehicle id -> what it was last slowed or held for
        self.released = {}             # released walker id -> approach velocity until it starts moving again
        self.waiting, self.waited = {}, {}      # vehicle id -> time waiting for this walker, and for any walker
        self.closures = {}
        self._vehicle_passes = {}      # driver id -> the closure it was sent around
        self.stats = dict(rules_engine=rules_engine, yield_ticks=0, walker_holds=0, merges=0, closure_holds=0,
                          retargets=0, invalid_light_handles=0)
        self._lights = _CityLights(self.map, self.stats)
        self.red_entries = self._lights.entries
        self.crossings = crossing_polygons(self.map)
        self._markings = [_MarkedCrossing(p) for p in self.crossings]
        self._crossing_stops = set()     # reachable crossing stops still being made for the same walker
        self._body_stops = set()         # pedestrian holds that can release as soon as the box clears
        self.dt = world.get_settings().fixed_delta_seconds or 0.1
        self._paths, self._guarded, self._giving_way, self.sent_off, self.on_road_since = {}, {}, {}, {}, {}
        self._junction_entry, self.nudged, self.refused = {}, {}, set()
        self._blocked_nudges = set()    # road walkers whose latest local search found no safe escape
        self._out_now = set()
        self.walker_of, self.gone = {}, {}         # walker id -> actor; walker id -> when it was found gone
        self.fixed_kmh, self._waiting_gap = {}, {}
        self._tick, self.now = 0, 0.0

    # -- placing ---------------------------------------------------------------------------------------------
    def _fleet(self, library):
        models = sorted(library.filter("vehicle.*"), key=lambda bp: bp.id)
        if self.rules["fleet"] == "all":
            return models, None
        kept, weights = [], []
        for bp in models:
            if bp.has_attribute("number_of_wheels") and bp.get_attribute("number_of_wheels").as_int() == 2:
                continue
            kind = bp.get_attribute("base_type").as_str() if bp.has_attribute("base_type") else "car"
            weight = MIX.get(kind, 1.0)
            if bp.id in TOO_WIDE:
                weight = self.rules.get("oversize", 0.0)        # wider than road-legal: only where a preset asks
            if weight > 0:
                kept.append(bp)
                weights.append(weight)
        return kept, weights

    def on_road(self, at):
        """True when a point is in the carriageway: a driving lane, a junction or a marked crossing."""
        carla = _carla()
        if self.map.get_waypoint(at, project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
            return True
        return any(_inside(polygon, at.x, at.y) for polygon in self.crossings)

    def _standing_room(self, at, *, off_road=False):
        """An off-road patch can host a wait if it connects to a sidewalk or out of the local window.
        off_road reuses the current walker's exact carriageway check from _people."""
        grid = KERB_GRID_M
        x, y, z = at.x, at.y, at.z
        u, v, level = x / grid, y / grid, round(z / grid)
        cell = (round(u), round(v), level)
        last = self._standing_queries.get(cell)
        if last is not None and last[:3] == (x, y, z):
            return last[3]
        try:
            room = (off_road or not self.on_road(at)) and self._reachable_standing_cell(at, u, v, level)
        except RuntimeError:
            # Only a confirmed enclosure waives the usual kerb stop. Retry an unavailable map next tick.
            self.stats["standing_room_read_errors"] = self.stats.get("standing_room_read_errors", 0) + 1
            return True
        self._standing_queries[cell] = (x, y, z, room)
        return room

    def _reachable_standing_cell(self, at, u, v, level):
        # An off-road kerb can round onto a road cell. Attach to reachable lattice corners, nearest first.
        grid, carla = KERB_GRID_M, _carla()
        corners = [(i, j) for i in {math.floor(u), math.ceil(u)} for j in {math.floor(v), math.ceil(v)}]
        for i, j in sorted(corners, key=lambda p: ((p[0] - u) ** 2 + (p[1] - v) ** 2, p)):
            known = self._standing_cells.get((i, j, level))
            if known is None and self.on_road(carla.Location(i * grid, j * grid, level * grid)):
                continue
            dx, dy = i * grid - at.x, j * grid - at.y
            if (dx or dy) and any(self.on_road(carla.Location(at.x + f * dx, at.y + f * dy, at.z))
                                  for f in (0.25, 0.5, 0.75)):
                continue
            if known is None:
                known = self._fill_standing_room(i, j, level)
            if known or (dx == 0 and dy == 0 and level * grid == at.z):
                return known
        # A sidewalk directly under the walker counts even if it is narrower than a grid cell.
        return self.map.get_waypoint(at, project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None

    def _fill_standing_room(self, cx, cy, level):
        grid, radius = KERB_GRID_M, round(KERB_WINDOW_M / KERB_GRID_M)
        carla = _carla()
        stack, seen, ground = [(cx, cy, 0, 0)], set(), []
        directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        while stack:
            x, y, dx, dy = stack.pop()
            if (x, y) in seen:
                continue
            if (dx or dy) and self.on_road(carla.Location((x - dx / 2) * grid, (y - dy / 2) * grid, level * grid)):
                continue                 # a different off-road link may still reach this cell
            seen.add((x, y))
            at = carla.Location(x * grid, y * grid, level * grid)
            if (x, y) != (cx, cy) and self.on_road(at):    # the starting node was checked before attachment
                continue
            ground.append((x, y))
            if self.map.get_waypoint(at, project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None:
                self._standing_cells.update(((i, j, level), True) for i, j in ground)
                return True
            if max(abs(x - cx), abs(y - cy)) > radius:
                # This escape proves room for the starting cell. Other starts have different windows.
                self._standing_cells[cx, cy, level] = True
                return True
            if (x, y) == (cx, cy):
                # A projected sidewalk orders the search. Only a connected, unprojected hit counts.
                try:
                    hint = self.map.get_waypoint(at, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
                except RuntimeError:
                    hint = None
                if hint is not None:
                    target = hint.transform.location
                    directions = sorted(directions, key=lambda d: d[0] * (target.x - at.x) + d[1] * (target.y - at.y))
            stack.extend((x + dx, y + dy, dx, dy) for dx, dy in directions)
        # The whole component is known. Cache the verdict each of its cells would get in its own window.
        xs, ys = zip(*ground)
        left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
        for x, y in ground:
            self._standing_cells[x, y, level] = max(x - left, right - x, y - bottom, top - y) > radius
        return False

    def _pavement_point(self, avoid=()):
        for _ in range(25):
            at = self.world.get_random_location_from_navigation()
            if at is None:
                continue
            if self.rules["walkers_on_pavement"] and self.on_road(at):
                continue
            if any(math.hypot(at.x - x, at.y - y) < 8.0 for x, y, _ in avoid):
                continue
            return at
        return None

    def populate(self, vehicles, walkers, keep_clear):
        """Traffic Manager cars and walker-controller pedestrians, seeded. Returns (actors to destroy, counts)."""
        carla = _carla()
        world, tm, rng, rules = self.world, self.tm, self.rng, self.rules
        library = world.get_blueprint_library()
        if rules["name"] != "legacy":
            world.reset_all_traffic_lights()        # every drive of a seed starts on the same phase of the lights
        tm.set_random_device_seed(self.seed)
        tm.set_global_distance_to_leading_vehicle(rules["follow_m"])
        if rules["wide_turns"] is not None:
            tm.global_large_vehicle_wide_turn(rules["wide_turns"])
        world.set_pedestrians_seed(self.seed)
        world.set_pedestrians_cross_factor(rules["cross_factor"])
        parked_removed = _set_parked_visibility(world, rules.get("clear_parked"))  # disabled static environment objects
        self.stats["parked_removed"] = parked_removed
        spawned = []
        models, weights = self._fleet(library)
        spots = sorted(self.map.get_spawn_points(), key=lambda p: (round(p.location.x, 1), round(p.location.y, 1)))
        rng.shuffle(spots)
        cars = 0
        for spot in spots:
            if cars >= vehicles:
                break
            if any(math.hypot(spot.location.x - x, spot.location.y - y) < radius for x, y, radius in keep_clear):
                continue
            bp = rng.choice(models) if weights is None else rng.choices(models, weights)[0]
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            actor = world.try_spawn_actor(bp, spot)
            if actor is None:
                continue
            actor.set_autopilot(True, tm.get_port())
            self.pace[actor.id] = rng.uniform(*rules["speed_spread"])
            if bp.id in TOO_WIDE:
                self.pace[actor.id] = max(self.pace[actor.id], OVERSIZE_PACE)     # a lorry or bus goes slower
            tm.vehicle_percentage_speed_difference(actor, self.pace[actor.id])
            if rules["auto_lane_change"] is not None:
                tm.auto_lane_change(actor, rules["auto_lane_change"])
            tm.update_vehicle_lights(actor, True)
            spawned.append(actor)
            self.vehicles.append(actor)
            cars += 1
        people = 0
        controller = library.find("controller.ai.walker")
        figures = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
        controllers = []
        for _ in range(walkers * 3):
            if people >= walkers:
                break
            if rules["walkers_on_pavement"]:
                at = self._pavement_point(keep_clear)
            else:
                at = world.get_random_location_from_navigation()
                if at is not None and any(math.hypot(at.x - x, at.y - y) < 8.0 for x, y, _ in keep_clear):
                    continue
            if at is None:
                continue
            bp = rng.choice(figures)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "true")
            actor = world.try_spawn_actor(bp, carla.Transform(at + carla.Location(z=0.9)))
            if actor is None:
                continue
            spawned.append(actor)
            self.walkers.append(actor)
            brain = world.spawn_actor(controller, carla.Transform(), attach_to=actor)
            controllers.append((actor, brain, rng.uniform(1.0, WALK_PACE_MAX)))
            people += 1
        world.tick()
        for walker, brain, pace in controllers:
            self.walker_of[walker.id] = walker
            spawned.append(brain)
            self.brains.append(brain)
            if not walker.is_alive or not brain.is_alive:
                continue
            self.pairs.append((brain, walker))
            brain.start()
            target = self._pavement_point() if rules["walkers_on_pavement"] else world.get_random_location_from_navigation()
            if target is not None:
                brain.go_to_location(target)
                self.goal[walker.id] = (brain, target, pace)
            brain.set_max_speed(pace)
        return spawned, dict(vehicles=cars, walkers=people, parked_removed=parked_removed)

    # -- minding ---------------------------------------------------------------------------------------------
    def step(self, now, hero=None, staged=(), command_hero=False):
        """Once per tick, after the hazards have moved: slow, hold and merge as drivers and walkers would.

        Actors can disappear between ticks. Skip stale handles before taking the snapshot or sending commands."""
        try:
            self._step(now, hero, staged, command_hero)
        except (RuntimeError, IndexError):
            self.stats["lost_commands"] = self.stats.get("lost_commands", 0) + 1
        finally:
            self._native_frame = None

    def _frame_for(self, cars, people=()):
        """Reuse this tick's actor snapshot; direct rule calls can supply their own scene."""
        frame = self._native_frame
        if frame is not None and frame.source_cars is cars and (not people or frame.source_people is people):
            return frame
        return self._native.frame(cars, people, now=self.now, still=getattr(self, "still", None))

    def _step(self, now, hero, staged, command_hero):
        rules = self.rules
        self._tick += 1
        self.now = now
        self._paths = {}
        self._hero = None if hero is None else hero.id
        active = any(rules.get(k) for k in ("yield_to_walkers", "walkers_look", "merge_at_closures", "keep_walking",
                                            "curve_speed", "keep_clear", "gap_acceptance", "remember_lights"))
        if not active and self._lights is None:
            return
        staged_ids = {actor.id for hazard in staged for actor in _live_actors(hazard.actors)}
        fleet = [v for v in _live_actors(self.vehicles) if v.id not in staged_ids]
        if hero is not None and hero.is_alive and command_hero:
            self.pace.setdefault(hero.id, 0.0)
            fleet.append(hero)
        for hazard in staged:                       # the rolling slow van is traffic too, at its own pace
            if hazard.kind == "slow-lead" and getattr(hazard, "fixed", False):
                for actor in hazard.actors:
                    if actor.is_alive and actor.type_id.startswith("vehicle."):
                        fleet.append(actor)
                        self.fixed_kmh[actor.id] = SLOW_LEAD_KMH
        # Everything on wheels is an obstacle to every rule (the car under test, staged vehicles, vehicles someone
        # else put down); only the City's own traffic is commanded.
        mine = {v.id for v in fleet}
        everyone = fleet
        if active:
            everyone = fleet + sorted(_live_actors(self.world.get_actors().filter("vehicle.*")), key=lambda v: v.id)
        cars, poses, staged_poses = [], {}, {}
        for v in _live_actors(everyone):
            try:
                tf, vel, extent = v.get_transform(), v.get_velocity(), v.bounding_box.extent
            except RuntimeError as error:
                if _destroyed_actor_error(error):
                    continue
                raise
            if v.id in mine:
                poses[v.id] = tf
            speed = math.hypot(vel.x, vel.y)
            if v.id in staged_ids:
                staged_poses[v.id] = (tf, speed)
            cars.append((v, tf.location.x, tf.location.y, tf.rotation.yaw, speed, extent.x, extent.y))
        commanded = mine.intersection(row[0].id for row in cars)
        if not active:
            self._lights.update(cars, poses, {}, now, self._hero, control=False)
            return
        want = {}
        previous_stops = {vid for vid in commanded if self.why.get(vid, "").startswith("traffic light ")}
        immediate_stops = set()
        self._forget_gone(now)
        people = self._people(staged)
        if self._native is not None:
            self._native_frame = self._native.frame(cars, people, now=now, still=self.still)
        if rules["yield_to_walkers"]:
            previous_stops.update(self._body_stops)
            self._yield(cars, commanded, people, want, poses=poses)
            immediate_stops.update(self._body_stops)
        priority = self._crossing_waits(cars, commanded, want, now)
        if rules["walkers_look"] and (people or self.kerb_waits):
            self._look(cars, people, now, priority)
        pass_requests = {}
        if rules["merge_at_closures"]:
            pass_requests = self._closures(cars, commanded, staged, want, now, staged_poses=staged_poses)
            previous_stops.update(vid for vid, kind in pass_requests.items() if self.why.get(vid) in (
                "closure stalled", "closure double-parked", f"keeping clear of {kind}"))
        if rules.get("curve_speed"):
            self._bends(cars, commanded, want)
        if rules.get("keep_clear"):
            self._guard(cars, commanded, staged, want, refresh=bool(pass_requests))
        self._out_now = set()
        lanes = {}
        if rules.get("gap_acceptance"):
            self._gaps(cars, commanded, want, lane_cache=lanes)
        if self._lights is not None:
            holds = self._lights.update(cars, poses, lanes, now, self._hero, rules.get("remember_lights", False))
            for vid, light_id in holds.items():
                if want.get(vid, math.inf) > 0.0:
                    want[vid], self.why[vid] = 0.0, f"traffic light {light_id}"
                    immediate_stops.add(vid)
        self._nudge(cars, now, priority)
        for v, *_ in cars:
            if v.id not in commanded or not v.is_alive:
                continue
            target = want.get(v.id)
            if target is not None:
                last = self.last_cmd.get(v.id)
                gap_change = v.id in self._out_now or self.why.get(v.id, "").startswith("waiting for a gap")
                stop_change = gap_change or v.id in previous_stops or v.id in immediate_stops
                if last is None or abs(last - target) > 0.25 or (stop_change and (last == 0.0) != (target == 0.0)):
                    self.tm.set_desired_speed(v, 3.6 * target)
                    self.last_cmd[v.id] = target
                self.held[v.id] = self._tick
            elif v.id in self.held and (v.id in previous_stops or self._tick - self.held[v.id] > 5 or (
                    v.id in self._out_now and self.why.get(v.id, "").startswith("waiting for a gap"))):
                # (a hold that was the gap rule's alone lapses at once when the vehicle is out: it is not left
                # standing there for the half second a hold otherwise lingers)
                if v.id in self.fixed_kmh:
                    self.tm.set_desired_speed(v, self.fixed_kmh[v.id])
                else:
                    self.tm.vehicle_percentage_speed_difference(v, self.pace.get(v.id, 0.0))     # back to its own pace
                del self.held[v.id]
                self.last_cmd.pop(v.id, None)
                self.why.pop(v.id, None)
        if rules["keep_walking"] and self._tick % 10 == 0:
            self._keep_walking(now)

    def _guard(self, cars, commanded, staged, want, *, refresh=False):
        """No vehicle drives into anything standing or slower on its path: the car under test wherever it stands
        (centred, angled, half over a line), a staged car or van, a cone, another vehicle. The Traffic Manager's own
        following misses some of these (it crept into a car standing centred in its lane at 2 m/s, seed 9 of the
        planner's city drives), so each vehicle is held to a speed from which it can stop GUARD_GAP short.
        Vehicles crossing its path on the move are left to the Traffic Manager's junction rules."""
        if self._tick % 2 == 0 and not refresh:     # recheck every obstacle before releasing a car to change lanes
            for vid, (target, why) in self._guarded.items():
                if vid in commanded and target < want.get(vid, float("inf")):
                    want[vid], self.why[vid] = target, why
            return
        things = list(cars)
        for a in _live_actors(actor for hazard in staged for actor in hazard.actors):
            if a.type_id.startswith("static.prop."):
                at = a.get_transform()
                things.append((a, at.location.x, at.location.y, at.rotation.yaw, 0.0, 0.3, 0.3))
        self._guarded = {}
        neighbors = self._guard_neighbors(cars, commanded, things)
        if self._native is not None:
            self._guard_native(cars, things, neighbors, want)
            return
        for index, reach, near in neighbors:
            v, x, y, yaw, speed, half_len, half_wide = cars[index]
            corners, owners = [], []
            for i in near:
                _, ox, oy, oyaw, _, ohl, ohw = things[i]
                ocos, osin = _yaw_vectors(oyaw)
                for fx in (-1.0, 0.0, 1.0):
                    for fy in (-1.0, 1.0):
                        corners.append((ox + fx * ohl * ocos - fy * ohw * osin, oy + fx * ohl * osin + fy * ohw * ocos))
                        owners.append(i)
            corners, owners = np.asarray(corners), np.asarray(owners)
            first = {}
            for path in (self._path(v, x, y, yaw, reach), self._arc(v, x, y, yaw, speed, reach)):
                along, off = self._along_many(path, corners)
                hit = (along > half_len * 0.5) & (off < half_wide + GUARD_SIDE)
                for i, a in zip(owners[hit], along[hit]):
                    first[i] = min(first.get(i, float("inf")), a)
            best = None
            for i, a in first.items():
                o, _, _, oyaw, ospeed, _, _ = things[i]
                turn = abs((oyaw - yaw + 180.0) % 360.0 - 180.0)
                ahead_speed = max(ospeed * math.cos(math.radians(turn)), 0.0) if ospeed > 0.5 else 0.0
                target = math.sqrt(ahead_speed ** 2 + 2.0 * GUARD_DECEL * max(a - half_len - GUARD_GAP, 0.0))
                if target < 1.0 and ahead_speed < 0.5:
                    target = 0.0
                if best is None or target < best[0]:
                    crossing = o.id == self._hero and ospeed > 0.5 and turn > 60.0
                    best = (target, "giving way to the car under test" if crossing else f"keeping clear of {o.type_id}")
            if best is not None and best[0] < speed + 0.5:
                self._apply_guard(v.id, speed, best, want)

    def _guard_neighbors(self, cars, commanded, things):
        if self._native is None:
            where = np.array([[t[1], t[2]] for t in things])
        else:
            where = self._frame_for(cars).cars[:, :2]
            if len(things) > len(cars):
                where = np.concatenate((where, [t[1:3] for t in things[len(cars):]]))
        for index, (v, x, y, yaw, speed, half_len, _) in enumerate(cars):
            if v.id not in commanded or not v.is_alive:
                continue
            reach = half_len + speed ** 2 / (2 * GUARD_DECEL) + speed + 12.0
            cos, sin = _yaw_vectors(yaw)
            dx, dy = where[:, 0] - x, where[:, 1] - y
            ahead, side = dx * cos + dy * sin, -dx * sin + dy * cos
            nearby = np.flatnonzero((ahead > -6.0) & (ahead < reach + 6.0) & (np.abs(side) < 9.0))
            near = []
            for i in nearby:
                o, _, _, oyaw, ospeed, _, _ = things[i]
                if o.id == v.id:
                    continue
                # The Traffic Manager handles traffic crossing on the move, except for the car under test.
                if ospeed > 0.5 and abs((oyaw - yaw + 180.0) % 360.0 - 180.0) > 60.0 and o.id != self._hero:
                    continue
                near.append(i)
            if near:
                yield index, reach, near

    def _guard_native(self, cars, things, candidates, want):
        neighbors, paths = [[] for _ in cars], [[] for _ in cars]
        try:
            for index, reach, near in candidates:
                v, x, y, yaw, speed, _, _ = cars[index]
                paths[index] = [self._path(v, x, y, yaw, reach), self._arc(v, x, y, yaw, speed, reach)]
                neighbors[index] = near
        finally:
            # Apply the completed subjects in order even if the next actor disappeared during path gathering.
            if any(paths):
                hero_index = next((i for i, row in enumerate(things) if row[0].id == self._hero), -1)
                caps, blockers, crossings = self._native.guard(self._frame_for(cars), things[len(cars):], hero_index,
                                                              neighbors, paths)
                for index, (cap, blocker, crossing) in enumerate(zip(caps, blockers, crossings)):
                    if blocker < 0:
                        continue
                    v, _, _, _, speed, _, _ = cars[index]
                    why = "giving way to the car under test" if crossing else f"keeping clear of {things[blocker][0].type_id}"
                    self._apply_guard(v.id, speed, (float(cap), why), want)

    def _apply_guard(self, vid, speed, best, want):
        self._gave_way(vid, best[1], speed)
        self._guarded[vid] = best
        if best[0] < want.get(vid, float("inf")):
            want[vid], self.why[vid] = best
        self.stats["guard_ticks"] = self.stats.get("guard_ticks", 0) + 1

    def _entry_lanes(self, cars, junctions):
        """Locate each vehicle once. Remember its approach while it follows a connector."""
        lanes = {}
        for v, x, y, *_ in cars:
            lane = lanes[v.id] = self._lane_at(x, y)
            if lane is None:
                self._junction_entry.pop(v.id, None)
                continue
            if lane.is_junction:
                if v.id in self._junction_entry:
                    continue
                lane, _ = self._approach(lane, junctions)
                if lane is None:
                    continue
            self._junction_entry[v.id] = (lane.road_id, lane.lane_id)
        return lanes

    def _lane_at(self, x, y, project=False):
        carla = _carla()
        return self.map.get_waypoint(carla.Location(x, y, 0.0), project_to_road=project, lane_type=carla.LaneType.Driving)

    def _same_stream(self, me, other):
        mine = self._junction_entry.get(me[0].id)
        if mine is not None and mine == self._junction_entry.get(other[0].id):
            return True
        # A leader may already be on the next road. Check that the two vehicles are actually in line.
        _, x, y, yaw, *_ = me
        _, ox, oy, oyaw, *_ = other
        cos, sin = _yaw_vectors(oyaw)
        return (abs((yaw - oyaw + 180.0) % 360.0 - 180.0) < GAP_SAME_WAY_DEG
                and abs(-(x - ox) * sin + (y - oy) * cos) < GAP_OWN_LANE_M)

    def _gap_ways(self, car, lane, junctions):
        """Sample the intended lane(s) to the vehicle's front bumper plus its look-ahead distance."""
        v, x, y, yaw, speed, half_len, _ = car
        reach = min(GAP_REACH_M, half_len + (speed * GAP_S if speed > GAP_MOVING else GAP_AHEAD_M))
        ways = []
        for path in self._path(v, x, y, yaw, reach, lane=lane, junctions=junctions):
            along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
            end = min(reach, along[-1])
            metres = np.append(np.arange(0.0, end, 1.0), end)
            ways.append((metres, np.column_stack([np.interp(metres, along, axis) for axis in path.T])))
        return ways

    def _gaps(self, cars, commanded, want, *, lane_cache=None):
        """Look before setting off. A car already in a moving vehicle's way is left to clear."""
        junctions = {}
        lanes = self._entry_lanes(cars, junctions)
        if lane_cache is not None:
            lane_cache.update(lanes)
        movers = [i for i, car in enumerate(cars) if car[4] > GAP_MOVING]
        if not movers:
            return
        ways = [[] for _ in cars]

        def way(i):
            if not ways[i]:
                car = cars[i]
                ways[i] = self._gap_ways(car, lanes[car[0].id], junctions)
            return ways[i]

        def candidates():
            for i, me in enumerate(cars):
                v, x, y, _, speed, _, _ = me
                # Direct map-only probes also pass numeric stand-ins without CARLA lifetimes.
                if v.id not in commanded or not getattr(v, "is_alive", True) or want.get(v.id, float("inf")) <= 0.0:
                    continue
                can_hold = speed < GAP_SLOW and not (
                    v.is_at_traffic_light() and v.get_traffic_light_state() == _carla().TrafficLightState.Red)
                if not can_hold and not self.why.get(v.id, "").startswith("waiting for a gap"):
                    continue
                others = [j for j in movers if cars[j][0].id != v.id and getattr(cars[j][0], "is_alive", True)
                          and math.hypot(cars[j][1] - x, cars[j][2] - y) < GAP_REACH_M
                          and not self._same_stream(me, cars[j])]
                if others:
                    yield i, can_hold, others

        if self._native is not None:
            modes = np.zeros(len(cars), dtype=np.int32)
            neighbors = [[] for _ in cars]
            failed = {}
            try:
                for i, can_hold, others in candidates():
                    way(i)
                    for j in others:
                        try:
                            way(j)
                        except (RuntimeError, IndexError) as error:
                            if not neighbors[i]:
                                raise
                            # The reference stops reading paths as soon as it finds an obstructed mover.
                            failed[i] = error
                            break
                        neighbors[i].append(j)
                    modes[i] = 2 if can_hold else 1
            finally:
                # Preserve completed decisions if a later actor disappears during the map reads.
                if modes.any():
                    out, _, reason = self._native.gaps(self._frame_for(cars), modes, neighbors, ways)
                    for i in np.flatnonzero(modes):
                        if i in failed and not out[i]:
                            raise failed[i]
                        coming = cars[reason[i]][0] if reason[i] >= 0 else None
                        self._apply_gap(cars[i][0], out[i], coming, want)
            return

        for i, can_hold, others in candidates():
            v, x, y, yaw, _, half_len, half_wide = cars[i]
            body = _outline(x, y, yaw, half_len, half_wide)
            ahead = [path[(m >= half_len) & (m <= half_len + GAP_AHEAD_M)] for m, path in way(i)]
            probes = np.concatenate([body, *ahead])
            coming = None
            for j in others:
                other, _, _, _, _, _, ohw = cars[j]
                occupied = True
                for _, path in way(j):
                    _, off = self._along_many(path, probes)
                    occupied &= bool(np.any(off[:len(body)] <= ohw))
                    if coming is None and np.any(off[len(body):] <= half_wide + ohw + GAP_SIDE):
                        coming = other
                if occupied:
                    break
            self._apply_gap(v, occupied, coming if can_hold else None, want)

    def _apply_gap(self, v, occupied, coming, want):
        if occupied:
            self._out_now.add(v.id)
            self.stats["gap_out_not_held"] = self.stats.get("gap_out_not_held", 0) + 1
        elif coming is not None and v.id not in self._out_now:
            want[v.id] = 0.0
            self.why[v.id] = f"waiting for a gap ({coming.type_id})"
            last = self._waiting_gap.get(v.id)
            if last is None or self.now - last > 2.0:
                key = "waited_for_gap_to_car" if coming.id == self._hero else "waited_for_gap"
                self.stats[key] = self.stats.get(key, 0) + 1
            self._waiting_gap[v.id] = self.now

    def _gave_way(self, vid, why, speed):
        """Count the occasions on which a vehicle on the move was slowed for the car under test crossing its path:
        the one case the guard does not leave to the Traffic Manager's right of way, so a car that pulls out in
        front of traffic shows in stats["gave_way_to_car"] instead of being silently forgiven. One occasion per
        vehicle until it has gone 2 s without."""
        if why == "giving way to the car under test" and speed > 0.5:
            last = self._giving_way.get(vid)
            if last is None or self.now - last > 2.0:
                self.stats["gave_way_to_car"] = self.stats.get("gave_way_to_car", 0) + 1
            self._giving_way[vid] = self.now

    @staticmethod
    def _along_many(path, points):
        """_along for many points at once: arrays of (distance along the path, distance off it)."""
        a, ab = path[:-1], np.diff(path, axis=0)
        lengths = np.hypot(ab[:, 0], ab[:, 1])
        rel = points[:, None, :] - a[None, :, :]
        t = np.clip((rel * ab[None]).sum(-1) / np.maximum(lengths ** 2, 1e-9)[None], 0.0, 1.0)
        gap = np.hypot(*(rel - t[..., None] * ab[None]).transpose(2, 0, 1))
        best = gap.argmin(axis=1)
        rows = np.arange(len(points))
        start = np.concatenate([[0.0], np.cumsum(lengths)])[best]
        return start + t[rows, best] * lengths[best], gap[rows, best]

    def _bends(self, cars, commanded, want):
        """A vehicle slows before a bend, and through it, to keep the sideways pull to an ordinary turn's."""
        candidates = self._bend_paths(cars, commanded)
        if self._native is not None:
            self._bends_native(cars, candidates, want)
            return
        for index, path in candidates:
            v, _, _, _, speed, _, _ = cars[index]
            path = path[1:]          # from the lane, not the car's own offset
            seg = np.diff(path, axis=0)
            heading = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
            step = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-3)
            lengths = np.concatenate([[0.0], np.cumsum(step)])
            cap = None
            for i in range(len(heading) - 3):
                bend = abs(heading[i + 3] - heading[i]) / max(lengths[i + 3] - lengths[i], 1e-3)    # 1/m over ~6 m
                if bend < 0.01:
                    continue
                fast = math.sqrt(CURVE_PULL / bend)
                allowed = math.sqrt(fast ** 2 + 2.0 * CURVE_DECEL * max(lengths[i] - 2.0, 0.0))
                cap = allowed if cap is None else min(cap, allowed)
            if cap is not None and cap < speed + 0.5:
                self._apply_bend(v.id, cap, want)

    def _bend_paths(self, cars, commanded):
        for index, (v, x, y, yaw, speed, _, _) in enumerate(cars):
            if v.id not in commanded or speed < 3.0 or not v.is_alive:
                continue
            reach = speed ** 2 / (2 * CURVE_DECEL) + 14.0
            path = self._path(v, x, y, yaw, reach)
            if len(path) >= 6:
                yield index, path

    def _bends_native(self, cars, candidates, want):
        paths = [[] for _ in cars]
        try:
            for index, path in candidates:
                paths[index] = [path]
        finally:
            if any(paths):
                caps = self._native.bends(self._frame_for(cars), paths)
                for (v, _, _, _, speed, _, _), cap in zip(cars, caps):
                    if cap < speed + 0.5:
                        self._apply_bend(v.id, float(cap), want)

    def _apply_bend(self, vid, cap, want):
        if cap < want.get(vid, float("inf")):
            want[vid] = cap
            self.why[vid] = "bend"
        self.stats["bend_ticks"] = self.stats.get("bend_ticks", 0) + 1

    def _crossing_waits(self, cars, commanded, want, now):
        """Keep the continuous wait for any pedestrian separate from the wait for one walker."""
        waiting, waited, priority = {}, {}, []
        for v, x, y, yaw, speed, *_ in cars:
            why = self.why.get(v.id, "")
            if v.id not in commanded or want.get(v.id) != 0.0 or speed >= 0.3 or not why.startswith("pedestrian "):
                continue
            walker_id = int(why.split()[1])
            since, previous = self.waiting.get(v.id, (now, walker_id))
            waiting[v.id] = (since if previous == walker_id else now, walker_id)
            waited[v.id] = self.waited.get(v.id, now)
            if now - waited[v.id] > TURN_S:
                priority.append((x, y, yaw))
        self.waiting, self.waited = waiting, waited
        return priority

    def _nudge_pavements(self, at, radius):
        """Sample local sidewalk cross-sections on all sides of the walker, nearest destination first."""
        carla = _carla()
        probes = [at]
        for distance in range(4, radius + 1, 4):
            for angle in range(0, 360, 45):
                dx, dy = _yaw_vectors(angle)
                probes.append(carla.Location(at.x + distance * dx, at.y + distance * dy, at.z))
        places = {}
        for probe in probes:
            lane = self.map.get_waypoint(probe, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if lane is None:
                continue
            pose = lane.transform
            centre, right = pose.location, pose.get_right_vector()
            # Stay a walker's shoulder inside the mapped pavement. Its near side and centre can
            # lead through different traffic, especially on a curved corner.
            inset = max(0.0, lane.lane_width / 2 - 0.5)
            lateral = (at.x - centre.x) * right.x + (at.y - centre.y) * right.y
            for side in (min(inset, max(-inset, lateral)), 0., -inset, inset):
                p = carla.Location(centre.x + side * right.x, centre.y + side * right.y, centre.z + side * right.z)
                if 0.0 < math.hypot(p.x - at.x, p.y - at.y) <= radius:
                    places[p.x, p.y, p.z] = p
        return sorted(places.values(), key=lambda p: math.hypot(p.x - at.x, p.y - at.y))

    @staticmethod
    def _crosses_waiting_path(start, end, path):
        """A finite walking chord may leave a driving path at its origin, but may not cross or follow it."""
        a, b = path[:-1], path[1:]
        edge, walk = b - a, end - start

        denominator = _cross2(walk, edge)
        nonparallel = np.abs(denominator) > 1e-10
        collinear = ~nonparallel & (np.abs(_cross2(a - start, walk)) <= 1e-10)
        if np.any(collinear):
            along = (path - start) @ walk / (walk @ walk)
            if np.any(collinear & (np.minimum(along[:-1], along[1:]) <= 1.)
                      & (np.maximum(along[:-1], along[1:]) > 1e-8)):
                return True
        relative = a[nonparallel] - start
        t = _cross2(relative, edge[nonparallel]) / denominator[nonparallel]
        u = _cross2(relative, walk) / denominator[nonparallel]
        return np.any((t > 1e-8) & (t <= 1.) & (u >= 0.) & (u <= 1.))

    def _nudge_goal(self, at, cars, walker_id):
        """Shortest sampled pavement escape clearing every live vehicle and each waiting driver's path."""
        radius = 20                      # metres, enough to reach the far kerb of a multi-lane crossing
        places = self._nudge_pavements(at, radius)
        if not places:
            return None
        start = np.array((at.x, at.y, at.z))
        paths, vehicles = [], []
        clearance = math.nextafter(1.0, 0.0)     # _box_near_segment includes equality; exactly 1 m is clear
        for v, x, y, yaw, speed, hl, _ in cars:
            if not v.is_alive:
                continue
            box = getattr(v, "bounding_box", None)
            if not hasattr(box, "location") or not hasattr(box, "rotation"):
                return None             # an extent alone cannot certify the walker's clearance
            # A conservative sphere around the actor includes offset, rotation, and all eight corners.
            # Vehicles beyond this bound cannot touch any chord in the entire search disk.
            if math.hypot(x - at.x, y - at.y) <= radius + box.location.length() + box.extent.length() + 1.0:
                vehicles.append(v)
            wait = self.waiting.get(v.id)
            if wait is not None and wait[1] == walker_id:
                reach = math.hypot(x - at.x, y - at.y) + radius + hl
                paths.extend((self._path(v, x, y, yaw, reach), self._arc(v, x, y, yaw, speed, reach)))
        for place in places:
            end = np.array((place.x, place.y, place.z))
            if any(self._crosses_waiting_path(start[:2], end[:2], path) for path in paths):
                continue
            segment = np.stack((start, end))
            if any(_box_near_segment(v, segment, clearance, escape_m=1.0) for v in vehicles if v.is_alive):
                continue
            if not self.on_road(place) and self._standing_room(place, off_road=True):
                return place
        return None

    def _nudge(self, cars, now, priority):
        """Break a stand-off: a car waiting for a pedestrian who waits for the car. (The simulator's walkers stop at
        a crossing while a vehicle is near, and a vehicle that has stopped for them stays near.) After NUDGE_S
        try a new destination. In the carriageway a change of goal requires a clear local walk."""
        candidates = [(vid, walker_id) for vid, (since, walker_id) in self.waiting.items()
                      if not (now - since <= NUDGE_S or walker_id not in self.goal or walker_id in self.paused
                              or walker_id in self.kerb_waits
                              or now - self.nudged.get(walker_id, -1e9) <= NUDGE_S)]
        if not candidates:
            return
        look = self.rules["walkers_look"]
        native = self._native if look else None
        blocked, read_error, positions = set(), None, {}
        if native is not None:
            probes = {}
            for walker_id in dict.fromkeys(walker_id for _, walker_id in candidates):
                try:
                    walker = self.walker_of[walker_id]
                    if not walker.is_alive or not self.goal[walker_id][0].is_alive:
                        blocked.add(walker_id)
                        continue
                    at = walker.get_location()
                    in_road = self.on_road(at)
                    positions[walker_id] = at, in_road
                    if not in_road:
                        probes[walker_id] = (at.x, at.y, at.x, at.y)
                except (RuntimeError, IndexError) as exc:
                    # Apply earlier nudges before reporting the vanished actor, as in the reference loop.
                    read_error = walker_id, exc
                    break
            if probes:
                danger, _, turning = native.kerb(self._frame_for(cars), priority, list(probes.values()))
                blocked.update(wid for wid, hold in zip(probes, np.logical_or(danger, turning)) if hold)
        for vid, walker_id in candidates:
            if now - self.nudged.get(walker_id, -1e9) <= NUDGE_S or walker_id in blocked:
                continue
            if read_error is not None and walker_id == read_error[0]:
                raise read_error[1]
            walker = self.walker_of[walker_id]
            brain, _, pace = self.goal[walker_id]
            if not walker.is_alive or not brain.is_alive:
                continue
            if walker_id in positions:
                at, in_road = positions[walker_id]
            else:
                at = walker.get_location()
                in_road = self.on_road(at)
            if look and native is None and not in_road and (
                    self._danger(cars, at.x, at.y) or self._their_turn(priority, at.x, at.y)):
                continue
            fresh = self._nudge_goal(at, cars, walker_id) if in_road else self._pavement_point()
            if not walker.is_alive or not brain.is_alive:
                continue
            if fresh is not None:
                brain.go_to_location(fresh)
                self.goal[walker_id] = (brain, fresh, pace)
                if in_road:
                    self._record_walk_off(walker_id, at, now, local=True)
            brain.set_max_speed(pace)
            self.waiting[vid] = (now, walker_id)
            self.stats["nudges"] = self.stats.get("nudges", 0) + 1
            self.nudged[walker_id] = now
            if in_road and fresh is None:
                self._blocked_nudges.add(walker_id)
            else:
                self._blocked_nudges.discard(walker_id)

    def _people(self, staged):
        """Every pedestrian as (actor, x, y, vx, vy, in the carriageway). Walkers report no velocity: it is taken
        from how far they moved since the last tick."""
        rows = []
        walkers = self.walkers + [a for hazard in staged for a in _live_actors(hazard.actors)
                                  if a.type_id.startswith("walker.")]
        dt = self.dt
        for w, at in _live_locations(walkers):
            last = self.trail.get(w.id)
            vx, vy = ((at.x - last[0]) / dt, (at.y - last[1]) / dt) if last else (0.0, 0.0)
            self.trail[w.id] = (at.x, at.y, getattr(at, "z", 0.0))
            rows.append((w, at.x, at.y, vx, vy, self.on_road(at)))
        return rows

    @staticmethod
    def _connector(wp, junctions):
        """The ends of this connector. Read a junction's endpoints once per gap check."""
        if not wp.is_junction:
            return None
        jid = wp.junction_id
        if jid not in junctions:
            try:
                pairs = wp.get_junction().get_waypoints(_carla().LaneType.Driving)
            except RuntimeError:
                return None
            if not pairs:
                return None
            junctions[jid] = {(s.road_id, s.lane_id): (s, e) for s, e in pairs}
        return junctions[jid].get((wp.road_id, wp.lane_id))

    def _approach(self, wp, junctions):
        """A waypoint just before this connector, and the distance back to it."""
        ends = self._connector(wp, junctions)
        if ends:
            start = ends[0]
            try:
                before = start.previous(1.0)
            except RuntimeError:
                before = []
            if len(before) == 1:
                return before[0], 1.0 + abs(wp.s - start.s)
        return None, 0.0

    def _turn_options(self, options, action, target, junctions):
        """Use the TM waypoint if supplied. A turn name alone can lead into either of two receiving lanes."""
        matching, to_target = [], []
        for wp in options:
            ends = self._connector(wp, junctions)
            if ends is None:
                continue
            start, end = ends
            if target is not None and (wp.road_id, wp.lane_id) == (target.road_id, target.lane_id):
                return [wp]
            angle = (end.transform.rotation.yaw - start.transform.rotation.yaw + 180.0) % 360.0 - 180.0
            if action == ("Left" if angle < -30.0 else "Right" if angle > 30.0 else "Straight"):
                matching.append(wp)
            if target is not None and any((w.road_id, w.lane_id) == (target.road_id, target.lane_id) for w in end.next(1.0)):
                to_target.append(wp)
        return to_target or matching

    def _path(self, vehicle, x, y, yaw, reach, *, lane=None, junctions=None):
        """Lane path ahead. For a gap check return each still possible lane for the TM's next turn."""
        if junctions is not None:                   # _gaps shares the result between all nearby drivers this tick
            return self._lane_paths(vehicle, x, y, yaw, reach, lane, junctions)
        known = self._paths.get(vehicle.id)
        if known is None or known[0] < reach:
            lane = self._lane_at(x, y, project=True)
            self._paths[vehicle.id] = (reach, self._lane_paths(vehicle, x, y, yaw, reach, lane)[0])
        return self._paths[vehicle.id][1]

    def _lane_paths(self, vehicle, x, y, yaw, reach, wp, junctions=None):
        try:
            action, target = self.tm.get_next_action(vehicle) if getattr(vehicle, "is_alive", True) else ("", None)
            action = str(action).rsplit(".", 1)[-1]
        except (RuntimeError, ValueError, TypeError, IndexError):
            action, target = "", None
        look = junctions is not None and (target is not None or action in ("Left", "Right", "Straight"))
        starts = [wp]
        if look and wp is not None and wp.is_junction:
            # A nearest-waypoint lookup can pick the straight connector on the shared beginning of a turn.
            before, distance = self._approach(wp, junctions)
            if before is not None:
                options = self._turn_options(before.next(distance), action, target, junctions)
                starts = [w for w in options if math.hypot(w.transform.location.x - x, w.transform.location.y - y)
                          <= w.lane_width / 2] or [wp]
            look = False                            # the next action describes only one junction
        elif junctions is not None and wp is not None and wp.is_junction and getattr(vehicle, "is_alive", True):
            # With no reported turn, an overlapping connector running against the mover is not its lane.
            vel = vehicle.get_velocity()
            cos, sin = _yaw_vectors(wp.transform.rotation.yaw)
            if math.hypot(vel.x, vel.y) > GAP_MOVING and vel.x * cos + vel.y * sin < 0.0:
                starts = [None]                     # use the straight velocity fallback

        def walk(wp, points, look):
            for _ in range(len(points) - 1, math.ceil(reach / 2.0)):
                options = wp.next(2.0) if wp is not None else []
                if not options:
                    break
                if len(options) > 1:
                    if look:
                        choices = self._turn_options(options, action, target, junctions)
                        if choices:
                            return [p for w in choices for p in walk(w, points + [xy(w)], False)]
                    def turn(w):
                        ahead = w.next(12.0)
                        end = ahead[0] if ahead else w
                        return (end.transform.rotation.yaw - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0
                    if action == "Left":
                        wp = min(options, key=turn)
                    elif action == "Right":
                        wp = max(options, key=turn)
                    else:
                        wp = min(options, key=lambda w: abs(turn(w)))
                else:
                    wp = options[0]
                points.append(xy(wp))
            if len(points) < 3:
                heading = yaw
                if junctions is not None and getattr(vehicle, "is_alive", True):
                    vel = vehicle.get_velocity()
                    if math.hypot(vel.x, vel.y) > GAP_MOVING:
                        heading = math.degrees(math.atan2(vel.y, vel.x))
                cos, sin = _yaw_vectors(heading)
                points = [(x + cos * d, y + sin * d) for d in np.arange(0.0, reach + 2.0, 2.0)]
            return [np.asarray(points)]

        def xy(w):
            at = w.transform.location
            return at.x, at.y

        return [p for start in starts for p in walk(start, [(x, y)], look)]

    @staticmethod
    def _along(path, px, py):
        """(distance along the path, distance off it) of a point's nearest place on a polyline."""
        a, ab = path[:-1], np.diff(path, axis=0)
        lengths = np.hypot(ab[:, 0], ab[:, 1])
        t = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / np.maximum(lengths ** 2, 1e-9), 0.0, 1.0)
        near = a + t[:, None] * ab
        gap = np.hypot(near[:, 0] - px, near[:, 1] - py)
        best = int(gap.argmin())
        return float(np.concatenate([[0.0], np.cumsum(lengths)])[best] + t[best] * lengths[best]), float(gap[best])

    def _body_walker(self, v, x, y, yaw, hl, hw, distances, xy, people, poses, *, speed=0.0):
        """First walker within 0.5 m of a standing body, or walking into a slowly moving body's flank."""
        box = getattr(v, "bounding_box", None)
        physical = hasattr(box, "get_world_vertices")
        radius = box.location.length() + box.extent.length() if physical else math.hypot(hl, hw)
        margin = 0.5 if speed < 0.3 else 1.5
        indices = np.flatnonzero(distances <= radius + margin)
        if not len(indices):
            return None
        points = xy[indices]
        if physical:
            pose = poses[v.id] if poses is not None else v.get_transform()
            inverse = (np.asarray(_carla().Transform(box.location, box.rotation).get_inverse_matrix())
                       @ np.asarray(pose.get_inverse_matrix()))
            # A direct planar rule probe may omit height. Live snapshots include every walker's z.
            z = []
            for i in indices:
                trail = self.trail.get(people[i][0].id, ()) if poses is not None else ()
                z.append(trail[2] if len(trail) == 3 else pose.location.z)
            local = np.column_stack((points, z)) @ inverse[:3, :3].T + inverse[:3, 3]
            extents = (hl, hw, box.extent.z)
        else:                                   # planar actor snapshots with only half-extents
            forward = np.array(_yaw_vectors(yaw))
            local = (points - (x, y)) @ np.column_stack((forward, _side(forward)))
            extents = (hl, hw)
        gap = np.maximum(np.abs(local) - extents, 0.0)
        d2 = np.sum(gap * gap, axis=1)
        if speed < 0.3:
            hits = np.flatnonzero(d2 <= 0.5 ** 2)
            return people[indices[hits[0]]][0].id if len(hits) else None
        # For a moving vehicle, catch a walking pedestrian whose 0.5 s step closes into the vehicle's body/flank.
        vel = np.array([[people[i][3], people[i][4]] for i in indices], dtype=np.float64)
        walking = np.hypot(vel[:, 0], vel[:, 1]) > 0.3
        if not walking.any():
            return None
        future_pts = points + 0.5 * vel
        if physical:
            future_local = np.column_stack((future_pts, z)) @ inverse[:3, :3].T + inverse[:3, 3]
        else:
            future_local = (future_pts - (x, y)) @ np.column_stack((forward, _side(forward)))
        fgap = np.maximum(np.abs(future_local) - extents, 0.0)
        fd2 = np.sum(fgap * fgap, axis=1)
        hits = np.flatnonzero(walking & (fd2 <= 0.35 ** 2) & (fd2 < d2 - 1e-4))
        return people[indices[hits[0]]][0].id if len(hits) else None

    def _yield(self, cars, commanded, people, want, *, poses=None):
        """A vehicle slows to stop short of any pedestrian on its path, or about to step onto it. Its path is taken
        two ways and both are watched: its lane ahead, and the arc it is turning on now (inside a junction the lane
        under a car is often not the one it is on)."""
        previous, self._crossing_stops = self._crossing_stops, set()
        self._body_stops = set()
        body_walkers = {}
        if not people:
            return
        native = self._native
        frame = self._frame_for(cars, people) if native is not None else None
        xy = frame.people[:, :2] if frame is not None else np.array([[p[1], p[2]] for p in people])
        gathered = [[] for _ in cars] if native is not None else None
        users = {}
        for mark in self._markings:
            indices = [j for j, person in enumerate(people) if mark.used_by(person)]
            if indices:
                users[mark] = indices
        rooms = np.full((2 * len(cars), len(people)), math.inf) if users else None
        stops = np.zeros(rooms.shape, dtype=np.int32) if users else None
        keys, npaths = {}, 0
        try:
            for car_index, (v, x, y, yaw, speed, half_len, half_wide) in enumerate(cars):
                if v.id not in commanded or not v.is_alive:
                    continue
                reach = half_len + speed * 1.5 + speed ** 2 / (2 * YIELD_DECEL) + 8.0
                distances = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
                walker = self._body_walker(v, x, y, yaw, half_len, half_wide, distances, xy, people, poses, speed=speed)
                if walker is not None:
                    body_walkers[v.id] = walker
                close = distances < reach + 2.0
                if not close.any():
                    continue
                paths = [self._path(v, x, y, yaw, reach), self._arc(v, x, y, yaw, speed, reach)]
                footprint = None
                for mark, indices in users.items():
                    nearby = [j for j in indices if close[j]]
                    if not nearby or not v.is_alive:
                        continue
                    if footprint is None:
                        footprint = _crossing_footprint(v, x, y, yaw, half_len, half_wide)
                    for i, path in enumerate(paths):
                        room = mark.room(path, yaw, footprint)
                        for j in nearby:
                            pos = (npaths + i, j)
                            if room < rooms[pos]:
                                key = v.id, i, people[j][0].id, mark
                                rooms[pos], stops[pos], keys[pos] = room, key in previous, key
                base = npaths
                npaths += len(paths)
                if gathered is not None:
                    gathered[car_index] = paths
                    continue
                wide = max(half_wide, YIELD_WIDTH)
                for index in np.flatnonzero(close):
                    for i, path in enumerate(paths):
                        pos = (base + i, index)
                        room, retained = (rooms[pos], stops[pos]) if users else (math.inf, False)
                        target, used = self._walker_yield(path, people[index], speed, half_len, wide, reach, room, retained)
                        if users:
                            stops[pos] = used
                        if target is not None and target < speed + 0.5:
                            if target < want.get(v.id, float("inf")):
                                want[v.id] = target
                                self.why[v.id] = f"pedestrian {people[index][0].id}"
                            self.stats["yield_ticks"] += 1
        finally:
            # Score the paths already gathered if a later actor goes away while its path is read.
            if gathered is not None and any(gathered):
                context = dict(crossing_rooms=rooms[:npaths], crossing_stops=stops[:npaths]) if users else {}
                caps, walkers, hits = native.yield_targets(frame, gathered, **context)
                for (v, *_), cap, index, count in zip(cars, caps, walkers, hits):
                    if index >= 0 and cap < want.get(v.id, float("inf")):
                        want[v.id] = float(cap)
                        self.why[v.id] = f"pedestrian {people[index][0].id}"
                    if count:
                        self.stats["yield_ticks"] += int(count)
            self._crossing_stops = {key for pos, key in keys.items() if pos[0] < npaths and stops[pos]}
            for vid, walker in body_walkers.items():
                if want.get(vid, math.inf) > 0.0:
                    want[vid], self.why[vid] = 0.0, f"pedestrian {walker}"
                    self._body_stops.add(vid)
                    self.stats["yield_ticks"] += 1

    @staticmethod
    def _arc(vehicle, x, y, yaw, speed, reach):
        """Points along the circle the vehicle is driving now, from its yaw rate."""
        yaw_rate = vehicle.get_angular_velocity().z if vehicle.is_alive else 0.0
        rate = math.radians(yaw_rate) / max(speed, 1.0)        # 1/m; yaw grows clockwise
        points, heading = [(x, y)], math.radians(yaw)
        for _ in range(int(reach / 1.0)):
            heading += rate * 1.0
            points.append((points[-1][0] + math.cos(heading), points[-1][1] + math.sin(heading)))
        return np.asarray(points)

    def _walker_target(self, path, person, speed, half_len, half_wide, reach, *, crossing_room=math.inf, crossing_stop=False):
        """Pedestrian yield cap in m/s, or None if the pedestrian is clear."""
        return self._walker_yield(path, person, speed, half_len, half_wide, reach, crossing_room, crossing_stop)[0]

    def _walker_yield(self, path, person, speed, half_len, half_wide, reach, crossing_room, crossing_stop):
        """Return the cap and whether the driver has selected the marked crossing as its stop."""
        walker, px, py, vx, vy, in_road = person
        s, off = self._along(path, px, py)
        if s <= 0.0 or s > reach:
            return None, False                  # behind the vehicle or beyond where it matters
        denom = max(speed, 1.5)
        t_front = min(max(s - half_len, 0.0) / denom, 3.0)
        t_rear = min(max(s + half_len, 0.0) / denom, 3.0)
        t_mid = 0.5 * (t_front + t_rear)
        off2 = min(self._along(path, px + vx * t, py + vy * t)[1] for t in (t_front, t_mid, t_rear))
        clearance = half_wide + 0.9
        walking = math.hypot(vx, vy) > 0.3
        if s <= half_len * 0.5 and not (walking and off2 < off and off2 < clearance):
            return None, False
        # On the carriageway near the path; walking onto it; or standing where the path itself runs (some junction
        # lanes cut across the corner of the pavement).
        # A car goes by a standing pedestrian only with SIDE_ROOM between its side and them: the audit found cars
        # creeping past at 2.5 m/s with less brushing people at junction corners, where the path swings.
        in_way = ((in_road and off < clearance + 0.6) or (walking and off2 < clearance and (in_road or off < 4.5))
                  or off < half_wide + SIDE_ROOM)
        standing = self.now - self.still.get(walker.id, (self.now,))[0]
        if in_way and not walking and off > half_wide + SIDE_ROOM and standing > WAVED_ON_S:
            in_way = False                      # stood at the edge this long, clear of the car's side: waved on, creep by
        if in_way:
            if crossing_room == -math.inf:
                return 0.0, True                # already on the marking
            marked = math.isfinite(crossing_room) and (
                crossing_stop or speed * speed / (2.0 * YIELD_DECEL) <= crossing_room)
            person_room = max(s - half_len - YIELD_SHORT_M, 0.0)
            room = min(person_room, crossing_room) if marked else person_room
            target = math.sqrt(2.0 * YIELD_DECEL * room)
            return (0.0 if target < 1.0 else target), marked
        if off < half_wide + SIDE_ROOM + 0.7:
            # Someone standing at the very edge of the path: go by at a walking pace, as a driver would.
            return math.sqrt(PASS_CLOSE ** 2 + 2.0 * YIELD_DECEL * max(s - half_len, 0.0)), False
        return None, False

    def _kerb_refuges(self, candidates, blockers):
        """First pavement destination clear of every waiting driver's lane and turning arc."""
        if self._native is not None:
            return self._native.kerb_refuges(candidates, blockers)
        if len(candidates) != len(blockers):
            raise ValueError("expected one set of blocker paths per walker")
        choices = []
        for points, ways in zip(candidates, blockers):
            points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            clear = np.ones(len(points), dtype=bool)
            if len(points):
                for path, width in ways:
                    _, off = self._along_many(np.asarray(path, dtype=np.float64), points)
                    clear &= off >= width
            found = np.flatnonzero(clear)
            choices.append(int(found[0]) if len(found) else -1)
        return choices

    def _step_back_points(self, at, waiting_car=None, cars=()):
        """Try walks away from the car first. The first 0.25 m must move outward or tangent to the kerb.
        Check its midpoint as well as all the normal quarter-metre samples, including both shoulders."""
        if self.on_road(at):
            return []
        near = [(x, y, *_yaw_vectors(yaw), hl + 0.35, max(hw, YIELD_WIDTH) + SIDE_ROOM)
                for _, x, y, yaw, _, hl, hw in cars
                if math.hypot(x - at.x, y - at.y) <= 5.0 + math.hypot(hl + 0.35, max(hw, YIELD_WIDTH) + SIDE_ROOM)]
        carla = _carla()

        def lane_edge(point):
            lane = self.map.get_waypoint(point, project_to_road=True, lane_type=carla.LaneType.Driving)
            if lane is None:
                return math.inf, 0.0, 0.0
            centre = lane.transform.location
            right = lane.transform.get_right_vector()
            dx, dy = point.x - centre.x, point.y - centre.y
            half = lane.lane_width / 2
            side = (dx * right.x + dy * right.y) / max(right.x ** 2 + right.y ** 2, 1e-12)
            side = min(half, max(-half, side))
            nx, ny = dx - side * right.x, dy - side * right.y
            gap = math.hypot(nx, ny)     # distance to the lane cross-section, also beyond a lane end
            if gap == 0 and abs(side) == half:
                nx, ny = side * right.x, side * right.y
            return gap, nx, ny

        # At a corner several edges can bound the first step. The offset from each finite crossing edge's
        # closest point defines its outward half-plane, including beside a vertex or a narrow crossing.
        lane_start, lane_x, lane_y = lane_edge(at)
        dx, dy = (lane_x, lane_y) if waiting_car is None else (at.x - waiting_car[1], at.y - waiting_car[2])
        heading = math.degrees(math.atan2(dy, dx))
        edges = [(lane_start, lane_x, lane_y)]
        for polygon in self.crossings:
            for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
                ex, ey = bx - ax, by - ay
                t = min(1.0, max(0.0, ((at.x - ax) * ex + (at.y - ay) * ey) / max(ex * ex + ey * ey, 1e-12)))
                nx, ny = at.x - ax - t * ex, at.y - ay - t * ey
                gap = math.hypot(nx, ny)
                if gap == 0:           # exactly on an edge: use the polygon's exterior normal
                    ccw = sum(x * v - u * y for (x, y), (u, v) in zip(polygon, polygon[1:] + polygon[:1])) > 0
                    nx, ny = (ey, -ex) if ccw else (-ey, ex)
                edges.append((gap, nx, ny))
        # Distances change by at most the step length. An edge over two steps beyond the nearest one
        # cannot become nearest anywhere on this first 0.25 m chord.
        closest = min(gap for gap, _, _ in edges)
        local_limit = closest + 0.5
        normals = [(nx, ny) for gap, nx, ny in edges if gap <= local_limit]

        def pavement(x, y, ux, uy):
            return all(not self.on_road(carla.Location(x - uy * side, y + ux * side, at.z))
                       for side in (0.0, -0.35, 0.35))

        def clear(x, y, ux, uy):
            for cx, cy, co, si, hl, hw in near:
                rx, ry = x - cx, y - cy
                if abs(rx * co + ry * si) <= hl and abs(ry * co - rx * si) <= hw:
                    return False
            return pavement(x, y, ux, uy)

        short, long = [], []
        rays = [_yaw_vectors(heading + angle) for angle in sorted(range(-165, 181, 15), key=abs)]
        # Close to the edge the perpendicular can be the only safe heading, between two of the usual rays.
        _, nx, ny = min(edges, key=lambda edge: edge[0])
        length = math.hypot(nx, ny)
        if length:
            outward = (nx / length, ny / length)
            if all(math.dist(outward, ray) > 1e-8 for ray in rays):
                rays.append(outward)
        for ux, uy in rays:
            if any(nx * ux + ny * uy < -1e-10 for nx, ny in normals):
                continue
            middle = carla.Location(at.x + 0.125 * ux, at.y + 0.125 * uy, at.z)
            first = carla.Location(at.x + 0.25 * ux, at.y + 0.25 * uy, at.z)
            if not pavement(at.x, at.y, ux, uy) or not pavement(middle.x, middle.y, ux, uy):
                continue
            # Reproject along the proposed step so a curving lane or changing lane width counts.
            # CARLA coordinates are float32; allow 10 micrometres of roundoff at each sample.
            middle_gap = min(lane_edge(middle)[0], local_limit)
            if (middle_gap + 1e-5 < min(lane_start, local_limit)
                    or min(lane_edge(first)[0], local_limit) + 1e-5 < middle_gap):
                continue
            for step in range(1, 21):                # 0.25 m intervals, endpoints at 3 m and 5 m
                x, y = at.x + 0.25 * step * ux, at.y + 0.25 * step * uy
                if not clear(x, y, ux, uy):
                    break
                if step == 12:
                    short.append(carla.Location(x, y, at.z))
                elif step == 20:
                    long.append(carla.Location(x, y, at.z))
        return short + long

    def _clear_kerb(self, cars, people, now):
        """Move our paused walker to safety. The vehicle keeps yielding to the walker's observed body."""
        waiting = {}
        for car in cars:
            wait = self.waiting.get(car[0].id)
            if wait is not None and car[0].is_alive:
                waiting.setdefault(wait[1], []).append((car, wait[0]))
        active, searches, paths, handled = {}, [], [], set()
        for walker, px, py, _, _, in_road in people:
            wid = walker.id
            if (in_road or wid not in waiting or wid not in self.walker_of or not walker.is_alive
                    or (wid not in self.paused and wid not in self.kerb_waits)):
                continue
            brain = self.goal[wid][0] if wid in self.goal else None
            at = None
            if brain is not None and brain.is_alive:
                try:
                    at = walker.get_location()
                except RuntimeError as error:
                    if _destroyed_actor_error(error):
                        continue
                    self.stats["kerb_retreat_refused"] = self.stats.get("kerb_retreat_refused", 0) + 1
            if at is not None and not self._standing_room(at, off_road=True):
                continue                # let a live walker finish crossing, even at an old retreat deadline
            drivers = waiting[wid]
            first_wait = min(t for _, t in drivers)
            paused_at = self.paused.get(wid, (now,))[0]
            since, retry = self.kerb_waits.get(wid, (max(first_wait, paused_at), now))
            self.stats["longest_kerb_wait_s"] = max(self.stats.get("longest_kerb_wait_s", 0.0), round(now - since, 1))
            # Always try the retreat first. Reserve the last second of a pre-existing wait for cap release.
            if wid in self.kerb_waits and now >= min(since + KERB_CLEAR_S, first_wait + 29.0):
                self._retire_at_kerb(walker, brain, now)
                self.stats.setdefault("kerb_retirements", []).append(dict(
                    walker=wid, t=round(now, 1), wait_s=round(now - since, 1), xy=(px, py),
                    vehicles=[car[0].id for car, _ in drivers], reason="kerb retreat failed"))
                handled.add(wid)
                continue
            active[wid] = (since, retry)
            if now < retry or at is None:
                continue
            active[wid] = (since, now + PAUSE_MAX_S)
            try:
                nearest, _ = min(drivers, key=lambda d: math.hypot(at.x - d[0][1], at.y - d[0][2]))
                places = self._step_back_points(at, nearest, cars)
                ways = []
                for (v, x, y, yaw, speed, hl, hw), _ in drivers:
                    if not v.is_alive:
                        continue
                    reach = hl + speed * 1.5 + speed ** 2 / (2 * YIELD_DECEL) + 8.0
                    width = max(hw, YIELD_WIDTH) + SIDE_ROOM + 0.5  # navigation can stop a little short
                    ways.extend((path, width) for path in (self._path(v, x, y, yaw, reach),
                                                           self._arc(v, x, y, yaw, speed, reach)))
            except (RuntimeError, IndexError):
                self.stats["kerb_retreat_refused"] = self.stats.get("kerb_retreat_refused", 0) + 1
                continue
            searches.append((walker, at, places))
            paths.append(ways)
        self.kerb_waits = active
        if searches:
            candidates = [np.array([(p.x, p.y) for p in places]).reshape(-1, 2) for _, _, places in searches]
            for (walker, at, places), choice in zip(searches, self._kerb_refuges(candidates, paths)):
                wid = walker.id
                brain, _, pace = self.goal[wid]
                if choice < 0:
                    self.stats["kerb_no_refuge"] = self.stats.get("kerb_no_refuge", 0) + 1
                    continue
                if not walker.is_alive or not brain.is_alive:
                    continue
                target = places[choice]
                try:
                    brain.go_to_location(target)
                    if not walker.is_alive or not brain.is_alive:
                        continue
                    brain.set_max_speed(pace)
                except RuntimeError:
                    self.stats["kerb_retreat_refused"] = self.stats.get("kerb_retreat_refused", 0) + 1
                    continue
                self.goal[wid] = (brain, target, pace)
                self.paused.pop(wid, None)
                self.released.pop(wid, None)
                self.still[wid] = (now, at.x, at.y)
                self.stats["kerb_retreats"] = self.stats.get("kerb_retreats", 0) + 1
                handled.add(wid)
        return handled

    def _retire_at_kerb(self, walker, brain, now):
        """Last resort for a city-owned pedestrian still immobilising a car after the retreat deadline."""
        wid = walker.id
        if brain is not None and brain.is_alive:
            try:
                brain.stop()
            except RuntimeError:
                self.stats["kerb_controller_stop_errors"] = self.stats.get("kerb_controller_stop_errors", 0) + 1
        try:
            if walker.is_alive:
                walker.destroy()
            if walker.is_alive:
                raise RuntimeError("walker body still present")
        except (RuntimeError, IndexError) as error:
            if walker.is_alive:
                message = f"Could not clear stuck city walker {wid} at {now:.1f} s: {error}"
                self.stats["kerb_safety_fault"] = message
                raise KerbRecoveryError(message) from error
        if brain is not None and brain.is_alive:
            try:
                brain.destroy()
            except RuntimeError:
                pass
            if brain.is_alive:           # the walker is clear; tear_down also owns the controller
                self.stats["kerb_controller_cleanup_errors"] = self.stats.get("kerb_controller_cleanup_errors", 0) + 1
        for table in (self.goal, self.paused, self.released, self.still, self.on_road_since, self.sent_off):
            table.pop(wid, None)
        self._blocked_nudges.discard(wid)
        self.gone[wid] = dict(t=round(now, 1), body=False, controller=bool(brain and brain.is_alive),
                              reason="kerb retreat failed")
        self.stats["kerb_retired"] = self.stats.get("kerb_retired", 0) + 1

    def _look(self, cars, people, now, priority=()):
        """Wait at the kerb for nearby moving traffic and give a long-waiting driver its turn at the crossing."""
        handled = self._clear_kerb(cars, people, now) if self.waiting or self.kerb_waits else ()
        traffic = None
        aheads = {}
        if self._native is not None:
            probes = {}
            for index, (walker, px, py, vx, vy, in_road) in enumerate(people):
                if (in_road or walker.id in handled or walker.id not in self.goal or not walker.is_alive
                        or not self.goal[walker.id][0].is_alive):
                    continue
                paused = self.paused.get(walker.id)
                if paused is not None:
                    _, vx, vy = paused
                elif not (math.hypot(vx, vy) >= 0.3):
                    pending = self.released.get(walker.id)
                    if pending is None:
                        continue
                    vx, vy = pending
                ahead_x, ahead_y = px + vx * 1.2, py + vy * 1.2
                if paused is None:
                    # Location uses float32 x and y, which are also the coordinates used for the map check.
                    ahead = aheads[index] = _carla().Location(ahead_x, ahead_y, 0.0)
                    ahead_x, ahead_y = ahead.x, ahead.y
                probes[index] = (px, py, ahead_x, ahead_y)
            if probes:
                danger, turning, _ = self._native.kerb(self._frame_for(cars, people), priority, list(probes.values()))
                traffic = dict(zip(probes, np.logical_or(danger, turning)))

        def blocked(index, px, py, ahead_x, ahead_y):
            if traffic is not None:
                return traffic[index]
            return self._danger(cars, px, py) or self._their_turn(priority, ahead_x, ahead_y)

        for index, (walker, px, py, vx, vy, in_road) in enumerate(people):
            if walker.id in handled or walker.id not in self.goal or not walker.is_alive:
                continue                        # staged walkers do as they are staged
            brain, _, pace = self.goal[walker.id]
            if not brain.is_alive:
                continue
            if walker.id in self.paused:
                since, ux, uy = self.paused[walker.id]
                if now - since > 0.5 and math.hypot(vx, vy) > 0.5:
                    self.stats["pause_ignored_ticks"] = self.stats.get("pause_ignored_ticks", 0) + 1
                if (in_road or not blocked(index, px, py, px + ux * 1.2, py + uy * 1.2)
                        or not self._standing_room(walker.get_location(), off_road=True)):
                    brain.set_max_speed(pace)
                    del self.paused[walker.id]
                    if not in_road:
                        self.released[walker.id] = (ux, uy)
                elif now - since >= PAUSE_MAX_S and walker.id not in self.kerb_waits:
                    at = walker.get_location()
                    self.paused[walker.id] = (now, ux, uy)     # retry after another wait if the redirect fails
                    fresh = self._kerb_destination(at, ux, uy)
                    if fresh is None or not walker.is_alive or not brain.is_alive:
                        continue
                    brain.go_to_location(fresh)
                    self.goal[walker.id] = (brain, fresh, pace)
                    brain.set_max_speed(pace)
                    del self.paused[walker.id]
                    self.still[walker.id] = (now, px, py)
                    self.stats["retargets"] += 1
                continue
            if in_road:
                self.released.pop(walker.id, None)
                continue
            if math.hypot(vx, vy) >= 0.3:
                self.released.pop(walker.id, None)
            else:
                pending = self.released.get(walker.id)
                if pending is None:
                    continue
                vx, vy = pending                 # check again even before a released walker has begun moving
            at = walker.get_location()
            if index in aheads:
                ahead = aheads[index]
                ahead.z = at.z
            else:
                ahead = _carla().Location(px + vx * 1.2, py + vy * 1.2, at.z)
            if not self.on_road(ahead):
                continue                        # not about to step off the kerb
            stop = walker.id in self.kerb_waits or blocked(index, px, py, ahead.x, ahead.y)
            if stop and self._standing_room(at, off_road=True):
                brain.set_max_speed(0.0)
                self.released.pop(walker.id, None)
                self.paused[walker.id] = (now, vx, vy)
                self.stats["walker_holds"] += 1

    @staticmethod
    def _their_turn(priority, px, py):
        """True for a crossing point just ahead of a driver who has been waiting for pedestrians."""
        for x, y, yaw in priority:
            cos, sin = _yaw_vectors(yaw)
            dx, dy = px - x, py - y
            ahead, side = dx * cos + dy * sin, -dx * sin + dy * cos
            if 0.0 < ahead < 18.0 and abs(side) < 8.0:
                return True
        return False

    @staticmethod
    def _danger(cars, px, py):
        return any(speed > KERB_DANGER_MPS and math.hypot(x - px, y - py) <= KERB_REACH_M
                   for _, x, y, _, speed, *_ in cars)

    def _kerb_destination(self, at, vx, vy):
        """Find a point a few metres along this pavement that can be reached without entering the road."""
        carla = _carla()
        pavement = self.map.get_waypoint(at, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        if pavement is None:
            return None
        places = [wp.transform.location for wp in pavement.previous(4.0) + pavement.next(4.0)
                  if wp.lane_type == carla.LaneType.Sidewalk]
        places.sort(key=lambda place: (place.x - at.x) * vx + (place.y - at.y) * vy)
        for place in places:
            dx, dy = place.x - at.x, place.y - at.y
            length = math.hypot(dx, dy)
            if not 3.0 <= length <= 8.0:
                continue
            steps = math.ceil(2.0 * length)
            if all(not self.on_road(carla.Location(at.x + dx * f, at.y + dy * f, at.z + (place.z - at.z) * f))
                   for f in (i / steps for i in range(1, steps + 1))):
                return place
        return None

    def _keep_walking(self, now):
        """A walker who has arrived picks a new place on the pavement to walk to, as people in a city keep coming."""
        for walker in self.walkers:
            if (not walker.is_alive or walker.id not in self.goal or walker.id in self.paused
                    or walker.id in self.kerb_waits):
                continue
            brain, target, pace = self.goal[walker.id]
            if not brain.is_alive:
                continue
            at = walker.get_location()
            if walker.id in self._blocked_nudges:
                # Both walk-off and ordinary arrival/stuck recovery can issue a random destination.
                # Preserve this goal through the cooldown and while a driver is still waiting.
                if self.on_road(at) and (now - self.nudged[walker.id] <= NUDGE_S or
                                         any(wid == walker.id for _, wid in self.waiting.values())):
                    continue
                self._blocked_nudges.discard(walker.id)
            sent = self.sent_off.get(walker.id)
            if sent is not None:                    # sent off the road: did it go?
                if not self.on_road(at):
                    self.stats["walked_off_road"] = self.stats.get("walked_off_road", 0) + 1
                    del self.sent_off[walker.id]
                elif now - sent["t"] > WALK_OFF_CHECK_S and math.hypot(at.x - sent["x"], at.y - sent["y"]) < 1.0:
                    # The walker did not go (no navigation warning comes with this: the p audit had five refusals and
                    # no "Failed to set request"). It is not asked again: with up to three requests in a row, audit
                    # seed 1 ran away inside world.tick() twice running; with one, it did not. The walker is left to
                    # the navigation as it is, and may stay standing in the road.
                    self.stats["walk_off_refused"] = self.stats.get("walk_off_refused", 0) + 1
                    del self.sent_off[walker.id]
                    self.refused.add(walker.id)
                    continue
                elif now - sent["t"] > WALK_OFF_CHECK_S:
                    if sent.get("local"):
                        # Still making progress towards the chosen kerb. It may already be within
                        # the normal arrival radius while the walker is still in a driving lane.
                        sent.update(t=now, x=at.x, y=at.y)
                        continue
                    del self.sent_off[walker.id]    # it moved: on its way
                else:
                    continue
            # Standing in the carriageway: the simulator's walkers wait at a crossing while a vehicle is near, and a
            # vehicle that stopped for them stays near, so neither goes (seed 8: a van waited 150 s behind people
            # who stood in the road through 20 nudges). After ROAD_STAND_S the walker walks off to the pavement.
            last = self.on_road_since.get(walker.id)
            moved = last is not None and math.hypot(at.x - last[1], at.y - last[2]) > 0.5
            if not self.on_road(at) or moved:
                self.on_road_since.pop(walker.id, None)
                if self.on_road(at):
                    self.on_road_since[walker.id] = (now, at.x, at.y)
            elif last is None:
                self.on_road_since[walker.id] = (now, at.x, at.y)
            elif now - last[0] > ROAD_STAND_S and walker.id not in self.refused:
                self._walk_off(walker, brain, now)
                continue
            since, x0, y0 = self.still.get(walker.id, (now, at.x, at.y))
            if math.hypot(at.x - x0, at.y - y0) > 1.0:
                since, x0, y0 = now, at.x, at.y
            self.still[walker.id] = (since, x0, y0)
            stuck = now - since > STUCK_WALKER_S
            if stuck:
                self.still[walker.id] = (now, at.x, at.y)
                self.stats["unstuck"] = self.stats.get("unstuck", 0) + 1
            if stuck or math.hypot(at.x - target.x, at.y - target.y) < 2.5:
                fresh = self._pavement_point()
                if fresh is not None and walker.is_alive and brain.is_alive:
                    brain.go_to_location(fresh)
                    brain.set_max_speed(pace)
                    self.goal[walker.id] = (brain, fresh, pace)
                    self.stats["retargets"] += 1

    def _forget_gone(self, now):
        """A walker whose body or controller has gone is no longer minded: nothing is sent to it again. The
        navigation drops a walker it finds dead and destroys its controller while the body lingers for 10 s (seen at
        "p": in the audit and in three of the planner's drives, the controller gone and the body 10.0-10.1 s later;
        once just after the car under test struck the walker). A command sent through that controller is the likely
        source of the paired warnings "Failed to set request to go to" and "failed to set max speed" (inferred: none
        were seen at "p", before or after this). Counted, and the first few printed."""
        for walker_id in list(self.goal):
            walker = self.walker_of.get(walker_id)
            if walker is None:
                continue
            brain = self.goal[walker_id][0]
            body, mind = walker.is_alive, brain.is_alive
            if body and mind:
                continue
            recovery = getattr(self, "kerb_waits", {})
            if body and walker_id in self.paused and walker_id not in recovery:
                waits = [t for t, wid in getattr(self, "waiting", {}).values() if wid == walker_id]
                if waits:
                    recovery[walker_id] = (min(waits), now)
            for table in (self.goal, self.paused, self.sent_off, self.on_road_since, self.still, self.released):
                table.pop(walker_id, None)
            self._blocked_nudges.discard(walker_id)
            if not body:
                recovery.pop(walker_id, None)
            self.gone[walker_id] = dict(t=round(now, 1), body=body, controller=mind)
            key = "walkers_gone_" + ("controller" if body else "body" if mind else "both")
            self.stats[key] = self.stats.get(key, 0) + 1
            if len(self.gone) <= 20:
                print(f"city: walker {walker_id} no longer minded at t={now:.1f} s "
                      f"(body {'there' if body else 'gone'}, controller {'there' if mind else 'gone'})", flush=True)
        for walker_id, seen in self.gone.items():
            if seen.get("body") and "body_gone_after_s" not in seen:
                walker = self.walker_of.get(walker_id)
                if walker is not None and not walker.is_alive:
                    seen["body_gone_after_s"] = round(now - seen["t"], 1)
                    print(f"city: walker {walker_id} body gone {seen['body_gone_after_s']} s later", flush=True)

    def _walk_off(self, walker, brain, now):
        """Send a walker who has stood in the carriageway to the nearest place on the pavement, through the
        simulator's own navigation: the walker stays in its hands and on its walkable mesh the whole way.

        (Until 30 November 2026 "n" the walker was taken out of the navigation, walked to a kerb point by hand and
        handed back. With that in place the simulator's client ran away inside world.tick(): seed 1 of the
        planner's drives stopped on memory every time, also with the time-out hand-back disabled, and completed
        once walkers were left in the navigation. Which step set it off, the stop or the hand-back at a kerb
        point, was not separated.)"""
        if not walker.is_alive or not brain.is_alive:
            return
        at = walker.get_location()
        places = []
        for _ in range(WALK_OFF_TRIES):
            place = self.world.get_random_location_from_navigation()
            if place is not None and not self.on_road(place):
                places.append((math.hypot(place.x - at.x, place.y - at.y), place))
        places.sort(key=lambda item: item[0])
        if not places or not walker.is_alive or not brain.is_alive:
            return
        place = places[0][1]
        _, _, pace = self.goal[walker.id]
        brain.go_to_location(place)
        brain.set_max_speed(pace)
        self.goal[walker.id] = (brain, place, pace)
        self._record_walk_off(walker.id, at, now)

    def _record_walk_off(self, walker_id, at, now, *, local=False):
        # Give navigation time to leave the road before the general arrival/stuck checks change its goal.
        self.on_road_since.pop(walker_id, None)
        self.sent_off[walker_id] = dict(t=now, x=at.x, y=at.y, local=local)
        self.stats["walk_off_requests"] = self.stats.get("walk_off_requests", 0) + 1

    # -- lane closures ---------------------------------------------------------------------------------------
    @staticmethod
    def _adjacent(wp, side):
        if side not in ("left", "right"):
            return None
        other = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        if other is not None and other.lane_type == _carla().LaneType.Driving and same_way(wp, other):
            return other
        return None

    @staticmethod
    def _vehicle_box(actor, pose):
        box = actor.bounding_box
        if hasattr(box, "get_world_vertices"):
            return np.array([(p.x, p.y) for p in box.get_world_vertices(pose)])
        # Planar snapshots can supply just half-extents; keep the CARLA corner ordering.
        fwd = np.array(_yaw_vectors(pose.rotation.yaw))
        at = np.array((pose.location.x, pose.location.y))
        return np.array([at + a * box.extent.x * fwd + b * box.extent.y * _side(fwd)
                         for a in (-1, 1) for b in (-1, 1) for _ in (0, 1)])

    @staticmethod
    def _blocks_lane(body, wp):
        pose = wp.transform
        right = pose.get_right_vector()
        cross = np.array((pose.location.x, pose.location.y)) + np.outer(
            (-0.5, 0.5), (right.x * wp.lane_width, right.y * wp.lane_width))
        return _footprint_gap(cross, body, (0., 0.)) <= 1e-6

    def _closure(self, hazard, actors, observation=None):
        """Use the parked body's observed footprint. A spawn handle can precede its first settled pose."""
        key = (id(hazard), tuple(a.id for a in actors))
        cached = self.closures.get(key)
        wp = hazard.wp
        side = hazard.beside if hazard.beside in ("left", "right") else None
        parked = actors[0] if hazard.kind in ("stalled", "double-parked") and actors[0].type_id.startswith("vehicle.") else None
        if parked is None:
            if cached is None:
                cached = self._closure_lanes(wp, side, False)
                at, fwd = wp.transform.location, wp.transform.get_forward_vector()
                cached["tip_back"] = max((at.x - p.x) * fwd.x + (at.y - p.y) * fwd.y
                                         for p in (a.get_location() for a in actors))
                self.closures[key] = cached
            return cached

        if observation is None:
            velocity = parked.get_velocity()
            observation = parked.get_transform(), math.hypot(velocity.x, velocity.y)
        pose, speed = observation
        if speed > 0.5:
            return None
        body = self._vehicle_box(parked, pose)
        at = pose.location
        z = getattr(at, "z", 0.0)
        if cached is not None and cached.get("height") == z and np.array_equal(cached["body"], body):
            return cached
        # A double-parked van can straddle the lane edge. Keep its assigned lane if the box
        # spans that cross-section; a car that rolled farther before stopping uses its actual lane.
        if not self._blocks_lane(body, wp):
            carla = _carla()
            wp = self.map.get_waypoint(carla.Location(at.x, at.y, z), project_to_road=True,
                                       lane_type=carla.LaneType.Driving)
            if wp is None or wp.is_junction or not self._blocks_lane(body, wp):
                return None
            side = lane_beside(wp)
        if cached is None or cached["wp"].id != wp.id:
            cached = self._closure_lanes(wp, side, True)
            self.closures[key] = cached
        centre = wp.transform.location
        stations = (body - (centre.x, centre.y)) @ np.array(_yaw_vectors(wp.transform.rotation.yaw))
        cached.update(height=z, blocker=parked.id, blocker_type=parked.type_id, body=body,
                      tip_back=-float(stations.min()), side=None)
        passage = cached["return"]
        if passage is not None:
            # The passing lane must continue alongside the whole body without being occupied by it.
            lo, hi = -float(stations.max()), cached["tip_back"]
            near = passage["beside"]
            near = near[(near[:, 2] >= lo - 2.) & (near[:, 2] <= hi + 2.)]
            if (len(near) >= 2 and near[0, 2] <= lo and near[-1, 2] >= hi and
                    all(_footprint_gap(near[i:i+2, :2], body, (0., 0.)) >= passage["half_width"]
                        for i in range(len(near) - 1))):
                cached["side"] = side
        return cached

    def _closure_lanes(self, wp, side, parked):
        """Sample the approach once; a staged vehicle also needs the two lanes beyond it for a return."""
        carla = _carla()
        # Back up the lane to the last junction (hazard sites have at least 30 m of plain road before them).
        chain, frontier = [], [(wp, 0.0)]
        seen = set()
        while frontier:
            here, back = frontier.pop()
            at = here.transform.location
            chain.append((at.x, at.y, back, here))
            if back >= CLOSURE_REACH_M:
                continue
            for earlier in here.previous(2.0):
                name = (earlier.road_id, earlier.section_id, earlier.lane_id, round(earlier.s))
                if name not in seen and earlier.lane_type == carla.LaneType.Driving and not earlier.is_junction:
                    seen.add(name)
                    frontier.append((earlier, back + 2.0))
        open_line = []
        opposite = self._adjacent(wp, side) if parked else None
        if parked and opposite is not None:
            # A lane-change opportunity farther back must lead all the way to the parked car.
            approach = self._paired_lanes(wp, opposite, side, upstream=True)
            open_line = [other for _, other in islice(approach, int(CLOSURE_REACH_M / 2) + 1)]
        elif not parked and side is not None:
            for x, y, back, here in chain:
                other = self._adjacent(here, side)
                if other is not None:
                    at = other.transform.location
                    open_line.append((at.x, at.y, back))
        closure = dict(chain=np.array([[x, y, b] for x, y, b, _ in chain]), open=np.array(open_line) if open_line else None,
                       side=side, yaw=wp.transform.rotation.yaw, wp=wp)
        if parked:
            closure["return"] = None
            if opposite is not None and open_line:
                # Same layout as the outward merge: on the way back "open" is the original lane.
                # Downstream stations are negative distances before the obstruction.
                passage = dict(chain=np.empty((0, 3)), open=closure["chain"],
                               beside=np.array(sorted(open_line, key=lambda p: p[2])),
                               side="left" if side == "right" else "right", half_width=opposite.lane_width / 2,
                               ahead=self._paired_lanes(wp, opposite, side), bounds=(0., float(closure["chain"][:, 2].max())))
                self._extend_passage(passage)
                if len(passage["chain"]) >= 2:
                    closure["return"] = passage
        return closure

    @classmethod
    def _paired_lanes(cls, here, other, side, *, upstream=False):
        """Follow this pair only while both lanes continue without a fork or junction."""
        seen, back = set(), 0.0
        while not here.is_junction and not other.is_junction:
            sample = (here.road_id, here.section_id, here.lane_id, round(here.s))
            if sample in seen:
                return
            seen.add(sample)
            a, b = here.transform.location, other.transform.location
            yield (a.x, a.y, back), (b.x, b.y, back)
            if upstream:
                a_next, b_next = here.previous(2.0), other.previous(2.0)
            else:
                a_next, b_next = here.next(2.0), other.next(2.0)
            if len(a_next) != 1 or len(b_next) != 1:
                return
            here = a_next[0]
            other = cls._adjacent(here, side)
            if other is None or (other.road_id, other.lane_id) != (b_next[0].road_id, b_next[0].lane_id):
                return
            back += 2.0 if upstream else -2.0

    @staticmethod
    def _extend_passage(passage):
        # A car waiting to return may travel farther than the original look-ahead distance.
        count = int(CLOSURE_REACH_M / 2)
        chunk = list(islice(passage["ahead"], count))
        if len(chunk) < count:
            passage["ahead"] = None
        if chunk:
            home, passing = map(np.asarray, zip(*chunk))
            passage["chain"] = np.vstack((passage["chain"], passing))
            passage["open"] = np.vstack((passage["open"], home))
            passage["beside"] = np.vstack((passing[::-1], passage["beside"]))
            passage["bounds"] = (home[-1, 2], passage["bounds"][1])

    @staticmethod
    def _on_line(line, x, y, width=1.4):
        """Distance before the obstruction of a point lying on a lane line [(x, y, back)], or None if off it."""
        if line is None or not len(line):
            return None
        gap = np.hypot(line[:, 0] - x, line[:, 1] - y)
        best = int(gap.argmin())
        return float(line[best, 2]) if gap[best] < width else None

    def _closures(self, cars, commanded, staged, want, now, *, staged_poses=None):
        """Drivers in a lane closed ahead merge into the lane beside when it has room, and wait short of the
        obstruction when it has not; drivers in the open lane do not change into the closed one."""
        active = []
        try:
            active.extend(self._active_closures(staged, staged_poses))
        finally:
            # Apply the gathered closures even if a later staged actor disappeared.
            if self._native is None:
                self._closures_python(cars, commanded, active, want, now)
            elif active and commanded:
                self._apply_closure_actions(cars, commanded, active, want, now)
        self._return_after_pass(cars, commanded, active, want, now)
        # Vehicles that have left a closure behind get their own lane-change habit back.
        for vid, (state, since) in list(self.merging.items()):
            if vid not in self._vehicle_passes and now - since > 12.0:
                actor = self.world.get_actor(vid)
                if actor is not None and actor.is_alive and self.rules["auto_lane_change"] is not False:
                    self.tm.auto_lane_change(actor, True if self.rules["auto_lane_change"] is None else self.rules["auto_lane_change"])
                del self.merging[vid]
        return {vid: c["blocker_type"] for vid, c in self._vehicle_passes.items() if self.merging.get(vid) == ("merge", now)}

    def _active_closures(self, staged, staged_poses=None):
        for hazard in staged:
            if hazard.kind not in ("stalled", "double-parked", "cones") or not hazard.actors:
                continue
            actors = list(_live_actors(hazard.actors))
            if not actors:
                continue
            if staged_poses is not None and actors[0].type_id.startswith("vehicle."):
                if actors[0].id not in staged_poses:
                    continue                         # the spawned vehicle has no world snapshot yet
                closure = self._closure(hazard, actors, staged_poses[actors[0].id])
            else:
                closure = self._closure(hazard, actors)
            if closure is not None:
                yield hazard.kind, closure, {a.id for a in actors}

    def _closures_python(self, cars, commanded, closures, want, now):
        for kind, closure, mine in closures:
            for v, x, y, yaw, speed, half_len, half_wide in cars:
                if v.id in mine or v.id not in commanded or not v.is_alive:
                    continue
                if abs((yaw - closure["yaw"] + 180.0) % 360.0 - 180.0) > 60.0:
                    continue                    # the other way, or across
                back = self._on_line(closure["chain"], x, y)
                beside = self._on_line(closure["open"], x, y)
                if beside is not None and back is None and beside < CLOSURE_REACH_M + 10.0:
                    self._closure_open(v, now)
                    continue
                if back is None:
                    continue
                gap = back - closure["tip_back"] - half_len     # bumper to the first cone or the stalled car
                if gap < -2.0 or gap > CLOSURE_REACH_M:
                    continue
                if self._closure_merging(v.id, now):
                    continue
                if closure["side"] is not None and beside_of(closure, back):
                    self.tm.auto_lane_change(v, False)
                    if (gap > CLOSURE_MERGE_M and not self._boxed_in(cars, v, x, y, yaw, half_len)
                            and self._room(cars, v, closure, back, speed, half_len)):
                        self._closure_merge(v, closure, now, want)
                        continue
                # Wait short of the obstruction until the merge is made.
                room = max(gap - CLOSURE_WAIT_M, 0.0)
                target = math.sqrt(2.0 * 2.5 * room)
                target = 0.0 if target < 1.0 else target
                if target < speed + 0.5:
                    self._closure_hold(v.id, kind, target, want)

    def _apply_closure_actions(self, cars, commanded, active, want, now):
        open_lane, disable_wait, force_merge = 1, 3, 4  # cr_closure_action in rules.h
        actions, caps = self._native.closures(self._frame_for(cars), [closure for _, closure, _ in active])
        for (kind, closure, mine), action_row, cap_row in zip(active, actions, caps):
            for row, action, cap in zip(cars, action_row, cap_row):
                v = row[0]
                if not action or v.id in mine or v.id not in commanded or not v.is_alive:
                    continue
                if action == open_lane:
                    self._closure_open(v, now)
                    continue
                if self._closure_merging(v.id, now):
                    continue
                if action >= disable_wait:
                    self.tm.auto_lane_change(v, False)
                if action == force_merge:
                    self._closure_merge(v, closure, now, want)
                elif cap < math.inf:
                    self._closure_hold(v.id, kind, float(cap), want)

    def _closure_open(self, vehicle, now):
        if vehicle.is_alive and vehicle.id not in self.merging:
            self.tm.auto_lane_change(vehicle, False)
            self.merging[vehicle.id] = ("open", now)

    def _closure_merging(self, vid, now):
        # Let a merge into a gap finish before applying a hold.
        state = self.merging.get(vid)
        return state is not None and state[0] == "merge" and now - state[1] < 4.0

    def _closure_merge(self, vehicle, closure, now, want):
        if not vehicle.is_alive or ("blocker" in closure and want.get(vehicle.id) == 0.0):
            return
        self.tm.force_lane_change(vehicle, closure["side"] == "right")
        if "blocker" in closure:
            self._vehicle_passes[vehicle.id] = closure
        self.merging[vehicle.id] = ("merge", now)
        self.stats["merges"] += 1

    def _return_after_pass(self, cars, commanded, active, want, now):
        if not self._vehicle_passes:
            return
        parked = {c["blocker"]: c for _, c, _ in active if "blocker" in c}
        subjects = {row[0].id: row for row in cars if row[0].id in commanded}
        for vid, closure in list(self._vehicle_passes.items()):
            if vid not in subjects:
                del self._vehicle_passes[vid]
                continue
            home = closure["return"]
            v, x, y, yaw, speed, hl, _ = subjects[vid]
            back = self._on_line(home["chain"], x, y)
            if back is not None and home["ahead"] is not None and back - home["bounds"][0] < CLOSURE_REACH_M / 2:
                self._extend_passage(home)
            if back is None:
                # Keep the intent through a slow merge or a wait beside the parked car.
                # Finish when back in the original lane downstream, or off this pair of lanes.
                original = self._on_line(home["open"], x, y)
                wide = closure["wp"].lane_width
                gone = closure["blocker"] not in parked and not self._closure_merging(vid, now)
                if ((original is not None and (original < 0.0 or gone)) or
                        all(self._on_line(home[line], x, y, wide) is None for line in ("open", "beside"))):
                    del self._vehicle_passes[vid]
                continue
            if (back >= 0.0 or self._closure_merging(vid, now) or want.get(vid) == 0.0 or not v.is_alive
                    or back - home["chain"][-1, 2] <= hl + MERGE_ROOM_M):
                continue
            pose = v.get_transform()
            carla = _carla()
            lane = self.map.get_waypoint(carla.Location(x, y, getattr(pose.location, "z", 0.0)),
                                         project_to_road=False, lane_type=carla.LaneType.Driving)
            target = self._adjacent(lane, home["side"]) if lane is not None and not lane.is_junction else None
            if target is None or target.is_junction or abs((yaw - lane.transform.rotation.yaw + 180.) % 360. - 180.) > 60.:
                continue
            at = target.transform.location
            target_back = self._on_line(home["open"], at.x, at.y)
            if target_back is None or abs(target_back - back) > 2.0:
                continue                            # this adjacent lane must actually be the original lane
            if any(c is not closure and self._on_line(c["chain"], at.x, at.y) is not None for _, c, _ in active):
                continue                            # do not cut back into the next closure
            forward = np.array(_yaw_vectors(lane.transform.rotation.yaw))
            rear = (self._vehicle_box(v, pose) @ forward).min()
            body = parked.get(closure["blocker"], closure)["body"]
            if rear - (body @ forward).max() <= MERGE_ROOM_M:
                continue
            if not self._boxed_in(cars, v, x, y, yaw, hl) and self._room(cars, v, home, target_back, speed, hl, at):
                self._closure_merge(v, home, now, want)

    def _closure_hold(self, vid, kind, target, want):
        if target < want.get(vid, float("inf")):
            want[vid] = target
            self.why[vid] = f"closure {kind}"
        self.stats["closure_holds"] += 1

    @staticmethod
    def _boxed_in(cars, me, x, y, yaw, half_len):
        """True when something stands close ahead in this vehicle's own lane: a lane change begun from there swings
        its nose into it (seed 1 of the planner's city drives: a car forced out from 6 m behind the standing car
        under test ran into its back)."""
        cos, sin = _yaw_vectors(yaw)
        for o, ox, oy, _, _, ohl, _ in cars:
            if o.id == me.id:
                continue
            ahead, side = (ox - x) * cos + (oy - y) * sin, -(ox - x) * sin + (oy - y) * cos
            if 0.0 < ahead < half_len + ohl + MERGE_ROOM_M and abs(side) < 2.5:
                return True
        return False

    def _room(self, cars, me, closure, back, speed, half_len, returning_at=None):
        """True when the open lane beside has a gap for this vehicle: nothing alongside, nothing close behind."""
        if closure["open"] is None:
            return False
        for v, x, y, yaw, other_speed, other_len, _ in cars:
            if v.id == me.id:
                continue
            front_gap = half_len + other_len + 3.0 + 0.5 * speed
            rear_gap = half_len + other_len + 4.0 + 1.5 * other_speed
            there = self._on_line(closure["open"], x, y, width=2.6)      # anything with part of itself in that lane
            if there is None:
                if returning_at is not None:
                    # Near the ends of the sampled road an unlocated car could be just past
                    # the last waypoint. Defer only if it is close enough to affect this gap.
                    lo, hi = closure["bounds"]
                    distance = math.hypot(x - returning_at.x, y - returning_at.y)
                    if ((back - lo < front_gap and distance <= front_gap + 2.6) or
                            (hi - back < rear_gap and distance <= rear_gap + 2.6)):
                        return False
                continue
            ahead = back - there              # > 0: the other is further on than me
            if ahead > 0 and ahead < front_gap:
                return False
            if ahead <= 0 and -ahead < rear_gap:
                return False
        return True

    def close(self):
        """Stop each walker controller the city started, once, while both it and its walker are there. (Stopping
        takes the walker out of the client's navigation and gives its body back its physics; for a body that has
        gone the second step fails: "could not restore movement of walker N: Actor could not be found".) Safe to
        call twice: a controller is stopped only the first time."""
        pairs, self.pairs = self.pairs, []
        for brain, walker in pairs:
            try:
                if brain.is_alive and walker.is_alive:
                    brain.stop()
            except RuntimeError:
                pass
        self.goal.clear()

    def tear_down(self, staged, extras, hero):
        """Everything the city and its hazards put down goes, in one order, by one owner: the controllers stopped
        (close), the staged hazards, then controllers destroyed, then walkers, then everything else and the car,
        and a tick to see the ids are gone. Each stop and destroy is tried on its own, so one failure does not skip
        the rest. Returns the ids still there after the ticks."""
        self.close()
        for hazard in staged:
            try:
                hazard.destroy()
            except RuntimeError:
                pass
        order = sorted(extras, key=lambda a: 0 if a.type_id.startswith("controller.") else
                       1 if a.type_id.startswith("walker.") else 2)
        if hero is not None:
            order.append(hero)
        ids = []
        for actor in order:
            try:
                if actor.is_alive:
                    ids.append(actor.id)
                    actor.destroy()
            except RuntimeError:
                pass
        for _ in range(5):
            self.world.tick()
        there = {a.id for a in self.world.get_actors()} if ids else set()     # the live list: get_actors(ids) also
        left = [i for i in ids if i in there]                                  # answers for ones already gone
        if left:
            print(f"city: {len(left)} actors still there after tear-down: {left[:10]}", flush=True)
        return left


def populate(world, tm, rng, vehicles, walkers, keep_clear, seed, rules=None):
    """Traffic Manager cars and walker-controller pedestrians, seeded. Returns the actors to destroy afterwards.

    Placing only: a drive that also wants them minded tick by tick makes a City and calls its step()."""
    return City(world, tm, rng, seed, rules).populate(vehicles, walkers, keep_clear)


class _ReaderWorld:
    """Give the shared scene reader and its recorder a CARLA ActorList containing live actors only."""

    def __init__(self, world):
        self._world = world

    def __getattr__(self, name):
        return getattr(self._world, name)

    def get_actors(self, *args, **kwargs):
        actors = self._world.get_actors(*args, **kwargs)
        ids = [a.id for a in _live_actors(actors)]
        return actors if len(ids) == len(actors) else self._world.get_actors(ids)


class CityReader(sim.SceneReader):
    """The simulator's list, with two things a city needs put right.

    Parked vehicles in these towns are part of the map, not actors, so the plain list leaves them out while a
    detector on the car finds them: they are added as standing road users. And a walker steered by the
    simulator's own navigation reports no velocity while it walks, so walkers' velocity is taken from how far
    they moved over the last three ticks.
    """

    def __init__(self, world, ego, route, **options):
        super().__init__(_ReaderWorld(world), ego, route, **options)
        carla = _carla()
        self.parked, self._walked = [], {}
        self._dt = world.get_settings().fixed_delta_seconds or 0.1
        hidden = hidden_parked(world)
        for name, kind in PARKED:
            label = getattr(carla.CityObjectLabel, name, None)
            for thing in (world.get_environment_objects(label) if label is not None else ()):
                if thing.id in hidden:
                    continue                        # taken away: it stood in a lane (see parked_in_lane)
                box = thing.bounding_box
                twin = any(math.hypot(box.location.x - row[1], box.location.y - row[2]) < 1.2 for row in self.parked)
                if box.extent.x > 0.3 and box.extent.y > 0.15 and not twin:      # some are listed under two labels
                    self.parked.append([kind, round(box.location.x, 3), round(box.location.y, 3), round(box.rotation.yaw, 2),
                                        0.0, 0.0, round(box.extent.x, 3), round(box.extent.y, 3), 0.0, 0.0])

    def raw(self):
        try:
            raw = super().raw()
        except RuntimeError as error:
            if not _destroyed_actor_error(error):
                raise
            raw = super().raw()         # take a fresh live list if a body vanished during SceneReader's reads
        moved = {}
        for actor, at in _live_locations(self.world.get_actors().filter("walker.*")):
            trail = self._walked.setdefault(actor.id, [])
            trail.append((at.x, at.y))
            del trail[:-4]
            if len(trail) > 1:
                span = (len(trail) - 1) * self._dt
                moved[(round(at.x, 3), round(at.y, 3))] = ((at.x - trail[0][0]) / span, (at.y - trail[0][1]) / span)
        for row in raw["actors"]:
            if row[0] == "pedestrian" and (row[1], row[2]) in moved:
                row[4], row[5] = (round(v, 3) for v in moved[(row[1], row[2])])
        for row in raw.get("world_actors", ()):             # [id, kind, x, y, ...]: the same walker velocities
            if row[1] == "pedestrian" and (row[2], row[3]) in moved:
                row[5], row[6] = (round(v, 3) for v in moved[(row[2], row[3])])
        x, y = raw["ego"][:2]
        parked = [list(row) for row in self.parked if math.hypot(row[1] - x, row[2] - y) <= self.REACH]
        raw["actors"] += sim.within_reach(parked, raw["ego"]) if self.eyes_reach else parked
        if "world_actors" in raw:                           # parked vehicles are part of the map: no actor id
            raw["world_actors"] += [[-1, *row] for row in parked]
        return raw


class Score:
    """What the drive is judged on, kept tick by tick."""

    def __init__(self, world, ego, wps, route):
        carla = _carla()
        self.world, self.ego, self.wps, self.route, self.map = world, ego, wps, route, world.get_map()
        self.contacts, self.red_lights, self.right_on_red, self._hit_at = [], [], [], {}
        self.began = world.get_snapshot().timestamp.elapsed_seconds
        self.sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        self.sensor.listen(self._contact)
        self.signals = []                                   # lights whose stop line the route crosses
        for light in world.get_actors().filter("traffic.traffic_light"):
            for stop in light.get_stop_waypoints():
                at, yaw = sim.stop_location(stop), stop.transform.rotation.yaw
                station = route.station(at.x, at.y)
                x, y, heading = route.at(station)
                if math.hypot(x - at.x, y - at.y) < 1.6 and abs((yaw - heading + 180) % 360 - 180) < 35:
                    # The route's turn through the junction: its heading 30 m past the stop point against 10 m
                    # before it (CARLA yaw grows clockwise, so a right turn is positive).
                    before, after = (wps[int(np.clip(round((station + d) / STEP), 0, len(wps) - 1))].transform.rotation.yaw
                                     for d in (-10.0, 30.0))
                    self.signals.append(dict(light=light, station=station, last=None, slowest=None,
                                             turn=(after - before + 180) % 360 - 180))
        self.offroad_ticks = self.oncoming_ticks = self.ticks = 0
        self.free_ratio, self.free_speed, self.corners, self.accel = [], [], [], []
        self.stand_ticks = self.stand_free_ticks = 0
        self._speed = None
        headings = np.unwrap(np.radians([w.transform.rotation.yaw for w in wps]))
        self.turning = np.abs(np.convolve(np.gradient(headings, STEP), np.ones(5) / 5, mode="same"))   # 1/m, over 10 m

    def _contact(self, event):
        other = event.other_actor
        # Keep the event's identity even if its actor has gone. Only living actors supply attributes.
        wheels = other.attributes.get("number_of_wheels", 4) if other.is_alive else 2
        kind = sim.actor_kind(other.type_id, wheels) or "object"
        now = event.timestamp - self.began
        if now - self._hit_at.get(other.id, -1e9) > 3.0:    # one long scrape is one contact
            impulse = event.normal_impulse
            # A contact while the car stands still is something running into it, which is not its doing.
            self.contacts.append(dict(t=round(now, 1), kind=kind, type=other.type_id, moving=bool((self._speed or 0.0) > 0.5),
                                      ego_mps=round(self._speed or 0.0, 2),
                                      impulse=round(math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2), 1)))
        self._hit_at[other.id] = now

    def step(self, now, station, speed, raw, dt, busy):
        """busy: inside a staged hazard's stretch, where slowing or leaving the lane is the point."""
        carla = _carla()
        self.ticks += 1
        pose = self.ego.get_transform()
        front = station + self.ego.bounding_box.extent.x
        for signal in self.signals:
            # The nose must be 3 m past the stop point to count. This town gives some approaches two lights whose
            # stop points lie 2 to 3 m apart; the car is told of the one it can read and stops for that one.
            line = signal["station"] + RED_PAST
            if 0.0 <= line - front < RIGHT_ON_RED_STOP_WITHIN:           # the slowest it went on the last metres up to the line
                signal["slowest"] = speed if signal["slowest"] is None else min(signal["slowest"], speed)
            if signal["last"] is not None and signal["last"] < line <= front and abs(front - line) < 6.0:
                if signal["light"].get_state() == carla.TrafficLightState.Red:
                    crossing = dict(t=round(now, 1), station_m=round(signal["station"], 1), mps=round(speed, 2),
                                    turn_deg=round(signal["turn"]), slowest_mps=round(signal["slowest"] or speed, 2))
                    # A right turn on red after stopping is lawful at nearly every junction in the United States,
                    # where the planner's recordings come from. The owner of this project takes one rolled through
                    # at walking pace as fine too (30 November 2026), so neither is counted against the drive.
                    slowed = signal["slowest"] is not None and signal["slowest"] < RIGHT_ON_RED_PACE
                    (self.right_on_red if signal["turn"] > RIGHT_TURN_DEG and slowed else self.red_lights).append(crossing)
                signal["slowest"] = None
            signal["last"] = front
        wp = self.map.get_waypoint(pose.location, project_to_road=False, lane_type=carla.LaneType.Any)
        x, y, _ = self.route.at(station)
        astray = math.hypot(pose.location.x - x, pose.location.y - y) > 2.5
        if (wp is None or wp.lane_type in (carla.LaneType.Sidewalk,)) and astray:
            self.offroad_ticks += 1                         # the map has stretches with no lane under the route itself
        elif wp is not None and wp.lane_type == carla.LaneType.Driving and not wp.is_junction:
            if abs((wp.transform.rotation.yaw - pose.rotation.yaw + 180) % 360 - 180) > 120:
                self.oncoming_ticks += 1
        if self._speed is not None:
            self.accel.append((speed - self._speed) / dt)
        self._speed = speed
        limit = self.ego.get_speed_limit() / 3.6
        index = int(np.clip(round(station / STEP), 0, len(self.wps) - 1))
        ahead = self.turning[index:index + 15]
        straight = float(ahead.max()) < 0.02                # no bend tighter than 50 m radius in the next 30 m
        cos, sin = math.cos(math.radians(pose.rotation.yaw)), math.sin(math.radians(pose.rotation.yaw))
        blocked = False
        for row in raw["actors"]:
            dx, dy = row[1] - pose.location.x, row[2] - pose.location.y
            along, across = dx * cos + dy * sin, -dx * sin + dy * cos
            if 0.0 < along < 40.0 and abs(across) < 2.2:
                blocked = True
                break
        signal_near = any(0.0 < signal["station"] - front < 55.0 and
                          signal["light"].get_state() != carla.TrafficLightState.Green for signal in self.signals)
        free = straight and not blocked and not signal_near and not busy and limit > 1.0
        if free and speed > 0.5:                            # standing with nothing ahead is counted on its own
            self.free_ratio.append(speed / limit)
            self.free_speed.append(speed)
        if speed < 0.3:
            self.stand_ticks += 1
            self.stand_free_ticks += int(not blocked and not signal_near and not busy)
        if float(self.turning[index]) > 0.05 and speed > 1.0:              # inside a bend tighter than 20 m radius
            self.corners.append(speed ** 2 * float(self.turning[index]))
        return dict(limit=round(limit, 2), free=free, blocked=blocked, signal=signal_near)

    def close(self):
        if self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()


def _scored_passing_hazards(rows):
    return [row for row in rows if row["kind"] in PASSING and row["reached"] and row["placed"]
            and (row["actor_missing_at_s"] is None or row["passed"])]


class _RouteProgress:
    """Track the hero along a route in ground metres, with a bounded projection on each tick."""

    def __init__(self, points):
        self.route = sim.Route(points)
        self.station = 0.0
        self._position = self.route.points[0]
        self._speed = 0.0

    def step(self, x, y, speed, dt):
        position = np.array([x, y])
        moved = float(np.linalg.norm(position - self._position))
        # Bound a pose jump by speed and allow 10 m/s² for acceleration between measurements.
        travel = min(moved, (max(speed, self._speed) + 5.0 * dt) * dt)
        self._position, self._speed = position, speed
        if travel > 0.0:
            # A car cutting inside a bend may travel less than the lane centre line.
            self.station = self.route.station_near(x, y, self.station, 1.5 * travel)
        return self.station

    def planner_path(self, mirrored, x, y, yaw, offset):
        """Return a window, its origin and the box centre's absolute station in ground metres."""
        along = self.route.along
        first = max(0, int(np.searchsorted(along, self.station - 4.0)) - 1)
        last = min(len(along), int(np.searchsorted(along, self.station + 80.0)) + 1)
        centre = sim.box_centre(x, y, yaw, *offset)
        station = self.route.station_near(*centre, self.station, max(1.0, 1.5 * math.hypot(*offset)))
        return mirrored[first:last], float(along[first]), station


def drive(world, tm, planner, seed, length=1800.0, vehicles=35, walkers=50, hazards=6, readable=True, hold=2.0,
          eyes_reach=True, record=None, make_reader=None, on_tick=None, kinds=HAZARDS, say=print, tow=60.0,
          on_start=None, *, rules_engine=None, course="roam", variant=0):
    """One drive. make_reader(world, ego, route_points) may supply a reader that perceives from sensors instead.

    tow: a hazard the car has stood at for this many seconds is taken away and counted as not passed, so one
    blocked lane does not hide how the rest of the route is driven. 0 leaves it there."""
    rules_engine, _ = _preflight_rules_engine(rules_engine)
    carla = _carla()
    sim.watch_memory(MEMORY_LIMIT_GB)
    sim.STOP_AT_JUNCTION = True         # this harness lists stop points at the junction's edge (see sim.stop_location)
    rng = random.Random(seed)
    road_map = world.get_map()
    # The planner is shown 60 m of route and slows for its end, so the route runs 80 m past where the drive is
    # scored to end: the car arrives there driving, not creeping up to the end of its line.
    if course == "hazardous-city":
        from . import hazardous_city
        wps = hazardous_city.hazardous_route(road_map, variant=variant, length=length + 80.0)
    else:
        wps = choose_route(road_map, rng, length + 80.0)
    points = [wp.transform.location for wp in wps]
    progress = _RouteProgress([(p.x, p.y) for p in points])
    route = sim.Route(progress.route.points)
    # Keep the scorer, hazard placements and trace in the map's STEP-per-waypoint coordinate.
    # Tracking motion and sampling the planner path use the actual ground distances separately.
    route.along = np.arange(len(route.points)) * STEP
    finish = float(route.along[-1]) - 80.0
    staged, extras, ego, score, city = [], [], None, None, None
    city_contacts = None
    try:
        start = wps[0].transform
        bp = world.get_blueprint_library().find("vehicle.lincoln.mkz")
        bp.set_attribute("role_name", "hero")
        ego = world.spawn_actor(bp, carla.Transform(start.location + carla.Location(z=0.4), start.rotation))
        if course == "hazardous-city":
            from . import hazardous_city
            sites = hazardous_city.hazardous_sites(wps, variant=variant)
        else:
            sites = hazard_sites(wps, rng, hazards, kinds)
        for index, kind in sites:
            staged.append(Hazard(world, tm, wps, index, kind, random.Random(rng.random()), staged=staged, ego=ego.id))
        keep_clear = [(start.location.x, start.location.y, 25.0)] + [
            (h.wp.transform.location.x, h.wp.transform.location.y, 18.0) for h in staged]
        city = City(world, tm, rng, seed, rules_engine=rules_engine)
        extras, counts = city.populate(vehicles, walkers, keep_clear)
        for _ in range(15):                                 # let everything settle on its wheels
            world.tick()
        if make_reader is not None:
            reader = make_reader(world, ego, points)
        else:
            reader = CityReader(world, ego, points, readable=readable, hold=hold, eyes_reach=eyes_reach,
                                pass_v2=getattr(planner, "pass_v2", False) is True)
        if on_start is not None:                            # e.g. a recorder that mounts its own camera on the car
            on_start(dict(world=world, ego=ego, reader=reader, route=[(p.x, p.y, p.z) for p in points], staged=staged,
                          seed=seed, town=road_map.name.rsplit("/", 1)[-1]))
        if hasattr(planner, "reset"):
            planner.reset()
        follower = sim.Follower(drag_by_speed=True, near_in_bends=True, stop_where_planned=True, smooth=True)
        score = Score(world, ego, wps, route)
        anchored_reader = isinstance(reader, sim.SceneReader)
        if anchored_reader and record is not None:
            reader.record_world = True          # a recording also keeps the whole world near the car, for replay
        whole = sim.mirror(progress.route.points if anchored_reader else reader.route)
        reader_offset = reader.offset if anchored_reader else (0.0, 0.0)
        dt = world.get_settings().fixed_delta_seconds
        rows, trace, station, moved_at, outcome = [], [], 0.0, 0.0, "time limit"
        over = dict(agents=0, lights=0, lanes=0)
        limit_s = finish / 1.8 + 120.0
        start_snapshot = world.get_snapshot()
        began = start_snapshot.timestamp.elapsed_seconds
        city_contacts = DriveContacts(world, ego.id, start_snapshot.frame, dt)
        city_contacts.watch_cast(extras, start_snapshot)
        city_contacts.watch_cast((a for h in staged for a in h.actors), start_snapshot, staged=True)
        best = 0.0
        for tick in range(int(limit_s / dt)):
            snapshot = world.get_snapshot()
            now = snapshot.timestamp.elapsed_seconds - began
            city_contacts.sample(snapshot)
            if tick % 50 == 0 and committed_gb() > MEMORY_LIMIT_GB:
                raise MemoryError(f"the drive's process committed {committed_gb():.1f} GB at tick {tick}: stopped")
            pose, velocity = ego.get_transform(), ego.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
            x, y, yaw = pose.location.x, pose.location.y, pose.rotation.yaw
            ground_station = progress.step(x, y, speed, dt)
            station = float(np.interp(ground_station, progress.route.along, route.along))
            reader.path, route_origin, route_station = progress.planner_path(whole, x, y, yaw, reader_offset)
            raw = reader.raw()
            if anchored_reader:
                reader.route_station = max(0.0, route_station - route_origin)
                if record is not None or on_tick is not None:
                    raw = dict(raw, route_station_m=route_station)
            keep, reader.raw = reader.raw, (lambda: raw)
            try:
                sample = reader.sample()
            finally:
                reader.raw = keep
            if sample is None:
                outcome = "left the route"
                break
            over["agents"] += int(len(raw["actors"]) > len(sample["agent_mask"]))
            over["lights"] += int(len(raw["lights"]) > len(sample["control_mask"]))
            over["lanes"] += int(bool(np.all(sample["lane_mask"])))
            paths, confidence = planner.plan(sample)
            chosen = int(confidence.argmax())
            steer, throttle, brake = follower.control(paths[chosen], float(sample["ego"][0]))
            ego.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))
            busy = False
            for hazard in staged:
                hazard.ego_at = (pose.location.x, pose.location.y)
                hazard.step(now, station, speed, dt, ego.id)
                if hazard.missing_at is not None:
                    continue
                busy |= hazard.in_encounter
                if tow and hazard.kind in PASSING and hazard.passed is None and not hazard.towed and hazard.stopped_s >= tow:
                    hazard.towed = True
                    hazard.destroy()
            # A hazard can spawn or claim a vehicle this tick. Arm it before the next world tick.
            city_contacts.watch_cast((a for h in staged for a in h.actors), snapshot, staged=True)
            try:
                city.step(now, hero=ego, staged=staged)
            except KerbRecoveryError:
                outcome = "city safety fault"          # keep the last safe command and publish the partial record
                break
            flags = score.step(now, station, speed, raw, dt, busy)
            if on_tick is not None:
                at = next((h for h in staged if h.in_encounter and not h.towed), None)
                on_tick(dict(tick=tick, t=now, station=station, raw=raw, sample=sample, paths=paths, confidence=confidence,
                             chosen=chosen, control=(steer, throttle, brake), staged=staged, world=world, ego=ego,
                             reader=reader, speed=speed, limit_kmh=flags["limit"] * 3.6, hazard=at.kind if at else None,
                             collisions=len(score.contacts), red_lights=len(score.red_lights)))
            trace.append(dict(t=round(now, 2), s=round(station, 2), x=round(pose.location.x, 2), y=round(pose.location.y, 2),
                              yaw=round(pose.rotation.yaw, 2), v=round(speed, 3), steer=round(steer, 3),
                              throttle=round(throttle, 3), brake=round(brake, 3), chosen=chosen,
                              conf=round(float(confidence[chosen]), 3),
                              plan_m=round(float(np.hypot(*np.diff(np.vstack([[0, 0], paths[chosen]]), axis=0).T).sum()), 2),
                              **{k: (v if not isinstance(v, bool) else int(v)) for k, v in flags.items()},
                              busy=int(busy), agents=len(raw["actors"]), lights=len(raw["lights"])))
            if record is not None:
                rows.append(raw)
            if station > best + 2.0:
                best, moved_at = station, now
            if station >= finish - 10.0:
                outcome = "complete"
                break
            if now - moved_at > 150.0:
                # Standing behind a vehicle that itself stands, with no staged hazard there, is the Traffic
                # Manager's cars locked together, which no driver gets out of: told apart from stalling.
                cos, sin = math.cos(math.radians(pose.rotation.yaw)), math.sin(math.radians(pose.rotation.yaw))
                queue = any(0.0 < (row[1] - pose.location.x) * cos + (row[2] - pose.location.y) * sin < 16.0
                            and abs(-(row[1] - pose.location.x) * sin + (row[2] - pose.location.y) * cos) < 1.8
                            and row[0] in ("vehicle", "cyclist") and math.hypot(row[4], row[5]) < 0.3 for row in raw["actors"])
                outcome = "jammed in traffic" if queue and not busy else "stalled"
                break
            if score.offroad_ticks > 50:
                outcome = "off the road"
                break
            world.tick()
        ego.apply_control(carla.VehicleControl(brake=1.0))
        final_snapshot = world.get_snapshot()
        now = final_snapshot.timestamp.elapsed_seconds - began
        free_speed = float(np.median(score.free_speed)) if score.free_speed else 0.0
        staged_rows = [hazard.summary(now, free_speed or 6.0) for hazard in staged]
        accel = np.array(score.accel) if score.accel else np.zeros(1)
        moving = [row["v"] for row in trace if row["v"] > 0.3]
        completion = float(np.clip(station / finish, 0.0, 1.0))
        factor = 1.0
        own = [contact for contact in score.contacts if contact["moving"]]
        for contact in own:
            factor *= PENALTY.get(contact["kind"], PENALTY["object"])
        factor *= PENALTY["red_light"] ** len(score.red_lights)
        towed_count = sum(1 for row in staged_rows if row.get("towed"))
        factor *= PENALTY["towed"] ** towed_count
        for row in staged_rows:
            row["passed"] = row["passed"] and not row["towed"]
        passing = _scored_passing_hazards(staged_rows)
        steers_arr = np.array([row["steer"] for row in trace], dtype=np.float64)
        vs_arr = np.array([row["v"] for row in trace], dtype=np.float64)
        mov_mask = vs_arr > 1.5
        mov_min = max(float(mov_mask.sum()) * dt / 60.0, 1e-6)
        ds_arr = np.diff(steers_arr) if len(steers_arr) > 2 else np.zeros(0)
        steer_rev_pm = round(float(((ds_arr[1:] * ds_arr[:-1] < 0) & (np.abs(ds_arr[1:]) > 0.02) & mov_mask[2:]).sum()) / mov_min, 2) if len(ds_arr) > 1 else 0.0
        bystanders = [row for row in staged_rows if row["kind"] == "bystander" and row["reached"] and row["approach_mps"]]
        city_contact_summary = city_contacts.finish(final_snapshot, city.stats.get("kerb_retirements", ()))
        city_contact_summary["red_entries"] = list(city.red_entries)
        summary = dict(
            town=road_map.name.rsplit("/", 1)[-1], seed=seed, outcome=outcome, duration_s=round(now, 1),
            route_length_m=round(finish, 1), progress_m=round(station, 1),
            completion=round(completion, 3), driving_score=round(100 * completion * factor, 1),
            collisions=len(own), struck_while_standing=len(score.contacts) - len(own), contacts=score.contacts,
            city_contacts=city_contact_summary,
            red_light_violations=len(score.red_lights),
            red_lights=score.red_lights, right_turns_on_red=score.right_on_red, offroad_s=round(score.offroad_ticks * dt, 1),
            oncoming_lane_s=round(score.oncoming_ticks * dt, 1),
            mean_speed_kmh=round(3.6 * station / max(now, 1.0), 1),
            mean_moving_speed_kmh=round(3.6 * float(np.mean(moving)), 1) if moving else 0.0,
            top_speed_kmh=round(3.6 * max((row["v"] for row in trace), default=0.0), 1),
            open_road_speed_over_limit=round(float(np.median(score.free_ratio)), 3) if score.free_ratio else None,
            open_road_s=round(len(score.free_ratio) * dt, 1),
            corner_sideways_mps2=round(float(np.median(score.corners)), 2) if score.corners else None,
            standing_s=round(score.stand_ticks * dt, 1), standing_for_nothing_s=round(score.stand_free_ticks * dt, 1),
            hardest_braking_mps2=round(float(-np.percentile(accel, 0.2)), 2),      # the worst 0.2% aside: a contact is not braking
            hardest_pull_mps2=round(float(np.percentile(accel, 99.8)), 2),
            braking_over_3_s=round(float((accel < -3.0).sum() * dt), 1),
            hazards=staged_rows, hazards_passed=sum(row["passed"] for row in passing), hazards_to_pass=len(passing),
            towed_hazards=towed_count, steer_reversals_per_min=steer_rev_pm,
            hazard_lost_s=round(float(np.mean([row["lost_s"] for row in passing if "lost_s" in row])), 1) if any(
                "lost_s" in row for row in passing) else None,
            bystander_slowdown=round(float(np.mean([1 - row["slowest_mps"] / row["approach_mps"] for row in bystanders])), 2)
            if bystanders else None,
            traffic=counts, signals_on_route=len(score.signals), list_overflow_ticks=over, ticks=len(trace),
            city=dict(version=CITY_VERSION, rules=city.rules["name"], **city.stats),
            lights="readable by the car's cameras, held %.0f s" % hold if make_reader is None and readable else "all" if make_reader is None else "from the eyes",
            road_users="simulator list within the detector's box" if make_reader is None and eyes_reach else
            "simulator list" if make_reader is None else "from the eyes")
        if record is not None:
            record.parent.mkdir(parents=True, exist_ok=True)
            recorded_route = progress.route.points.tolist() if anchored_reader else reader.route
            first = dict(seed=seed, kind="roam", map=reader.map_name, dt=dt, offset=list(reader.offset), route=recorded_route,
                         scene=getattr(sim.scene, "VERSION", ""))
            if getattr(reader, "pass_v2", False) is True:
                first["pass_v2"] = True
            with gzip.open(record, "wt", encoding="utf8") as stream:
                for row in (first, *rows):
                    stream.write(json.dumps(row) + "\n")
        return summary, trace
    finally:
        if city_contacts is not None:
            city_contacts.close()
        if make_reader is not None and "reader" in locals() and hasattr(reader, "close"):
            reader.close()
        if score is not None:
            score.close()
        if city is not None:
            city.tear_down(staged, extras, ego)
        else:
            for hazard in staged:
                hazard.destroy()
            if ego is not None and ego.is_alive:
                ego.destroy()
            for _ in range(5):
                world.tick()


def line(summary):
    return (f"seed {summary['seed']:4d}: {summary['outcome']:14} {summary['progress_m']:6.0f} of {summary['route_length_m']:.0f} m "
            f"in {summary['duration_s']:5.0f} s, score {summary['driving_score']:5.1f}, contacts {summary['collisions']}, "
            f"red {summary['red_light_violations']} (+{len(summary.get('right_turns_on_red', []))} right on red), open road {summary['open_road_speed_over_limit']} of limit, "
            f"passed {summary['hazards_passed']}/{summary['hazards_to_pass']}, lost {summary['hazard_lost_s']} s")


def table(results):
    """Totals over a batch of drives, for comparing two drivers on the same seeds."""
    def mean(key):
        values = [r[key] for r in results if r.get(key) is not None]
        return round(float(np.mean(values)), 3) if values else None
    return dict(drives=len(results), completed=sum(r["outcome"] == "complete" for r in results),
                outcomes={o: sum(r["outcome"] == o for r in results) for o in sorted({r["outcome"] for r in results})},
                driving_score=mean("driving_score"), collisions=sum(r["collisions"] for r in results),
                struck_while_standing=sum(r.get("struck_while_standing", 0) for r in results),
                contact_kinds={k: sum(c["kind"] == k and c.get("moving", True) for r in results for c in r["contacts"])
                               for k in sorted({c["kind"] for r in results for c in r["contacts"] if c.get("moving", True)})},
                red_light_violations=sum(r["red_light_violations"] for r in results),
                right_turns_on_red=sum(len(r.get("right_turns_on_red", [])) for r in results), offroad_s=mean("offroad_s"),
                mean_speed_kmh=mean("mean_speed_kmh"), open_road_speed_over_limit=mean("open_road_speed_over_limit"),
                corner_sideways_mps2=mean("corner_sideways_mps2"), standing_for_nothing_s=mean("standing_for_nothing_s"),
                hazards_passed=sum(r["hazards_passed"] for r in results), hazards_to_pass=sum(r["hazards_to_pass"] for r in results),
                hazard_lost_s=mean("hazard_lost_s"), bystander_slowdown=mean("bystander_slowdown"),
                hardest_braking_mps2=mean("hardest_braking_mps2"), braking_over_3_s=mean("braking_over_3_s"))


def _preflight_rules_engine(rules_engine=None, rules=None):
    """Resolve the CLI override or preset before opening a simulator or accepting a cached result."""
    if rules_engine is None:
        rule_set = PRESETS[DEFAULT_PRESET] if rules is None else rules
        rules_engine = rule_set.get("rules_engine", "python")
    if rules_engine == "python":
        return rules_engine, None
    if rules_engine == "native":
        from . import city_native
        return rules_engine, city_native.load()
    raise ValueError(f"unknown city rules engine {rules_engine!r}")


def _read_summary(path, rules_engine):
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf8"))
    cached_engine = (summary.get("city") or {}).get("rules_engine", "python")
    if cached_engine != rules_engine:
        raise RuntimeError(f"{path} uses the {cached_engine} city rules engine. Choose a different --out folder "
                           f"for --rules-engine {rules_engine}.")
    return summary


def run(args):
    rules_engine, _ = _preflight_rules_engine(getattr(args, "rules_engine", None))
    from crosswalk import runtime
    from .runtime import Planner
    planner = Planner(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    make_reader = None
    if args.eyes:
        from ado.eyes import live

        def make_reader(world, ego, points):
            return live.Reader(world, ego, points, args.eyes, args.lamps, pass_v2=planner.pass_v2)
    quality = dict(quality="Low") if args.eyes else dict(physics_only=True)
    with runtime.simulator(args.port, map_name=args.town, with_manager=True, **quality) as (world, tm):
        if args.eyes:
            import carla
            world.set_weather(carla.WeatherParameters.ClearNoon)
        for seed in args.seeds:
            folder = args.out / f"{seed}"
            summary = _read_summary(folder / "summary.json", rules_engine)
            if summary is not None:
                results.append(summary)
                continue
            try:
                summary, trace = drive(world, tm, planner, seed, args.length, args.vehicles, args.walkers, args.hazards,
                                       readable=not args.all_lights, hold=args.light_hold, eyes_reach=not args.full_list,
                                       record=folder / "scenes.jsonl.gz" if args.record else None, tow=args.tow,
                                       make_reader=make_reader, rules_engine=rules_engine,
                                       course=getattr(args, "course", "roam"), variant=getattr(args, "variant", 0))
            except Exception as problem:
                print(f"seed {seed}: could not run ({type(problem).__name__}: {problem})"[:300], flush=True)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            with gzip.open(folder / "trace.jsonl.gz", "wt", encoding="utf8") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in trace)
            (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
            results.append(summary)
            print(line(summary), flush=True)
    return results


def _deal(args, todo):
    rules_engine, _ = _preflight_rules_engine(getattr(args, "rules_engine", None))
    ports = args.ports[:max(1, min(len(args.ports), len(todo)))]
    workers = []
    for index, port in enumerate(ports):
        seeds = todo[index::len(ports)]
        command = [sys.executable, "-m", "ado.brain.roam", "drive", "--model", str(args.model), "--town", args.town,
                   "--out", str(args.out), "--port", str(port), "--length", str(args.length), "--vehicles", str(args.vehicles),
                   "--walkers", str(args.walkers), "--hazards", str(args.hazards), "--light-hold", str(args.light_hold),
                   "--tow", str(args.tow), "--rules-engine", rules_engine,
                   "--seeds", *map(str, seeds)]
        command += ["--record"] if args.record else []
        command += ["--all-lights"] if args.all_lights else []
        command += ["--full-list"] if args.full_list else []
        command += ["--eyes", str(args.eyes)] if args.eyes else []
        command += ["--lamps", str(args.lamps)] if args.lamps else []
        if getattr(args, "course", "roam") != "roam":
            command += ["--course", str(args.course), "--variant", str(getattr(args, "variant", 0))]
        args.out.mkdir(parents=True, exist_ok=True)
        log = (args.out / f"worker-{port}.log").open("ab")
        workers.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(20)                                      # simulators started together fight over the disk
    for worker, log in workers:
        worker.wait()
        log.close()


def batch(args):
    """Several simulators side by side, the seeds dealt round them.

    A worker that dies (the memory watchdog stops one whose simulator client runs away) takes its remaining seeds
    with it, so seeds left without a result are dealt out again, twice at most."""
    rules_engine, _ = _preflight_rules_engine(getattr(args, "rules_engine", None))
    for attempt in range(3):
        left = [seed for seed in args.seeds if _read_summary(args.out / f"{seed}" / "summary.json", rules_engine) is None]
        if not left:
            break
        if attempt:
            print(f"round {attempt + 1}: seeds {left} have no result yet", flush=True)
            time.sleep(10)
        _deal(args, left)
    results = [summary for seed in args.seeds
               if (summary := _read_summary(args.out / f"{seed}" / "summary.json", rules_engine)) is not None]
    for summary in results:
        print(line(summary), flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("drive", "batch", "table"))
    parser.add_argument("--model", type=Path, help="brain.onnx exported by ado.brain.train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--port", type=int, default=PORTS[0])
    parser.add_argument("--ports", nargs="+", type=int, default=list(PORTS))
    parser.add_argument("--length", type=float, default=1800.0, help="route length in metres")
    parser.add_argument("--vehicles", type=int, default=35)
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--hazards", type=int, default=6)
    parser.add_argument("--course", choices=("roam", "hazardous-city"), default="roam")
    parser.add_argument("--variant", type=int, default=0, help="hazardous-city tour variant (0, 1, 2)")
    parser.add_argument("--rules-engine", choices=("python", "native"),
                        help="city traffic rules implementation (default: python)")
    parser.add_argument("--light-hold", type=float, default=2.0)
    parser.add_argument("--tow", type=float, default=60.0,
                        help="seconds the car may stand at a hazard before it is taken away and counted as not passed (0: never)")
    parser.add_argument("--all-lights", action="store_true", help="list every light, not only those a camera could read")
    parser.add_argument("--full-list", action="store_true", help="list every road user within 100 m, not only the detector's box")
    parser.add_argument("--record", action="store_true", help="also save what the planner saw on every tick")
    parser.add_argument("--eyes", type=Path, help="eyes.onnx: perceive with the car's sensors (starts a rendering simulator)")
    parser.add_argument("--lamps", type=Path, help="lamps.onnx for --eyes")
    args = parser.parse_args(argv)
    if args.command == "table":
        results = [json.loads(path.read_text(encoding="utf8")) for path in sorted(args.out.glob("*/summary.json"))]
    else:
        if args.model is None:
            parser.error("--model is required")
        results = batch(args) if args.command == "batch" else run(args)
    report = table(results)
    (args.out / "roam.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("ADO_ROAM " + json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
from pathlib import Path

import numpy as np

from . import sim

PORTS = (2568, 2608, 2648, 2728, 2768)     # 40 apart: each simulator also takes port+1, +2 and +20
STEP = 2.0                       # m between route points
HAZARDS = ("stalled", "double-parked", "cones", "slow-lead", "jaywalker", "bystander")
PASSING = ("stalled", "double-parked", "cones", "slow-lead")        # hazards the car should get past, not wait behind
RIGHT_TURN_DEG, RIGHT_ON_RED_STOP_WITHIN, RIGHT_ON_RED_PACE = 45.0, 15.0, 2.0   # deg, m before the line, m/s it must have slowed to
RED_PAST = 3.0                   # m the nose must be past a red light's stop point to count as running it
PENALTY = dict(pedestrian=0.5, vehicle=0.6, cyclist=0.6, object=0.65, red_light=0.7)      # as CARLA's leaderboard


MEMORY_LIMIT_GB = 6.0            # a drive whose process has committed more than this is stopped: one ran away to 85 GB


committed_gb = sim.committed_gb


def _carla():
    import carla
    return carla


def same_way(a, b):
    return a is not None and b is not None and a.lane_id * b.lane_id > 0


def choose_route(road_map, rng, length, start=None):
    """A seeded walk along the town's lanes: follows the lane, picks a branch at each junction. Returns waypoints."""
    spawns = sorted(road_map.get_spawn_points(), key=lambda p: (round(p.location.x, 1), round(p.location.y, 1)))
    for _ in range(200):
        wps = [road_map.get_waypoint((start or rng.choice(spawns)).location)]
        while (len(wps) - 1) * STEP < length:
            options = wps[-1].next(STEP)
            if not options:
                break
            wps.append(rng.choice(sorted(options, key=lambda w: (w.road_id, w.lane_id))))
        if start is None and any(wp.is_junction for wp in wps[:25]):
            continue                    # a spawn point just past a stop line leaves the car in the junction's mouth
        if (len(wps) - 1) * STEP >= length or start is not None:
            return wps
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

    def __init__(self, world, tm, wps, index, kind, rng, fixed=True):
        """fixed: the hazard as put right on 30 November 2026 (see the jaywalker, the cone taper and the slow
        vehicle); False stages it as before, for the world audit's legacy city."""
        carla = _carla()
        self.world, self.tm, self.kind, self.station, self.fixed = world, tm, kind, index * STEP, fixed
        self.wp, self.beside, self.actors, self.rng = wps[index], lane_beside(wps[index]), [], rng
        self.entered = self.passed = self.triggered = None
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
                actor = world.try_spawn_actor(bp, carla.Transform(at + carla.Location(z=1.0),
                                                                  carla.Rotation(yaw=pose.rotation.yaw - 90.0)))
                if actor is not None and off > self.wp.lane_width / 2 + 1.0:
                    self.actors.append(actor)
                    # Out across the car's lane to 4 m past it, as ever. Then on over to the far pavement (until
                    # 30 November 2026 the walker stopped there, in the road, for the rest of the drive, and the
                    # traffic behind stood or ran into it), or back to this kerb if the far side has none.
                    self.walked, self.cross = 0.0, off + self.wp.lane_width / 2 + 4.0
                    far = self._far_pavement() if fixed else None
                    there = None if far is None else (far.transform.location.x - at.x) * self.across[0] + (
                        far.transform.location.y - at.y) * self.across[1]
                    self.onward = (there + 0.6 - self.cross) if there is not None and there > self.cross else None
                    self.back = (self.cross if self.onward is None else 0.0) if fixed else 0.0
                elif actor is not None:
                    actor.destroy()
        self.ready = bool(self.actors)                      # the passing kinds become ready when they are set down
        self.wps, self.index, self.gone = wps, index, False

    def _slow_lead(self, now, station, ahead):
        """A slow delivery van on the route, already rolling when the car first has it in view: it is set down
        SLOW_SET_DOWN_M ahead of the car (out of sight), at SLOW_LEAD_KMH, told to follow the route's own turns,
        and the hazard's place moves on with it. It stops only for what the Traffic Manager stops for.

        Until 30 November 2026 it was set down standing 90 m ahead, in view, at 9 km/h, which the Traffic Manager
        never got the van moving at: the car came up on a parked van (fixed=False keeps that)."""
        carla = _carla()
        if self.triggered is None and ahead < 90.0:
            self.triggered, self.ready = now, False         # never a free spot out of sight: not staged on this drive
        if self.triggered is None and ahead < SLOW_SET_DOWN_M:
            pose = self.wp.transform                        # wait for its spot to be free of traffic
            busy = any(v.get_location().distance(pose.location) < 20.0 for v in self.world.get_actors().filter("vehicle.*"))
            actor = None if busy else self._spawn(self.world.get_blueprint_library(), ("vehicle.sprinter.mercedes",),
                                                  carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation))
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
            self.lead_top = max(getattr(self, "lead_top", 0.0), math.hypot(v.x, v.y))
            at = self.actors[0].get_location()       # the hazard is where the van is now, along the route
            window = self.wps[self.along:self.along + 60]
            if window:
                best = min(range(len(window)), key=lambda k: window[k].transform.location.distance(at))
                if window[best].transform.location.distance(at) < 4.0:
                    self.along += best
                    self.station = self.along * STEP

    def _far_pavement(self):
        """The pavement on the far side of the road from the car's lane, or None (a lane's left is its own left,
        so past the centre line the way on is the oncoming lanes' right)."""
        carla = _carla()
        lane = self.wp.get_left_lane()
        for _ in range(8):
            if lane is None:
                return None
            if lane.lane_type == carla.LaneType.Sidewalk:
                return lane
            lane = lane.get_right_lane() if lane.lane_id * self.wp.lane_id < 0 else lane.get_left_lane()
        return None

    def _clear(self, ego, station):
        """True when no vehicle is on the route between the car and a little past the spot: its lane ahead is empty."""
        line = [(w.transform.location.x, w.transform.location.y)
                for w in self.wps[int(station / STEP) + 4:self.index + 8]]
        for actor in self.world.get_actors().filter("vehicle.*"):
            at = actor.get_location()
            if actor.id != ego and any(math.hypot(at.x - x, at.y - y) < 3.2 for x, y in line):
                return False
        return True

    def _lead(self, ego, station):
        """The vehicle driving ahead of the car in its lane, 18 to 45 m on, on plain road with a lane beside it."""
        carla = _carla()
        line = [(w.transform.location.x, w.transform.location.y) for w in self.wps[int(station / STEP) + 9:int(station / STEP) + 23]]
        road_map = self.world.get_map()
        for x, y in line:
            for actor in self.world.get_actors().filter("vehicle.*"):
                at = actor.get_location()
                if actor.id == ego or math.hypot(at.x - x, at.y - y) > 2.0:
                    continue
                wp = road_map.get_waypoint(at)
                clear_of_junctions = not any(w.is_junction for step in (10.0, 20.0, 30.0) for w in wp.next(step)) and not wp.is_junction
                if clear_of_junctions and lane_beside(wp) in ("left", "right") and int(actor.attributes.get("number_of_wheels", 4)) == 4:
                    return actor
                return None
        return None

    def _set_down(self):
        carla = _carla()
        library, pose = self.world.get_blueprint_library(), self.wp.transform
        right = pose.get_right_vector()
        if self.kind in ("stalled", "double-parked"):
            names = ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.mini.cooper") if self.kind == "stalled" else (
                "vehicle.mercedes.sprinter", "vehicle.sprinter.mercedes", "vehicle.ford.ambulance", "vehicle.audi.a2")
            spot = carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation)
            if self.kind == "double-parked":
                spot.location += right * 1.35               # half out of the lane, against the kerb side
            actor = self._spawn(library, names, spot)
            if actor is not None:
                actor.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
        else:
            cone = next(iter(library.filter("static.prop.trafficcone01")), None) or next(iter(library.filter("static.prop.*cone*")))
            width = self.wp.lane_width
            # A taper across the lane from the kerb side to the open lane, so it leads traffic out the way it can go.
            lean = -1.0 if self.beside == "right" and self.fixed else 1.0
            for along, across in ((0.0, 0.45 * lean), (2.5, 0.0), (5.0, -0.45 * lean)):
                at = self.wp.next(along)[0].transform if along else pose
                spot = carla.Transform(at.location + at.get_right_vector() * (across * width) + carla.Location(z=0.2), at.rotation)
                actor = self.world.try_spawn_actor(cone, spot)
                if actor is not None:
                    self.actors.append(actor)

    def _spawn(self, library, names, spot):
        for name in names:
            found = library.filter(name)
            if len(found):
                actor = self.world.try_spawn_actor(found[0], spot)
                if actor is not None:
                    self.actors.append(actor)
                    return actor
        return None

    def step(self, now, station, speed, dt, ego=None):
        carla = _carla()
        ahead = self.station - station
        if self.kind in ("stalled", "double-parked", "cones"):
            # A car left standing in a lane jams the Traffic Manager's cars behind it for good. So the obstacle
            # is set down when the car is 60 to 110 m short of it and nothing drives between them, and is taken
            # away once the car is 60 m past.
            lead = self._lead(ego, station) if self.kind == "stalled" and self.triggered is None and ahead < 110.0 else None
            if lead is not None:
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
            elif self.triggered is None and 45.0 < ahead < 110.0 and self._clear(ego, station):
                self.triggered = now
                self._set_down()
                self.ready = bool(self.actors)
            elif self.triggered is None and ahead <= 45.0:
                self.triggered, self.ready = now, False     # never a clear moment: not staged on this drive
            if self.actors and ahead < -60.0:
                self.destroy()
        if self.kind == "slow-lead" and self.fixed:
            self._slow_lead(now, station, ahead)
        elif self.kind == "slow-lead" and self.triggered is None and ahead < 90.0 and not self._clear(ego, station):
            self.triggered, self.ready = now, False
        elif self.kind == "slow-lead" and self.triggered is None and ahead < 90.0:
            self.triggered = now                            # a slow vehicle sets off when the car is 90 m behind it
            self.ready = True
            library = self.world.get_blueprint_library()
            pose = self.wp.transform
            # (Until 30 November 2026 none of the names asked for here was in this simulator's library, so the slow
            # vehicle never appeared. The delivery van is the nearest road-legal one it has.)
            names = ("vehicle.carlamotors.carlacola", "vehicle.volkswagen.t2", "vehicle.audi.a2")
            actor = self._spawn(library, names + (("vehicle.sprinter.mercedes", "vehicle.nissan.patrol") if self.fixed else ()),
                                carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation))
            if actor is not None:
                actor.set_autopilot(True, self.tm.get_port())
                self.tm.auto_lane_change(actor, False)
                self.tm.set_desired_speed(actor, 9.0)
                self.tm.ignore_lights_percentage(actor, 0.0)
        if self.kind == "jaywalker" and self.actors:
            walker = self.actors[0]
            if self.triggered is None and 0.0 < ahead < max(speed, 2.5) * 4.5:
                self.triggered = now                        # steps out about four and a half seconds ahead of the car
            onward, back = getattr(self, "onward", None) or 0.0, getattr(self, "back", 0.0)
            if self.triggered is not None and self.walked < self.cross + onward:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(self.across[0], self.across[1], 0.0), 1.5, False))
                self.walked += 1.5 * dt
            elif self.triggered is not None and self.walked < self.cross + onward + back:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(-self.across[0], -self.across[1], 0.0), 1.5, False))
                self.walked += 1.5 * dt
            elif self.triggered is not None:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(), 0.0, False))
        if self.kind == "slow-lead" and self.actors:
            lead = self.actors[0].get_transform().location
            self.lead_station = lead
        if self.entered is None and ahead < 40.0 and self.ready:
            self.entered, self.approach = now, speed
        if self.entered is not None and self.passed is None:
            self.slowest = min(self.slowest, speed)
            standing = speed < 0.3
            if self.kind == "slow-lead" and self.fixed and self.actors and self.actors[0].is_alive:
                van = self.actors[0].get_velocity()
                standing &= math.hypot(van.x, van.y) > 1.0         # held up while the van itself rolls on
            self.stopped_s += dt if standing else 0.0
            if self.kind == "slow-lead" and self.actors:
                here = self.actors[0].get_transform()
                forward = here.get_forward_vector()
                ego = self.ego_at
                lead_ahead = (here.location.x - ego[0]) * forward.x + (here.location.y - ego[1]) * forward.y
                if lead_ahead < -8.0:
                    self.passed = now
            elif ahead < -12.0:
                self.passed = now
        for actor in self.actors:
            at = actor.get_transform().location
            self.closest = min(self.closest, math.hypot(at.x - self.ego_at[0], at.y - self.ego_at[1]))

    def summary(self, now, free_speed):
        took = None if self.entered is None else round((self.passed if self.passed is not None else now) - self.entered, 1)
        row = dict(kind=self.kind, station_m=round(self.station, 1), lane_beside=self.beside, placed=self.ready,
                   reached=self.entered is not None, passed=self.passed is not None, took_s=took,
                   closest_m=None if math.isinf(self.closest) else round(self.closest, 2),
                   slowest_mps=None if math.isinf(self.slowest) else round(self.slowest, 2),
                   approach_mps=None if self.approach is None else round(self.approach, 2),
                   stopped_s=round(self.stopped_s, 1), towed=self.towed, broke_down=self.broke_down,
                   entered_s=None if self.entered is None else round(self.entered, 1),
                   passed_s=None if self.passed is None else round(self.passed, 1))
        if self.kind == "slow-lead" and self.fixed:
            row["lead_top_kmh"] = round(3.6 * getattr(self, "lead_top", 0.0), 1)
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
# the same number and mix of road users and puts right what made them crash. See world_audit for the numbers.
WIDEST_VEHICLE_M = 2.6          # the widest road-legal vehicle in the United States, mirrors aside
# Measured in this simulator (Town10HD, CARLA 1.0): the three models wider than that. A 3.16 m bus in a 3.5 m lane
# has 0.17 m to spare on each side.
TOO_WIDE = {"vehicle.fuso.mitsubishi": 3.16, "vehicle.carlacola.actors": 2.91, "vehicle.firetruck.actors": 2.90}
# How often each kind of vehicle is drawn, by the blueprint's base_type: mostly cars, some vans and larger vehicles,
# some motorcycles and bicycles, roughly a downtown street's mix.
MIX = dict(car=1.0, van=1.5, truck=0.8, bus=0.8, motorcycle=0.35, bicycle=0.25)
LEGACY = dict(name="legacy", fleet="all", follow_m=2.0, speed_spread=(-15.0, 20.0), cross_factor=0.05,
              auto_lane_change=None, wide_turns=None, walkers_on_pavement=False, keep_walking=False,
              yield_to_walkers=False, walkers_look=False, merge_at_closures=False, clear_parked=False, curve_speed=False)
# The Traffic Manager's own lane changes are off: they check too little before they swing over. Over the audits they
# were the cause of most traffic-on-traffic contacts left (round 2, seeds 1-6, 1 h each: 1 contact with them on,
# 0 with them off, at the same gridlock and 0.5 km/h less mean speed). Merges out of a closed lane are still made.
CITY = dict(name="city", fleet="city", follow_m=2.5, speed_spread=(-10.0, 15.0), cross_factor=0.0,
            auto_lane_change=False, wide_turns=None, walkers_on_pavement=True, keep_walking=True,
            yield_to_walkers=True, walkers_look=True, merge_at_closures=True, clear_parked=True, curve_speed=True,
            keep_clear=True, steady_bikes=False, gap_acceptance=True, right_bikes=True)
# The same city with the Traffic Manager's own lane changes off (merges at a closure are still made): for the
# audit to weigh, since its lane changes check too little before they swing over.
CALM = dict(CITY, name="city-calm", auto_lane_change=False)      # the default since round 2; kept by name
LANE_CHANGES = dict(CITY, name="city-lane-changes", auto_lane_change=None)      # the Traffic Manager's own lane changes on
# The city with some of the simulator's oversize lorries and bus (2.9-3.2 m wide) back in, at a small share and a
# slower pace, for the owner to weigh against the plain city: see the world audit for what they cost.
LARGE = dict(CITY, name="city-large", oversize=0.4)
OVERSIZE_PACE = 20.0            # % under the limit at least, for an oversize vehicle
# The simulator's motorcycles and bicycles fall over: the round 2 audit found stalled jam-heads lying at 80-90 degrees
# of roll with the Traffic Manager still giving throttle, and nearly all contacts with the road surface were theirs.
# Their centre of mass is set this much lower, so a hard stop or a kerb no longer tips them.
BIKE_BALLAST_M = 0.6            # alone in town with hard stops every 15 s: 1 of 7 fell without; 0 of 7 at 0.3 or 0.6
# Off by default since 30 November 2026: in traffic (audit, seeds 1-6, 1 h in all) the ballasted bikes no longer fell
# (0 against 6) but stood upright and braked in junctions for up to 3 minutes at the head of a jam, and gridlock
# more than doubled (44 vehicles against 19). A fallen bike is cleared by the Traffic Manager after 90 s.
BALLAST = dict(CITY, name="city-bike-ballast", steady_bikes=True)
NO_BALLAST = dict(CITY, name="city-no-ballast", steady_bikes=False)       # the default; the name the audit used
PRESETS = dict(legacy=LEGACY, city=CITY, **{"city-calm": CALM, "city-large": LARGE, "city-lane-changes": LANE_CHANGES,
                                            "city-no-ballast": NO_BALLAST, "city-bike-ballast": BALLAST})
DEFAULT_PRESET = "city"
CITY_VERSION = "2026-11-30 p"   # changes with the city's behaviour; the world audit records it
YIELD_DECEL = 3.5               # m/s^2 a driver slowing for a pedestrian plans on: firm, not an emergency stop
YIELD_SHORT_M = 2.5             # stops this far short of the pedestrian
GUARD_DECEL, GUARD_GAP, GUARD_SIDE = 3.0, 3.0, 0.35     # m/s^2, m short, m beside the path: room kept to what stands
MERGE_ROOM_M = 8.0              # a forced merge needs this much clear road ahead in the vehicle's own lane
PASS_CLOSE = 2.0                # m/s past someone standing near the edge of the vehicle's path
SIDE_ROOM = 1.0                 # m a vehicle keeps between its side and a pedestrian it passes
YIELD_WIDTH = 0.9               # m: half-width a vehicle yields with at least (a motorcycle sways, a rider's knees)
ROAD_STAND_S = 8.0              # a walker standing this long in the carriageway walks off it
WALK_OFF_CHECK_S = 10.0         # a walker sent off the road that has not moved in this long was refused
WALK_OFF_TRIES = 40             # places on the walkable mesh drawn to find the nearest bit of pavement
STUCK_WALKER_S = 20.0           # a walker who has not moved a metre in this long is given somewhere else to go
WAVED_ON_S = 6.0                # a pedestrian who has stood this long at the edge of a car's path lets it creep by
PAUSE_MAX_S, PAUSE_GRACE_S = 8.0, 10.0      # a walker waits at the kerb this long at most, then may go for a while
GAP_S = 4.0                     # s: a vehicle setting off leaves this much time before anything on the move reaches it
GAP_SLOW, GAP_MOVING = 2.0, 2.0  # m/s: below this a vehicle is setting off; above this one is coming
GAP_REACH_M, GAP_AHEAD_M, GAP_SIDE = 70.0, 15.0, 0.8
GAP_ACROSS_DEG = 30.0           # a part of a vehicle in another lane running this far from its heading: across it
GAP_INSIDE_M = 0.3              # m: a part of a vehicle counts as in a lane only this far inside its edge
GAP_OUTLINE_M = 1.0             # m between the points a vehicle's outline is sampled at
GAP_OWN_LANE_M = 1.5            # m to one side: a vehicle behind within this is in the standing one's own lane
GAP_SAME_WAY_DEG = 30.0         # a vehicle heading within this of the standing one's way is followed, not given way to
TURN_S = 10.0                   # a vehicle that has waited this long for pedestrians gets its turn at the crossing
NUDGE_S = 10.0                  # a car stood this long for a pedestrian who does not move: the pedestrian is sent on
# Through a bend no faster than this sideways pull. The Traffic Manager takes junction turns at up to 8 m/s and
# runs wide out of them: a lone car on Town10HD strayed over its lane line on 24% of samples (a Tesla), 8% (the
# Lincoln); 30% slower, 5% and 2%. Run wide, cars side-swipe the oncoming lane and clip the map's parked cars.
CURVE_PULL = 2.0                # m/s^2: an ordinary city turn
CURVE_DECEL = 2.5               # m/s^2 to slow for a bend ahead
CLOSURE_REACH_M = 60.0          # how far before a lane closure drivers in that lane start to merge out
# A lane change takes room: begun closer than this to the obstruction, the car clips it on the way out, so a driver
# who could not merge sooner waits this far back (the soak audit saw 1.5 m/s scrapes when cars waited 4 m short).
CLOSURE_MERGE_M, CLOSURE_WAIT_M = 7.0, 9.0
PARKED_INTRUSION_M = 0.15       # a parked car of the map's own standing this far into a driving lane is taken away,
PARKED_MOUTH_M, PARKED_NEAR_M = 6.0, 0.6        # and one within 6 m (20 ft) of a junction, nearer 0.6 m to its lane
HIDDEN_PARKED = set()           # ids of the map's parked vehicles taken away in this process (CityReader leaves them out)


def parked_in_lane(world, depth=PARKED_INTRUSION_M, mouth=PARKED_MOUTH_M, near=PARKED_NEAR_M):
    """The map's own parked vehicles that are in the way, as {id: why}: standing more than `depth` into a driving
    lane, or within `mouth` of a junction and nearer than `near` to a lane's edge.

    The Traffic Manager cannot see them. Town10HD parks a 10 m bus 0.42 m into a lane, which traffic struck 13 times
    in 40 audited minutes, and cars right at junction mouths, where turning traffic clips them (one at (-26, 31)
    five times in ten minutes). Parking that close to a junction is unlawful in the United States anyway."""
    carla = _carla()
    road_map, found = world.get_map(), {}
    for name in ("Car", "Truck", "Bus", "Motorcycle", "Bicycle"):
        label = getattr(carla.CityObjectLabel, name, None)
        for thing in (world.get_environment_objects(label) if label is not None else ()):
            box = thing.bounding_box
            if box.extent.x < 0.3:
                continue
            cos, sin = _yaw_vectors(box.rotation.yaw)
            worst, gap, junction = 0.0, float("inf"), False
            for fx in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for fy in (-1.0, 1.0):
                    dx, dy = fx * box.extent.x, fy * box.extent.y
                    at = carla.Location(box.location.x + dx * cos - dy * sin, box.location.y + dx * sin + dy * cos, box.location.z)
                    wp = road_map.get_waypoint(at, project_to_road=True, lane_type=carla.LaneType.Driving)
                    if wp is None:
                        continue
                    right, centre = wp.transform.get_right_vector(), wp.transform.location
                    off = abs((at.x - centre.x) * right.x + (at.y - centre.y) * right.y)
                    if math.hypot(at.x - centre.x, at.y - centre.y) > wp.lane_width + 2.0:
                        continue                    # the nearest lane is not beside it
                    worst = max(worst, wp.lane_width / 2 - off)
                    gap = min(gap, off - wp.lane_width / 2)
                    junction |= wp.is_junction or any(w.is_junction for d in (2.0, 4.0, mouth) for w in wp.next(d) + wp.previous(d))
            if worst > depth:
                found[thing.id] = f"{worst:.2f} m into a lane"
            elif junction and gap < near:
                found[thing.id] = f"{gap:.2f} m from a lane at a junction"
    return found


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


def beside_of(closure, back):
    """True when the closure's open lane runs beside the closed one at this distance before the obstruction."""
    line = closure["open"]
    return line is not None and len(line) and float(np.abs(line[:, 2] - back).min()) <= 2.0


class City:
    """The Traffic Manager's vehicles and the walkers, placed and then minded tick by tick.

    The Traffic Manager drives well in a lane but has blind spots: it brakes for a pedestrian only once the
    pedestrian is inside the box it sweeps straight ahead, so a car turning across a crossing finds the people on
    it too late; and it cannot see props, so it drives into cones. `step` covers those as a driver would: it slows
    a vehicle whose path a pedestrian is on or about to step onto, holds a pedestrian at the kerb when a vehicle is
    too near to stop, and merges vehicles out of a closed lane when the lane beside has room. It does this only
    through the Traffic Manager's own speed and lane-change commands, never by moving anything.

    The car under test (`hero`) is never commanded unless `command_hero` is set (the world audit's stand-in)."""

    def __init__(self, world, tm, rng, seed, rules=None):
        self.world, self.tm, self.rng, self.seed = world, tm, rng, seed
        self.rules = dict(PRESETS[DEFAULT_PRESET] if rules is None else rules)
        self.map = world.get_map()
        self.vehicles, self.walkers, self.brains, self.pairs = [], [], [], []
        self.pace, self.held, self.last_cmd, self.merging = {}, {}, {}, {}
        self.goal, self.paused, self.trail, self.still = {}, {}, {}, {}
        self.why = {}                   # vehicle id -> what it was last slowed or held for
        self.released, self.waiting, self.waited = {}, {}, {}
        self.closures = {}
        self.stats = dict(yield_ticks=0, walker_holds=0, merges=0, closure_holds=0, retargets=0)
        self.crossings = crossing_polygons(self.map)
        self.dt = world.get_settings().fixed_delta_seconds or 0.1
        self._paths, self._guarded, self._giving_way, self.sent_off, self.on_road_since = {}, {}, {}, {}, {}
        self._junction_entry, self.nudged, self.refused = {}, {}, set()
        self._lane_now, self._junction_lanes, self._out_now = {}, {}, set()
        self.walker_of, self.gone = {}, {}         # walker id -> actor; walker id -> when it was found gone
        self.fixed_kmh, self._waiting_gap, self._fallen = {}, {}, {}
        self._tick, self.now = 0, 0.0

    # -- placing ---------------------------------------------------------------------------------------------
    def _fleet(self, library):
        models = sorted(library.filter("vehicle.*"), key=lambda bp: bp.id)
        if self.rules["fleet"] == "all":
            return models, None
        kept, weights = [], []
        for bp in models:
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
        if rules.get("clear_parked"):
            if not HIDDEN_PARKED:
                HIDDEN_PARKED.update(parked_in_lane(world))
            if HIDDEN_PARKED:
                world.enable_environment_objects(list(HIDDEN_PARKED), False)
        elif HIDDEN_PARKED:                         # a legacy city after a fixed one in the same simulator
            world.enable_environment_objects(list(HIDDEN_PARKED), True)
            HIDDEN_PARKED.clear()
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
            if rules.get("steady_bikes") and bp.has_attribute("number_of_wheels") and bp.get_attribute("number_of_wheels").as_int() == 2:
                physics = actor.get_physics_control()             # see BIKE_BALLAST_M
                low = physics.center_of_mass
                physics.center_of_mass = carla.Vector3D(low.x, low.y, low.z - BIKE_BALLAST_M)
                actor.apply_physics_control(physics)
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
            controllers.append((actor, brain, rng.uniform(1.0, 1.8)))
            people += 1
        world.tick()
        for walker, brain, pace in controllers:
            self.walker_of[walker.id] = walker
            self.pairs.append((brain, walker))
            brain.start()
            target = self._pavement_point() if rules["walkers_on_pavement"] else world.get_random_location_from_navigation()
            if target is not None:
                brain.go_to_location(target)
                self.goal[walker.id] = (brain, target, pace)
            brain.set_max_speed(pace)
            spawned.append(brain)
            self.brains.append(brain)
        return spawned, dict(vehicles=cars, walkers=people)

    # -- minding ---------------------------------------------------------------------------------------------
    def step(self, now, hero=None, staged=(), command_hero=False):
        """Once per tick, after the hazards have moved: slow, hold and merge as drivers and walkers would.

        An actor can go between ticks (the Traffic Manager removes a vehicle that has stood blocked for 90 s), so a
        command to one that is gone is let pass and counted in stats["lost_commands"] rather than ending the drive."""
        try:
            self._step(now, hero, staged, command_hero)
        except (RuntimeError, IndexError):
            self.stats["lost_commands"] = self.stats.get("lost_commands", 0) + 1

    def _step(self, now, hero, staged, command_hero):
        rules = self.rules
        self._tick += 1
        self.now = now
        self._paths = {}
        self._hero = None if hero is None else hero.id
        if not any(rules.get(k) for k in ("yield_to_walkers", "walkers_look", "merge_at_closures", "keep_walking", "curve_speed",
                                          "keep_clear", "gap_acceptance", "right_bikes")):
            return
        staged_ids = {actor.id for hazard in staged for actor in hazard.actors}
        fleet = [v for v in self.vehicles if v.is_alive and v.id not in staged_ids]
        if hero is not None and command_hero:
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
        everyone = fleet + sorted((v for v in self.world.get_actors().filter("vehicle.*") if v.id not in mine),
                                  key=lambda v: v.id)
        cars = []
        for v in everyone:
            tf, vel = v.get_transform(), v.get_velocity()
            cars.append((v, tf.location.x, tf.location.y, tf.rotation.yaw, math.hypot(vel.x, vel.y),
                         v.bounding_box.extent.x, v.bounding_box.extent.y))
        commanded = {row[0].id for row in cars if row[0] in fleet}
        want = {}
        self._forget_gone(now)
        people = self._people(staged)
        if rules["yield_to_walkers"] and people:
            self._yield(cars, commanded, people, want)
        if rules["walkers_look"] and people:
            self._look(cars, people, now)
        if rules["merge_at_closures"]:
            self._closures(cars, commanded, staged, want, now)
        if rules.get("curve_speed"):
            self._bends(cars, commanded, want)
        if rules.get("keep_clear"):
            self._guard(cars, commanded, staged, want)
        self._out_now = set()
        if rules.get("gap_acceptance"):
            self._junction_entries(cars, commanded)
            self._gaps(cars, commanded, want)
        if rules.get("right_bikes") and self._tick % 10 == 0:
            self._right_bikes(now)
        self._nudge(cars, commanded, want, now)
        for v, *_ in cars:
            if v.id not in commanded:
                continue
            target = want.get(v.id)
            if target is not None:
                last = self.last_cmd.get(v.id)
                if last is None or abs(last - target) > 0.25:
                    self.tm.set_desired_speed(v, 3.6 * target)
                    self.last_cmd[v.id] = target
                self.held[v.id] = self._tick
            elif v.id in self.held and (self._tick - self.held[v.id] > 5 or (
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

    def _guard(self, cars, commanded, staged, want):
        """No vehicle drives into anything standing or slower on its path: the car under test wherever it stands
        (centred, angled, half over a line), a staged car or van, a cone, another vehicle. The Traffic Manager's own
        following misses some of these (it crept into a car standing centred in its lane at 2 m/s, seed 9 of the
        planner's city drives), so each vehicle is held to a speed from which it can stop GUARD_GAP short.
        Vehicles crossing its path on the move are left to the Traffic Manager's junction rules."""
        if self._tick % 2 == 0:                     # every other tick (0.2 s); the last answer holds between
            for vid, (target, why) in self._guarded.items():
                if vid in commanded and target < want.get(vid, float("inf")):
                    want[vid], self.why[vid] = target, why
            return
        things = list(cars)
        for hazard in staged:
            for a in hazard.actors:
                if a.is_alive and a.type_id.startswith("static.prop."):
                    at = a.get_transform()
                    things.append((a, at.location.x, at.location.y, at.rotation.yaw, 0.0, 0.3, 0.3))
        where = np.array([[t[1], t[2]] for t in things])
        self._guarded = {}
        for v, x, y, yaw, speed, half_len, half_wide in cars:
            if v.id not in commanded:
                continue
            reach = half_len + speed ** 2 / (2 * GUARD_DECEL) + speed + 12.0
            cos, sin = _yaw_vectors(yaw)
            dx, dy = where[:, 0] - x, where[:, 1] - y
            ahead, side = dx * cos + dy * sin, -dx * sin + dy * cos
            near = np.flatnonzero((ahead > -6.0) & (ahead < reach + 6.0) & (np.abs(side) < 9.0))
            near = [i for i in near if things[i][0].id != v.id]
            if not near:
                continue
            corners, owners = [], []
            for i in near:
                o, ox, oy, oyaw, ospeed, ohl, ohw = things[i]
                if ospeed > 0.5 and abs((oyaw - yaw + 180.0) % 360.0 - 180.0) > 60.0 and o.id != self._hero:
                    continue                    # crossing traffic on the move: the Traffic Manager's junction rules
                    # (but never the car under test, which the Traffic Manager does not let go first: seed 11)
                ocos, osin = _yaw_vectors(oyaw)
                for fx in (-1.0, 0.0, 1.0):
                    for fy in (-1.0, 1.0):
                        corners.append((ox + fx * ohl * ocos - fy * ohw * osin, oy + fx * ohl * osin + fy * ohw * ocos))
                        owners.append(i)
            if not corners:
                continue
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
                self._gave_way(v.id, best[1], speed)
                self._guarded[v.id] = best
                if best[0] < want.get(v.id, float("inf")):
                    want[v.id], self.why[v.id] = best
                self.stats["guard_ticks"] = self.stats.get("guard_ticks", 0) + 1

    def _gaps(self, cars, commanded, want):
        """A vehicle standing or at walking pace does not set off across or into the path of a vehicle that would
        reach the conflict within GAP_S, as a driver pulling out looks first, whatever the lights say. The coming
        vehicle is judged by where it is and where it is heading now. Only vehicles on the move count, so a car
        standing still holds no one by this rule, and nothing already moving at speed is slowed by it.
        (Seed 11 of the planner's drives: a van City had held inside a junction was let go with the car under test
        22 m away at 7.3 m/s, turned right across its lane, and was struck in the side. A police car did the same
        at the same place in another run.)"""
        carla = _carla()
        movers = [row for row in cars if row[4] > GAP_MOVING]
        if not movers:
            return
        where = np.array([[row[1], row[2]] for row in movers])
        for v, x, y, yaw, speed, half_len, half_wide in cars:
            if v.id not in commanded or speed >= GAP_SLOW:
                continue
            if v.is_at_traffic_light() and v.get_traffic_light_state() == carla.TrafficLightState.Red:
                continue                            # held by its light anyway
            near = np.flatnonzero(np.hypot(where[:, 0] - x, where[:, 1] - y) < GAP_REACH_M)
            if not len(near):
                continue
            if want.get(v.id, float("inf")) <= 0.0:
                continue                            # already held, for a pedestrian or by the guard: keep its reason
            velocities = {movers[i][0].id: movers[i][0].get_velocity() for i in near}
            path = self._path(v, x, y, yaw, half_len + GAP_AHEAD_M)
            coming = None
            for i in near:
                o, ox, oy, oyaw, ospeed, ohl, ohw = movers[i]
                if o.id == v.id or self._same_stream(v, x, y, yaw, o, ox, oy, oyaw):
                    continue                        # a leader pulling away, or one behind in its own lane
                vel = velocities[o.id]
                if self._reaches(path, half_len, half_wide, ox, oy, vel.x, vel.y, ohw) is not None:
                    coming = o
                    break
            if coming is None and not self.why.get(v.id, "").startswith("waiting for a gap"):
                continue
            out = self._out(v, x, y, yaw, half_len, half_wide, [(movers[i], velocities[movers[i][0].id]) for i in near])
            if out:
                self._out_now.add(v.id)
                if coming is not None:
                    key = "gap_out_not_held_" + out
                    self.stats[key] = self.stats.get(key, 0) + 1
                continue                            # already out: it finishes and clears, it is never parked there
            if coming is not None:
                want[v.id] = 0.0
                self.why[v.id] = f"waiting for a gap ({coming.type_id})"
                last = self._waiting_gap.get(v.id)
                if last is None or self.now - last > 2.0:
                    key = "waited_for_gap_to_car" if coming.id == self._hero else "waited_for_gap"
                    self.stats[key] = self.stats.get(key, 0) + 1
                self._waiting_gap[v.id] = self.now

    @staticmethod
    def _following(x, y, yaw, ox, oy, oyaw):
        """True when a vehicle on the move going the same way is plain following: ahead (pulling away) or behind
        in the standing vehicle's own lane. One coming up beside, in the lane the standing vehicle would pull out
        into, is not (seed 4: a police car City had held in a side lane pulled out at a shallow angle 13 m ahead
        of the car under test, coming up at 7.6 m/s, and the car ran into it)."""
        if abs((oyaw - yaw + 180.0) % 360.0 - 180.0) >= GAP_SAME_WAY_DEG:
            return False
        cos, sin = _yaw_vectors(yaw)
        ahead, side = (ox - x) * cos + (oy - y) * sin, -(ox - x) * sin + (oy - y) * cos
        return ahead > 0.0 or abs(side) < GAP_OWN_LANE_M

    def _same_stream(self, v, x, y, yaw, o, ox, oy, oyaw):
        """True when a vehicle on the move is in the standing vehicle's own stream: a leader pulling away, or one
        behind it in its lane (_following), or one coming along the lane the standing vehicle is in, or came into
        the junction from, behind it. The lane is read from the map, not from the standing vehicle's heading, so one
        behind a vehicle that has angled towards its turn is still known for a follower. Such a vehicle neither
        holds it nor makes it count as out."""
        if self._following(x, y, yaw, ox, oy, oyaw):
            return True
        mine = self._junction_entry.get(v.id)
        if mine is None:
            return False
        theirs = self._lane_at(ox, oy, project=True)
        if theirs is None or theirs.is_junction or (theirs.road_id, theirs.lane_id) != mine:
            return False
        lane_yaw = theirs.transform.rotation.yaw
        if abs((oyaw - lane_yaw + 180.0) % 360.0 - 180.0) >= GAP_SAME_WAY_DEG:
            return False
        cos, sin = _yaw_vectors(lane_yaw)
        return (x - ox) * cos + (y - oy) * sin > 0.0          # the standing vehicle is further along the lane

    def _out(self, v, x, y, yaw, half_len, half_wide, movers):
        """Whether a vehicle that is standing or setting off has already entered, so the gap rule must leave it to
        finish and clear: "strip" when a part of its body that is outside its own lanes lies in the way of a vehicle
        on the move that is not in its own stream (any such vehicle, not only one it would wait for; a vehicle wholly
        inside its own lanes is never out by this, whatever is pointed at it), "lane" when part of its body is inside a
        lane that is not its own and runs another way, "" when it is still in its own lane's run and can be held.
        How far it has rolled or turned does not count: a van standing a few metres into a junction in its own lane
        is held, an unprotected left waiting in its own pocket is held, and once its nose is in the opposing lane
        it is not. (Round 5's replays: a mini at 46 degrees across the lane of the car under test, a van at 64
        degrees in front of it and a saloon at 90 degrees in the middle of a junction were all held there by this
        rule, because the "already out" test was made only against the vehicle being waited for.)"""
        points, inside_own, across = self._lanes_under(v, x, y, yaw, half_len, half_wide)
        if across:
            return "lane"
        sticking_out = points[~inside_own]
        if not len(sticking_out):
            return ""                               # wholly inside its own lanes: whatever is pointed at it, not out
        for (o, ox, oy, oyaw, ospeed, ohl, ohw), vel in movers:
            if o.id == v.id or self._same_stream(v, x, y, yaw, o, ox, oy, oyaw):
                continue                            # one coming up behind in its own lane is no sign it has entered
            if self._sweeps(sticking_out, ox, oy, vel.x, vel.y, ohw):
                return "strip"
        return ""

    def _lanes_under(self, v, x, y, yaw, half_len, half_wide):
        """The vehicle's outline (sampled every GAP_OUTLINE_M, so a long vehicle or a narrow lane is not missed
        between corners), which of its points lie inside one of its own lanes, and whether any lies well inside
        (GAP_INSIDE_M from the edge) a driving lane that is not its own and runs more than GAP_ACROSS_DEG from its
        heading. Its own lanes: the lane it is in, or came into the junction from, every way through the junction
        from that lane, and where those come out. Inside a junction the lanes overlap and the map names only one of
        them at a point, so there the junction's lanes are walked one by one. (Only a part outside its own lanes can
        be in another's way: a vehicle exiting a turn at 15 degrees, its 4 s strip drawn straight on, clipped cars
        queued squarely in their own lane in round 5's replays.)"""
        points = _outline(x, y, yaw, half_len, half_wide)
        inside_own = np.zeros(len(points), dtype=bool)
        base = self._junction_entry.get(v.id)
        here = self._lane_now.get(v.id)
        own_keys = {base} if base is not None else set()
        if here is not None and not here.is_junction:
            own_keys.add((here.road_id, here.lane_id))
        checked = {}

        def own_of(lanes):
            own = checked.get(id(lanes))
            if own is None:
                if base is not None:
                    own = np.array([base in entries for entries in lanes["entries"]])
                else:                               # put down inside the junction: the ways under it that run its way
                    d = np.hypot(lanes["xy"][:, 0] - x, lanes["xy"][:, 1] - y)
                    turn = np.abs((lanes["yaw"] - yaw + 180.0) % 360.0 - 180.0)
                    own = np.zeros(len(lanes["keys"]), dtype=bool)
                    own[np.unique(lanes["lane"][(d < lanes["half"]) & (turn < GAP_ACROSS_DEG)])] = True
                checked[id(lanes)] = own
                for i in np.flatnonzero(own):
                    own_keys.add(lanes["keys"][i])
                    own_keys.update(lanes["exits"][i])
            return own

        if here is not None and here.is_junction:
            lanes = self._junction_paths(here)
            if lanes is not None:
                own_of(lanes)                       # where its own ways come out is its own before any point is read
        for k, (px, py) in enumerate(points):
            wp = self._lane_at(px, py)
            if wp is None:
                continue
            if wp.is_junction:
                lanes = self._junction_paths(wp)
                if lanes is None:
                    continue
                own = own_of(lanes)
                d = np.hypot(lanes["xy"][:, 0] - px, lanes["xy"][:, 1] - py)
                mine = own[lanes["lane"]]
                inside_own[k] = bool(np.any((d < lanes["half"]) & mine))
                turn = np.abs((lanes["yaw"] - yaw + 180.0) % 360.0 - 180.0)
                if np.any((d < lanes["half"] - GAP_INSIDE_M) & (turn > GAP_ACROSS_DEG) & ~mine):
                    return points, inside_own, True
                continue
            if (wp.road_id, wp.lane_id) in own_keys:
                inside_own[k] = True
                continue
            at = wp.transform.location
            if math.hypot(px - at.x, py - at.y) > 0.5 * wp.lane_width - GAP_INSIDE_M:
                continue                            # only just over its edge
            if abs((wp.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0) > GAP_ACROSS_DEG:
                return points, inside_own, True
        return points, inside_own, False

    def _lane_at(self, x, y, project=False):
        carla = _carla()
        return self.map.get_waypoint(carla.Location(x, y, 0.0), project_to_road=project, lane_type=carla.LaneType.Driving)

    def _junction_paths(self, wp):
        """A junction's lanes, each walked every metre: points, headings, half widths, and for each lane the lanes
        it comes from and goes on to. Read from the map once per junction."""
        known = self._junction_lanes.get(wp.junction_id)
        if known is not None or wp.junction_id in self._junction_lanes:
            return known
        carla = _carla()
        xy, yaws, half, which, keys, entries, exits = [], [], [], [], [], [], []
        try:
            pairs = wp.get_junction().get_waypoints(carla.LaneType.Driving)
        except RuntimeError:
            pairs = []
        for start, end in pairs:
            walk = [start] + list(start.next_until_lane_end(1.0))
            for w in walk:
                at = w.transform.location
                xy.append((at.x, at.y))
                yaws.append(w.transform.rotation.yaw)
                half.append(0.5 * w.lane_width)
                which.append(len(keys))
            keys.append((start.road_id, start.lane_id))
            entries.append({(p.road_id, p.lane_id) for p in start.previous(1.0)})
            exits.append({(n.road_id, n.lane_id) for n in end.next(1.0)})
        known = None if not keys else dict(xy=np.asarray(xy, dtype=np.float64), yaw=np.asarray(yaws, dtype=np.float64),
                                           half=np.asarray(half), lane=np.asarray(which), keys=keys, entries=entries,
                                           exits=exits)
        self._junction_lanes[wp.junction_id] = known
        return known

    def _junction_entries(self, cars, commanded):
        """The lane each of the city's vehicles is in, and outside junctions remember it: inside one, that is the
        lane it came in from."""
        for v, x, y, yaw, *_ in cars:
            if v.id not in commanded:
                continue
            lane = self._lane_at(x, y, project=True)
            self._lane_now[v.id] = lane
            if lane is not None and not lane.is_junction:
                self._junction_entry[v.id] = (lane.road_id, lane.lane_id)

    @staticmethod
    def _already_across(x, y, yaw, half_len, half_wide, ox, oy, vx, vy, other_wide, horizon=None):
        """True when part of a vehicle's body already lies in the way a coming vehicle is driving (the strip it will
        sweep in the next GAP_S): it is out, and stopping would park it across a live lane. (Seed 11 of the round 4
        drives: a police car part-way out at 1.6 m/s was stopped by this rule with its tail across the lane of the
        car under test, which ran into it.) The outline is sampled every GAP_OUTLINE_M."""
        return City._sweeps(_outline(x, y, yaw, half_len, half_wide), ox, oy, vx, vy, other_wide, horizon)

    @staticmethod
    def _sweeps(points, ox, oy, vx, vy, other_wide, horizon=None):
        """True when any of the points lies in the strip a vehicle at (ox, oy) going (vx, vy) sweeps in GAP_S."""
        horizon = GAP_S if horizon is None else horizon
        speed = math.hypot(vx, vy)
        if speed < 0.1:
            return False
        ux, uy = vx / speed, vy / speed
        along = (points[:, 0] - ox) * ux + (points[:, 1] - oy) * uy
        off = np.abs(-(points[:, 0] - ox) * uy + (points[:, 1] - oy) * ux)
        return bool(np.any((along > 0.0) & (along < speed * horizon + 5.0) & (off < other_wide + 0.3)))

    @staticmethod
    def _reaches(path, half_len, half_wide, ox, oy, vx, vy, other_wide, horizon=None):
        """Seconds until a vehicle at (ox, oy) going (vx, vy) comes within reach of the stretch of a path ahead of a
        standing vehicle's nose (path from the standing vehicle's centre), or None if not within the horizon."""
        horizon = GAP_S if horizon is None else horizon
        times = np.arange(0.0, horizon + 1e-9, 0.25)
        points = np.column_stack([ox + vx * times, oy + vy * times])
        along, off = City._along_many(np.asarray(path, dtype=np.float64), points)
        hit = (along > half_len * 0.8) & (off < half_wide + other_wide + GAP_SIDE)
        return float(times[np.argmax(hit)]) if hit.any() else None

    def _right_bikes(self, now):
        """A rider who falls gets up: a motorcycle or bicycle of the city's lying on its side for 2 s is stood up
        where it lies, at rest, pointing the way its lane runs. (Six fell in an audited hour; lying there they
        blocked junctions until the Traffic Manager removed them after 90 s. Stood up facing the way it slid, a bike
        set off across the road and was struck.)"""
        carla = _carla()
        for v in self.vehicles:
            if not v.is_alive or v.attributes.get("number_of_wheels") != "2":
                continue
            tf = v.get_transform()
            if abs(tf.rotation.roll) < 45.0:
                self._fallen.pop(v.id, None)
                continue
            since = self._fallen.setdefault(v.id, now)
            if now - since >= 2.0:
                lane = self.map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                yaw = tf.rotation.yaw if lane is None else lane.transform.rotation.yaw
                v.set_transform(carla.Transform(tf.location + carla.Location(z=0.3), carla.Rotation(yaw=yaw)))
                v.set_target_velocity(carla.Vector3D())
                del self._fallen[v.id]
                self.stats["bikes_stood_up"] = self.stats.get("bikes_stood_up", 0) + 1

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
        for v, x, y, yaw, speed, half_len, half_wide in cars:
            if v.id not in commanded or speed < 3.0:
                continue
            reach = speed ** 2 / (2 * CURVE_DECEL) + 14.0
            path = self._path(v, x, y, yaw, reach)[1:]          # from the lane, not the car's own offset
            if len(path) < 5:
                continue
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
                if cap < want.get(v.id, float("inf")):
                    want[v.id] = cap
                    self.why[v.id] = "bend"
                self.stats["bend_ticks"] = self.stats.get("bend_ticks", 0) + 1

    def _nudge(self, cars, commanded, want, now):
        """Break a stand-off: a car waiting for a pedestrian who waits for the car. (The simulator's walkers stop at
        a crossing while a vehicle is near, and a vehicle that has stopped for them stays near.) After NUDGE_S the
        pedestrian is sent on to somewhere new, as a pedestrian waved across would go."""
        waiting = {}
        for v, x, y, yaw, speed, *_ in cars:
            why = self.why.get(v.id, "")
            if v.id in commanded and want.get(v.id) == 0.0 and speed < 0.3 and why.startswith("pedestrian "):
                walker_id = int(why.split()[1])
                since = self.waiting.get(v.id, (now, walker_id))
                since = since if since[1] == walker_id else (now, walker_id)
                waiting[v.id] = since
                if now - since[0] > NUDGE_S and walker_id in self.goal and \
                        now - self.nudged.get(walker_id, -1e9) > NUDGE_S:     # one walker, one nudge, whoever waits
                    brain, _, pace = self.goal[walker_id]
                    fresh = self._pavement_point()
                    if fresh is not None:
                        brain.go_to_location(fresh)
                        self.goal[walker_id] = (brain, fresh, pace)
                    brain.set_max_speed(pace)
                    self.paused.pop(walker_id, None)
                    self.released[walker_id] = now
                    waiting[v.id] = (now, walker_id)
                    self.stats["nudges"] = self.stats.get("nudges", 0) + 1
                    self.nudged[walker_id] = now
        self.waiting = waiting
        self.waited = {vid: self.waited.get(vid, now) for vid in waiting}     # how long it has waited for anyone

    def _people(self, staged):
        """Every pedestrian as (actor, x, y, vx, vy, in the carriageway). Walkers report no velocity: it is taken
        from how far they moved since the last tick."""
        rows = []
        walkers = [w for w in self.walkers if w.is_alive] + [
            a for hazard in staged for a in hazard.actors if a.is_alive and a.type_id.startswith("walker.")]
        dt = self.dt
        for w in walkers:
            at = w.get_location()
            last = self.trail.get(w.id)
            vx, vy = ((at.x - last[0]) / dt, (at.y - last[1]) / dt) if last else (0.0, 0.0)
            self.trail[w.id] = (at.x, at.y)
            rows.append((w, at.x, at.y, vx, vy, self.on_road(at)))
        return rows

    def _path(self, vehicle, x, y, yaw, reach):
        """The vehicle's path ahead as points: its lane, and through a junction the way the Traffic Manager means to
        take (its next action: left, right or straight on). Kept for the rest of the tick."""
        known = self._paths.get(vehicle.id)
        if known is not None and known[0] >= reach:
            return known[1]
        path = self._lane_path(vehicle, x, y, yaw, reach)
        self._paths[vehicle.id] = (reach, path)
        return path

    def _lane_path(self, vehicle, x, y, yaw, reach):
        try:
            option = str(self.tm.get_next_action(vehicle)[0]).rsplit(".", 1)[-1]
        except (RuntimeError, IndexError):     # no plan yet (just handed to the Traffic Manager), or none now
            option = ""
        carla = _carla()
        wp = self.map.get_waypoint(_carla().Location(x, y, 0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
        points, gone = [(x, y)], 0.0
        while wp is not None and gone < reach:
            options = wp.next(2.0)
            if not options:
                break
            if len(options) > 1:
                def turn(w):
                    ahead = w.next(12.0)
                    end = ahead[0] if ahead else w
                    return (end.transform.rotation.yaw - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0
                if option == "Left":
                    wp = min(options, key=turn)
                elif option == "Right":
                    wp = max(options, key=turn)
                else:
                    wp = min(options, key=lambda w: abs(turn(w)))
            else:
                wp = options[0]
            at = wp.transform.location
            points.append((at.x, at.y))
            gone += 2.0
        if len(points) < 3:
            cos, sin = _yaw_vectors(yaw)
            points = [(x + cos * d, y + sin * d) for d in np.arange(0.0, reach + 2.0, 2.0)]
        return np.asarray(points)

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

    def _yield(self, cars, commanded, people, want):
        """A vehicle slows to stop short of any pedestrian on its path, or about to step onto it. Its path is taken
        two ways and both are watched: its lane ahead, and the arc it is turning on now (inside a junction the lane
        under a car is often not the one it is on)."""
        xy = np.array([[p[1], p[2]] for p in people])
        for v, x, y, yaw, speed, half_len, half_wide in cars:
            if v.id not in commanded:
                continue
            reach = half_len + speed * 1.5 + speed ** 2 / (2 * YIELD_DECEL) + 8.0
            close = np.hypot(xy[:, 0] - x, xy[:, 1] - y) < reach + 2.0
            if not close.any():
                continue
            paths = [self._path(v, x, y, yaw, reach), self._arc(v, x, y, yaw, speed, reach)]
            wide = max(half_wide, YIELD_WIDTH)
            for index in np.flatnonzero(close):
                for path in paths:
                    target = self._walker_target(path, people[index], speed, half_len, wide, reach)
                    if target is not None and target < speed + 0.5:
                        if target < want.get(v.id, float("inf")):
                            want[v.id] = target
                            self.why[v.id] = f"pedestrian {people[index][0].id}"
                        self.stats["yield_ticks"] += 1

    @staticmethod
    def _arc(vehicle, x, y, yaw, speed, reach):
        """Points along the circle the vehicle is driving now, from its yaw rate."""
        rate = math.radians(vehicle.get_angular_velocity().z) / max(speed, 1.0)        # 1/m; yaw grows clockwise
        points, heading = [(x, y)], math.radians(yaw)
        for _ in range(int(reach / 1.0)):
            heading += rate * 1.0
            points.append((points[-1][0] + math.cos(heading), points[-1][1] + math.sin(heading)))
        return np.asarray(points)

    def _walker_target(self, path, person, speed, half_len, half_wide, reach):
        """The speed (m/s) a vehicle on this path may do now to stop short of this pedestrian, or None if the
        pedestrian is not in its way."""
        walker, px, py, vx, vy, in_road = person
        s, off = self._along(path, px, py)
        if s <= half_len * 0.5 or s > reach:
            return None                         # beside or behind the vehicle, or beyond where it matters
        arrive = min(max(s - half_len, 0.0) / max(speed, 1.5), 3.0)
        _, off2 = self._along(path, px + vx * arrive, py + vy * arrive)
        clearance = half_wide + 0.9
        walking = math.hypot(vx, vy) > 0.3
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
            room = max(s - half_len - YIELD_SHORT_M, 0.0)
            target = math.sqrt(2.0 * YIELD_DECEL * room)
            return 0.0 if target < 1.0 else target
        if off < half_wide + SIDE_ROOM + 0.7:
            # Someone standing at the very edge of the path: go by at a walking pace, as a driver would.
            return math.sqrt(PASS_CLOSE ** 2 + 2.0 * YIELD_DECEL * max(s - half_len, 0.0))
        return None

    def _look(self, cars, people, now):
        """A pedestrian about to step into the carriageway waits at the kerb while a vehicle is too near to stop,
        and also lets a vehicle go that has been waiting at that crossing for TURN_S: people take turns with traffic.
        (Seed 8 of the planner's drives: a van turning right waited 150 s while one walker after another, eight
        in all, stepped onto the crossing in front of it, and the car under test waited behind the van.)"""
        waiting = [(x, y, yaw) for v, x, y, yaw, *_ in cars
                   if v.id in self.waited and now - self.waited[v.id] > TURN_S]
        for walker, px, py, vx, vy, in_road in people:
            if walker.id not in self.goal:
                continue                        # staged walkers do as they are staged
            brain, target, pace = self.goal[walker.id]
            if walker.id in self.paused:
                since, ux, uy = self.paused[walker.id]
                if now - since > 0.5 and math.hypot(vx, vy) > 0.5:
                    self.stats["pause_ignored_ticks"] = self.stats.get("pause_ignored_ticks", 0) + 1
                clear = not self._danger(cars, px + ux * 1.2, py + uy * 1.2) and not self._their_turn(waiting, px, py)
                if clear or now - since > PAUSE_MAX_S:
                    brain.set_max_speed(pace)
                    del self.paused[walker.id]
                    self.released[walker.id] = now
                continue
            if in_road or math.hypot(vx, vy) < 0.3 or now - self.released.get(walker.id, -1e9) < PAUSE_GRACE_S:
                continue
            ahead = _carla().Location(px + vx * 1.2, py + vy * 1.2, walker.get_location().z)
            if not self.on_road(ahead):
                continue                        # not about to step off the kerb
            if self._danger(cars, px + vx * 1.2, py + vy * 1.2) or self._their_turn(waiting, px + vx * 1.2, py + vy * 1.2):
                brain.set_max_speed(0.0)
                self.paused[walker.id] = (now, vx, vy)
                self.stats["walker_holds"] += 1

    @staticmethod
    def _their_turn(waiting, px, py):
        """True when a vehicle that has waited long for pedestrians has this point just ahead of it."""
        for x, y, yaw in waiting:
            cos, sin = _yaw_vectors(yaw)
            ahead, side = (px - x) * cos + (py - y) * sin, -(px - x) * sin + (py - y) * cos
            if 0.0 < ahead < 18.0 and abs(side) < 8.0:
                return True
        return False

    @staticmethod
    def _danger(cars, px, py):
        """True when a vehicle would reach this point within a few seconds and could not comfortably stop first."""
        for v, x, y, yaw, speed, half_len, half_wide in cars:
            if speed < 1.0:
                continue
            cos, sin = _yaw_vectors(yaw)
            dx, dy = px - x, py - y
            ahead, side = dx * cos + dy * sin, -dx * sin + dy * cos
            if ahead <= 0.0 or ahead > 45.0 or abs(side) > half_wide + 2.5:
                continue
            stop = speed ** 2 / (2 * YIELD_DECEL) + speed * 0.8 + half_len + YIELD_SHORT_M
            if ahead < stop or ahead / speed < 3.0:
                return True
        return False

    def _keep_walking(self, now):
        """A walker who has arrived picks a new place on the pavement to walk to, as people in a city keep coming."""
        for walker in self.walkers:
            if not walker.is_alive or walker.id not in self.goal or walker.id in self.paused:
                continue
            brain, target, pace = self.goal[walker.id]
            at = walker.get_location()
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
                if fresh is not None:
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
            for table in (self.goal, self.paused, self.sent_off, self.on_road_since, self.still, self.released):
                table.pop(walker_id, None)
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
        at = walker.get_location()
        places = []
        for _ in range(WALK_OFF_TRIES):
            place = self.world.get_random_location_from_navigation()
            if place is not None and not self.on_road(place):
                places.append((math.hypot(place.x - at.x, place.y - at.y), place))
        places.sort(key=lambda item: item[0])
        if not places:
            return
        place = places[0][1]
        _, _, pace = self.goal[walker.id]
        brain.go_to_location(place)
        brain.set_max_speed(pace)
        self.goal[walker.id] = (brain, place, pace)
        self.on_road_since.pop(walker.id, None)
        self.sent_off[walker.id] = dict(t=now, x=at.x, y=at.y)
        self.stats["walk_off_requests"] = self.stats.get("walk_off_requests", 0) + 1

    # -- lane closures ---------------------------------------------------------------------------------------
    def _closure(self, hazard):
        """The closed lane's centre line for 60 m before the obstruction, and the open lane beside it."""
        key = id(hazard)
        if key in self.closures:
            return self.closures[key]
        carla = _carla()
        wp = hazard.wp
        first = min(hazard.actors, key=lambda a: (a.get_location().x - wp.transform.location.x) * wp.transform.get_forward_vector().x
                    + (a.get_location().y - wp.transform.location.y) * wp.transform.get_forward_vector().y)
        tip = first.get_location()
        fwd = wp.transform.get_forward_vector()
        if first.type_id.startswith("vehicle."):
            tip = tip - fwd * first.bounding_box.extent.x
        side = hazard.beside if hazard.beside in ("left", "right") else None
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
        if side is not None:
            for x, y, back, here in chain:
                other = here.get_left_lane() if side == "left" else here.get_right_lane()
                if other is not None and other.lane_type == carla.LaneType.Driving and same_way(here, other):
                    at = other.transform.location
                    open_line.append((at.x, at.y, back))
        # Distance along the closed lane from the obstruction's waypoint to its first actor (cones start at it).
        tip_back = (wp.transform.location.x - tip.x) * fwd.x + (wp.transform.location.y - tip.y) * fwd.y
        closure = dict(chain=np.array([[x, y, b] for x, y, b, _ in chain]), open=np.array(open_line) if open_line else None,
                       side=side, tip_back=tip_back, yaw=wp.transform.rotation.yaw, wp=wp)
        self.closures[key] = closure
        return closure

    @staticmethod
    def _on_line(line, x, y, width=1.4):
        """Distance before the obstruction of a point lying on a lane line [(x, y, back)], or None if off it."""
        if line is None or not len(line):
            return None
        gap = np.hypot(line[:, 0] - x, line[:, 1] - y)
        best = int(gap.argmin())
        return float(line[best, 2]) if gap[best] < width else None

    def _closures(self, cars, commanded, staged, want, now):
        """Drivers in a lane closed ahead merge into the lane beside when it has room, and wait short of the
        obstruction when it has not; drivers in the open lane do not change into the closed one."""
        for hazard in staged:
            if hazard.kind not in ("stalled", "double-parked", "cones") or not hazard.actors:
                continue
            if not any(a.is_alive for a in hazard.actors):
                continue
            closure = self._closure(hazard)
            mine = {a.id for a in hazard.actors}
            for v, x, y, yaw, speed, half_len, half_wide in cars:
                if v.id in mine or v.id not in commanded:
                    continue
                if abs((yaw - closure["yaw"] + 180.0) % 360.0 - 180.0) > 60.0:
                    continue                    # the other way, or across
                back = self._on_line(closure["chain"], x, y)
                beside = self._on_line(closure["open"], x, y)
                if beside is not None and back is None and beside < CLOSURE_REACH_M + 10.0:
                    if v.id not in self.merging:
                        self.tm.auto_lane_change(v, False)
                        self.merging[v.id] = ("open", now)
                    continue
                if back is None:
                    continue
                gap = back - closure["tip_back"] - half_len     # bumper to the first cone or the stalled car
                if gap < -2.0 or gap > CLOSURE_REACH_M:
                    continue
                state = self.merging.get(v.id)
                if state is not None and state[0] == "merge" and now - state[1] < 4.0:
                    continue                    # merging now, into a gap there was: let it finish, never stop it across
                if closure["side"] is not None and beside_of(closure, back):
                    self.tm.auto_lane_change(v, False)
                    if (gap > CLOSURE_MERGE_M and not self._boxed_in(cars, v, x, y, yaw, half_len)
                            and self._room(cars, v, closure, back, speed, half_len)):
                        self.tm.force_lane_change(v, closure["side"] == "right")
                        self.merging[v.id] = ("merge", now)
                        self.stats["merges"] += 1
                        continue
                # Wait short of the obstruction until the merge is made.
                room = max(gap - CLOSURE_WAIT_M, 0.0)
                target = math.sqrt(2.0 * 2.5 * room)
                target = 0.0 if target < 1.0 else target
                if target < speed + 0.5:
                    if target < want.get(v.id, float("inf")):
                        want[v.id] = target
                        self.why[v.id] = f"closure {hazard.kind}"
                    self.stats["closure_holds"] += 1
        # Vehicles that have left a closure behind get their own lane-change habit back.
        for vid, (state, since) in list(self.merging.items()):
            if now - since > 12.0:
                actor = self.world.get_actor(vid)
                if actor is not None and actor.is_alive and self.rules["auto_lane_change"] is not False:
                    self.tm.auto_lane_change(actor, True if self.rules["auto_lane_change"] is None else self.rules["auto_lane_change"])
                del self.merging[vid]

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

    def _room(self, cars, me, closure, back, speed, half_len):
        """True when the open lane beside has a gap for this vehicle: nothing alongside, nothing close behind."""
        if closure["open"] is None:
            return False
        for v, x, y, yaw, other_speed, other_len, _ in cars:
            if v.id == me.id:
                continue
            there = self._on_line(closure["open"], x, y, width=2.6)      # anything with part of itself in that lane
            if there is None:
                continue
            ahead = back - there              # > 0: the other is further on than me
            if ahead > 0 and ahead < half_len + other_len + 3.0 + 0.5 * speed:
                return False
            if ahead <= 0 and -ahead < half_len + other_len + 4.0 + 1.5 * other_speed:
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


PARKED = (("Car", "vehicle"), ("Truck", "vehicle"), ("Bus", "vehicle"), ("Motorcycle", "vehicle"), ("Bicycle", "cyclist"))


class CityReader(sim.SceneReader):
    """The simulator's list, with two things a city needs put right.

    Parked vehicles in these towns are part of the map, not actors, so the plain list leaves them out while a
    detector on the car finds them: they are added as standing road users. And a walker steered by the
    simulator's own navigation reports no velocity while it walks, so walkers' velocity is taken from how far
    they moved over the last three ticks.
    """

    def __init__(self, world, ego, route, **options):
        super().__init__(world, ego, route, **options)
        carla = _carla()
        self.parked, self._walked = [], {}
        self._dt = world.get_settings().fixed_delta_seconds or 0.1
        for name, kind in PARKED:
            label = getattr(carla.CityObjectLabel, name, None)
            for thing in (world.get_environment_objects(label) if label is not None else ()):
                if thing.id in HIDDEN_PARKED:
                    continue                        # taken away: it stood in a lane (see parked_in_lane)
                box = thing.bounding_box
                twin = any(math.hypot(box.location.x - row[1], box.location.y - row[2]) < 1.2 for row in self.parked)
                if box.extent.x > 0.3 and box.extent.y > 0.15 and not twin:      # some are listed under two labels
                    self.parked.append([kind, round(box.location.x, 3), round(box.location.y, 3), round(box.rotation.yaw, 2),
                                        0.0, 0.0, round(box.extent.x, 3), round(box.extent.y, 3), 0.0, 0.0])

    def raw(self):
        raw = super().raw()
        moved = {}
        for actor in self.world.get_actors().filter("walker.*"):
            at = actor.get_location()
            trail = self._walked.setdefault(actor.id, [])
            trail.append((at.x, at.y))
            del trail[:-4]
            if len(trail) > 1:
                span = (len(trail) - 1) * self._dt
                moved[(round(at.x, 3), round(at.y, 3))] = ((at.x - trail[0][0]) / span, (at.y - trail[0][1]) / span)
        for row in raw["actors"]:
            if row[0] == "pedestrian" and (row[1], row[2]) in moved:
                row[4], row[5] = (round(v, 3) for v in moved[(row[1], row[2])])
        x, y = raw["ego"][:2]
        parked = [list(row) for row in self.parked if math.hypot(row[1] - x, row[2] - y) <= self.REACH]
        raw["actors"] += sim.within_reach(parked, raw["ego"]) if self.eyes_reach else parked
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
        kind = sim.actor_kind(other.type_id, other.attributes.get("number_of_wheels", 4)) or "object"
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


def drive(world, tm, planner, seed, length=1800.0, vehicles=35, walkers=50, hazards=6, readable=True, hold=2.0,
          eyes_reach=True, record=None, make_reader=None, on_tick=None, kinds=HAZARDS, say=print, tow=60.0,
          on_start=None):
    """One drive. make_reader(world, ego, route_points) may supply a reader that perceives from sensors instead.

    tow: a hazard the car has stood at for this many seconds is taken away and counted as not passed, so one
    blocked lane does not hide how the rest of the route is driven. 0 leaves it there."""
    carla = _carla()
    sim.watch_memory(MEMORY_LIMIT_GB)
    sim.STOP_AT_JUNCTION = True         # this harness lists stop points at the junction's edge (see sim.stop_location)
    rng = random.Random(seed)
    road_map = world.get_map()
    # The planner is shown 60 m of route and slows for its end, so the route runs 80 m past where the drive is
    # scored to end: the car arrives there driving, not creeping up to the end of its line.
    wps = choose_route(road_map, rng, length + 80.0)
    points = [wp.transform.location for wp in wps]
    route = sim.Route([(p.x, p.y) for p in points])
    # One measure of distance along the route everywhere: STEP per route point, the map's own lane coordinate.
    # (Points are up to 15% nearer or further apart on the ground. Until 29 November the scorer placed stop lines
    # by ground distance and the car by this one, up to 55 m apart on a 1.2 km route, so red lights were judged
    # at the wrong place and the red-light counts before that date mean nothing.)
    route.along = np.arange(len(route.points)) * STEP
    finish = float(route.along[-1]) - 80.0
    staged, extras, ego, score, city = [], [], None, None, None
    try:
        start = wps[0].transform
        bp = world.get_blueprint_library().find("vehicle.lincoln.mkz")
        bp.set_attribute("role_name", "hero")
        ego = world.spawn_actor(bp, carla.Transform(start.location + carla.Location(z=0.4), start.rotation))
        sites = hazard_sites(wps, rng, hazards, kinds)
        for index, kind in sites:
            staged.append(Hazard(world, tm, wps, index, kind, random.Random(rng.random())))
        keep_clear = [(start.location.x, start.location.y, 25.0)] + [
            (h.wp.transform.location.x, h.wp.transform.location.y, 18.0) for h in staged]
        city = City(world, tm, rng, seed)
        extras, counts = city.populate(vehicles, walkers, keep_clear)
        for _ in range(15):                                 # let everything settle on its wheels
            world.tick()
        if make_reader is not None:
            reader = make_reader(world, ego, points)
        else:
            reader = CityReader(world, ego, points, readable=readable, hold=hold, eyes_reach=eyes_reach)
        if on_start is not None:                            # e.g. a recorder that mounts its own camera on the car
            on_start(dict(world=world, ego=ego, reader=reader, route=[(p.x, p.y, p.z) for p in points], staged=staged,
                          seed=seed, town=road_map.name.rsplit("/", 1)[-1]))
        follower = sim.Follower(drag_by_speed=True, near_in_bends=True, stop_where_planned=True)
        score = Score(world, ego, wps, route)
        whole = sim.mirror(reader.route)
        dt = world.get_settings().fixed_delta_seconds
        rows, trace, station, moved_at, outcome = [], [], 0.0, 0.0, "time limit"
        over = dict(agents=0, lights=0, lanes=0)
        limit_s = finish / 1.8 + 120.0
        began = world.get_snapshot().timestamp.elapsed_seconds
        best = 0.0
        for tick in range(int(limit_s / dt)):
            now = world.get_snapshot().timestamp.elapsed_seconds - began
            if tick % 50 == 0 and committed_gb() > MEMORY_LIMIT_GB:
                raise MemoryError(f"the drive's process committed {committed_gb():.1f} GB at tick {tick}: stopped")
            pose, velocity = ego.get_transform(), ego.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
            # The route may cross itself, so the car is placed on it by searching only near where it last was,
            # and the planner is shown only the stretch from 40 m behind to 200 m ahead.
            low, high = max(int((station - 40) / STEP), 0), min(int((station + 200) / STEP) + 2, len(wps))
            near = sim.Route(route.points[low:high])
            near.along = np.arange(len(near.points)) * STEP
            station = low * STEP + near.station(pose.location.x, pose.location.y)
            reader.path = whole[low:high]
            raw = reader.raw()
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
                busy |= hazard.entered is not None and hazard.passed is None
                if tow and hazard.kind in PASSING and hazard.passed is None and not hazard.towed and hazard.stopped_s >= tow:
                    hazard.towed = True
                    hazard.destroy()
            city.step(now, hero=ego, staged=staged)
            flags = score.step(now, station, speed, raw, dt, busy)
            if on_tick is not None:
                at = next((h for h in staged if h.entered is not None and h.passed is None and not h.towed), None)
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
        now = world.get_snapshot().timestamp.elapsed_seconds - began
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
        for row in staged_rows:
            row["passed"] = row["passed"] and not row["towed"]
        passing = [row for row in staged_rows if row["kind"] in PASSING and row["reached"] and row["placed"]]
        bystanders = [row for row in staged_rows if row["kind"] == "bystander" and row["reached"] and row["approach_mps"]]
        summary = dict(
            town=road_map.name.rsplit("/", 1)[-1], seed=seed, outcome=outcome, duration_s=round(now, 1),
            route_length_m=round(finish, 1), progress_m=round(station, 1),
            completion=round(completion, 3), driving_score=round(100 * completion * factor, 1),
            collisions=len(own), struck_while_standing=len(score.contacts) - len(own), contacts=score.contacts,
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
            first = dict(seed=seed, kind="roam", map=reader.map_name, dt=dt, offset=list(reader.offset), route=reader.route,
                         scene=getattr(sim.scene, "VERSION", ""))
            with gzip.open(record, "wt", encoding="utf8") as stream:
                for row in (first, *rows):
                    stream.write(json.dumps(row) + "\n")
        return summary, trace
    finally:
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


def run(args):
    from crosswalk import runtime
    from .runtime import Planner
    planner = Planner(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    make_reader = None
    if args.eyes:
        from ado.eyes import live

        def make_reader(world, ego, points):
            return live.Reader(world, ego, points, args.eyes, args.lamps)
    quality = dict(quality="Low") if args.eyes else dict(physics_only=True)
    with runtime.simulator(args.port, map_name=args.town, with_manager=True, **quality) as (world, tm):
        if args.eyes:
            import carla
            world.set_weather(carla.WeatherParameters.ClearNoon)
        for seed in args.seeds:
            folder = args.out / f"{seed}"
            if (folder / "summary.json").is_file():
                results.append(json.loads((folder / "summary.json").read_text(encoding="utf8")))
                continue
            try:
                summary, trace = drive(world, tm, planner, seed, args.length, args.vehicles, args.walkers, args.hazards,
                                       readable=not args.all_lights, hold=args.light_hold, eyes_reach=not args.full_list,
                                       record=folder / "scenes.jsonl.gz" if args.record else None, tow=args.tow,
                                       make_reader=make_reader)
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
    ports = args.ports[:max(1, min(len(args.ports), len(todo)))]
    workers = []
    for index, port in enumerate(ports):
        seeds = todo[index::len(ports)]
        command = [sys.executable, "-m", "ado.brain.roam", "drive", "--model", str(args.model), "--town", args.town,
                   "--out", str(args.out), "--port", str(port), "--length", str(args.length), "--vehicles", str(args.vehicles),
                   "--walkers", str(args.walkers), "--hazards", str(args.hazards), "--light-hold", str(args.light_hold),
                   "--tow", str(args.tow),
                   "--seeds", *map(str, seeds)]
        command += ["--record"] if args.record else []
        command += ["--all-lights"] if args.all_lights else []
        command += ["--full-list"] if args.full_list else []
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
    for attempt in range(3):
        left = [seed for seed in args.seeds if not (args.out / f"{seed}" / "summary.json").is_file()]
        if not left:
            break
        if attempt:
            print(f"round {attempt + 1}: seeds {left} have no result yet", flush=True)
            time.sleep(10)
        _deal(args, left)
    results = [json.loads(path.read_text(encoding="utf8")) for seed in args.seeds
               for path in [args.out / f"{seed}" / "summary.json"] if path.is_file()]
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

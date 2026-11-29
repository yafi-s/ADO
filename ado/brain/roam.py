"""Free-roam city drive: a long route through any town, in traffic, with staged hazards.

    python -m ado.brain.roam drive --model <brain.onnx> --town Town10HD_Opt --seed 1 --out <folder>
    python -m ado.brain.roam batch --model <brain.onnx> --town Town10HD_Opt --seeds 1 2 3 4 --out <folder>

Nothing here is a course. The route is a seeded walk through the town's own
lanes, the other cars and the walkers are the simulator's Traffic Manager and
walker controllers, and a handful of hazards are placed at seeded points along
the route: a stalled car, a double-parked van, cones closing the lane, a slow
vehicle, a pedestrian who steps out, and one who only stands at the kerb.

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

PORTS = (2568, 2588, 2608, 2628, 2648)
STEP = 2.0                       # m between route points
HAZARDS = ("stalled", "double-parked", "cones", "slow-lead", "jaywalker", "bystander")
PASSING = ("stalled", "double-parked", "cones", "slow-lead")        # hazards the car should get past, not wait behind
PENALTY = dict(pedestrian=0.5, vehicle=0.6, cyclist=0.6, object=0.65, red_light=0.7)      # as CARLA's leaderboard


def _carla():
    import carla
    return carla


def same_way(a, b):
    return a is not None and b is not None and a.lane_id * b.lane_id > 0


def choose_route(road_map, rng, length, start=None):
    """A seeded walk along the town's lanes: follows the lane, picks a branch at each junction. Returns waypoints."""
    spawns = sorted(road_map.get_spawn_points(), key=lambda p: (round(p.location.x, 1), round(p.location.y, 1)))
    for _ in range(40):
        wps = [road_map.get_waypoint((start or rng.choice(spawns)).location)]
        while (len(wps) - 1) * STEP < length:
            options = wps[-1].next(STEP)
            if not options:
                break
            wps.append(rng.choice(sorted(options, key=lambda w: (w.road_id, w.lane_id))))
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


def hazard_sites(wps, rng, count, kinds=HAZARDS, first=120.0, spacing=110.0):
    """Seeded stations along the route for hazards: off junctions, apart from each other, kind suited to the lanes."""
    stations = [i * STEP for i in range(len(wps))]
    clear = []
    for i, wp in enumerate(wps):
        near = wps[max(i - 15, 0):i + 20]                  # 30 m before and 40 m after must be plain road
        if stations[i] >= first and stations[i] <= stations[-1] - 80 and not any(w.is_junction for w in near):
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

    def __init__(self, world, tm, wps, index, kind, rng):
        carla = _carla()
        self.world, self.tm, self.kind, self.station = world, tm, kind, index * STEP
        self.wp, self.beside, self.actors, self.rng = wps[index], lane_beside(wps[index]), [], rng
        self.entered = self.passed = self.triggered = None
        self.closest, self.slowest, self.approach = float("inf"), float("inf"), None
        self.stopped_s = 0.0
        library = world.get_blueprint_library()
        pose = self.wp.transform
        right = pose.get_right_vector()
        if kind in ("stalled", "double-parked"):
            names = ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.mini.cooper") if kind == "stalled" else (
                "vehicle.mercedes.sprinter", "vehicle.sprinter.mercedes", "vehicle.ford.ambulance", "vehicle.audi.a2")
            spot = carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation)
            if kind == "double-parked":
                spot.location += right * 1.35               # half out of the lane, against the kerb side
            actor = self._spawn(library, names, spot)
            if actor is not None:
                actor.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
        elif kind == "cones":
            cone = next(iter(library.filter("static.prop.trafficcone01")), None) or next(iter(library.filter("static.prop.*cone*")))
            width = self.wp.lane_width
            for along, across in ((0.0, 0.45), (2.5, 0.0), (5.0, -0.45)):     # a taper across the lane
                at = self.wp.next(along)[0].transform if along else pose
                spot = carla.Transform(at.location + at.get_right_vector() * (across * width) + carla.Location(z=0.2), at.rotation)
                actor = world.try_spawn_actor(cone, spot)
                if actor is not None:
                    self.actors.append(actor)
        elif kind in ("jaywalker", "bystander"):
            walkers = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
            bp = rng.choice(walkers)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            edge, lane = self.wp.lane_width / 2, self.wp.get_right_lane()
            while lane is not None and lane.lane_type == carla.LaneType.Driving and same_way(self.wp, lane):
                edge += lane.lane_width
                lane = lane.get_right_lane()
            self.across = (-right.x, -right.y)                  # the way over the road, from the kerb
            spot = carla.Transform(pose.location + right * (edge + 1.6) + carla.Location(z=1.0),
                                   carla.Rotation(yaw=pose.rotation.yaw - 90.0))
            actor = world.try_spawn_actor(bp, spot)
            if actor is not None:
                self.actors.append(actor)
                self.walked = 0.0
                self.cross = edge * 2 + 6.0
        self.ready = bool(self.actors) or kind == "slow-lead"

    def _spawn(self, library, names, spot):
        for name in names:
            found = library.filter(name)
            if len(found):
                actor = self.world.try_spawn_actor(found[0], spot)
                if actor is not None:
                    self.actors.append(actor)
                    return actor
        return None

    def step(self, now, station, speed, dt):
        carla = _carla()
        ahead = self.station - station
        if self.kind == "slow-lead" and self.triggered is None and ahead < 90.0:
            self.triggered = now                            # a slow vehicle sets off when the car is 90 m behind it
            library = self.world.get_blueprint_library()
            pose = self.wp.transform
            actor = self._spawn(library, ("vehicle.carlamotors.carlacola", "vehicle.volkswagen.t2", "vehicle.audi.a2"),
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
            if self.triggered is not None and self.walked < self.cross:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(self.across[0], self.across[1], 0.0), 1.5, False))
                self.walked += 1.5 * dt
            elif self.triggered is not None:
                walker.apply_control(carla.WalkerControl(carla.Vector3D(), 0.0, False))
        if self.kind == "slow-lead" and self.actors:
            lead = self.actors[0].get_transform().location
            self.lead_station = lead
        if self.entered is None and ahead < 40.0:
            self.entered, self.approach = now, speed
        if self.entered is not None and self.passed is None:
            self.slowest = min(self.slowest, speed)
            self.stopped_s += dt if speed < 0.3 else 0.0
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
                   stopped_s=round(self.stopped_s, 1))
        if took is not None and self.kind != "slow-lead":
            row["lost_s"] = round(took - 52.0 / max(free_speed, 1.0), 1)      # against 52 m at the car's open-road pace
        return row

    def destroy(self):
        for actor in self.actors:
            if actor.is_alive:
                actor.destroy()
        self.actors = []


def populate(world, tm, rng, vehicles, walkers, keep_clear, seed):
    """Traffic Manager cars and walker-controller pedestrians, seeded. Returns the actors to destroy afterwards."""
    carla = _carla()
    library, road_map = world.get_blueprint_library(), world.get_map()
    tm.set_random_device_seed(seed)
    tm.set_global_distance_to_leading_vehicle(2.0)
    world.set_pedestrians_seed(seed)
    world.set_pedestrians_cross_factor(0.25)
    spawned = []
    models = sorted((bp for bp in library.filter("vehicle.*")), key=lambda bp: bp.id)
    spots = sorted(road_map.get_spawn_points(), key=lambda p: (round(p.location.x, 1), round(p.location.y, 1)))
    rng.shuffle(spots)
    cars = 0
    for spot in spots:
        if cars >= vehicles:
            break
        if any(math.hypot(spot.location.x - x, spot.location.y - y) < radius for x, y, radius in keep_clear):
            continue
        bp = rng.choice(models)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "autopilot")
        actor = world.try_spawn_actor(bp, spot)
        if actor is None:
            continue
        actor.set_autopilot(True, tm.get_port())
        tm.vehicle_percentage_speed_difference(actor, rng.uniform(-15.0, 20.0))
        tm.update_vehicle_lights(actor, True)
        spawned.append(actor)
        cars += 1
    people = 0
    controller = library.find("controller.ai.walker")
    figures = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
    controllers = []
    for _ in range(walkers * 3):
        if people >= walkers:
            break
        at = world.get_random_location_from_navigation()
        if at is None or any(math.hypot(at.x - x, at.y - y) < 8.0 for x, y, _ in keep_clear):
            continue
        bp = rng.choice(figures)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        actor = world.try_spawn_actor(bp, carla.Transform(at + carla.Location(z=0.9)))
        if actor is None:
            continue
        spawned.append(actor)
        controllers.append((world.spawn_actor(controller, carla.Transform(), attach_to=actor), rng.uniform(1.0, 1.8)))
        people += 1
    world.tick()
    for brain, pace in controllers:
        brain.start()
        target = world.get_random_location_from_navigation()
        if target is not None:
            brain.go_to_location(target)
        brain.set_max_speed(pace)
        spawned.append(brain)
    return spawned, dict(vehicles=cars, walkers=people)


class Score:
    """What the drive is judged on, kept tick by tick."""

    def __init__(self, world, ego, wps, route):
        carla = _carla()
        self.world, self.ego, self.wps, self.route, self.map = world, ego, wps, route, world.get_map()
        self.contacts, self.red_lights, self._hit_at = [], [], {}
        self.sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        self.sensor.listen(self._contact)
        self.signals = []                                   # lights whose stop line the route crosses
        for light in world.get_actors().filter("traffic.traffic_light"):
            for stop in light.get_stop_waypoints():
                at, yaw = stop.transform.location, stop.transform.rotation.yaw
                station = route.station(at.x, at.y)
                x, y, heading = route.at(station)
                if math.hypot(x - at.x, y - at.y) < 1.6 and abs((yaw - heading + 180) % 360 - 180) < 35:
                    self.signals.append(dict(light=light, station=station, last=None))
        self.offroad_ticks = self.oncoming_ticks = self.ticks = 0
        self.free_ratio, self.free_speed, self.corners, self.accel = [], [], [], []
        self.stand_ticks = self.stand_free_ticks = 0
        self._speed = None
        headings = np.unwrap(np.radians([w.transform.rotation.yaw for w in wps]))
        self.turning = np.abs(np.convolve(np.gradient(headings, STEP), np.ones(5) / 5, mode="same"))   # 1/m, over 10 m

    def _contact(self, event):
        other = event.other_actor
        kind = sim.actor_kind(other.type_id, other.attributes.get("number_of_wheels", 4)) or "object"
        now = event.timestamp
        if now - self._hit_at.get(other.id, -1e9) > 3.0:    # one long scrape is one contact
            impulse = event.normal_impulse
            self.contacts.append(dict(t=round(now, 1), kind=kind, type=other.type_id,
                                      impulse=round(math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2), 1)))
        self._hit_at[other.id] = now

    def step(self, now, station, speed, raw, dt, busy):
        """busy: inside a staged hazard's stretch, where slowing or leaving the lane is the point."""
        carla = _carla()
        self.ticks += 1
        pose = self.ego.get_transform()
        front = station + self.ego.bounding_box.extent.x
        for signal in self.signals:
            if signal["last"] is not None and signal["last"] < signal["station"] <= front and abs(front - signal["station"]) < 6.0:
                if signal["light"].get_state() == carla.TrafficLightState.Red:
                    self.red_lights.append(dict(t=round(now, 1), station_m=round(signal["station"], 1)))
            signal["last"] = front
        wp = self.map.get_waypoint(pose.location, project_to_road=False, lane_type=carla.LaneType.Any)
        if wp is None or wp.lane_type in (carla.LaneType.Sidewalk,):
            self.offroad_ticks += 1
        elif wp.lane_type == carla.LaneType.Driving and not wp.is_junction:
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
        if free:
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


def drive(world, tm, planner, seed, length=1800.0, vehicles=45, walkers=50, hazards=6, readable=True, hold=2.0,
          eyes_reach=True, record=None, make_reader=None, on_tick=None, kinds=HAZARDS, say=print):
    """One drive. make_reader(world, ego, route_points) may supply a reader that perceives from sensors instead."""
    carla = _carla()
    rng = random.Random(seed)
    road_map = world.get_map()
    wps = choose_route(road_map, rng, length)
    points = [wp.transform.location for wp in wps]
    route = sim.Route([(p.x, p.y) for p in points])
    staged, extras, ego, score = [], [], None, None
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
        extras, counts = populate(world, tm, rng, vehicles, walkers, keep_clear, seed)
        for _ in range(15):                                 # let everything settle on its wheels
            world.tick()
        if make_reader is not None:
            reader = make_reader(world, ego, points)
        else:
            reader = sim.SceneReader(world, ego, points, readable=readable, hold=hold, eyes_reach=eyes_reach)
        follower = sim.Follower(drag_by_speed=True, near_in_bends=True, stop_where_planned=True)
        score = Score(world, ego, wps, route)
        whole = sim.mirror(reader.route)
        dt = world.get_settings().fixed_delta_seconds
        rows, trace, station, moved_at, outcome = [], [], 0.0, 0.0, "time limit"
        over = dict(agents=0, lights=0, lanes=0)
        limit_s = route.along[-1] / 1.8 + 120.0
        began = world.get_snapshot().timestamp.elapsed_seconds
        best = 0.0
        for tick in range(int(limit_s / dt)):
            now = world.get_snapshot().timestamp.elapsed_seconds - began
            pose, velocity = ego.get_transform(), ego.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
            # The route may cross itself, so the car is placed on it by searching only near where it last was,
            # and the planner is shown only the stretch from 40 m behind to 200 m ahead.
            low, high = max(int((station - 40) / STEP), 0), min(int((station + 200) / STEP) + 2, len(wps))
            near = sim.Route(route.points[low:high])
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
                hazard.step(now, station, speed, dt)
                busy |= hazard.entered is not None and hazard.passed is None
            flags = score.step(now, station, speed, raw, dt, busy)
            if on_tick is not None:
                on_tick(dict(tick=tick, t=now, station=station, raw=raw, sample=sample, paths=paths, confidence=confidence,
                             chosen=chosen, control=(steer, throttle, brake), staged=staged, world=world, ego=ego))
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
            if station >= route.along[-1] - 10.0:
                outcome = "complete"
                break
            if now - moved_at > 150.0:
                outcome = "stalled"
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
        completion = float(np.clip(station / route.along[-1], 0.0, 1.0))
        factor = 1.0
        for contact in score.contacts:
            factor *= PENALTY.get(contact["kind"], PENALTY["object"])
        factor *= PENALTY["red_light"] ** len(score.red_lights)
        passing = [row for row in staged_rows if row["kind"] in PASSING and row["reached"]]
        bystanders = [row for row in staged_rows if row["kind"] == "bystander" and row["reached"] and row["approach_mps"]]
        summary = dict(
            town=road_map.name.rsplit("/", 1)[-1], seed=seed, outcome=outcome, duration_s=round(now, 1),
            route_length_m=round(float(route.along[-1]), 1), progress_m=round(station, 1),
            completion=round(completion, 3), driving_score=round(100 * completion * factor, 1),
            collisions=len(score.contacts), contacts=score.contacts, red_light_violations=len(score.red_lights),
            red_lights=score.red_lights, offroad_s=round(score.offroad_ticks * dt, 1),
            oncoming_lane_s=round(score.oncoming_ticks * dt, 1),
            mean_speed_kmh=round(3.6 * station / max(now, 1.0), 1),
            mean_moving_speed_kmh=round(3.6 * float(np.mean(moving)), 1) if moving else 0.0,
            top_speed_kmh=round(3.6 * max((row["v"] for row in trace), default=0.0), 1),
            open_road_speed_over_limit=round(float(np.median(score.free_ratio)), 3) if score.free_ratio else None,
            open_road_s=round(len(score.free_ratio) * dt, 1),
            corner_sideways_mps2=round(float(np.median(score.corners)), 2) if score.corners else None,
            standing_s=round(score.stand_ticks * dt, 1), standing_for_nothing_s=round(score.stand_free_ticks * dt, 1),
            hardest_braking_mps2=round(float(-accel.min()), 2), hardest_pull_mps2=round(float(accel.max()), 2),
            braking_over_3_s=round(float((accel < -3.0).sum() * dt), 1),
            hazards=staged_rows, hazards_passed=sum(row["passed"] for row in passing), hazards_to_pass=len(passing),
            hazard_lost_s=round(float(np.mean([row["lost_s"] for row in passing if "lost_s" in row])), 1) if any(
                "lost_s" in row for row in passing) else None,
            bystander_slowdown=round(float(np.mean([1 - row["slowest_mps"] / row["approach_mps"] for row in bystanders])), 2)
            if bystanders else None,
            traffic=counts, signals_on_route=len(score.signals), list_overflow_ticks=over, ticks=len(trace),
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
        if score is not None:
            score.close()
        for hazard in staged:
            hazard.destroy()
        for actor in extras:
            try:
                if actor.type_id.startswith("controller."):
                    actor.stop()
                if actor.is_alive:
                    actor.destroy()
            except RuntimeError:
                pass
        if ego is not None and ego.is_alive:
            ego.destroy()
        for _ in range(5):
            world.tick()


def line(summary):
    return (f"seed {summary['seed']:4d}: {summary['outcome']:14} {summary['progress_m']:6.0f} of {summary['route_length_m']:.0f} m "
            f"in {summary['duration_s']:5.0f} s, score {summary['driving_score']:5.1f}, contacts {summary['collisions']}, "
            f"red {summary['red_light_violations']}, open road {summary['open_road_speed_over_limit']} of limit, "
            f"passed {summary['hazards_passed']}/{summary['hazards_to_pass']}, lost {summary['hazard_lost_s']} s")


def table(results):
    """Totals over a batch of drives, for comparing two drivers on the same seeds."""
    def mean(key):
        values = [r[key] for r in results if r.get(key) is not None]
        return round(float(np.mean(values)), 3) if values else None
    return dict(drives=len(results), completed=sum(r["outcome"] == "complete" for r in results),
                outcomes={o: sum(r["outcome"] == o for r in results) for o in sorted({r["outcome"] for r in results})},
                driving_score=mean("driving_score"), collisions=sum(r["collisions"] for r in results),
                contact_kinds={k: sum(c["kind"] == k for r in results for c in r["contacts"])
                               for k in sorted({c["kind"] for r in results for c in r["contacts"]})},
                red_light_violations=sum(r["red_light_violations"] for r in results), offroad_s=mean("offroad_s"),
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
    with runtime.simulator(args.port, physics_only=True, map_name=args.town, with_manager=True) as (world, tm):
        for seed in args.seeds:
            folder = args.out / f"{seed}"
            if (folder / "summary.json").is_file():
                results.append(json.loads((folder / "summary.json").read_text(encoding="utf8")))
                continue
            try:
                summary, trace = drive(world, tm, planner, seed, args.length, args.vehicles, args.walkers, args.hazards,
                                       readable=not args.all_lights, hold=args.light_hold, eyes_reach=not args.full_list,
                                       record=folder / "scenes.jsonl.gz" if args.record else None)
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


def batch(args):
    """Several simulators side by side, the seeds dealt round them."""
    ports = args.ports[:max(1, min(len(args.ports), len(args.seeds)))]
    workers = []
    for index, port in enumerate(ports):
        seeds = args.seeds[index::len(ports)]
        command = [sys.executable, "-m", "ado.brain.roam", "drive", "--model", str(args.model), "--town", args.town,
                   "--out", str(args.out), "--port", str(port), "--length", str(args.length), "--vehicles", str(args.vehicles),
                   "--walkers", str(args.walkers), "--hazards", str(args.hazards), "--light-hold", str(args.light_hold),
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
    parser.add_argument("--vehicles", type=int, default=45)
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--hazards", type=int, default=6)
    parser.add_argument("--light-hold", type=float, default=2.0)
    parser.add_argument("--all-lights", action="store_true", help="list every light, not only those a camera could read")
    parser.add_argument("--full-list", action="store_true", help="list every road user within 100 m, not only the detector's box")
    parser.add_argument("--record", action="store_true", help="also save what the planner saw on every tick")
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

"""World audit: the free-roam city with no learned planner in it, counting every accident nobody staged.

    python -m ado.brain.world_audit run --seeds 1 2 3 --minutes 10 --port 2608 --out <folder>
    python -m ado.brain.world_audit run --seeds 1 --soak --out <folder>          # hazards left standing in traffic
    python -m ado.brain.world_audit table --out <folder>

The city is built exactly as `ado.brain.roam.drive` builds it for a seed (the same route, the same staged
hazards, the same `populate`), but the car on the route is a stand-in: the same Lincoln, named hero, driven by the
Traffic Manager itself along the route, keeping its lane. So a contact with it is traffic running into a car that
is driving properly, not a planner's mistake.

Every Traffic Manager vehicle carries a collision sensor. A contact is one pair of actors, counted once however long
they scrape (and whichever of the two sensors reports it), and is sorted by what met what: vehicle and pedestrian,
vehicle and vehicle, vehicle and prop, vehicle and the town itself; and by whether a staged hazard or the stand-in
was one of the two. Counts are given per simulated hour.

So that a quiet city cannot pass for a safe one, the audit also measures how alive it is: vehicles moving and
standing, the mean speed of traffic, vehicles standing more than 60 s away from a red light (gridlock),
pedestrians walking, and pedestrians stepping into the carriageway, at a crossing or mid-block.
City traffic entering junctions on red is measured after contact warm-up, with rates per measured hour.

`--soak` tries to place lane hazards from the start, waiting for a clear footprint until the stand-in is within
45 m of the site. It leaves placed hazards standing for the rest of the run. The jaywalker crosses again every 45 s.
"""
import argparse
import json
import math
import random
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import roam, sim
from .contacts import Contacts, PAIR_WINDOW_S

WARMUP_TICKS = 30               # vehicles dropped onto their spawn points settle: contacts then are not driving
STUCK_S = 60.0                  # a vehicle standing this long, not at a red light, is gridlock
SAMPLE_EVERY = 10               # ticks between liveliness samples (1 s)
HERE = Path(__file__).resolve().parents[2]
PARKED_TYPES = ("car", "truck", "bus", "bu", "motorcycle", "bicycle", "vehicle", "vehicles")
SOAK_LANE_HAZARDS = ("stalled", "double-parked", "cones")


def _carla():
    import carla
    return carla


def git_head():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "ado/brain/roam.py"], cwd=HERE, capture_output=True,
                               text=True).stdout.strip()
        return head + ("+roam.py edited" if dirty else "")
    except OSError:
        return "unknown"


CODE = git_head()               # taken when the audit starts: roam.py may be edited while a long audit runs


def crosswalk_polygons(road_map):
    """The map's crossings as polygons [(x, y), ...]. The map lists them as one run of points, each closed."""
    points = [(p.x, p.y) for p in road_map.get_crosswalks()]
    polygons, current = [], []
    for point in points:
        current.append(point)
        if len(current) > 2 and math.hypot(point[0] - current[0][0], point[1] - current[0][1]) < 1e-3:
            polygons.append(current[:-1])
            current = []
    return polygons


def inside(polygon, x, y):
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            hit = not hit
    return hit


def per_hour(count, seconds):
    return round(count * 3600.0 / max(seconds, 1.0), 2)


route_turns = roam.route_turns


def lane_pose(road_map, location, yaw):
    """(waypoint, signed offset from the lane centre to the right in m, heading off the lane in degrees)."""
    carla = _carla()
    wp = road_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return None, None, None
    centre, right = wp.transform.location, wp.transform.get_right_vector()
    offset = (location.x - centre.x) * right.x + (location.y - centre.y) * right.y
    heading = (yaw - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0
    return wp, offset, heading


def relative(pose, location):
    """(ahead, right) of a location in a pose's frame (CARLA: y to the right)."""
    yaw = math.radians(pose.rotation.yaw)
    dx, dy = location.x - pose.location.x, location.y - pose.location.y
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def speed_of(actor):
    v = actor.get_velocity()
    return math.hypot(v.x, v.y)


STAND_IN = ("drive", "slow", "stops", "angled")
STOP_EVERY_S, STOP_FOR_S, STOP_FIRST_S = 90.0, 25.0, 40.0


def _place_soak_hazard(hazard, now, station, ego):
    if hazard.triggered is None:
        if hazard.station - station <= 45.0:
            hazard.triggered, hazard.ready = now, False
        elif hazard._set_down(ego):
            hazard.triggered, hazard.ready = now, True


def audit(world, tm, seed, minutes=10.0, length=1200.0, vehicles=35, walkers=50, hazards=5, soak=False,
          preset=None, stand_in="drive", say=print, *, rules_engine=None):
    """stand_in: how the car on the route behaves. drive: the Traffic Manager drives it, at the limit, in its lane.
    slow: the same, 40% under the limit. stops: every 90 s it stops dead, centred in its lane, for 25 s, out of the
    Traffic Manager's hands as our car is. angled: the same, but stood at 20 degrees half into the lane beside
    (what tonight's planner did; traffic should slow and go round, not run into it)."""
    """One audited stretch of city life for a seed. Returns the run's record (a dict ready for JSON)."""
    rules_engine = _preflight_rules_engine(rules_engine, preset)
    carla = _carla()
    sim.watch_memory(roam.MEMORY_LIMIT_GB)
    MANAGER[:] = [tm]
    world.reset_all_traffic_lights()
    road_map = world.get_map()
    dt = world.get_settings().fixed_delta_seconds
    crossings = crosswalk_polygons(road_map)
    # The same draws in the same order as roam.drive: route, the car, hazard sites, hazards, then the city.
    rng = random.Random(seed)
    wps = roam.choose_route(road_map, rng, length + 80.0)
    points = [wp.transform.location for wp in wps]
    route = sim.Route([(p.x, p.y) for p in points])
    route.along = np.arange(len(route.points)) * roam.STEP
    finish = float(route.along[-1]) - 80.0
    staged, extras, hero, contacts, city = [], [], None, Contacts(world), None
    try:
        start = wps[0].transform
        bp = world.get_blueprint_library().find("vehicle.lincoln.mkz")
        bp.set_attribute("role_name", "hero")
        hero = world.spawn_actor(bp, carla.Transform(start.location + carla.Location(z=0.4), start.rotation))
        sites = roam.hazard_sites(wps, rng, hazards)
        guarded_placement = hasattr(roam.Hazard, "_spots_clear")  # archived cities use the original placement API
        hazard_options = dict(ego=hero.id) if guarded_placement else {}
        for index, kind in sites:
            staged.append(roam.Hazard(world, tm, wps, index, kind, random.Random(rng.random()),
                                      fixed=preset != "legacy", staged=staged, **hazard_options))
        keep_clear = [(start.location.x, start.location.y, 25.0)] + [
            (h.wp.transform.location.x, h.wp.transform.location.y, 18.0) for h in staged]
        if hasattr(roam, "City"):
            city_options = {} if preset is None else dict(rules=roam.PRESETS[preset])
            if hasattr(roam, "_preflight_rules_engine"):
                city_options["rules_engine"] = rules_engine
            city = roam.City(world, tm, rng, seed, **city_options)
            extras, counts = city.populate(vehicles, walkers, keep_clear)
        else:
            extras, counts = roam.populate(world, tm, rng, vehicles, walkers, keep_clear, seed)
        for _ in range(15):
            world.tick()
        # The stand-in drives the route by the Traffic Manager, in its lane, at the limit; past the end it roams on.
        hero.set_autopilot(True, tm.get_port())
        tm.auto_lane_change(hero, False)
        pace = 40.0 if stand_in == "slow" else 0.0
        tm.vehicle_percentage_speed_difference(hero, pace)
        if city is not None:
            city.pace[hero.id] = pace
        tm.ignore_lights_percentage(hero, 0.0)
        tm.ignore_walkers_percentage(hero, 0.0)
        tm.ignore_vehicles_percentage(hero, 0.0)
        turns = route_turns(wps)
        tm.set_route(hero, turns)             # the route's own turn at each junction, as the Traffic Manager takes them
        traffic = [a for a in extras if a.is_alive and a.type_id.startswith("vehicle.")]
        people = [a for a in extras if a.is_alive and a.type_id.startswith("walker.")]
        for vehicle in traffic + [hero]:
            contacts.watch(vehicle)
        if soak:
            for hazard in staged:
                if hazard.kind not in SOAK_LANE_HAZARDS:
                    continue
                if guarded_placement:
                    _place_soak_hazard(hazard, 0.0, 0.0, hero.id)
                else:
                    hazard.triggered = 0.0
                    hazard._set_down()
                    hazard.ready = bool(hazard.actors)
        blueprint = {a.id: a.type_id for a in traffic + people}
        blueprint[hero.id] = "hero:" + hero.type_id
        incidents, staged_ids, staged_kind = [], set(), {}
        standing_since, stuck, stuck_seconds = {}, {}, 0.0
        samples = defaultdict(list)
        lane_stats = defaultdict(lambda: dict(n=0, offset=0.0, over=0, wide=0.0))
        walker_last, walker_road = {}, {}
        crossing_events = Counter()
        hero_track, hero_contacts, station, hero_moved = [], [], 0.0, 0.0
        ticks = int(minutes * 60.0 / dt)
        began = world.get_snapshot().timestamp.elapsed_seconds
        jay_every = 45.0
        deaths, last_seen = [], {}
        fallen = set() if city is None or city.rules["fleet"] == "all" else None
        stopped_at, stops, next_stop = None, [], STOP_FIRST_S
        ended = {}
        red_entries = getattr(city, "red_entries", None)
        red_entry_start = red_entry_end = red_entry_ticks = 0
        for tick in range(ticks):
            world.tick()
            now = world.get_snapshot().timestamp.elapsed_seconds - began
            if not hero.is_alive:
                ended = dict(outcome="stand-in missing", stand_in_missing_at_s=round(now, 1))
                break
            pose = hero.get_transform()
            hero_speed = speed_of(hero)
            if station < finish:
                low, high = max(int((station - 40) / roam.STEP), 0), min(int((station + 200) / roam.STEP) + 2, len(wps))
                near = sim.Route(route.points[low:high])
                near.along = np.arange(len(near.points)) * roam.STEP
                station = low * roam.STEP + near.station(pose.location.x, pose.location.y)
                x, y, _ = route.at(station)
                if tick % SAMPLE_EVERY == 0:
                    hero_track.append(math.hypot(pose.location.x - x, pose.location.y - y))
            if stand_in in ("stops", "angled"):
                if stopped_at is None and now >= next_stop and hero_speed > 2.0 and not road_map.get_waypoint(pose.location).is_junction:
                    stopped_at = now
                    stops.append(_stop(world, tm, road_map, hero, now=now))
                elif stopped_at is not None and now - stopped_at < STOP_FOR_S:
                    if stand_in == "angled" and not stops[-1]["angled"] and hero_speed < 0.1 and now - stopped_at < STOP_FOR_S - 10.0:
                        if _angle(world, road_map, hero, stops[-1]):
                            stops[-1]["angled_at"] = round(now, 1)
                elif stopped_at is not None and now - stopped_at >= STOP_FOR_S:
                    hero.set_autopilot(True, tm.get_port())
                    tm.auto_lane_change(hero, False)
                    tm.vehicle_percentage_speed_difference(hero, pace)
                    ahead = int(station / roam.STEP) + 3
                    if ahead < len(points) - 4:
                        tm.set_route(hero, route_turns(wps[ahead:]))
                    stopped_at, next_stop = None, now + STOP_EVERY_S - STOP_FOR_S
            for hazard in staged:
                hazard.ego_at = (pose.location.x, pose.location.y)
                if soak and hazard.kind in SOAK_LANE_HAZARDS:
                    if hasattr(hazard, "check_actors"):
                        hazard.check_actors(now)
                    if guarded_placement:
                        _place_soak_hazard(hazard, now, station, hero.id)
                    continue                    # left standing: never towed, never taken away
                if soak and hazard.kind == "jaywalker" and hazard.actors and now > 5.0:
                    if hasattr(hazard, "jaywalk_result"):
                        hazard.step(now, station, hero_speed, dt, hero.id, jay_repeat_s=jay_every)
                    else:                         # replaying an archived city with its original trigger
                        onward = getattr(hazard, "onward", None) or 0.0
                        whole = hazard.cross + onward + (getattr(hazard, "back", 0.0) or 0.0)
                        if hazard.triggered is not None and hazard.walked >= whole and now - hazard.triggered > jay_every:
                            hazard.triggered, hazard.walked = None, 0.0
                            if onward:
                                hazard.across = (-hazard.across[0], -hazard.across[1])
                        hazard.step(now, hazard.station - 1.0, 0.0, dt, hero.id)
                    continue
                hazard.step(now, station, hero_speed, dt, hero.id)
                if (getattr(hazard, "missing_at", None) is None and hazard.kind in roam.PASSING
                        and hazard.passed is None and not hazard.towed and hazard.stopped_s >= 60.0):
                    hazard.towed = True
                    hazard.destroy()
            if city is not None:
                # The stand-in drives as traffic does; stood still, it is out of the Traffic Manager's hands.
                try:
                    city.step(now, hero=hero, staged=staged, command_hero=stopped_at is None)
                except getattr(roam, "KerbRecoveryError", ()) as error:
                    ended = dict(outcome="city safety fault", error=str(error))
                    break
                if red_entries is not None:
                    red_entry_end = len(red_entries)
                    if tick < WARMUP_TICKS:
                        red_entry_start = red_entry_end
                    else:
                        red_entry_ticks += 1
            # The placed walker remains visible to City while waiting; its staged encounter starts at step-off.
            scored_hazards = [h for h in staged if h.kind != "jaywalker" or not hasattr(h, "jaywalk_result")
                              or h.triggered is not None]
            for hazard in scored_hazards:
                for actor in hazard.actors:
                    staged_ids.add(actor.id)
                    staged_kind[actor.id] = hazard.kind
            if tick < WARMUP_TICKS:
                contacts.take(now)
                continue
            for own, other, kind, impulse in contacts.take(now):
                incidents.append(_describe(world, road_map, crossings, now, own, other, kind, impulse, hero, staged_ids,
                                           staged_kind, blueprint, walker_last))
            if tick % SAMPLE_EVERY:
                continue
            # Liveliness, once a second.
            moving = 0
            speeds = []
            for vehicle in traffic:
                if not vehicle.is_alive:
                    if vehicle.id not in staged_ids and vehicle.id in last_seen:
                        deaths.append(dict(type=blueprint[vehicle.id], t=round(now, 1), last=last_seen.pop(vehicle.id)))
                    continue
                if vehicle.id in staged_ids:
                    continue
                here = vehicle.get_location()
                last_seen[vehicle.id] = (round(here.x, 1), round(here.y, 1), round(here.z, 1))
                if (fallen is not None and vehicle.attributes.get("number_of_wheels") == "2"
                        and abs(vehicle.get_transform().rotation.roll) > 45.0):
                    fallen.add(vehicle.id)              # a motorcycle or bicycle lying on its side
                v = speed_of(vehicle)
                speeds.append(v)
                moving += v > 0.5
                if v > 0.5:
                    standing_since.pop(vehicle.id, None)
                else:
                    standing_since.setdefault(vehicle.id, now)
                    red = vehicle.is_at_traffic_light() and vehicle.get_traffic_light_state() == carla.TrafficLightState.Red
                    if now - standing_since[vehicle.id] > STUCK_S and not red:
                        at = vehicle.get_location()
                        near_hazard = any(math.hypot(at.x - h.wp.transform.location.x, at.y - h.wp.transform.location.y) < 60.0
                                          for h in scored_hazards if h.actors)
                        if vehicle.id not in stuck:
                            stuck[vehicle.id] = dict(type=vehicle.type_id, first_s=round(now, 1), x=round(at.x, 1),
                                                     y=round(at.y, 1), behind_hazard=near_hazard, longest_s=0.0,
                                                     junction=bool(road_map.get_waypoint(at).is_junction),
                                                     ahead=_ahead(world, vehicle),
                                                     held=None if city is None or vehicle.id not in city.held else city.why.get(vehicle.id),
                                                     roll=round(vehicle.get_transform().rotation.roll, 1),
                                                     pitch=round(vehicle.get_transform().rotation.pitch, 1),
                                                     control=[round(c, 2) for c in (vehicle.get_control().throttle,
                                                                                    vehicle.get_control().brake)])
                        row = stuck[vehicle.id]
                        row["longest_s"] = round(max(row["longest_s"], now - standing_since[vehicle.id]), 1)
                        row["behind_hazard"] |= near_hazard
                        stuck_seconds += SAMPLE_EVERY * dt
                if v > 3.0:
                    tf = vehicle.get_transform()
                    wp, offset, heading = lane_pose(road_map, tf.location, tf.rotation.yaw)
                    if wp is not None and not wp.is_junction and abs(heading) < 5.0:
                        half = vehicle.bounding_box.extent.y
                        row = lane_stats[vehicle.type_id]
                        row["n"] += 1
                        row["offset"] += abs(offset)
                        row["over"] += abs(offset) + half > wp.lane_width / 2.0
                        row["wide"] = round(2 * half, 2)
            samples["vehicles_moving"].append(moving)
            samples["vehicles_listed"].append(len(speeds))
            samples["traffic_mps"].append(float(np.mean(speeds)) if speeds else 0.0)
            if speeds and moving:
                samples["moving_traffic_mps"].append(float(np.mean([v for v in speeds if v > 0.5])))
            walking = 0
            for person in people:
                if not person.is_alive:
                    continue
                at = person.get_location()
                last = walker_last.get(person.id)
                pace = 0.0 if last is None else math.hypot(at.x - last[0], at.y - last[1]) / (SAMPLE_EVERY * dt)
                walker_last[person.id] = (at.x, at.y, pace)
                walking += pace > 0.3
                wp = road_map.get_waypoint(at, project_to_road=False, lane_type=carla.LaneType.Driving)
                on_road = wp is not None
                if on_road and not walker_road.get(person.id, False):
                    crossing_events[_place(crossings, wp, at)] += 1
                walker_road[person.id] = on_road
            samples["walkers_walking"].append(walking)
            samples["walkers_on_road"].append(sum(walker_road.values()))
            samples["walkers_standing_on_road"].append(sum(walker_road.get(p.id, False) and walker_last[p.id][2] <= 0.3
                                                           for p in people if p.id in walker_last))
        duration = now if ended else ticks * dt
        record_extra = dict(stand_in_mode=stand_in, stops=stops, vehicles_gone=deaths, **ended)
        if fallen is not None:
            record_extra["fallen_two_wheelers"] = len(fallen)
        record = _record(city, seed, minutes, soak, preset, counts, duration, incidents, samples, stuck, stuck_seconds,
                         lane_stats, crossing_events, hero_track, staged, finish, station)
        if red_entries is not None:
            entries = red_entries[red_entry_start:red_entry_end]
            count = len(entries)
            observed_s = red_entry_ticks * dt
            record["red_entries"] = entries
            record["red_entries_observed_s"] = observed_s
            record["counts"]["red_entries"] = count
            record["per_hour"]["red_entries"] = round(count * 3600.0 / observed_s, 2) if observed_s else None
        record.update(record_extra)
        return record
    finally:
        contacts.close()
        if city is not None:
            city.tear_down(staged, extras, hero)      # one owner and one order for both drives and the audit
        else:                                         # a roam without a City (older code): nothing was minded
            for hazard in staged:
                hazard.destroy()
            for actor in extras:
                if actor.is_alive:
                    actor.destroy()
            if hero is not None and hero.is_alive:
                hero.destroy()
            for _ in range(5):
                world.tick()


def _place(crossings, wp, at):
    if any(inside(polygon, at.x, at.y) for polygon in crossings):
        return "crossing"
    return "junction" if wp is not None and wp.is_junction else "mid-block"


def _describe(world, road_map, crossings, now, own, other, kind, impulse, hero, staged_ids, staged_kind, blueprint,
              walker_last):
    """One contact as a row: what met what, how fast, where, and for the stand-in whose doing it was."""
    carla = _carla()
    me, them = world.get_actor(own), world.get_actor(other) if other else None
    if me is not None and not me.is_alive:
        me = None
    if them is not None and not them.is_alive:
        them = None
    other_type = kind or (them.type_id if them is not None else "")
    if other_type.startswith("walker."):
        what = "vehicle-pedestrian"
    elif other_type.startswith("vehicle."):
        what = "vehicle-vehicle"
    elif other_type.startswith("static.prop."):
        what = "vehicle-prop"
    elif other_type.split(".")[-1] in PARKED_TYPES:
        what = "vehicle-parked"             # the map's own parked cars, which the Traffic Manager cannot see
    else:
        what = "vehicle-town"
    row = dict(t=round(now, 1), kind=what, self=blueprint.get(own, me.type_id if me else "?"), other=other_type,
               impulse=round(impulse, 1), hero=own == hero.id or other == hero.id,
               staged=(own in staged_ids) or (other in staged_ids),
               staged_kind=staged_kind.get(other) or staged_kind.get(own))
    if me is not None and me.is_alive:
        tf = me.get_transform()
        row.update(x=round(tf.location.x, 1), y=round(tf.location.y, 1), self_mps=round(speed_of(me), 2))
        wp = road_map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        row["junction"] = bool(wp is not None and wp.is_junction)
    if them is not None and them.is_alive:
        if what == "vehicle-pedestrian":
            at = them.get_location()
            last = walker_last.get(other)
            row["other_mps"] = round(last[2], 2) if last else 0.0
            wp = road_map.get_waypoint(at, project_to_road=False, lane_type=carla.LaneType.Driving)
            row["where"] = _place(crossings, wp, at) if wp is not None else "pavement"
            row["vehicle_moving"] = bool(row.get("self_mps", 0.0) > 0.5)
            if me is not None and me.is_alive:
                ahead, right = relative(me.get_transform(), at)
                row.update(walker_ahead_m=round(ahead, 2), walker_right_m=round(right, 2),
                           turning_dps=round(me.get_angular_velocity().z, 1), action=_action(world, me),
                           light=str(me.get_traffic_light_state()).rsplit(".", 1)[-1] if me.is_at_traffic_light() else None)
        elif what == "vehicle-vehicle" and me is not None and me.is_alive:
            row["other_mps"] = round(speed_of(them), 2)
            hitter = _striker(me, them)
            hit = them if hitter is me else me
            ahead, right = relative(hitter.get_transform(), hit.get_location())
            row.update(striker=hitter.type_id, struck=hit.type_id, struck_ahead_m=round(ahead, 2), struck_right_m=round(right, 2),
                       striker_mps=round(speed_of(hitter), 2), struck_mps=round(speed_of(hit), 2),
                       heading_deg=round((hit.get_transform().rotation.yaw - hitter.get_transform().rotation.yaw + 180) % 360 - 180, 1),
                       striker_action=_action(world, hitter), struck_action=_action(world, hit))
            for name, actor in (("striker", hitter), ("struck", hit)):
                tf = actor.get_transform()
                wp, offset, heading = lane_pose(road_map, tf.location, tf.rotation.yaw)
                if wp is not None:
                    row[name + "_lane_offset_m"] = round(offset, 2)
                    row[name + "_lane_heading_deg"] = round(heading, 1)
                    row[name + "_over_line"] = bool(abs(offset) + actor.bounding_box.extent.y > wp.lane_width / 2)
    if row["hero"] and what == "vehicle-vehicle" and them is not None and me is not None:
        car, other_actor = (me, them) if own == hero.id else (them, me)
        tf = car.get_transform()
        wp, offset, heading = lane_pose(road_map, tf.location, tf.rotation.yaw)
        ahead, right = relative(tf, other_actor.get_location())
        other_tf = other_actor.get_transform()
        row.update(hero_mps=round(speed_of(car), 2), hero_offset_m=None if offset is None else round(offset, 2),
                   hero_heading_deg=None if heading is None else round(heading, 1), other_ahead_m=round(ahead, 2),
                   other_right_m=round(right, 2), other_type=other_actor.type_id,
                   other_heading_deg=round((other_tf.rotation.yaw - tf.rotation.yaw + 180) % 360 - 180, 1),
                   hero_other_mps=round(speed_of(other_actor), 2))
        reach = car.bounding_box.extent.x + other_actor.bounding_box.extent.x
        in_front = ahead > reach * 0.6 and abs(right) < car.bounding_box.extent.y + other_actor.bounding_box.extent.y
        proper = offset is not None and abs(offset) < 0.5 and abs(heading) < 10.0
        row["fault"] = ("stand-in" if in_front and speed_of(car) > 0.5 else
                        "traffic" if proper or speed_of(car) < 0.3 else "unclear")
    return row


MANAGER = []                    # the Traffic Manager of the run, for what a vehicle was about to do


def _action(world, vehicle):
    try:
        option = MANAGER[0].get_next_action(vehicle)[0] if MANAGER else None
        return None if option is None else str(option)
    except Exception:                   # a vehicle out of the Traffic Manager's hands has no plan
        return None


def _stop(world, tm, road_map, hero, now):
    """Take the stand-in out of the Traffic Manager's hands and brake it to a stop in its lane (a hard stop, about
    8 m/s^2, not an instant one). Returns what was done."""
    carla = _carla()
    hero.set_autopilot(False, tm.get_port())
    tf = hero.get_transform()
    hero.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False))
    return dict(t=round(now, 1), x=round(tf.location.x, 1), y=round(tf.location.y, 1), angled=False)


def _angle(world, road_map, hero, row):
    """Once stopped, set the stand-in at 20 degrees half into the lane beside, but only when nothing is within
    25 m of that spot (put down in front of a car, it would be a car appearing from nowhere). True when done."""
    carla = _carla()
    wp = road_map.get_waypoint(hero.get_location())
    side = roam.lane_beside(wp)
    sign = 1.0 if side == "right" else -1.0             # the oncoming lane when that is all there is
    right = wp.transform.get_right_vector()
    place = wp.transform.location + right * (sign * 1.4) + carla.Location(z=0.3)
    for other in world.get_actors().filter("vehicle.*"):
        if other.is_alive and other.id != hero.id and other.get_location().distance(place) < 25.0:
            return False
    hero.set_transform(carla.Transform(place, carla.Rotation(yaw=wp.transform.rotation.yaw + sign * 20.0)))
    hero.set_target_velocity(carla.Vector3D())
    hero.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
    row.update(angled=True, into=side)
    return True


def _ahead(world, vehicle, reach=15.0):
    """What stands in front of a vehicle: the nearest road user in its path within reach, as 'kind type speed'."""
    tf = vehicle.get_transform()
    best = None
    for other in world.get_actors():
        if not other.is_alive or other.id == vehicle.id or not other.type_id.startswith(("vehicle.", "walker.")):
            continue
        ahead, right = relative(tf, other.get_location())
        if 0.0 < ahead < reach and abs(right) < 2.5 and (best is None or ahead < best[0]):
            best = (ahead, other)
    if best is None:
        return None
    return f"{best[1].type_id} {best[0]:.1f} m ahead at {speed_of(best[1]):.1f} m/s"


def _striker(a, b):
    """Of two vehicles in contact, the one closing on the other faster: the one that ran into it."""
    pa, pb = a.get_location(), b.get_location()
    gap = max(math.hypot(pb.x - pa.x, pb.y - pa.y), 1e-6)
    ux, uy = (pb.x - pa.x) / gap, (pb.y - pa.y) / gap
    va, vb = a.get_velocity(), b.get_velocity()
    return a if va.x * ux + va.y * uy >= -(vb.x * ux + vb.y * uy) else b


def _mean(values):
    return round(float(np.mean(values)), 2) if values else None


def _record(city, seed, minutes, soak, preset, counts, duration, incidents, samples, stuck, stuck_seconds, lane_stats,
            crossing_events, hero_track, staged, finish, station):
    def count(**match):
        return sum(all(row.get(k) == v for k, v in match.items()) for row in incidents)
    unstaged = [row for row in incidents if not row["staged"]]
    rates = dict(
        vehicle_pedestrian=per_hour(sum(r["kind"] == "vehicle-pedestrian" for r in unstaged), duration),
        vehicle_pedestrian_struck_moving=per_hour(sum(r["kind"] == "vehicle-pedestrian" and r.get("vehicle_moving", True)
                                                      for r in unstaged), duration),
        vehicle_vehicle=per_hour(sum(r["kind"] == "vehicle-vehicle" and not r["hero"] for r in unstaged), duration),
        hero_struck_by_traffic=per_hour(sum(r["kind"] == "vehicle-vehicle" and r["hero"] and r.get("fault") == "traffic"
                                            for r in unstaged), duration),
        hero_contacts_all=per_hour(sum(r["hero"] for r in unstaged if r["kind"] != "vehicle-town"), duration),
        vehicle_prop=per_hour(sum(r["kind"] == "vehicle-prop" for r in unstaged), duration),
        vehicle_town=per_hour(sum(r["kind"] == "vehicle-town" for r in unstaged), duration),
        vehicle_parked=per_hour(sum(r["kind"] == "vehicle-parked" for r in unstaged), duration),
        staged_hit_by_traffic=per_hour(sum(r["staged"] and not r["hero"] for r in incidents), duration))
    staged_hits = Counter(f"{r['staged_kind']}:{r['kind']}" for r in incidents if r["staged"] and not r["hero"])
    involved, strikers = Counter(), Counter()
    for r in unstaged:
        if r["kind"] in ("vehicle-vehicle", "vehicle-pedestrian"):
            involved[r["self"]] += 1
            strikers[r.get("striker", r["self"])] += 1
            if r["kind"] == "vehicle-vehicle":
                involved[r["other"]] += 1
    lanes = {name: dict(width_m=row["wide"], samples=row["n"], mean_abs_offset_m=round(row["offset"] / row["n"], 3),
                        over_line_share=round(row["over"] / row["n"], 3)) for name, row in sorted(lane_stats.items()) if row["n"]}
    life = dict(
        vehicles_listed=_mean(samples["vehicles_listed"]), vehicles_moving=_mean(samples["vehicles_moving"]),
        moving_share=round(float(np.sum(samples["vehicles_moving"]) / max(np.sum(samples["vehicles_listed"]), 1)), 3),
        mean_traffic_kmh=round(3.6 * float(np.mean(samples["traffic_mps"])), 1) if samples["traffic_mps"] else None,
        mean_moving_traffic_kmh=round(3.6 * float(np.mean(samples["moving_traffic_mps"])), 1) if samples["moving_traffic_mps"] else None,
        gridlocked_vehicles=len(stuck), gridlocked_unstaged=sum(not row["behind_hazard"] for row in stuck.values()),
        gridlock_vehicle_s=round(stuck_seconds, 1),
        walkers_walking=_mean(samples["walkers_walking"]), walkers_on_road=_mean(samples["walkers_on_road"]),
        walkers_standing_on_road=_mean(samples["walkers_standing_on_road"]),
        road_entries_per_hour={k: per_hour(v, duration) for k, v in sorted(crossing_events.items())})
    return dict(
        city_stats=None if city is None else dict(city.stats),
        city_version=getattr(roam, "CITY_VERSION", None),
        seed=seed, minutes=minutes, soak=soak, code=CODE,
        preset=preset or (getattr(roam, "DEFAULT_PRESET", None) or "pre-fix code"), traffic=counts,
        simulated_s=round(duration, 1), per_hour=rates,
        counts=dict(incidents=len(incidents), unstaged=len(unstaged), staged_hits=dict(staged_hits),
                    vehicle_pedestrian=count(kind="vehicle-pedestrian", staged=False),
                    vehicle_vehicle=sum(r["kind"] == "vehicle-vehicle" and not r["hero"] for r in unstaged),
                    hero_vehicle=sum(r["kind"] == "vehicle-vehicle" and r["hero"] for r in unstaged),
                    hero_struck_by_traffic=sum(r["kind"] == "vehicle-vehicle" and r["hero"] and r.get("fault") == "traffic"
                                               for r in unstaged),
                    vehicle_prop=count(kind="vehicle-prop", staged=False),
                    vehicle_parked=count(kind="vehicle-parked", staged=False)),
        types_in_contacts=dict(involved.most_common()), strikers=dict(strikers.most_common()), life=life, stuck=list(stuck.values()), lanes=lanes,
        stand_in=dict(route_m=round(finish, 1), reached_m=round(station, 1),
                      cross_track_median_m=_mean([float(np.median(hero_track))]) if hero_track else None,
                      cross_track_p95_m=round(float(np.percentile(hero_track, 95)), 2) if hero_track else None),
        hazards=[dict(kind=h.kind, station_m=round(h.station, 1), placed=bool(h.ready), towed=h.towed,
                      actor_missing_at_s=None if getattr(h, "missing_at", None) is None else round(h.missing_at, 1),
                      actors=len(h.actors), lead_top_kmh=round(3.6 * getattr(h, "lead_top", 0.0), 1),
                      **(h.jaywalk_result(duration) if hasattr(h, "jaywalk_result") else {})) for h in staged],
        incidents=incidents)


def _preflight_rules_engine(rules_engine, preset=None):
    if hasattr(roam, "City") and hasattr(roam, "_preflight_rules_engine"):
        rules = roam.PRESETS[preset] if preset is not None else None
        return roam._preflight_rules_engine(rules_engine, rules)[0]
    if rules_engine not in (None, "python"):
        raise RuntimeError(f"This version of ado.brain.roam does not support --rules-engine {rules_engine}.")
    return "python"


def run(args):
    rules_engine = _preflight_rules_engine(getattr(args, "rules_engine", None), args.preset)
    from crosswalk import runtime
    args.out.mkdir(parents=True, exist_ok=True)
    with runtime.simulator(args.port, map_name=args.town, with_manager=True, physics_only=True) as (world, tm):
        for seed in args.seeds:
            mode = "" if args.stand_in == "drive" else "-" + args.stand_in
            path = args.out / f"seed-{seed}{'-soak' if args.soak else ''}{mode}{'-' + args.tag if args.tag else ''}.json"
            if path.is_file() and not args.again:
                cached = json.loads(path.read_text(encoding="utf8"))
                cached_engine = (cached.get("city_stats") or {}).get("rules_engine", "python")
                if cached_engine != rules_engine:
                    raise RuntimeError(f"{path} uses the {cached_engine} city rules engine. Choose a different --out folder "
                                       f"or --tag for --rules-engine {rules_engine}.")
                continue
            began = time.time()
            record = audit(world, tm, seed, args.minutes, args.length, args.vehicles, args.walkers, args.hazards,
                           soak=args.soak, preset=args.preset, stand_in=args.stand_in, rules_engine=rules_engine)
            record["wall_s"] = round(time.time() - began, 1)
            path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf8")
            print(line(record), flush=True)


def line(record):
    r, life = record["per_hour"], record["life"]
    red_rate = r.get("red_entries")
    red = f" red entries {red_rate:4.1f}" if red_rate is not None else ""
    return (f"seed {record['seed']:3d}{' soak' if record['soak'] else ''} {record['preset']}: per hour ped {r['vehicle_pedestrian']:5.1f} "
            f"veh {r['vehicle_vehicle']:5.1f} hero-by-traffic {r['hero_struck_by_traffic']:4.1f} prop {r['vehicle_prop']:4.1f} "
            f"staged-hit {r['staged_hit_by_traffic']:4.1f}{red} | moving {life['vehicles_moving']}/{life['vehicles_listed']} "
            f"{life['mean_traffic_kmh']} km/h, gridlock {life['gridlocked_unstaged']}, walking {life['walkers_walking']}")


def table(folder, pattern="seed-*.json"):
    """A markdown table over the runs in a folder, and the totals."""
    records = [json.loads(p.read_text(encoding="utf8")) for p in sorted(folder.glob(pattern))]
    head = ("| run | sim min | ped/h | ped struck by moving/h | veh-veh/h | hero struck by traffic/h | hero all/h | prop/h | "
            "parked/h | staged hit by traffic | moving/listed | traffic km/h | moving km/h | gridlocked (unstaged) | walking | "
            "road entries/h (crossing, junction, mid-block) | red entries/h |")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    total = Counter()
    seconds = 0.0
    red_count, red_seconds = 0, 0.0
    for rec in records:
        r, life, c = rec["per_hour"], rec["life"], rec["counts"]
        entries = life["road_entries_per_hour"]
        red_rate = r.get("red_entries")
        if red_rate is not None:
            red_count += c["red_entries"]
            red_seconds += rec["red_entries_observed_s"]
        rows.append(f"| {rec['seed']}{' soak' if rec['soak'] else ''} {rec['preset']} | {rec['simulated_s'] / 60:.0f} | "
                    f"{r['vehicle_pedestrian']} | {r['vehicle_pedestrian_struck_moving']} | {r['vehicle_vehicle']} | "
                    f"{r['hero_struck_by_traffic']} | {r['hero_contacts_all']} | {r['vehicle_prop']} | {r.get('vehicle_parked')} | "
                    f"{sum(c['staged_hits'].values())} {dict(c['staged_hits']) or ''} | {life['vehicles_moving']}/{life['vehicles_listed']} | "
                    f"{life['mean_traffic_kmh']} | {life['mean_moving_traffic_kmh']} | {life['gridlocked_vehicles']} ({life['gridlocked_unstaged']}) | "
                    f"{life['walkers_walking']} | {entries.get('crossing', 0)}, {entries.get('junction', 0)}, "
                    f"{entries.get('mid-block', 0)} | {'–' if red_rate is None else red_rate} |")
        seconds += rec["simulated_s"]
        for key in ("vehicle_pedestrian", "vehicle_vehicle", "hero_vehicle", "hero_struck_by_traffic", "vehicle_prop",
                    "vehicle_parked"):
            total[key] += c.get(key, 0)
        total["ped_moving"] += sum(i["kind"] == "vehicle-pedestrian" and not i["staged"] and i.get("vehicle_moving", True)
                                   for i in rec["incidents"])
        total["staged"] += sum(c["staged_hits"].values())
        total["gridlocked_unstaged"] += life["gridlocked_unstaged"]
    if records:
        red_rate = round(red_count * 3600.0 / red_seconds, 2) if red_seconds else "–"
        rows.append(f"| **all {len(records)}** | {seconds / 60:.0f} | {per_hour(total['vehicle_pedestrian'], seconds)} | "
                    f"{per_hour(total['ped_moving'], seconds)} | {per_hour(total['vehicle_vehicle'], seconds)} | "
                    f"{per_hour(total['hero_struck_by_traffic'], seconds)} | {per_hour(total['hero_vehicle'], seconds)} (veh) | "
                    f"{per_hour(total['vehicle_prop'], seconds)} | {per_hour(total['vehicle_parked'], seconds)} | "
                    f"{total['staged']} | | | | {total['gridlocked_unstaged']} | | | {red_rate} |")
        rows.append("")
        rows.append(f"Counts over {seconds / 3600:.2f} simulated hours: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())) +
                    f". A count of zero bounds the rate below {3.0 * 3600 / max(seconds, 1):.1f} per hour (95%).")
        if red_seconds:
            rows.append(f"Red entry count was {red_count} over {red_seconds:.1f} measured simulated seconds.")
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "table"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--port", type=int, default=2608)
    parser.add_argument("--minutes", type=float, default=10.0, help="simulated minutes per seed")
    parser.add_argument("--length", type=float, default=1200.0, help="route length in metres, as the evaluation drives")
    parser.add_argument("--vehicles", type=int, default=35)
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--hazards", type=int, default=5)
    parser.add_argument("--rules-engine", choices=("python", "native"),
                        help="city traffic rules implementation (default: python)")
    parser.add_argument("--stand-in", choices=STAND_IN, default="drive", help="how the car on the route behaves")
    parser.add_argument("--soak", action="store_true", help="place lane hazards as soon as clear and leave them standing")
    parser.add_argument("--preset", default=None, help="a world preset from ado.brain.roam.PRESETS (default: the city)")
    parser.add_argument("--tag", default="", help="added to the file names, to keep variants apart")
    parser.add_argument("--again", action="store_true", help="run seeds that already have a result")
    parser.add_argument("--pattern", default="seed-*.json", help="for table: which result files")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
    text = table(args.out, args.pattern)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

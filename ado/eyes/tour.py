"""Record a labelled tape in any town, with the car on the simulator's autopilot in busy traffic.

    python -m ado.eyes.tour --town Town10HD_Opt --seed 440 --out <folder>/440-town10 --ticks 3000

The city course (ado.eyes.record) is one route in Town03. This is for
everywhere else: a car of the same model with the same sensors is put down at
a spawn point the seed picks and driven by the Traffic Manager among other
vehicles of every model, walkers, a few standing vehicles at the kerb and
cones and barriers at lane edges. The traffic and the walkers are the free-roam
city's (ado.brain.roam.City: the same fleet, walkers on the pavement, minded
tick by tick so that nobody is run down); --world legacy gives the tour's own
traffic as it was before. Nothing of v0.7's driver or the course is used. The folder gets what a course recording gets (the tape, `scenes.jsonl.gz`
with the planner's ground truth of the same ticks), so `ado.eyes.label`,
`ado.eyes.score` and `ado.eyes.train` read it unchanged. The route in the
scenes header is the path the car actually drove.

--no-cameras records lidar and radar only on a simulator that does not render
(no pictures, no cut-outs of signal heads): enough to teach and score the
detector, and it leaves the rendering GPU alone.
"""
import argparse
import json
import math
import random
import time
import types
from pathlib import Path

from ado.brain import sim

from . import live, record

PROPS = ("static.prop.trafficcone01", "static.prop.trafficcone02", "static.prop.constructioncone",
         "static.prop.streetbarrier", "static.prop.trafficwarning", "static.prop.warningconstruction")
FASTEST_WALKER = 4.0          # m/s: a walker that moved faster between two ticks was moved, it did not walk
STUCK_TICKS = 1500            # the tape ends early when the car has stood this long (150 s): a jam teaches nothing


def walker_velocities(rows, truth, dt=0.1):
    """Give every walker the velocity its positions show. Changes `rows` in place and returns how many were set.

    A walker steered by the simulator's own navigation reports no velocity at all while it walks (measured in
    Town10HD_Opt: 1.2 m/s by positions, 0.0 reported), so labels taken from the simulator would teach the
    detector that people stand still. rows: SceneReader.raw() of consecutive ticks. truth: the tape's rows of
    the same ticks, whose actors carry the simulator's id in the same order.
    """
    last, first, changed = {}, {}, 0
    for row, extra in zip(rows, truth):
        for actor, facts in zip(row["actors"], extra["actors"]):
            if actor[0] != "pedestrian":
                continue
            key, here = facts[0], (actor[1], actor[2])
            if key in last:
                actor[4], actor[5] = round((here[0] - last[key][0]) / dt, 3), round((here[1] - last[key][1]) / dt, 3)
                if math.hypot(actor[4], actor[5]) > FASTEST_WALKER:
                    actor[4], actor[5] = 0.0, 0.0        # put somewhere else by the simulator, not walking
                changed += 1
                if key in first:                      # its first sighting had no earlier place: use this step
                    first.pop(key)[4:6] = actor[4:6]
            else:
                first[key] = actor
            last[key] = here
    return changed


def fix(folder):
    """Apply walker_velocities to a tape recorded before it was built in, and label the tape again."""
    import gzip

    from . import label, tape
    header, rows = sim.load_recording(folder / "scenes.jsonl.gz")
    if header.get("walker_velocity") == "from positions, at most 4 m/s":
        return 0
    changed = walker_velocities(rows, tape.Tape(folder).truth(), header.get("dt", 0.1))
    with gzip.open(folder / "scenes.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in (dict(header, walker_velocity="from positions, at most 4 m/s"), *rows):
            stream.write(json.dumps(row))
            stream.write(chr(10))
    if (folder / "labels.npz").is_file():
        label.label(folder)
    return changed


STAGED = ("stalled", "double-parked", "cones", "bystander")
STALLED = ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.mini.cooper")
VANS = ("vehicle.sprinter.mercedes", "vehicle.ambulance.ford", "vehicle.carlacola.actors", "vehicle.volkswagen.t2*",
        "vehicle.mercedes.sprinter", "vehicle.ford.ambulance", "vehicle.carlamotors.carlacola")
# Big vehicles are a small share of the library, and after a first fine-tune they were what the detector still
# missed standing close by (an ambulance and a lorry, four sightings in ten). --heavy gives them more of the traffic.
HEAVY = ("ambulance", "carlacola", "firetruck", "fuso", "sprinter", "cybertruck", "european_hgv", "t2", "bus", "truck")


def stage(world, rng, count, ego_point):
    """Things a city puts in a lane, as the planner's free-roam harness stages them (ado.brain.roam.Hazard): a car
    stalled in the lane, a van double-parked half out of it, a taper of cones across it, somebody standing at the
    kerb. Returns (actors, {kind: how many})."""
    import carla
    library, road_map = world.get_blueprint_library(), world.get_map()
    lanes = [w for w in road_map.generate_waypoints(15.0) if not w.is_junction and w.lane_type == carla.LaneType.Driving]
    rng.shuffle(lanes)
    made, placed, counts = [], [], {}

    def first(names, where):
        found = [blueprint for name in names for blueprint in library.filter(name)]
        rng.shuffle(found)
        for blueprint in found:
            actor = world.try_spawn_actor(blueprint, where)
            if actor is not None:
                return actor
        return None

    for waypoint in lanes:
        if len(placed) >= count:
            break
        before, after = waypoint.previous(20.0), waypoint.next(25.0)
        here = waypoint.transform.location
        if not before or not after or before[0].is_junction or after[0].is_junction or here.distance(ego_point.location) < 30.0:
            continue
        if any(here.distance(other) < 60.0 for other in placed):
            continue
        beside = [lane for lane in (waypoint.get_left_lane(), waypoint.get_right_lane()) if lane is not None
                  and lane.lane_type == carla.LaneType.Driving and lane.lane_id * waypoint.lane_id > 0]
        kind = STAGED[len(placed) % len(STAGED)]
        if kind in ("stalled", "cones") and not beside:
            kind = "double-parked" if kind == "stalled" else "bystander"     # never close a street's only lane
        pose = waypoint.transform
        right = pose.get_right_vector()
        new = []
        if kind in ("stalled", "double-parked"):
            spot = carla.Transform(pose.location + carla.Location(z=0.35), pose.rotation)
            if kind == "double-parked":
                spot.location += right * 1.35
            actor = first(STALLED if kind == "stalled" else VANS, spot)
            if actor is not None:
                actor.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                new.append(actor)
        elif kind == "cones":
            cone = library.find("static.prop.trafficcone01")
            for along, across in ((0.0, 0.45), (2.5, 0.0), (5.0, -0.45)):
                at = waypoint.next(along)[0].transform if along else pose
                actor = world.try_spawn_actor(cone, carla.Transform(
                    at.location + at.get_right_vector() * (across * waypoint.lane_width) + carla.Location(z=0.2), at.rotation))
                if actor is not None:
                    new.append(actor)
        else:
            edge, lane = waypoint.lane_width / 2, waypoint.get_right_lane()
            while lane is not None and lane.lane_type == carla.LaneType.Driving and lane.lane_id * waypoint.lane_id > 0:
                edge += lane.lane_width
                lane = lane.get_right_lane()
            figures = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
            actor = world.try_spawn_actor(rng.choice(figures), carla.Transform(
                pose.location + right * (edge + 1.6) + carla.Location(z=1.0), carla.Rotation(yaw=pose.rotation.yaw - 90.0)))
            if actor is not None:
                new.append(actor)
        if new:
            made.extend(new)
            placed.append(here)
            counts[kind] = counts.get(kind, 0) + 1
    return made, counts


def populate(world, client, manager, rng, vehicles, walkers, standing, props, ego_point, heavy=0.0, city=None):
    """Put the other road users down. Returns (actors to destroy at the end, walker controllers, counts).

    city: an ado.brain.roam.City. When given, the traffic and the walkers are the free-roam city's own (the same
    fleet, walkers on the pavement, minded tick by tick by city.step), and only the standing vehicles and the
    props are put down here."""
    import carla
    library = world.get_blueprint_library()
    road_map = world.get_map()
    points = [p for p in road_map.get_spawn_points() if p.location.distance(ego_point.location) > 8.0]
    rng.shuffle(points)
    models = sorted(library.filter("vehicle.*"), key=lambda bp: bp.id)
    big = [bp for bp in models if any(name in bp.id for name in HEAVY)] or models
    made, counts = [], dict(vehicles=0, standing=0, props=0, walkers=0)
    city_made, city_brains = [], []
    if city is not None:
        city_made, city_counts = city.populate(vehicles, walkers, [(ego_point.location.x, ego_point.location.y, 8.0)])
        city_brains = [a for a in city_made if a.type_id.startswith("controller.")]
        city_made = [a for a in city_made if not a.type_id.startswith("controller.")]
        counts.update(city_counts)
        vehicles = 0                        # the city's traffic is down; walkers too (below)
    for point in points[:vehicles]:
        blueprint = rng.choice(big if rng.random() < heavy else models)
        if blueprint.has_attribute("color"):
            blueprint.set_attribute("color", rng.choice(sorted(blueprint.get_attribute("color").recommended_values)))
        blueprint.set_attribute("role_name", "autopilot")
        actor = world.try_spawn_actor(blueprint, point)
        if actor is None:
            continue
        actor.set_autopilot(True, manager.get_port())
        manager.vehicle_percentage_speed_difference(actor, rng.uniform(-10.0, 30.0))
        made.append(actor)
        counts["vehicles"] += 1
    # Standing vehicles beside the driving lanes (parking lanes and shoulders), and props on lane edges.
    lanes = road_map.generate_waypoints(12.0)
    rng.shuffle(lanes)
    for waypoint in lanes:
        if counts["standing"] >= standing:
            break
        side = waypoint.get_right_lane()
        if side is None or side.lane_type not in (carla.LaneType.Parking, carla.LaneType.Shoulder) or side.lane_width < 2.2:
            continue
        where = side.transform
        where.location.z += 0.4
        blueprint = rng.choice(big if rng.random() < heavy else models)
        blueprint.set_attribute("role_name", "standing")
        actor = world.try_spawn_actor(blueprint, where)
        if actor is None:
            continue
        actor.apply_control(carla.VehicleControl(hand_brake=True))
        made.append(actor)
        counts["standing"] += 1
    rng.shuffle(lanes)
    for waypoint in lanes:
        if counts["props"] >= props:
            break
        if waypoint.is_junction:
            continue
        right = waypoint.transform.get_right_vector()
        shift = waypoint.lane_width / 2.0 + rng.uniform(0.1, 0.5)
        where = carla.Transform(waypoint.transform.location + carla.Location(right.x * shift, right.y * shift, 0.2),
                                carla.Rotation(yaw=waypoint.transform.rotation.yaw + rng.uniform(-20.0, 20.0)))
        actor = world.try_spawn_actor(library.find(rng.choice(PROPS)), where)
        if actor is not None:
            made.append(actor)
            counts["props"] += 1
    if city is not None:
        return made + city_made, city_brains, counts
    walker_models = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
    people = []
    for _ in range(walkers * 3):
        if len(people) >= walkers:
            break
        place = world.get_random_location_from_navigation()
        if place is None:
            break                           # this town has no walker navigation
        blueprint = rng.choice(walker_models)
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "true")
        actor = world.try_spawn_actor(blueprint, carla.Transform(place + carla.Location(z=0.3)))
        if actor is not None:
            people.append(actor)
    world.tick()
    controllers = []
    brain = library.find("controller.ai.walker")
    for person in people:
        controller = world.spawn_actor(brain, carla.Transform(), attach_to=person)
        controllers.append(controller)
    world.tick()
    for controller in controllers:
        controller.start()
        target = world.get_random_location_from_navigation()
        if target is not None:
            controller.go_to_location(target)
        controller.set_max_speed(rng.uniform(1.0, 1.9))
    counts["walkers"] = len(people)
    return made + people, controllers, counts


def relocate(world, ego, rng):
    """Put the car down at a spawn point with no vehicle near it. True when one was found."""
    import carla
    points = world.get_map().get_spawn_points()
    rng.shuffle(points)
    others = [actor.get_location() for actor in world.get_actors().filter("vehicle.*") if actor.id != ego.id]
    for point in points:
        if all(point.location.distance(other) > 12.0 for other in others):
            ego.set_transform(point)
            ego.set_target_velocity(carla.Vector3D())
            return True
    return False


def run(world, manager, args):
    import carla
    rng = random.Random(args.seed)
    client = None
    world.set_weather(getattr(carla.WeatherParameters, live.WEATHER))
    city = None
    if args.world == "legacy":
        manager.set_random_device_seed(args.seed)
        manager.set_global_distance_to_leading_vehicle(2.0)
        world.set_pedestrians_seed(args.seed)
        world.set_pedestrians_cross_factor(args.crossing)
    else:
        from ado.brain import roam                    # the free-roam city: same fleet, walkers and minding
        city = roam.City(world, manager, random.Random(rng.random()), args.seed, roam.PRESETS[args.world])
    library = world.get_blueprint_library()
    points = world.get_map().get_spawn_points()
    start = points[rng.randrange(len(points))]
    blueprint = library.find("vehicle.lincoln.mkz")
    blueprint.set_attribute("role_name", "hero")
    ego = world.spawn_actor(blueprint, start)
    others, controllers, rig = [], [], None
    try:
        staged, staged_counts = stage(world, rng, args.hazards, start)
        others, controllers, counts = populate(world, client, manager, rng, args.vehicles, args.walkers, args.standing,
                                               args.props, start, args.heavy, city=city)
        minded = types.SimpleNamespace(kind="staged", actors=staged)     # the city keeps clear of these
        others, counts = staged + others, dict(counts, staged=staged_counts)
        ego.set_autopilot(True, manager.get_port())
        manager.vehicle_percentage_speed_difference(ego, 0.0)
        manager.auto_lane_change(ego, True)
        rig = live.Rig(world, ego, cameras=not args.no_cameras)
        reader = sim.SceneReader(world, ego, [start.location])
        recorder = record.Recorder(None, reader)
        recorder.folder, recorder.views = args.out, not args.no_cameras
        if args.no_cameras:
            recorder.lidars = ("top",)
        for _ in range(20):                               # let everything settle and the sensors start
            rig.read(world.tick())
        record.Tap.rig = rig
        sim.watch_memory()
        path, stood, started, ended, moved_at, driven = [], 0, time.time(), "complete", [], 0.0
        for tick in range(args.ticks):
            frame = world.tick()
            if city is not None:
                city.step(tick * 0.1, hero=ego, staged=[minded], command_hero=True)   # the car drives as traffic does
            record.Tap.latest, record.Tap.frame = rig.read(frame), frame
            raw = reader.raw()
            recorder.rows.append(raw)
            recorder._tape(raw)
            x, y = raw["ego"][0], raw["ego"][1]
            if not path or math.hypot(x - path[-1][0], y - path[-1][1]) >= 1.0:
                if path and math.hypot(x - path[-1][0], y - path[-1][1]) < 5.0:
                    driven += math.hypot(x - path[-1][0], y - path[-1][1])
                path.append((round(x, 3), round(y, 3)))
            stood = stood + 1 if math.hypot(raw["ego"][3], raw["ego"][4]) < 0.2 else 0
            # The Traffic Manager jams in a busy town (a walker standing in a junction holds a car for good).
            # A car that has stood this long without a red light is put down somewhere else and the tape goes on.
            waiting = str(ego.get_traffic_light_state()).endswith("Red")
            if (stood >= args.unstick and not waiting) or stood >= 3 * args.unstick:
                if relocate(world, ego, rng):
                    moved_at.append(tick)
                    stood = 0
            if tick % 250 == 0:
                print(f"tick {tick} of {args.ticks}: {len(raw['actors'])} road users within reach, "
                      f"{driven:.0f} m driven, wall {time.time() - started:.0f} s", flush=True)
            if stood >= STUCK_TICKS:
                ended = "stood too long"
                break
        reader.route = path if len(path) > 1 else [path[0], (path[0][0] + 1.0, path[0][1])]
        recorder.save(args.out / "scenes.jsonl.gz", seed=args.seed, town=args.town, driver="traffic manager autopilot")
        fix(args.out)                                     # walkers get the velocity their positions show
        return dict(town=args.town, seed=args.seed, ticks=len(recorder.rows), ended=ended, driven_m=round(driven),
                    world=args.world, city=None if city is None else dict(city.stats),
                    put_elsewhere_at_ticks=moved_at,
                    cameras=not args.no_cameras, weather=live.WEATHER, spawned=counts, collisions=rig.collisions(),
                    wall_seconds=round(time.time() - started, 1))
    finally:
        if rig is not None:
            rig.close()
        for controller in controllers:
            controller.stop()
        for actor in [*controllers, *others, ego]:
            if actor.is_alive:
                actor.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--town", default="Town10HD_Opt")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fix", type=Path, nargs="+", metavar="FOLDER",
                        help="no recording: give the walkers of these earlier tapes the velocity their positions show")
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--vehicles", type=int, default=50)
    parser.add_argument("--walkers", type=int, default=70)
    parser.add_argument("--standing", type=int, default=10, help="vehicles left standing in parking lanes and on shoulders")
    parser.add_argument("--props", type=int, default=14, help="cones and barriers on lane edges")
    parser.add_argument("--hazards", type=int, default=8,
                        help="things staged in a lane: stalled cars, double-parked vans, cone tapers, people at the kerb")
    parser.add_argument("--heavy", type=float, default=0.0,
                        help="share of the traffic and of the standing vehicles drawn from vans, lorries and buses only")
    parser.add_argument("--crossing", type=float, default=0.15,
                        help="legacy world only: share of walkers that may cross the road anywhere")
    parser.add_argument("--world", default="city",
                        help="'city' (default): traffic and walkers as ado.brain.roam.City builds and minds them, or "
                             "another of its presets; 'legacy': the tour's own traffic as before 30 November 2026")
    parser.add_argument("--unstick", type=int, default=300,
                        help="ticks the car may stand without a red light before it is put down elsewhere")
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--port", type=int, default=2468)
    parser.add_argument("--quality", default="Low")
    args = parser.parse_args(argv)
    if args.fix:
        for folder in args.fix:
            print(f"ADO_EYES_TOUR_FIXED {folder.name}: {fix(folder)} walker sightings", flush=True)
        return 0
    if args.seed is None or args.out is None:
        parser.error("--seed and --out are needed to record")
    if (args.out / "eyes.json").is_file():
        parser.error(f"{args.out} already holds a tape")
    from crosswalk.runtime import simulator
    args.out.mkdir(parents=True, exist_ok=True)
    with simulator(args.port, quality=args.quality, with_manager=True, physics_only=args.no_cameras,
                   map_name=args.town) as (world, manager):
        summary = run(world, manager, args)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    print("ADO_EYES_TOUR " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

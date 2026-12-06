"""Drive the planner in CARLA: build its scene from simulator ground truth and follow the chosen path.

The planner was trained on Waymo records, where every road user is a labelled
box. Until ADO has its own perception network, this module gives the planner
the same thing from the simulator: exact boxes, lane centres and light states.
That tests the planner alone. It is not a sensor-driven drive.

Two pieces here are hand-written and sit in the driving path: picking the
candidate with the highest confidence, and `Follower`, which turns the chosen
path into steering and pedals. Neither looks at other road users.

Everything in the first half takes plain numbers in CARLA's own convention
(left-handed, +y right, yaw in degrees) and converts once, so it can be tested
without the simulator. NumPy only; `carla` is never imported.
"""
import gzip
import json
import math

import numpy as np

from . import scene

LIGHTS = {"Red": "red", "Yellow": "yellow", "Green": "green"}
BICYCLES = ("crossbike", "omafiets", "century", "bike")
# CARLA boxes a walker by its torso (about 0.4 m). Waymo's labels span the whole person, limbs included.
PEDESTRIAN_BOX = 0.8
EGO_FRONT_TRAINED = 2.4            # centre to front bumper assumed when obstacle samples were made (train.EGO_FRONT)


def box_centre(x, y, yaw_deg, offset_x, offset_y):
    """World position of a bounding-box centre given the actor origin and the box offset in the actor frame."""
    yaw = math.radians(yaw_deg)
    return (x + offset_x * math.cos(yaw) - offset_y * math.sin(yaw),
            y + offset_x * math.sin(yaw) + offset_y * math.cos(yaw))


def agent_row(kind, x, y, yaw_deg, vx, vy, half_length, half_width, offset_x=0.0, offset_y=0.0):
    """One road user in CARLA terms -> a row for scene.pack_agents (right-handed, box centre)."""
    cx, cy = box_centre(x, y, yaw_deg, offset_x, offset_y)
    px, py, heading = scene.from_carla(cx, cy, yaw_deg)
    length, width = 2.0 * half_length, 2.0 * half_width
    if kind == "pedestrian":
        length, width = max(length, PEDESTRIAN_BOX), max(width, PEDESTRIAN_BOX)
    return (kind, px, py, heading, float(vx), -float(vy), length, width)


def ego_frame(x, y, yaw_deg, offset_x=0.0, offset_y=0.0):
    return scene.Frame(*scene.from_carla(*box_centre(x, y, yaw_deg, offset_x, offset_y), yaw_deg))


def mirror(points):
    """CARLA world points (N, 2) -> right-handed world points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points * np.array([1.0, -1.0])


def build_sample(frame, speed, agents, lights, pieces, route_path, limit_mps=None, *, route_station=None):
    """frame: ego_frame(). agents: agent_row() rows. lights: (state, x, y) with CARLA world stop points.
    pieces: scene.lane_pieces() of right-handed lanes. route_path: right-handed world polyline. Returns a sample or None."""
    route = scene.route_from_path(route_path, frame, route_station=route_station)
    if route is None:
        return None
    controls = [(name, float(x), -float(y)) for name, x, y in lights]
    sample = scene.make_sample(float(speed), frame, agents, pieces, controls, route, limit_mps=limit_mps)
    sample["frame"] = frame              # not a model input; lets a recording express later positions in this frame
    return sample


def lanes_from_map(road_map, spacing=scene.LANE_SPACING, *, pass_v2=False):
    """Every driving-lane centre of a carla.Map as {id: (right-handed points every `spacing` m, exit ids)}.

    Junction connectors are lanes too, as in Waymo's maps. Works on a map
    loaded from an OpenDRIVE file, so it needs no running simulator.
    """
    segments = [(a, b) for a, b in road_map.get_topology() if str(a.lane_type) == "Driving"]
    lanes, starts = {}, []
    for index, (start, end) in enumerate(segments):
        key = (start.road_id, start.section_id, start.lane_id)
        # A topology edge can end before the next waypoint with the same lane key.
        # In that case appending its endpoint after the overshoot creates a backwards piece.
        direction = 0
        if pass_v2 and start.road_id == end.road_id:
            direction = (end.s > start.s) - (end.s < start.s)
        points, at = [start], start
        for _ in range(5000):
            onward = at.next(spacing)
            if not onward:
                break
            at = onward[0]
            if (at.road_id, at.section_id, at.lane_id) != key:
                break
            if direction and direction * (at.s - end.s) >= 0.0:
                break
            points.append(at)
        xy = [(p.transform.location.x, p.transform.location.y) for p in points]
        xy.append((end.transform.location.x, end.transform.location.y))
        line = scene.resample(mirror(xy), spacing)
        if len(line) > 1:
            lanes[index] = [line, ()]
            starts.append((index, line[0]))
    first = np.array([p for _, p in starts])
    ids = np.array([i for i, _ in starts])
    for index, (line, _) in lanes.items():
        near = np.hypot(*(first - line[-1]).T) < 0.5
        lanes[index][1] = tuple(int(i) for i in ids[near] if i != index)
    return {index: (line, exits) for index, (line, exits) in lanes.items()}


def map_lane_pieces(road_map, *, pass_v2=False):
    """Prepare one CARLA map for repeated packing of planner samples."""
    if pass_v2:
        return scene.lane_pieces(lanes_from_map(road_map, pass_v2=True), pass_v2=True)
    return scene.lane_pieces(lanes_from_map(road_map))


def actor_kind(type_id, wheels=4):
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id.startswith("vehicle."):
        return "cyclist" if int(wheels) == 2 and any(name in type_id for name in BICYCLES) else "vehicle"
    if type_id.startswith("static.prop."):
        return "object"                 # a cone or a barrier board: a box with no kind
    return None


def pack(raw, offset, pieces, path, *, route_station=None):
    """Pack a raw tick against the recorded route, or a local path with an explicit station."""
    x, y, yaw, vx, vy = raw["ego"]
    frame = ego_frame(x, y, yaw, *offset)
    limit_kmh = raw.get("posted_limit_kmh", (raw.get("planner") or {}).get("posted_limit_kmh"))
    if route_station is None:
        route_station = raw.get("route_station_m")
    return build_sample(frame, math.hypot(vx, vy), [agent_row(*row) for row in raw["actors"]], raw["lights"], pieces,
                        path, limit_mps=None if limit_kmh is None else float(limit_kmh) / 3.6, route_station=route_station)


def readable_lights(lights, ego, table, cameras):
    """Of the light rows [state, x, y] a tick lists, those whose signal head a camera on the car could read.

    The simulator knows the state of every light within reach, most of which face other streets. A driver that
    reads sensors only ever gets the ones it can see, so the planner is trained and tested on those.
    table, cameras: the map's light table and the car's camera layout (ado.eyes.record.light_table, rig_layout).
    """
    from ado.eyes.lights import in_view
    seen = in_view(table, ego[0], ego[1], ego[2], cameras)
    points = np.array([stop for stops in seen.values() for stop in stops], dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return []
    return [row for row in lights if np.hypot(*(points - np.array(row[1:3], dtype=np.float64)).T).min() < 0.5]


EYES_REACH = (100.0, 100.0, 52.0)     # m behind, ahead and to either side that the sensor stack's detector covers
EYES_REACH_E7 = (48.0, 80.0, 52.0)    # the same for the detectors up to e7, whose grid was shorter


def within_reach(actors, ego, reach=EYES_REACH):
    """Of the road-user rows [kind, x, y, ...] a tick lists, those inside the box the detector covers round the car.

    The simulator lists every road user within 100 m all round. The detector's grid is 52 m to either side (and up
    to e7 ended 48 m behind the car, so a car coming up fast in the next lane was not there until late). A planner
    tested on the full list is flattered.
    """
    behind, ahead, aside = reach
    cos, sin = math.cos(math.radians(ego[2])), math.sin(math.radians(ego[2]))
    kept = []
    for row in actors:
        dx, dy = row[1] - ego[0], row[2] - ego[1]
        along, across = dx * cos + dy * sin, -dx * sin + dy * cos
        if -behind <= along <= ahead and abs(across) <= aside:
            kept.append(row)
    return kept


def committed_gb():
    """Memory this process has committed, in GB (Windows; 0 elsewhere)."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                     "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                     "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PagefileUsage / 2 ** 30
    except Exception:
        pass
    return 0.0


def watch_memory(limit_gb=6.0, every=2.0):
    """Stop this process outright once it has committed more than `limit_gb`. Returns the watching thread.

    The simulator's client steers walkers itself, inside `world.tick()`. Three times on 29 November 2026 one tick
    never came back and the process committed 42 to 85 GB in a few minutes (each time just after the client said
    a walker "could not be found in the registry"), which took other programs on the PC down with it. A check
    between ticks cannot see that, so a thread does it. The cause is not known: Town10HD tour seed 411 does it
    every time a little after tick 250, also with walkers that cannot die.
    """
    import os
    import subprocess
    import threading
    import time

    def watch():
        while True:
            time.sleep(every)
            used = committed_gb()
            if used > limit_gb:
                print(f"ADO_MEMORY_STOP this process committed {used:.1f} GB (limit {limit_gb:.0f}): stopped", flush=True)
                if os.name == "nt":             # the simulator this process started goes with it, or it keeps its port
                    subprocess.call(["taskkill", "/F", "/T", "/PID", str(os.getpid())],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os._exit(86)

    for thread in threading.enumerate():
        if thread.name == "memory-watch":
            return thread
    thread = threading.Thread(target=watch, daemon=True, name="memory-watch")
    thread.start()
    return thread


STOP_AT_JUNCTION = False   # set by a harness: list each light's stop point at the junction's edge, not where the map has it


def stop_location(waypoint, short=3.0):
    """Where a light's stop point is listed. The map's own point, or with STOP_AT_JUNCTION the place `short`
    metres before the lane runs into its junction: in Town10 the map's points lie 5 to 7 m back from there, and a
    car that leaves its usual gap to them stops a car's length and more short of the line."""
    at = waypoint.transform.location
    if not STOP_AT_JUNCTION:
        return at
    here, gone = waypoint, 0.0
    while gone < 12.0 and not here.is_junction:
        ahead = here.next(0.5)
        if not ahead:
            break
        here, gone = ahead[0], gone + 0.5
    if not here.is_junction or gone <= short:
        return at
    back = waypoint.next(gone - short)
    return back[0].transform.location if back else at


class SceneReader:
    """Reads the live world. This is the only part that touches simulator objects."""
    REACH = 100.0
    route_station = None         # optional tracked projection from the first point of self.path
    record_world = False         # also list every road user and signal within REACH, with ids (see raw)

    def __init__(self, world, ego, route, road_map=None, readable=False, hold=0.0, eyes_reach=False, *, pass_v2=False):
        self.world, self.ego, self.eyes_reach = world, ego, eyes_reach
        self.table = self.cameras = None
        # With readable lights: seconds a light stays listed, in the colour last read, after it was last readable.
        # The sensor stack does the same (ado.eyes.runtime.LightWatch holds a read for 2 s), so a head that is
        # briefly out of every camera's view is not taken for no light at all.
        self.hold, self._read = float(hold), {}
        if readable:                      # list only the lights a camera on the car could read
            from ado.eyes.record import light_table, rig_layout
            self.table, self.cameras = light_table(world), rig_layout()["cameras"]
        road_map = road_map or world.get_map()
        self.map_name = road_map.name.rsplit("/", 1)[-1]
        self.pieces = map_lane_pieces(road_map, pass_v2=pass_v2)
        self.pass_v2 = pass_v2
        self.route = [(round(p.x, 3), round(p.y, 3)) for p in route]
        self.path = mirror(self.route)
        self.lights = []
        for light in world.get_actors().filter("traffic.traffic_light"):
            stops = [(round(at.x, 3), round(at.y, 3)) for at in map(stop_location, light.get_stop_waypoints())]
            if stops:
                self.lights.append((light, stops))
        box = ego.bounding_box
        self.offset = (box.location.x, box.location.y)
        self.front = box.extent.x          # box centre to front bumper; compare with EGO_FRONT_TRAINED

    def raw(self):
        """Everything the planner's sample is built from, as plain CARLA numbers that can be saved and repacked.

        With record_world set, two more lists are kept for replaying the world with the car somewhere else:
        world_actors, every road user within REACH as [id, kind, x, y, ...] before the detector's box is applied,
        and world_lights, every signal stop within REACH as [light id, state, x, y] before the cameras' view is."""
        pose, velocity = self.ego.get_transform(), self.ego.get_velocity()
        here = pose.location
        actors, everyone = [], []
        for actor in self.world.get_actors():
            if actor.id == self.ego.id or getattr(actor, "parent", None) is not None:
                continue                # the ego itself, and anything mounted on a vehicle
            kind = actor_kind(actor.type_id, actor.attributes.get("number_of_wheels", 4))
            if kind is None:
                continue
            at = actor.get_transform()
            if math.hypot(at.location.x - here.x, at.location.y - here.y) > self.REACH:
                continue
            box, speed = actor.bounding_box, actor.get_velocity()
            actors.append([kind, *(round(v, 3) for v in (
                at.location.x, at.location.y, at.rotation.yaw, speed.x, speed.y,
                box.extent.x, box.extent.y, box.location.x, box.location.y))])
            if self.record_world:
                everyone.append([actor.id, *actors[-1]])
        lights, every_light = [], []
        for light, stops in self.lights:
            name = LIGHTS.get(str(light.get_state()).rsplit(".", 1)[-1])
            if name:
                near = [[name, x, y] for x, y in stops if math.hypot(x - here.x, y - here.y) <= self.REACH]
                lights.extend(near)
                if self.record_world:
                    every_light.extend([light.id, *row] for row in near)
        ego = [round(v, 3) for v in (here.x, here.y, pose.rotation.yaw, velocity.x, velocity.y)]
        if self.eyes_reach:
            actors = within_reach(actors, ego)
        if self.table is not None:
            lights = readable_lights(lights, ego, self.table, self.cameras)
            if self.hold > 0:
                lights = self._held(lights, self.world.get_snapshot().timestamp.elapsed_seconds)
        raw = dict(ego=ego, actors=actors, lights=lights, posted_limit_kmh=float(self.ego.get_speed_limit()))
        if self.record_world:
            raw.update(world_actors=everyone, world_lights=every_light)
        return raw

    def _held(self, lights, now):
        for name, x, y in lights:
            self._read[(x, y)] = (name, now)
        listed = {(x, y) for _, x, y in lights}
        self._read = {at: read for at, read in self._read.items() if now - read[1] <= self.hold + 1e-6}
        return lights + [[name, x, y] for (x, y), (name, _) in self._read.items() if (x, y) not in listed]

    def sample(self):
        return pack(self.raw(), self.offset, self.pieces, self.path, route_station=self.route_station)


class Follower:
    """Turns a planned path into steering and pedals. Tracks the plan and nothing else.

    path: (steps, 2) box-centre positions in the ego frame (+y left) at 0.5 s
    intervals. Returns CARLA's (steer, throttle, brake), where +steer is right.
    """

    # Path curvature (1/m) the car really turns per unit of steering command, by speed (m/s). Measured from
    # recorded drives of this car (yaw rate over speed against the command); it turns less the faster it goes.
    TURN_SPEEDS, TURN_PER_STEER = (3.0, 5.0, 7.0, 9.0), (0.342, 0.334, 0.317, 0.305)

    def __init__(self, wheelbase=2.85, dt=0.1, drag_by_speed=False, near_in_bends=False, stop_where_planned=False,
                 smooth=False):
        self.wheelbase, self.dt, self.drag_by_speed, self.near_in_bends = wheelbase, dt, drag_by_speed, near_in_bends
        self.stop_where_planned = stop_where_planned
        self.smooth = bool(smooth)
        self.steer = self.carry = self._wanted = self._prev_dsteer = 0.0
        self._braking = False
        self._thr_on = False
        self._pedal_hold = 0

    # What the pedals really do, measured from recorded drives of this car: the acceleration (m/s2) the car
    # settles at for a throttle position, and the deceleration per unit of brake.
    PULL, THROTTLE = (-0.4, 0.0, 0.25, 0.6, 1.2, 1.85, 2.6, 3.9), (0.0, 0.12, 0.20, 0.30, 0.40, 0.52, 0.65, 0.75)
    BRAKING_PER_UNIT = 6.6
    # How fast the car slows by itself with both pedals up, by speed (m/s). Measured the same way: it barely slows
    # at a crawl, so a single figure (0.4) leaves it rolling past where the plan stops.
    DRAG_SPEEDS, DRAG = (1.0, 2.5, 4.0, 6.5, 10.0), (0.15, 0.15, 0.30, 0.44, 0.80)
    NEAR, TURNED = 2.5, 0.3     # m: the nearest the aim point is brought; rad: a step of the plan this far off straight
    SETTLE = 0.75          # s: the plan's speed between 0.5 s and 1.0 s from now is due at this point

    def control(self, path, speed):
        path = np.vstack([[0.0, 0.0], np.asarray(path, dtype=np.float64)])
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        # Aim for the speed the plan holds between 0.5 s and 1.0 s from now, reached when that time comes, and
        # ask the pedals for exactly the acceleration that takes. The carried term removes what is left over.
        target = (along[2] - along[1]) / scene.FUTURE_DT
        error = target - speed
        self.carry = float(np.clip(self.carry + 0.15 * error * self.dt, -0.5, 0.5))
        wanted = error / self.SETTLE + self.carry
        if self.stop_where_planned and along[-1] - along[-2] < 0.05 and speed > 0.2:
            # The plan ends standing still a known distance on. Matching its speed half a second ahead never gets
            # there: each new plan rolls on a little before it stops, and the car creeps a metre a second over a
            # stop line. Brake at least hard enough to be at rest within the distance the plan covers.
            wanted = min(wanted, -speed ** 2 / (2.0 * max(float(along[-1]), 0.15)))
        if self.smooth:
            # Instant response to real braking (wanted < -0.5); smooth brief 10 Hz cruise/perception jitter.
            if wanted < -0.5:
                self._wanted = wanted
            else:
                self._wanted = 0.25 * wanted + 0.75 * self._wanted
            wanted = self._wanted
        throttle = float(np.interp(wanted, self.PULL, self.THROTTLE))
        drag = float(np.interp(speed, self.DRAG_SPEEDS, self.DRAG)) if self.drag_by_speed else 0.4
        brake = float(np.clip(-(wanted + drag) / self.BRAKING_PER_UNIT, 0.0, 1.0))
        if self.smooth:
            # Suppress brief throttle/brake overlap after firm braking without interrupting steady cruise throttle (~0.12).
            if brake > 0.10:
                throttle = 0.0
                self._braking = True
            elif self._braking and wanted < 0.08:
                throttle = 0.0
            else:
                self._braking = False
                if brake < 0.07:
                    brake = 0.0
        if along[-1] < 0.5 and speed < 0.5:                 # the plan is to stay put
            throttle, brake, self.carry, self._wanted = 0.0, 1.0, 0.0, -1.0
            self._braking = True
        reach = min(float(np.clip(speed, 4.0, 10.0)), along[-1])
        if self.near_in_bends and reach > self.NEAR:
            # Aiming a car's length or two ahead cuts a tight corner by a metre: the straight line to the aim point
            # runs inside the bend. Where the plan turns away, aim no further than the point where it does.
            steps = np.diff(path, axis=0)
            away = np.abs(np.arctan2(steps[:, 1], steps[:, 0])) > self.TURNED
            away &= np.hypot(*steps.T) > 0.05               # a step this short has no direction
            if away.any():
                reach = max(min(reach, float(along[int(away.argmax())])), self.NEAR)
        if reach > 1.0:                                     # a shorter plan gives no direction: keep the wheel
            aim = np.array([np.interp(reach, along, path[:, 0]), np.interp(reach, along, path[:, 1])])
            aim[0] += 0.5 * self.wheelbase                  # measured from the rear axle
            curvature = 2.0 * aim[1] / float(aim @ aim)      # of the circle from the rear axle through the aim point
            turn = float(np.interp(speed, self.TURN_SPEEDS, self.TURN_PER_STEER))
            raw_steer = float(np.clip(-curvature / turn, -1.0, 1.0))
            if self.smooth:
                max_step = 0.036 if speed > 2.0 else 0.06
                self.steer = float(np.clip(raw_steer, self.steer - max_step, self.steer + max_step))
            else:
                self.steer = raw_steer
        return self.steer, throttle, brake


class Driver:
    """Planner plus follower behind the observer interface of crosswalk.drive.episode."""

    def __init__(self, planner, reader, follower=None):
        self.planner, self.reader, self.follower = planner, reader, follower or Follower()
        self.last_info = None             # crosswalk.drive.episode copies this into each trace row

    def observe_and_predict(self, *_, **__):
        sample = self.reader.sample()
        if sample is None:
            raise RuntimeError("The route no longer passes the car, so the planner has no input.")
        paths, confidence = self.planner.plan(sample)
        chosen = int(confidence.argmax())
        control = self.follower.control(paths[chosen], float(sample["ego"][0]))
        self.last_info = dict(chosen=chosen, confidence=round(float(confidence[chosen]), 4),
                              planned_travel_m=round(float(np.hypot(*paths[chosen][-1])), 3),
                              posted_limit_kmh=round(float(self.reader.ego.get_speed_limit()), 2))
        return control


class Recorder:
    """Wraps another driver's observer and notes what the planner would have seen on every tick.

    The wrapped driver still does all the driving. The raw rows are saved, so
    how they become planner samples can change without driving again.
    """

    def __init__(self, inner, reader):
        self._inner, self._reader = inner, reader
        self.rows = []

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name not in ("observe", "observe_and_predict"):
            return value

        def noted(*args, **kwargs):
            self.rows.append(self._reader.raw())
            return value(*args, **kwargs)
        return noted

    def save(self, path, dt=0.1, **header):
        reader = self._reader
        first = dict(header, map=reader.map_name, dt=dt, offset=list(reader.offset), route=reader.route,
                     scene=scene.VERSION)
        if getattr(reader, "pass_v2", False) is True:
            first["pass_v2"] = True
        with gzip.open(path, "wt", encoding="utf8") as stream:
            for row in (first, *self.rows):
                stream.write(json.dumps(row))
                stream.write(chr(10))


def load_recording(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        header = json.loads(next(stream))
        return header, [json.loads(line) for line in stream]


def nudged(raw, sideways, turn_deg, faster):
    """The same tick with the car `sideways` metres to its left, turned `turn_deg` to the left and `faster` m/s quicker."""
    x, y, yaw, vx, vy = raw["ego"]
    heading = math.radians(yaw)
    x, y = x + sideways * math.sin(heading), y - sideways * math.cos(heading)      # CARLA's +y is the car's right
    speed = max(0.0, math.hypot(vx, vy) + faster)
    yaw -= turn_deg                                                              # CARLA yaw grows clockwise
    moved = dict(raw, ego=[x, y, yaw, speed * math.cos(math.radians(yaw)), speed * math.sin(math.radians(yaw))])
    if sideways or turn_deg:
        moved.pop("route_station_m", None)          # the caller can project the changed pose on the known branch
    return moved


RETURN = 1.0 - np.clip(np.arange(1, scene.FUTURE_STEPS + 1) / 6.0, 0.0, 1.0) ** 2 * (
    3.0 - 2.0 * np.clip(np.arange(1, scene.FUTURE_STEPS + 1) / 6.0, 0.0, 1.0))   # share of a nudge left after each step


class Route:
    """The course's centre line in CARLA terms, for placing the car at a distance along it."""

    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self._segments = np.diff(self.points, axis=0)
        self.along = np.concatenate([[0.0], np.cumsum(np.hypot(*self._segments.T))])

    def station(self, x, y):
        """Distance along the line of the point on it nearest to (x, y)."""
        a, ab = self.points[:-1], self._segments
        t = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0.0, 1.0)
        gap = np.hypot(*(a + t[:, None] * ab - np.array([x, y])).T)
        best = int(gap.argmin())
        return float(self.along[best] + t[best] * (self.along[best + 1] - self.along[best]))

    def station_near(self, x, y, station, reach):
        """Project onto the portion of the route within `reach` of a known station."""
        along = self.along
        lo, hi = max(0.0, station - reach), min(along[-1], station + reach)
        first = max(0, int(np.searchsorted(along, lo, side="left")) - 1)
        last = min(len(along) - 1, int(np.searchsorted(along, hi, side="right")))
        segments = slice(first, last)
        start = along[segments]
        length = along[first + 1:last + 1] - start
        a, ab = self.points[segments], self._segments[segments]
        relative = np.array([x, y]) - a
        safe_length = np.maximum(length, 1e-9)
        fraction = np.clip((relative * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12),
                           np.maximum(lo - start, 0.0) / safe_length,
                           np.minimum(hi - start, length) / safe_length)
        projected = start + fraction * length
        delta = fraction[:, None] * ab - relative
        gap_squared = (delta * delta).sum(axis=1)
        # Coincident projections stay on the branch closest to the known station.
        best = np.lexsort((np.abs(projected - station), gap_squared))[0]
        return float(projected[best])

    def at(self, station):
        """(x, y, yaw in degrees) on the line at a distance along it."""
        station = float(np.clip(station, 0.0, self.along[-1]))
        index = int(np.clip(np.searchsorted(self.along, station, side="right") - 1, 0, len(self.points) - 2))
        step = self.points[index + 1] - self.points[index]
        return (float(np.interp(station, self.along, self.points[:, 0])),
                float(np.interp(station, self.along, self.points[:, 1])), math.degrees(math.atan2(step[1], step[0])))

    def clear(self, first, last, actors, margin=2.5):
        """True when no recorded road user or object is within `margin` of the line between two distances along it."""
        stations = np.arange(max(first, 0.0), max(last, 0.0) + 0.5, 1.0)
        line = np.column_stack([np.interp(stations, self.along, self.points[:, 0]),
                                np.interp(stations, self.along, self.points[:, 1])])
        return all(np.hypot(*(line - np.array(actor[1:3])).T).min() > margin for actor in actors)


PULL_AWAY = 1.8        # m/s2: how briskly a stalled copy is shown getting back up to the driver's pace


def training_samples(header, rows, pieces, keep=None, nudges=0, seed=0, stalled=0.0, set_back=0.0):
    """Pair each recorded tick with where the car was over the next four seconds. Returns (samples, futures, indices).

    keep: optional per-tick booleans; ticks marked False are left out (their later positions still count as futures).
    nudges: extra copies of each moving tick with the car put slightly off the driver's line, heading and speed.
    Their answer is the driver's own later positions, reached over three seconds, so the planner sees how to come
    back from a small error it will make itself. A car that is standing is never nudged.
    stalled: share of the ticks where the driver keeps going that also get a copy with the car at rest. Its answer
    follows the driver's own path, pulling away at PULL_AWAY and never getting ahead of the driver. The scene is one
    the driver drove through, so nothing in it calls for standing.
    set_back: share of the ticks where the driver stands that also get a copy with the car at rest 3 to 16 m
    further back along the route, when that stretch of lane is empty. Its answer closes up along the route to
    where the driver stood and then follows the driver, never getting ahead of it. Where the driver chose to
    stand is the lesson, so a car that stopped short learns to close up and to leave when the driver left.
    """
    stride = round(scene.FUTURE_DT / header["dt"])
    path, offset = mirror(header["route"]), header["offset"]
    centres = mirror([box_centre(*row["ego"][:3], *offset) for row in rows])
    random = np.random.default_rng(seed)
    line = Route(header["route"])
    seconds = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    samples, futures, indices = [], [], []
    for index in range(max(0, len(rows) - stride * scene.FUTURE_STEPS)):
        if keep is not None and not keep[index]:
            continue
        raw = rows[index]
        route_station = raw.get("route_station_m")
        sample = pack(raw, offset, pieces, path)
        if sample is None:
            continue
        ahead = centres[index + stride:index + stride * scene.FUTURE_STEPS + 1:stride]
        samples.append(sample)
        futures.append(sample["frame"].points(ahead).astype(np.float32))
        indices.append(index)
        speed = math.hypot(*raw["ego"][3:5])
        if speed < 0.5 and random.random() < set_back:
            x, y = raw["ego"][:2]
            reach = max(1.0, 1.5 * math.hypot(*offset))
            stood = line.station(x, y) if route_station is None else line.station_near(x, y, route_station, reach)
            back = random.uniform(3.0, 16.0)
            if stood - back > 1.0 and line.clear(stood - back - 6.0, stood - 1.0, raw["actors"]):
                moved = dict(raw, ego=[*line.at(stood - back), 0.0, 0.0])
                if route_station is not None:
                    centre = box_centre(*moved["ego"][:3], *offset)
                    moved["route_station_m"] = line.station_near(*centre, stood - back, reach)
                other = pack(moved, offset, pieces, path)
                if other is not None:
                    start = mirror([box_centre(*moved["ego"][:3], *offset)])
                    between = mirror([line.at(s)[:2] for s in np.arange(stood - back + offset[0] + 1.0,
                                                                         stood + offset[0] - 1.0, 1.0)])
                    trail = centres[index:index + stride * scene.FUTURE_STEPS + 1]
                    join = np.vstack([start, between, trail])
                    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(join, axis=0).T))])
                    driver = along[len(start) + len(between) + stride::stride]        # how far the driver has got
                    reached = np.minimum(driver, 0.5 * PULL_AWAY * seconds ** 2)
                    answer = np.column_stack([np.interp(reached, along, join[:, 0]), np.interp(reached, along, join[:, 1])])
                    samples.append(other)
                    futures.append(other["frame"].points(answer).astype(np.float32))
                    indices.append(index)
        if speed < 1.5 or np.hypot(*(ahead[-1] - centres[index])) < 4.0:
            continue
        if speed >= 2.0 and random.random() < stalled:
            trail = centres[index:index + stride * scene.FUTURE_STEPS + 1]
            along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(trail, axis=0).T))])
            if along[-1] >= 6.0:
                reached = np.minimum(along[stride::stride], 0.5 * PULL_AWAY * seconds ** 2)
                answer = np.column_stack([np.interp(reached, along, trail[:, 0]), np.interp(reached, along, trail[:, 1])])
                other = pack(nudged(raw, 0.0, 0.0, -speed), offset, pieces, path)
                if other is not None:
                    samples.append(other)
                    futures.append(other["frame"].points(answer).astype(np.float32))
                    indices.append(index)
        for _ in range(nudges):
            reach = 0.7 if speed >= 4.0 else 0.35
            moved = nudged(raw, random.uniform(-reach, reach), float(np.clip(random.normal(0.0, 3.0), -6.0, 6.0)),
                           random.uniform(-0.3, 0.3) * speed)
            centre = box_centre(*moved["ego"][:3], *offset)
            shift = mirror([centre])[0] - centres[index]
            if route_station is not None:
                moved["route_station_m"] = line.station_near(*centre, route_station, 1.5 * float(np.linalg.norm(shift)))
            other = pack(moved, offset, pieces, path)
            if other is None:
                continue
            samples.append(other)
            futures.append(other["frame"].points(ahead + RETURN[:, None] * shift).astype(np.float32))
            indices.append(index)
    return samples, futures, indices

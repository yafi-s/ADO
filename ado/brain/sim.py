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


def build_sample(frame, speed, agents, lights, pieces, route_path):
    """frame: ego_frame(). agents: agent_row() rows. lights: (state, x, y) with CARLA world stop points.
    pieces: scene.lane_pieces() of right-handed lanes. route_path: right-handed world polyline. Returns a sample or None."""
    route = scene.route_from_path(route_path, frame)
    if route is None:
        return None
    controls = [(name, float(x), -float(y)) for name, x, y in lights]
    sample = scene.make_sample(float(speed), frame, agents, pieces, controls, route)
    sample["frame"] = frame              # not a model input; lets a recording express later positions in this frame
    return sample


def lanes_from_map(road_map, spacing=scene.LANE_SPACING):
    """Every driving-lane centre of a carla.Map as {id: (right-handed points every `spacing` m, exit ids)}.

    Junction connectors are lanes too, as in Waymo's maps. Works on a map
    loaded from an OpenDRIVE file, so it needs no running simulator.
    """
    segments = [(a, b) for a, b in road_map.get_topology() if str(a.lane_type) == "Driving"]
    lanes, starts = {}, []
    for index, (start, end) in enumerate(segments):
        key = (start.road_id, start.section_id, start.lane_id)
        points, at = [start], start
        for _ in range(5000):
            onward = at.next(spacing)
            if not onward:
                break
            at = onward[0]
            if (at.road_id, at.section_id, at.lane_id) != key:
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


def actor_kind(type_id, wheels=4):
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id.startswith("vehicle."):
        return "cyclist" if int(wheels) == 2 and any(name in type_id for name in BICYCLES) else "vehicle"
    return None


class SceneReader:
    """Reads the live world into planner samples. This is the only part that touches simulator objects."""

    def __init__(self, world, ego, route, road_map=None):
        self.world, self.ego = world, ego
        self.pieces = scene.lane_pieces(lanes_from_map(road_map or world.get_map()))
        self.path = mirror([(p.x, p.y) for p in route])
        self.lights = []
        for light in world.get_actors().filter("traffic.traffic_light"):
            stops = [(w.transform.location.x, w.transform.location.y) for w in light.get_stop_waypoints()]
            if stops:
                self.lights.append((light, stops))
        box = ego.bounding_box
        self.offset = (box.location.x, box.location.y)
        self.front = box.extent.x          # box centre to front bumper; compare with EGO_FRONT_TRAINED

    def agents(self):
        rows = []
        for actor in self.world.get_actors():
            if actor.id == self.ego.id:
                continue
            kind = actor_kind(actor.type_id, actor.attributes.get("number_of_wheels", 4))
            if kind is None:
                continue
            pose, box, velocity = actor.get_transform(), actor.bounding_box, actor.get_velocity()
            rows.append(agent_row(kind, pose.location.x, pose.location.y, pose.rotation.yaw, velocity.x, velocity.y,
                                  box.extent.x, box.extent.y, box.location.x, box.location.y))
        return rows

    def signals(self):
        out = []
        for light, stops in self.lights:
            name = LIGHTS.get(str(light.get_state()).rsplit(".", 1)[-1])
            if name:
                out.extend((name, x, y) for x, y in stops)
        return out

    def sample(self):
        pose, velocity = self.ego.get_transform(), self.ego.get_velocity()
        frame = ego_frame(pose.location.x, pose.location.y, pose.rotation.yaw, *self.offset)
        speed = math.hypot(velocity.x, velocity.y)
        return build_sample(frame, speed, self.agents(), self.signals(), self.pieces, self.path)


class Follower:
    """Turns a planned path into steering and pedals. Tracks the plan and nothing else.

    path: (steps, 2) box-centre positions in the ego frame (+y left) at 0.5 s
    intervals. Returns CARLA's (steer, throttle, brake), where +steer is right.
    The pedal gains are the ones crosswalk.world already uses to drive its
    scripted cars.
    """

    def __init__(self, wheelbase=2.85, max_steer_deg=70.0, dt=0.1):
        self.wheelbase, self.max_steer, self.dt = wheelbase, math.radians(max_steer_deg), dt
        self.steer = self.carry = 0.0

    def control(self, path, speed):
        path = np.vstack([[0.0, 0.0], np.asarray(path, dtype=np.float64)])
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        # Aim for the speed the plan holds between 0.5 s and 1.0 s from now; the car needs that long to respond.
        target = (along[2] - along[1]) / scene.FUTURE_DT
        error = target - speed
        # The carried term is the steady pedal a proportional response cannot hold: cruising, and getting a
        # car at rest to answer a slow plan.
        self.carry = float(np.clip(self.carry + 0.25 * error * self.dt, -0.3, 0.5))
        pedal = 0.40 * error + self.carry
        throttle = float(np.clip(pedal, 0.0, 0.75))
        brake = float(np.clip(-0.875 * pedal, 0.0, 1.0))
        if along[-1] < 0.5 and speed < 0.5:                 # the plan is to stay put
            throttle, brake, self.carry = 0.0, 1.0, 0.0
        reach = min(float(np.clip(speed, 4.0, 10.0)), along[-1])
        if reach > 1.0:                                     # a shorter plan gives no direction: keep the wheel
            aim = np.array([np.interp(reach, along, path[:, 0]), np.interp(reach, along, path[:, 1])])
            aim[0] += 0.5 * self.wheelbase                  # measured from the rear axle
            angle = math.atan2(aim[1], aim[0])
            wheel = math.atan2(2.0 * self.wheelbase * math.sin(angle), math.hypot(*aim))
            self.steer = float(np.clip(-wheel / self.max_steer, -1.0, 1.0))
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
                              planned_travel_m=round(float(np.hypot(*paths[chosen][-1])), 3))
        return control


class Recorder:
    """Wraps another driver's observer and notes the planner's view of the scene on every tick.

    The wrapped driver still does all the driving. Afterwards `samples()` pairs
    each scene with where that driver actually took the car over the next four
    seconds, which is the planner's training target.
    """

    def __init__(self, inner, reader, dt=0.1):
        self._inner, self._reader, self._dt = inner, reader, dt
        self.rows = []

    def _note(self):
        pose = self._reader.ego.get_transform()
        centre = box_centre(pose.location.x, pose.location.y, pose.rotation.yaw, *self._reader.offset)
        self.rows.append((self._reader.sample(), (centre[0], -centre[1])))

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name not in ("observe", "observe_and_predict"):
            return value

        def noted(*args, **kwargs):
            self._note()
            return value(*args, **kwargs)
        return noted

    def samples(self):
        """(samples, futures) for every tick that has four more seconds of driving after it."""
        stride = round(scene.FUTURE_DT / self._dt)
        centres = np.array([centre for _, centre in self.rows], dtype=np.float64).reshape(-1, 2)
        samples, futures = [], []
        for index, (sample, _) in enumerate(self.rows[:max(0, len(self.rows) - stride * scene.FUTURE_STEPS)]):
            if sample is None:
                continue
            ahead = centres[index + stride:index + stride * scene.FUTURE_STEPS + 1:stride]
            samples.append(sample)
            futures.append(sample["frame"].points(ahead).astype(np.float32))
        return samples, futures

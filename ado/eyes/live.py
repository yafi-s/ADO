"""The eyes on any car in any town: mount the sensors, then read the planner's row from them every tick.

    from ado.eyes import live
    reader = live.Reader(world, ego, route, eyes_onnx, lamps_onnx)   # mounts lidar, radars and cameras on `ego`
    ...                                                              # every tick, after world.tick():
    sample = reader.sample()                                         # or ado.brain.sim.Driver(planner, reader)
    reader.close()                                                   # takes the sensors off again

`Reader` has the interface of ado.brain.sim.SceneReader and is built from the
same three things (world, car, route), so it goes wherever a SceneReader goes.
The road users and the light colours in its row come from the sensors; the
rest of the row (the car's own pose and speed, and whatever else the planner's
reader adds) is the simulator's. Nothing here knows about a course.

What it needs:

  * a rendering simulator (the lamp reader looks at camera pictures) in
    synchronous mode at 10 Hz, and one call per tick from the moment it was
    made: the detector is shown the last 0.8 s of sweeps, so skipped ticks
    blur moving things. A second call on the same tick returns the same row.
    Making a Reader ticks the world once, so its sensors have a reading for
    the tick the caller is on (warm=False leaves the world alone);
  * the car the networks were trained on (vehicle.lincoln.mkz), or at least
    one whose sensors sit where `record.rig_layout()` says;
  * for the lights of a town, nothing prepared: the table of signal heads is
    read from the running world (`record.light_table`: every traffic light
    with stop points, and the boxes of its heads). What has to hold is that
    the lamp reader has seen that town's heads: it was trained on Town03's.

`reader.readings` holds the latest pictures and returns (keys as
crosswalk.sensors.Rig.read, plus "top"), `reader.truth` the simulator's own
row of the same tick, `reader.last` what the eyes reported, and
`reader.collisions()` what the car touched. `visuals=True` also mounts the
harness's chase camera ("chase" in the readings), so a film needs no second rig.

`Rig(world, ego, cameras=False)` is the same without cameras, for recording
lidar and radar on a simulator that does not render.
"""
from queue import Empty, Queue
import math

import numpy as np

from ado.brain import sim

from . import record, runtime

WEATHER = "ClearNoon"       # every tape the networks learnt from was recorded in this weather, at quality Low


class Rig:
    """v0.7's surround rig and the eyes' own lidar on a car the caller spawned."""

    def __init__(self, world, ego, cameras=True, visuals=False):
        from crosswalk.radar_geometry import CORNER_RADARS, RADARS
        from crosswalk.robotaxi import MOUNTS
        from crosswalk.sensors import Rig as Surround, pose
        self.sensors, self.queues = [], {}
        self.base = Surround(world, ego, visuals, surround=True) if cameras else None
        library = world.get_blueprint_library()

        def attach(name, kind, where, attributes):
            blueprint = library.find(kind)
            for key, value in attributes.items():
                blueprint.set_attribute(key, str(value))
            sensor = world.spawn_actor(blueprint, where, attach_to=ego)
            self.sensors.append(sensor)
            self.queues[name] = Queue()
            sensor.listen(self.queues[name].put)

        try:
            attach("top", "sensor.lidar.ray_cast", pose(z=MOUNTS["lidar"][2]), record.TOP_LIDAR)
            if not cameras:                 # the radars exactly as the surround rig mounts them
                attach("radar", "sensor.other.radar", pose(*MOUNTS["radar"][:3]), dict(
                    range=60, horizontal_fov=36, vertical_fov=8, points_per_second=12000, noise_seed=32))
                for index, name in enumerate(CORNER_RADARS):
                    x, y, z, yaw = RADARS[name]
                    attach(name, "sensor.other.radar", pose(x, y, z, yaw=yaw), dict(
                        range=40, horizontal_fov=100, vertical_fov=12, points_per_second=4500, sensor_tick=0,
                        noise_seed=33 + index))
        except BaseException:
            self.close()
            raise

    @property
    def rendering(self):
        return self.base.rendering if self.base is not None else {}

    def read(self, frame, timeout=12):
        """Everything the sensors delivered for simulator frame `frame`, as crosswalk.sensors.Rig.read plus "top"."""
        result = self.base.read(frame, timeout) if self.base is not None else {}
        for name, queue in self.queues.items():
            while True:
                try:
                    item = queue.get(timeout=timeout)
                except Empty:
                    raise RuntimeError(f"Timed out waiting for the {name} sensor's frame {frame}") from None
                if item.frame >= frame:
                    break
            if item.frame != frame:
                raise RuntimeError(f"Expected the {name} sensor's frame {frame}, received {item.frame}")
            result[name] = np.frombuffer(item.raw_data, "<f4").reshape(-1, 4).copy()
        return result

    def collisions(self):
        return self.base.collisions() if self.base is not None else []

    def close(self):
        for sensor in reversed(self.sensors):
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()
        self.sensors.clear()
        if self.base is not None:
            self.base.close()


def layout(world, ego):
    """What ado.eyes.runtime.Eyes needs to know about the car and the town: sensor mounts, the car's box, the lights."""
    box = ego.bounding_box
    return dict(record.rig_layout(), lights=record.light_table(world),
                ego=dict(offset=[box.location.x, box.location.y, box.location.z],
                         extent=[box.extent.x, box.extent.y, box.extent.z]))


def _parked_vehicles(world):
    """Static map vehicles (excluding roam's hidden_parked), matching ado.brain.roam.CityReader."""
    if not hasattr(world, "get_environment_objects"):
        return []
    try:
        import carla
        from ado.brain.roam import PARKED, hidden_parked
    except Exception:
        return []
    parked = []
    hidden = hidden_parked(world)
    for name, kind in PARKED:
        label = getattr(carla.CityObjectLabel, name, None)
        for thing in (world.get_environment_objects(label) if label is not None else ()):
            if thing.id in hidden:
                continue
            box = thing.bounding_box
            twin = any(math.hypot(box.location.x - row[1], box.location.y - row[2]) < 1.2 for row in parked)
            if box.extent.x > 0.3 and box.extent.y > 0.15 and not twin:
                parked.append([kind, round(box.location.x, 3), round(box.location.y, 3), round(box.rotation.yaw, 2),
                               0.0, 0.0, round(box.extent.x, 3), round(box.extent.y, 3), 0.0, 0.0])
    return parked


def merged(truth, seen):
    """The simulator's row with the road users and lights the eyes reported in place of its own."""
    return dict(truth, actors=seen["actors"], lights=seen["lights"])


class Reader(runtime.EyesReader):
    """ado.brain.sim.SceneReader whose road users and light colours come from sensors it mounts on the car itself."""
    lights_from_truth = False             # True: light states from the simulator, to try the detector alone
    patience = 90.0                       # seconds to wait for a tick's readings: a busy PC slows a drive, it does not end it

    def __init__(self, world, ego, route, eyes, lamps=None, *, threads=4, least=0.3, visuals=False, rig=None,
                 warm=True, **reader_options):
        """eyes, lamps: the detector's and the lamp reader's .onnx files (lamps=None: no light is ever reported).
        rig: sensors already on the car (a `Rig`), else they are mounted here, and with `warm` the world is
        ticked once so that they have a reading for the tick the caller is on. reader_options go to SceneReader."""
        detector = eyes if hasattr(eyes, "detect") else runtime.Detector(eyes, threads, least)
        lamp_reader = lamps if lamps is None or hasattr(lamps, "read") else runtime.LampReader(lamps)
        sim.SceneReader.__init__(self, world, ego, route, **reader_options)
        self.eyes = runtime.Eyes(detector, lamp_reader, layout(world, ego))
        self.tap, self.truth, self.last, self.readings, self._frame = None, None, None, None, None
        self._parked = _parked_vehicles(world)
        self._own_rig = rig is None
        self.rig = Rig(world, ego, visuals=visuals) if rig is None else rig
        if rig is None and warm:
            world.tick()                  # sensors deliver from the tick after they were mounted

    def raw(self):
        frame = self.world.get_snapshot().frame
        if frame == self._frame:
            return self.last              # asked twice on one tick: the sweeps and the tracker must not run twice
        got = self.rig.read(frame, self.patience)
        self.truth = sim.SceneReader.raw(self)
        parked = getattr(self, "_parked", ())
        if parked and "world_actors" in self.truth:
            x, y = self.truth["ego"][:2]
            near = [list(row) for row in parked if math.hypot(row[1] - x, row[2] - y) <= self.REACH]
            self.truth["world_actors"] = list(self.truth["world_actors"]) + [[-1, *row] for row in near]
        pose = self.ego.get_transform()
        six = (pose.location.x, pose.location.y, pose.location.z, pose.rotation.pitch, pose.rotation.yaw,
               pose.rotation.roll)
        radars = self.eyes.layout["radars"]
        seen = self.eyes.see(self.truth["ego"], six, got[self.eyes.detector.lidar],
                             {name: got[name] for name in radars}, got if "front" in got else None, self.REACH)
        if self.lights_from_truth:
            seen["lights"] = self.truth["lights"]
        self.last, self.readings, self._frame = merged(self.truth, seen), got, frame
        return self.last

    def collisions(self):
        return self.rig.collisions()

    def close(self):
        if self._own_rig:
            self.rig.close()

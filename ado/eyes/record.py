"""Record what the sensors saw while the v0.7 driver drives the city course.

    python -m ado.eyes.record --seed 300 --out <folder>

This is `python -m ado.brain.city teacher` with one addition: next to the
planner's ground truth it saves a tape (ado.eyes.tape) of the lidar, the five
radars, reduced camera pictures and cut-outs of the mapped traffic-light
heads, on the same ticks. The sensors are v0.7's own rig, so the eyes are
trained on exactly what a drive on this car delivers.

Two things are put in place at run time and nothing in `crosswalk` or
`ado.brain` is edited: the harness's sensor rig is replaced by a subclass that
keeps each tick's readings (the harness cuts the lidar to 60 m before a driver
sees it), and the city course's scene recorder by one that also writes the tape.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

from ado.brain import sim

from . import lights, tape

VIEW_EVERY = 5              # ticks between saved camera pictures (2 Hz)
# v0.7's own lidar returns about 8,000 points a tick: a walker 30 m away gets two of them. The eyes get a
# second scanner on the same mast with the beam count and turn rate of a common 64-beam unit (64 x 1024 x 10 Hz).
TOP_LIDAR = dict(channels=64, range=100, points_per_second=655360, rotation_frequency=10, upper_fov=4,
                 lower_fov=-26, horizontal_fov=360, noise_stddev=0.015, noise_seed=41, dropoff_general_rate=0.1)
STATIC_LABELS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Train")


class Tap:
    """Holds the rig of the running drive and what it read on the latest tick."""
    rig = None
    latest = None
    frame = None


def install_tap():
    """Make crosswalk.drive build a rig that remembers its latest readings. Returns the Tap."""
    from queue import Empty, Queue

    import crosswalk.drive as drive
    from crosswalk.robotaxi import MOUNTS
    from crosswalk.sensors import Rig, pose

    if getattr(drive.Rig, "tapped", False):
        return Tap

    class TappedRig(Rig):
        tapped = True

        def __init__(self, world, ego, *args, **kwargs):
            super().__init__(world, ego, *args, **kwargs)
            try:
                blueprint = world.get_blueprint_library().find("sensor.lidar.ray_cast")
                for key, value in TOP_LIDAR.items():
                    blueprint.set_attribute(key, str(value))
                top = world.spawn_actor(blueprint, pose(z=MOUNTS["lidar"][2]), attach_to=ego)
                self.sensors.append(top)
                self._top = Queue()
                top.listen(self._top.put)
            except BaseException:
                self.close()
                raise
            Tap.rig, Tap.latest, Tap.frame = self, None, None

        def read(self, frame, timeout=12):
            result = super().read(frame, timeout)
            while True:
                try:
                    item = self._top.get(timeout=timeout)
                except Empty:
                    raise RuntimeError(f"Timed out waiting for the top lidar's frame {frame}") from None
                if item.frame >= frame:
                    break
            if item.frame != frame:
                raise RuntimeError(f"Expected the top lidar's frame {frame}, received {item.frame}")
            # The harness changes its own copy afterwards, and never sees the top lidar.
            Tap.latest = dict(result, top=np.frombuffer(item.raw_data, "<f4").reshape(-1, 4).copy())
            Tap.frame = frame
            return result

    drive.Rig = TappedRig
    return Tap


def rig_layout():
    """Where every sensor sits on the car, from the constants the rig itself is built from."""
    from crosswalk.camera_geometry import CAMERAS
    from crosswalk.radar_geometry import RADARS
    from crosswalk.robotaxi import MOUNTS
    cameras = {name: dict(x=c.x, y=c.y, z=c.z, yaw=c.yaw, width=c.width, height=c.height, hfov=c.hfov)
               for name, c in CAMERAS.items()}
    mast = dict(zip("xyz", MOUNTS["lidar"][:3]), yaw=MOUNTS["lidar"][3])
    return dict(lidars=dict(lidar=dict(mast, note="v0.7's own: 32 beams, 160,000 points a second, +10 to -28 degrees"),
                            top=dict(mast, **TOP_LIDAR)),
                cameras=cameras, radars={name: list(mount) for name, mount in RADARS.items()})


LEAST_HEAD = 0.8            # metres: a box lower than this is not a three-lamp head (Town03's are 0.9, Town10's 1.2)


def vehicle_heads(heads):
    """Of a light's boxes, those tall enough to be a head with three lamps. Town10 also boxes each pole's
    pedestrian signal (0.5 m) and push button (0.2 m), which show nothing a driver reads."""
    return [head for head in heads if float(np.ptp(np.asarray(head)[:, 2])) >= LEAST_HEAD]


def light_table(world):
    """Every traffic light that has stop lines: its id, stop points with travel direction, and head corners."""
    from crosswalk.lamp import head_vertices
    table = []
    for light in world.get_actors().filter("traffic.traffic_light"):
        stops = []
        for waypoint in light.get_stop_waypoints():
            from ado.brain.sim import stop_location          # the same point the planner's ground truth lists
            at, arrow = stop_location(waypoint), waypoint.transform.get_forward_vector()
            stops.append([round(at.x, 3), round(at.y, 3), round(arrow.x, 4), round(arrow.y, 4)])
        if stops:
            table.append(dict(id=light.id, stops=stops,
                              heads=[np.round(head, 3).tolist() for head in vehicle_heads(head_vertices(light))]))
    return table


def static_boxes(world):
    """Vehicle-shaped parts of the map itself. They are not actors, so the planner's ground truth leaves them out.
    Parked cars the free-roam city has taken away (ado.brain.roam.HIDDEN_PARKED) are not in the world, so not here."""
    import carla
    from ado.brain.roam import HIDDEN_PARKED
    found = []
    for label in STATIC_LABELS:
        for thing in world.get_environment_objects(getattr(carla.CityObjectLabel, label)):
            if thing.id in HIDDEN_PARKED:
                continue
            box = thing.bounding_box
            found.append([label, thing.name, *(round(v, 3) for v in (
                box.location.x, box.location.y, box.location.z, box.extent.x, box.extent.y, box.extent.z,
                box.rotation.yaw))])
    return found


class Recorder(sim.Recorder):
    """ado.brain.sim.Recorder that also writes a tape of the sensors into `folder`."""
    folder = None
    views = True
    lidars = None               # names of the lidars to tape, when the car carries fewer than rig_layout() lists

    def __init__(self, inner, reader):
        super().__init__(inner, reader)
        self._writer = None

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name not in ("observe", "observe_and_predict"):
            return value

        def noted(*args, **kwargs):
            raw = self._reader.raw()
            self.rows.append(raw)
            self._tape(raw)
            return value(*args, **kwargs)
        return noted

    def _start(self):
        reader = self._reader
        box = reader.ego.bounding_box
        self._layout = rig_layout()
        if self.lidars is not None:
            self._layout["lidars"] = {name: self._layout["lidars"][name] for name in self.lidars}
        self._table = light_table(reader.world)
        known = {row["id"] for row in self._table}
        self._light_actors = {light.id: light for light in reader.world.get_actors().filter("traffic.traffic_light")
                              if light.id in known}
        header = dict(self._layout, map=reader.map_name, dt=0.1, view_every=VIEW_EVERY,
                      ego=dict(offset=[box.location.x, box.location.y, box.location.z],
                               extent=[box.extent.x, box.extent.y, box.extent.z], type=reader.ego.type_id),
                      rig=getattr(Tap.rig, "rendering", {}).get("surround", {}),
                      lights=self._table, static=static_boxes(reader.world),
                      lamp_states=list(tape.LAMP_STATES), lamp_cameras=[*self._layout["cameras"], lights.SHARP],
                      convention="CARLA: metres, +x forward, +y right, +z up, yaw degrees clockwise from above")
        self._writer = tape.Writer(self.folder, header)

    def _tape(self, raw):
        import cv2
        if self._writer is None:
            self._start()
        reader, got = self._reader, Tap.latest
        if got is None:
            raise RuntimeError("The sensor rig has delivered nothing to record.")
        pose = reader.ego.get_transform()
        here = pose.location
        actors = []
        for actor in reader.world.get_actors():                 # the same road users, in the same order, as raw()
            if actor.id == reader.ego.id or getattr(actor, "parent", None) is not None:
                continue
            if sim.actor_kind(actor.type_id, actor.attributes.get("number_of_wheels", 4)) is None:
                continue
            at = actor.get_transform()
            if math.hypot(at.location.x - here.x, at.location.y - here.y) > reader.REACH:
                continue
            box = actor.bounding_box
            actors.append([actor.id, actor.type_id, round(at.location.z, 3), round(box.extent.z, 3),
                           round(box.location.z, 3), round(at.location.x, 3), round(at.location.y, 3)])
        if len(actors) != len(raw["actors"]) or any(
                abs(a[5] - r[1]) > 0.002 or abs(a[6] - r[2]) > 0.002 for a, r in zip(actors, raw["actors"])):
            raise RuntimeError("The tape's road users do not line up with the planner's ground truth.")
        states = {key: str(light.get_state()).rsplit(".", 1)[-1] for key, light in self._light_actors.items()}
        ego = [round(v, 4) for v in (here.x, here.y, here.z, pose.rotation.pitch, pose.rotation.yaw,
                                     pose.rotation.roll)]
        truth = dict(frame=int(Tap.frame), ego=ego,
                     actors=[a[:5] for a in actors], lights=[[key, state] for key, state in states.items()])
        tick = self._writer.ticks
        views = []
        if self.views and tick % VIEW_EVERY == 0:
            for name in self._layout["cameras"]:
                ok, data = cv2.imencode(".jpg", got[name][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                views.append((name, data.tobytes()))
        self._writer.add(truth, {name: got[name] for name in self._layout["lidars"]},
                         {name: got[name] for name in self._layout["radars"]}, views, self._lamps(ego, got, states))

    def _lamps(self, ego, got, states):
        """Cut-outs of the mapped heads in view, each with the state the simulator says its light is in."""
        import cv2
        found = []
        for facts, crop in lights.cutouts(self._table, ego, got, self._layout["cameras"]):
            ok, data = cv2.imencode(".png", np.ascontiguousarray(crop[:, :, ::-1]))
            state = states[facts["light"]] if states[facts["light"]] in tape.LAMP_STATES else "Unknown"
            found.append((dict(facts, state=tape.LAMP_STATES.index(state)), data.tobytes()))
        return found

    def save(self, path, dt=0.1, **header):
        super().save(path, dt, **header)
        if self._writer is not None:
            self._writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-views", action="store_true", help="leave the reduced camera pictures out")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    from ado.brain import city
    install_tap()
    Recorder.folder, Recorder.views = args.out, not args.no_views
    city.sim.Recorder = Recorder
    return city.main(["teacher", "--out", str(args.out), *rest])


if __name__ == "__main__":
    raise SystemExit(main())

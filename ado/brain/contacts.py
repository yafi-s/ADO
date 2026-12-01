"""Vehicle collision sensors for City drives and the world audit."""
import math
from array import array

PAIR_WINDOW_S = 3.0


class Contacts:
    """Collision sensors on vehicles. The callbacks only queue; the main loop sorts what they heard."""

    def __init__(self, world):
        self.world, self.sensors, self.queue, self.last = world, [], [], {}
        self.blueprint = world.get_blueprint_library().find("sensor.other.collision")

    def watch(self, vehicle):
        import carla
        sensor = self.world.spawn_actor(self.blueprint, carla.Transform(), attach_to=vehicle)
        self.sensors.append(sensor)           # close it even if installing the listener fails
        own = vehicle.id
        sensor.listen(lambda event, own=own: self.queue.append(
            (event.frame, own, event.other_actor.id if event.other_actor is not None else 0,
             event.other_actor.type_id if event.other_actor is not None else "",
             math.sqrt(event.normal_impulse.x ** 2 + event.normal_impulse.y ** 2 + event.normal_impulse.z ** 2))))

    def drain(self):
        # Callbacks append to the same list throughout. An append during the drain stays queued.
        count = len(self.queue)
        events = self.queue[:count]
        del self.queue[:count]
        return events

    def _new_pair(self, own, other, kind, now):
        key = (min(own, other), max(own, other)) if other else (own, kind)
        seen = self.last.get(key)
        self.last[key] = now
        return seen is None or now - seen >= PAIR_WINDOW_S

    def take(self, now):
        """Audit contacts as (self id, other id, other type, impulse), one per pair per window."""
        return [(own, other, kind, impulse) for _, own, other, kind, impulse in self.drain()
                if self._new_pair(own, other, kind, now)]

    def close(self):
        for sensor in self.sensors:
            for release in (sensor.stop, sensor.destroy):
                try:
                    if sensor.is_alive:
                        release()
                except RuntimeError:
                    pass
        self.sensors = []


class DriveContacts(Contacts):
    """Non-hero collisions and walker body losses over the scored part of one synchronous drive."""

    def __init__(self, world, hero_id, first_frame, dt):
        super().__init__(world)
        self.hero_id, self.first_frame, self.dt = hero_id, first_frame, dt
        self.vehicles = {}
        self.walkers = {w.id: w for w in world.get_actors().filter("walker.*") if w.is_alive}
        self.staged_walkers, self.events = set(), []

    def watch_cast(self, actors, snapshot, *, staged=False):
        for actor in actors:
            if actor.id == self.hero_id or not actor.is_alive:
                continue
            if actor.type_id.startswith("walker."):
                self.walkers[actor.id] = actor
                if staged:
                    self.staged_walkers.add(actor.id)
            elif actor.type_id.startswith("vehicle.") and actor.id not in self.vehicles:
                try:
                    observed = snapshot.find(actor.id)
                    v = (observed if observed is not None else actor).get_velocity()
                    self.watch(actor)
                except RuntimeError:
                    if actor.is_alive:
                        raise
                    continue
                self.vehicles[actor.id] = (actor.type_id, snapshot.frame, array("f", [math.hypot(v.x, v.y)]))

    def sample(self, snapshot):
        # ActorSnapshot velocities are local. Four bytes per vehicle per frame let a late
        # callback use the speed at impact even after its actor has disappeared.
        for ident, (_, first, speeds) in self.vehicles.items():
            index = snapshot.frame - first
            if index < len(speeds):
                continue
            actor = snapshot.find(ident)
            if actor is None:
                continue
            if index > len(speeds):
                speeds.extend(array("f", [math.nan]) * (index - len(speeds)))
            v = actor.get_velocity()
            speeds.append(math.hypot(v.x, v.y))
        self.events.extend((frame, own, other, kind) for frame, own, other, kind, _ in self.drain()
                           if other != self.hero_id and kind.startswith(("walker.", "vehicle.")))

    def finish(self, snapshot, retirements=()):
        self.close()
        self.sample(snapshot)                # drain the final callbacks before any drive actors are destroyed
        pedestrians, vehicles = [], []
        vanished = {wid for wid, walker in self.walkers.items() if not walker.is_alive}
        self.last.clear()
        for frame, own, other, kind in sorted(self.events):
            vehicle_type, first, speeds = self.vehicles[own]
            now = (frame - self.first_frame) * self.dt
            if frame < first or not self._new_pair(own, other, kind, now):
                continue
            index = min(frame - first, len(speeds) - 1)
            # A vehicle can disappear in the impact frame. Identify an older speed explicitly.
            while index > 0 and not math.isfinite(speeds[index]):
                index -= 1
            row = dict(t=round(now, 2), vehicle_id=own, vehicle_type=vehicle_type, other_id=other,
                       other_type=kind, vehicle_mps=round(speeds[index], 2))
            if first + index != frame:
                row["speed_age_frames"] = frame - (first + index)
            if kind.startswith("walker."):
                row["staged"] = other in self.staged_walkers
                pedestrians.append(row)
                if other not in self.walkers and snapshot.find(other) is None:
                    vanished.add(other)
            else:
                vehicles.append(row)
        return dict(vehicle_pedestrian=pedestrians, vehicle_vehicle=vehicles, walkers_vanished=len(vanished),
                    walkers_retired=sum(row["walker"] in vanished for row in retirements))

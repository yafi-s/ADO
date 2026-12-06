"""One tick of a learned-driver drive, written the way ADO's in-car display reads a recording.

The display (web/ado-home.js and web/perception-scene.js) plays a list of
frames. This module builds such a frame from what a paired drive saved:

  the harness's trace row     speed, pedals, steering, route progress, encounters
  the eyes' row (seen)        the car's own pose, the road users and the light states the eyes listed
  the brain's plan            every candidate path with its confidence, and which one was followed

Nothing here reads the simulator's ground truth of other road users. Frames
are marked `perception_version: "learned-v1"`, and the display draws their
road users exactly as listed (web/learned-drive.mjs) instead of passing them
through the memory it keeps for v0.7's tracker.

Three things on the screen are given to the driver and not perceived by it:
the car's own position and heading, the road map with the route, and where the
traffic-light heads hang. `GIVEN` and `PERCEIVED` say so in the words the
display shows.

Everything is in CARLA's convention (metres, +x forward, +y right, yaw in
degrees clockwise from above), which is also the display's. Standard library
and NumPy only.
"""
import math

import numpy as np

VERSION = "learned-v1"
PERCEIVED = ("Road users: found by the eyes network in lidar and radar, then numbered and steadied by its tracker "
             "(the tracker is hand-written, not a network)",
             "Traffic-light colours: the lamp reader network, from camera cut-outs of mapped heads. A colour is "
             "kept for 2 s after the last reading, and lights every head of that light",
             "Planned path and the alternatives: the brain network")
GIVEN = ("The car's own position, heading and speed (taken from the simulator)",
         "Road map, lanes and route",
         "Where traffic-light heads and stop lines are (the map)",
         "Pedals and steering: a fixed path follower, not a network",
         "The \"Scenario\" line and the encounter list: the course's own bookkeeping, which the driver never sees")

GIVEN_ROAM = (*GIVEN[:4],
              "The \"Hazard\" line and the hazard list: the test's own note of what it staged, which the driver never sees")


def hazard_events(hazards):
    """The staged hazards of a free drive, as the display's chapter marks: one per hazard, at the time it began."""
    out = []
    for number, hazard in enumerate(hazards):
        if not isinstance(hazard.get("start_s"), (int, float)):
            continue
        label = str(hazard.get("label") or hazard.get("kind") or "hazard")
        out.append(dict(hazard, id=f"hazard-{number}", kind=str(hazard.get("kind") or label), label=label[:1].upper() + label[1:],
                        triggered=True, exposed=True, exposed_s=float(hazard["start_s"])))
    return out


# The eyes name four kinds. The display has a symbol per label, so a "vehicle" gets the symbol its listed length
# suggests. Heights are not listed by the eyes at all: these are stand-ins for drawing only.
HEIGHT = dict(car=1.55, truck=3.0, bus=3.1, person=1.75, bicycle=1.6, traffic_cone=0.75, barrier=1.05, unknown=1.0)
LIGHT_REACH = 120.0         # metres within which a mapped head is put on the screen


def label_of(kind, length, width=0.0):
    if kind == "pedestrian":
        return "person"
    if kind == "cyclist":
        return "bicycle"
    if kind == "object":
        return "traffic_cone" if max(length, width) < 0.95 else "barrier"
    if kind != "vehicle":
        return "unknown"
    return "car" if length < 6.5 else "truck" if length < 9.5 else "bus"


def tracks(actors, ids, ego):
    """The eyes' road users (rows of ado.brain.sim.SceneReader.raw()) -> the display's track rows.

    ids: the eyes' tracker's number for each row. ego: x, y, yaw of the car.
    `x`, `y` are relative to the car (x ahead, y to its right); `world` is the listed place itself.
    """
    ex, ey, yaw = ego[:3]
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    out = []
    for number, row in zip(ids, actors):
        kind, x, y, heading, vx, vy, half_length, half_width = row[:8]
        length, width = 2.0 * half_length, 2.0 * half_width
        label = label_of(kind, length, width)
        dx, dy = x - ex, y - ey
        out.append(dict(id=int(number), label=label, kind=kind,
                        x=round(cos * dx + sin * dy, 3), y=round(-sin * dx + cos * dy, 3),
                        world=[round(x, 3), round(y, 3), round(heading, 2)],
                        velocity=[round(vx, 3), round(vy, 3)], speed_mps=round(math.hypot(vx, vy), 3),
                        length=round(length, 3), width=round(width, 3), height=HEIGHT[label],
                        sources=["eyes"], cameras=[], coasting=False))
    return out


class Numbering:
    """Numbers for road users of a drive that was saved without the tracker's own.

    The same road user keeps its number from tick to tick: each listed row
    takes the number of the nearest row of its kind on the previous tick,
    moved on by that row's velocity, if it is within `reach` metres.
    """

    def __init__(self, dt=0.1, reach=2.5):
        self.dt, self.reach, self.last, self.next = dt, reach, [], 1

    def update(self, actors):
        free = list(self.last)
        ids = []
        for row in actors:
            best, gap = None, self.reach
            for item in free:
                number, kind, x, y, vx, vy = item
                distance = math.hypot(row[1] - x - vx * self.dt, row[2] - y - vy * self.dt)
                if kind == row[0] and distance < gap:
                    best, gap = item, distance
            if best is None:
                ids.append(self.next)
                self.next += 1
            else:
                free.remove(best)
                ids.append(best[0])
        self.last = [(number, row[0], row[1], row[2], row[4], row[5]) for number, row in zip(ids, actors)]
        return ids


class Lights:
    """Turns the eyes' light states (a colour per stop point) into the display's lit and unlit heads."""

    def __init__(self, table, posts=()):
        """table: the lights of ado.eyes.record.light_table (id, stops, head corners).
        posts: the map's signal posts (web/media/map-features), so a head can be joined to its pole."""
        self.heads, self.by_stop = [], {}
        for row in table:
            stop_yaws = []
            for stop in row["stops"]:
                self.by_stop[(round(stop[0], 1), round(stop[1], 1))] = row["id"]
                if len(stop) >= 4 and (stop[2] or stop[3]):
                    stop_yaws.append(math.degrees(math.atan2(float(stop[3]), float(stop[2]))))
            for index, corners in enumerate(row["heads"]):
                x, y, z = np.asarray(corners, dtype=np.float64).mean(axis=0)
                aligned = []
                if stop_yaws:
                    for p in posts:
                        if "governs_yaw" in p:
                            pyaw = float(p["governs_yaw"])
                            if any(abs((pyaw - sy + 180.0) % 360.0 - 180.0) <= 50.0 for sy in stop_yaws):
                                aligned.append(p)
                pool = aligned or posts
                post = min(pool, key=lambda p: math.hypot(p["post"][0] - x, p["post"][1] - y), default=None)
                near = post is not None and math.hypot(post["post"][0] - x, post["post"][1] - y) <= 14.0
                self.heads.append(dict(light=row["id"], head=index, id=f"light/{x:.2f}/{y:.2f}/{z:.2f}",
                                       map_id=str(post["id"]) if near else f"light-{row['id']}",
                                       x=round(float(x), 3), y=round(float(y), 3), z=round(float(z), 3)))

    def states(self, seen):
        """seen: [colour, x, y] per stop point, as the eyes list them -> {light id: colour}."""
        out = {}
        for name, x, y in seen:
            light = self.by_stop.get((round(x, 1), round(y, 1)))
            if light is not None:
                out[light] = name
        return out

    def signals(self, seen, ego, read=None):
        """Every mapped head near the car. One whose light the lamp reader gave a colour is lit
        (source "camera"); the others are drawn unlit (source "map").
        read: {(light id, head number): dict(view, pixel_box, pixel_size)} for heads whose cut-out the lamp
        reader was shown on this very tick, when the drive saved that. It lets the display outline the
        head in that camera's picture."""
        states = self.states(seen)
        out = []
        for head in self.heads:
            if math.hypot(head["x"] - ego[0], head["y"] - ego[1]) > LIGHT_REACH:
                continue
            colour = states.get(head["light"])
            row = dict(id=head["id"], map_id=head["map_id"], light=head["light"], x=head["x"], y=head["y"], z=head["z"],
                       state=colour or "unknown", source="camera" if colour else "map")
            if colour and read and (head["light"], head["head"]) in read:
                row.update(read[(head["light"], head["head"])])
            out.append(row)
        return out


def plan_world(paths, ego, offset):
    """The planner's paths (modes, steps, 2), in its own frame (origin at the middle of the car's box, +x ahead,
    +y LEFT) -> the same points in the world, each path starting at the car."""
    ex, ey, yaw = ego[:3]
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    ox, oy = offset[0], offset[1]
    out = []
    for path in np.asarray(paths, dtype=np.float64):
        ahead, right = path[:, 0] + ox, -path[:, 1] + oy
        xs, ys = ex + cos * ahead - sin * right, ey + sin * ahead + cos * right
        out.append([[round(ex, 3), round(ey, 3)], *np.column_stack([xs, ys]).round(3).tolist()])
    return out


def frame(index, trace, seen, *, route, ids, signals, plan=None, ego_z=None, sensors=None, run_id="learned-drive",
          destination="market-loop", dt=0.1):
    """One display frame. trace: the harness's row. seen: the eyes' row. route: the course centre line.
    plan: dict(paths=world paths, confidence=[...], chosen=int) or None. sensors: dict of lidar_xyz, lidar,
    radar, corner_radar for a drive that kept them."""
    ego = seen["ego"]
    out = {key: value for key, value in trace.items() if key != "planner"}
    if "posted_limit_kmh" in (trace.get("planner") or {}):
        out["posted_limit_kmh"] = trace["planner"]["posted_limit_kmh"]       # the map's limit where the car is
    if trace.get("scenario") == "roam":
        out["phase_title"] = "Hazard"        # what the display calls the line that shows `phase`
    out.update(run_id=run_id, destination=destination, perception_version=VERSION,
               video_index=index, video_time=round(index * dt, 3), detections=[], detection_age_s=0.0)
    path = [[round(x, 2), round(y, 2)] for x, y in route[:-1:4]] + [[round(v, 2) for v in route[-1]]]
    out["observer_map"] = dict(path=path, ego=[round(ego[0], 3), round(ego[1], 3), round(ego[2], 3)], others=[],
                               traffic=None, hazard=trace.get("hazard_xy"), hazard_type=trace.get("hazard_kind"))
    if ego_z is not None:
        out["observer_map"]["ego_z"] = round(ego_z, 3)
    out["tracks"] = tracks(seen["actors"], ids, ego)
    out["signals"] = signals
    planner = dict(trace.get("planner") or {})
    if plan is not None:
        chosen = int(plan["chosen"])
        out["plan_xy"] = plan["paths"][chosen]
        planner.update(chosen=chosen, confidence=round(float(plan["confidence"][chosen]), 4),
                       candidates=[dict(path=path, confidence=round(float(share), 4))
                                   for number, (path, share) in enumerate(zip(plan["paths"], plan["confidence"]))
                                   if number != chosen])
    out["learned"] = dict(planner=planner, eyes=dict(road_users=len(out["tracks"]),
                                                    lights_read=len({s["light"] for s in signals
                                                                     if s["source"] == "camera"})))
    for key, value in (sensors or {}).items():
        out[key] = value
    return out

"""Closed-loop kinematic checks of the selected planner mode, in world-frame metres."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from . import losses, pass_lanes, scene

COHORTS = ("cone_straight", "cone_bend", "stalled_moving", "stalled_from_rest",
           "taper_from_rest", "double_parked_van", "red_line", "walker", "stopped_queue")
PASSING = COHORTS[:6]
DEFAULT_HELDOUT_LIMIT = 1024
DEFAULT_PER_COHORT = 4
DEFAULT_STEPS = 20
DT = scene.FUTURE_DT
L, W = scene.EGO_HALF_LENGTH, scene.EGO_HALF_WIDTH
BODY = np.array([(x, y) for x in (-L, 0., L) for y in (-W, 0., W)])
LANE_RADIUS = losses.LANE_HALF_WIDTH + losses.LANE_MARGIN


def _left(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def _unit(angles):
    return np.stack((np.cos(angles), np.sin(angles)), axis=-1)


class Road:
    """Directed route polyline. Replan from the new projection at every tick."""
    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        self.points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-5]]
        segments = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(segments, axis=1)
        if not len(segments):
            raise ValueError("rollout route has zero length")
        self.direction = segments / self.length[:, None]
        self.stations = np.r_[0., np.cumsum(self.length)]

    def at(self, s):
        s = np.asarray(s)
        idx = np.clip(np.searchsorted(self.stations, s, side="right") - 1, 0, len(self.length) - 1)
        return self.points[idx] + (s - self.stations[idx])[..., None] * self.direction[idx], self.direction[idx]

    def project(self, points):
        points = np.asarray(points)
        diff = points[..., None, :] - self.points[:-1]
        along = np.clip((diff * self.direction).sum(-1), 0., self.length)
        off = diff - along[..., None] * self.direction
        idx = (off * off).sum(-1).argmin(axis=-1)
        foot = np.take_along_axis(off, idx[..., None, None], axis=-2)[..., 0, :]
        s = self.stations[idx] + np.take_along_axis(along, idx[..., None], axis=-1)[..., 0]
        extension = (foot * self.direction[idx]).sum(-1)
        s += np.where(((idx == 0) & (extension < 0)) | ((idx == len(self.length)-1) & (extension > 0)),
                      extension, 0.)
        return s, (foot * _left(self.direction[idx])).sum(-1)


@dataclass
class Case:
    cohort: str
    sample: dict
    road: Road
    targets: tuple = ()
    line: int = -1
    source: str = "synthetic"
    row: int = -1
    sides: tuple = (1, -1)


def _fixture(cohort, index):
    # Deterministic changes of speed, adjacent width, approach distance and bend direction.
    side = 1 if index % 2 == 0 else -1
    width = 3.45 + .4 * ((index * 41 % 101) / 100)
    approach = 16. + 4. * ((index * 23 % 101) / 100)
    k = math.radians(26. + 13. * ((index * 43 % 101) / 100)) / 40. * (1 if index % 4 < 2 else -1)
    if cohort != "cone_bend":
        k = 0.

    def geometry(s, offset=0.):
        s = np.asarray(s)
        arc = np.clip(s, 0., 40.)
        angle = k * arc
        xy = np.stack((arc * np.sinc(angle / np.pi),
                       arc * .5 * angle * np.sinc(.5 * angle / np.pi)**2), axis=-1)
        direction = _unit(angle)
        return xy + (s - arc)[..., None] * direction + offset * _left(direction), direction

    sample = {name: np.zeros(shape, bool if name.endswith("mask") else np.float32)
              for name, (shape, _) in scene.ARRAYS.items()}
    sample["ego"][0] = (5. + 3. * ((index * 47 % 101) / 100)
                        if cohort in ("cone_straight", "cone_bend", "stalled_moving", "double_parked_van") else 0.)
    if cohort == "stopped_queue":
        sample["ego"][0] = 3. if index % 2 == 0 else 0.
    sample["route"][:] = geometry(np.arange(1, scene.ROUTE_POINTS + 1) * scene.ROUTE_SPACING)[0]
    road = Road(geometry(np.arange(0., 181., 2.))[0])
    lane_offsets = (0.,) if cohort == "stopped_queue" else (0., side * width)
    pieces = 18 * np.arange(-1, 10)[:, None] + 2 * np.arange(scene.LANE_POINTS)
    for i, offset in enumerate(lane_offsets):
        slots = slice(i * len(pieces), (i + 1) * len(pieces))
        sample["lanes"][slots] = geometry(pieces, offset)[0]
        sample["lane_mask"][slots] = True

    def place(s, offset, length, breadth, kind):
        slot = int(sample["agent_mask"].sum())
        point, direction = geometry(s, offset)
        actor = sample["agents"][slot]
        actor[:4] = np.r_[point, direction]
        actor[6:8] = length, breadth
        if kind is not None:
            actor[8 + kind] = 1.
        sample["agent_mask"][slot] = True
        return slot

    targets = ()
    line = -1
    if cohort in ("cone_straight", "cone_bend", "taper_from_rest"):
        if cohort == "taper_from_rest":
            approach = 10. + (index % 3)
        targets = tuple(place(approach + 2.5 * i, (i - 1) * side * .45 * width, .95, .95, None)
                        for i in range(3))
    elif cohort == "red_line":
        line = 0
        sample["controls"][0] = [L + .25 + (index % 3) * .1, 0., 1., 0., 0., 0., 1.]
        sample["control_mask"][0] = True
    elif cohort == "walker":
        # Gap between the physical boxes. Every other case tests a closer walker.
        gap = .15 if index % 2 else 2.5
        targets = (place(L + gap + .4, 0., .8, .8, 1),)
    elif cohort == "stopped_queue":
        targets = (place(11., 0., 4.6, 1.95, 0),)
        place(18., 0., 4.6, 1.95, 0)
    elif cohort == "double_parked_van":
        targets = (place(approach, -1.35 * side, 5.5, 2.1, 0),)
    else:
        targets = (place(10. if cohort == "stalled_from_rest" else approach, 0., 4.6, 1.95, 0),)
    return Case(cohort, sample, road, targets, line, sides=(side,))


def _axes_hit(start, finish, direction, facing, size, padding=0.):
    """Continuous separating-axis test for two translating, oriented rectangles."""
    cross = _left(facing)
    side = _left(direction)
    axes = np.stack((np.broadcast_to(direction, facing.shape), np.broadcast_to(side, facing.shape),
                     facing, cross), axis=1)
    dot = lambda u: np.abs((axes * u).sum(-1))
    radius = L * dot(direction) + W * dot(side) + size[:, :1] * dot(facing[:, None]) + size[:, 1:] * dot(cross[:, None]) + padding
    pos = (axes * start[:, None]).sum(-1)
    vel = (axes * (finish - start)[:, None]).sum(-1)
    moving = np.abs(vel) > 1e-12
    t0 = (-radius - pos) / np.where(moving, vel, 1.)
    t1 = (radius - pos) / np.where(moving, vel, 1.)
    lower = np.where(moving, np.minimum(t0, t1), -np.inf).max(1)
    upper = np.where(moving, np.maximum(t0, t1), np.inf).min(1)
    return ((radius >= 0.).all(1) & (moving | (np.abs(pos) <= radius)).all(1)
            & (np.maximum(0., lower) <= np.minimum(1., upper)))


def _sweep(start, finish, yaw, turn, facing, size):
    # During rotation the farthest corner can move by at most |dyaw| * box radius.
    # Refine only ambiguous hits. For translation the test is exact at any speed.
    mid = _unit(yaw + .5 * turn)
    pad = math.hypot(L, W) * .5 * abs(turn)
    possible = _axes_hit(start, finish, mid, facing, size, pad)
    if pad < .0001 or not possible.any():
        return possible
    definite = _axes_hit(start, finish, mid, facing, size, -pad)
    maybe = possible & ~definite
    if maybe.any():
        a, b = start[maybe], finish[maybe]
        m = (a+b) * .5
        left = _sweep(a, m, yaw, turn/2, facing[maybe], size[maybe])
        right = ~left
        if right.any():
            left[right] = _sweep(m[right], b[right], yaw + turn/2, turn/2, facing[maybe][right], size[maybe][right])
        definite[maybe] = left
    return definite


def _batch_input(samples):
    return {name: torch.from_numpy(np.stack([s[name] for s in samples])) for name in scene.ARRAYS}

def _natural_cases(sample, row, needed):
    from .pass_bends import _turn
    from .pass_probes import _clear_corridors
    actors = sample["agents"]
    active = np.flatnonzero(sample["agent_mask"])
    controls = sample["controls"]
    speed = sample["ego"][0]
    if (not sample["lane_mask"].any() or not np.isfinite(speed) or speed < 0
            or not np.isfinite(sample["route"]).all() or not (np.diff(sample["route"], axis=0)**2).sum()
            or not np.isfinite(actors[active]).all() or np.any(actors[active, 6:8] <= 0)
            or np.any(np.linalg.norm(actors[active, 2:4], axis=1) < .8)):
        return []
    road = Road(np.vstack(([0., 0.], sample["route"])))
    s, d = road.project(actors[:, :2])
    v = np.linalg.norm(actors[:, 4:6], axis=1)
    results = []

    def case(name, targets=(), line=-1, sides=()):
        if name in needed:
            results.append(Case(name, sample, road, tuple(int(i) for i in targets), int(line),
                                "heldout", row, tuple(sides)))

    if len(active):
        facing = actors[active, 2:4].astype(float)
        facing /= np.linalg.norm(facing, axis=1, keepdims=True)
        if _axes_hit(actors[active, :2], actors[active, :2], np.array([1., 0.]), facing,
                     actors[active, 6:8] / 2.).any():
            return []

    if speed < .5:
        red = (sample["control_mask"] & (controls[:, 2] > .5) & (controls[:, 6] > .5))
        line_s, line_d = road.project(controls[:, :2])
        for i in np.flatnonzero(red & (abs(line_d) < 1.75) & (line_s >= L) & (line_s <= L + 1.)):
            direction = road.at(line_s[i])[1]
            nose_gap = ((controls[i, :2] - BODY) * direction).sum(-1).min()
            if 0. <= nose_gap <= 1.:
                case("red_line", line=i)
                break
        half_extent = (abs(actors[:, 2])*actors[:, 6] + abs(actors[:, 3])*actors[:, 7]) * .5
        walk_gap = actors[:, 0] - half_extent - L
        walkers = active[(actors[active, 9] > .5) & (v[active] < .1) & (abs(d[active]) < 1.)
                         & (walk_gap[active] > 0) & (walk_gap[active] <= 2.75)]
        if len(walkers):
            case("walker", walkers[:1])

    # Use only naturally present actors. A cone is inferred from the same untyped
    # compact token as the staged taper. Require all three in staggered order.
    near = (s > L + 1.) & (s < 30.) & (abs(d) < 2.1) & (v < .1)
    cars = active[near[active] & (actors[active, 8] > .5) & (actors[active, 6] >= 3.)]
    cars = cars[np.argsort(s[cars])]
    centred = cars[abs(d[cars]) <= .75]
    cones = active[near[active] & (actors[active, 8:].max(axis=1) < .5)
                   & (actors[active, 6:8].min(axis=1) >= .4) & (actors[active, 6:8].max(axis=1) <= 1.3)]
    cones = cones[np.argsort(s[cones])]
    triples = []
    for i in range(len(cones)-2):
        target = cones[i:i+3]
        gap, offset = np.diff(s[target]), np.diff(d[target])
        if ((gap >= 1) & (gap <= 4)).all() and (abs(offset) > .45).all() and offset.prod() > 0 and abs(d[target[1]]) < 1.:
            triples.append(target)
            break
    if not len(cars) and not triples:
        return results
    inputs = _batch_input([sample])
    future = inputs["route"][:, :scene.FUTURE_STEPS]
    lanes = pass_lanes.find_lanes(inputs, future)
    if len(centred) >= 2 and lanes.single_lane[0] and 4. <= s[centred[1]] - s[centred[0]] <= 12.:
        case("stopped_queue", centred[:1])
    if not (lanes.same_way & lanes.usable).any():
        return results

    choices = []
    if triples and (5 <= speed <= 8 or speed < .5):
        angle = math.degrees(float(_turn(inputs["route"])[0][0]))
        bend = 20. - 1e-4 <= angle <= 40. + 1e-4
        straight = angle <= 6.
        if speed < .5 or bend or straight:
            name = "taper_from_rest" if speed < .5 else ("cone_bend" if bend else "cone_straight")
            choices.append((name, triples[0]))
    if len(centred):
        choices.append(("stalled_from_rest" if speed < .5 else "stalled_moving", centred[:1]))
    vans = cars[(abs(d[cars]) >= .8) & (actors[cars, 6] >= 5.) & (actors[cars, 7] >= 1.9)]
    if len(vans) and speed >= .5:
        choices.append(("double_parked_van", vans[:1]))
    for name, targets in choices:
        if name not in needed:
            continue
        clear = inputs["agent_mask"].clone()
        clear[0, targets] = False
        proof = _clear_corridors(dict(inputs, agent_mask=clear), lanes)
        legal = tuple(side for side, yes in zip((1, -1), proof.usable[0].tolist()) if yes)
        if legal:
            case(name, targets, sides=legal)
    return results


def _select_rows(value, index):
    if torch.is_tensor(value):
        return value.index_select(0, torch.as_tensor(index, device=value.device))
    return torch.as_tensor(np.asarray(value)[index])


def _heldout(data, limit, per_cohort):
    cases = []
    counts = dict.fromkeys(COHORTS, 0)
    n = min(len(data["ego"]), limit) if data is not None else 0
    if not n:
        return cases, 0
    # Sample across the full split and transfer only the selected small batches.
    indices = np.linspace(0, len(data["ego"])-1, n).round().astype(int)
    scanned = 0
    for start in range(0, n, 64):
        indices_seen = indices[start:start+64]
        scanned += len(indices_seen)
        # A necessary condition for every natural scenario is either an on-route
        # red signal near the stationary ego or a nearby stationary actor. Read
        # these compact fields on their original device before transferring maps.
        actors = _select_rows(data["agents"], indices_seen).float()
        near = (actors[..., :2].square().sum(-1) <= 36.**2) & (actors[..., 4:6].square().sum(-1) < .1**2)
        near &= _select_rows(data["agent_mask"], indices_seen).bool()
        controls = _select_rows(data["controls"], indices_seen).float()
        signal = ((controls[..., 2] > .5) & (controls[..., 6] > .5)
                  & (controls[..., :2].square().sum(-1) < 6.**2)
                  & _select_rows(data["control_mask"], indices_seen).bool())
        chunk = indices_seen[(near.any(1) | signal.any(1)).cpu().numpy()]
        if not len(chunk):
            continue
        batch = {}
        for name in scene.ARRAYS:
            part = _select_rows(data[name], chunk).detach().cpu().numpy()
            batch[name] = part.astype(bool if name.endswith("mask") else np.float32, copy=False)
        batch["ego"] = scene.upgrade_ego(batch["ego"])
        for i, row in enumerate(chunk):
            needed = {name for name in COHORTS if counts[name] < per_cohort}
            if not needed:
                return cases, scanned
            for case in _natural_cases({k: v[i] for k, v in batch.items()}, int(row), needed):
                cases.append(case)
                counts[case.cohort] += 1
    return cases, scanned


class Episode:
    def __init__(self, case):
        self.case = case
        self.position = np.zeros(2)
        self.yaw = self.time = self.travel = 0.
        self.speed = float(case.sample["ego"][0])
        self.active = np.flatnonzero(case.sample["agent_mask"])
        actors = case.sample["agents"][self.active].astype(float)
        self.centres, self.velocity = actors[:, :2], actors[:, 4:6]
        self.facing = actors[:, 2:4] / np.maximum(np.linalg.norm(actors[:, 2:4], axis=1, keepdims=True), 1e-9)
        self.size = actors[:, 6:8] / 2.
        self.touching = np.zeros(len(actors), bool)
        self.contacts = []
        self.left = self.crossed = self.bad_side = False
        self.stop_travel = None
        self.stop_time = 0.
        self.stopped_before_clear = False
        self.clear = False
        self.walker_slots = set(self.active[actors[:, 9] > .5])
        station, offset = case.road.project(self.centres)
        tangent = case.road.at(station)[1]
        aligned = (self.facing * tangent).sum(-1)
        # A vehicle's flank can protrude into our path when its centre is offset.
        side_extent = (abs((_left(tangent)*self.facing).sum(-1))*self.size[:, 0]
                       + abs(aligned)*self.size[:, 1])
        self.lead_slots = set(self.active[(actors[:, 8] > .5) & (station > 0.)
                                          & (abs(offset) <= side_extent + W) & (aligned > .7)])
        self.lead_slots.update(slot for slot in case.targets if case.sample["agents"][slot, 8] > .5)
        self.line_point = self.line_direction = None
        if case.line >= 0:
            self.line_point = case.sample["controls"][case.line, :2]
            s, _ = case.road.project(self.line_point)
            self.line_direction = case.road.at(s)[1]
        self.front = self.back = np.inf
        if case.targets:
            target = case.sample["agents"][list(case.targets)]
            s, _ = case.road.project(target[:, :2])
            forward = case.road.at(s)[1]
            half = .5 * (abs((target[:, 2:4] * forward).sum(-1)) * target[:, 6]
                         + abs((_left(target[:, 2:4]) * forward).sum(-1)) * target[:, 7])
            self.front = float(np.min(s-half))
            self.back = float(np.max(s+half))
        if case.line >= 0:
            self.front = float(case.road.project(self.line_point)[0])
        pieces = case.sample["lanes"][case.sample["lane_mask"]]
        head, tail = pieces[:, :-1].reshape(-1, 2), pieces[:, 1:].reshape(-1, 2)
        length2 = ((tail-head)**2).sum(-1)
        valid = (length2 > 1e-6) & (length2 <= losses.MAX_PACKED_SEGMENT**2)
        self.head = head[valid].astype(float)
        self.vector = (tail-head)[valid].astype(float)
        self.length2 = length2[valid]

    def observe(self):
        case = self.case
        frame = scene.Frame(*self.position, self.yaw)
        s = case.road.project(self.position)[0]
        stations = s + scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1)
        out = {name: value.copy() for name, value in case.sample.items()}
        if self.position.any() or self.yaw:
            out["route"][:] = frame.points(case.road.at(stations)[0])
        out["ego"][0] = self.speed
        out["lanes"][out["lane_mask"]] = frame.points(out["lanes"][out["lane_mask"]])
        idx = out["control_mask"]
        out["controls"][idx, :2] = frame.points(out["controls"][idx, :2])
        if self.position.any() or self.yaw:
            positions = out["controls"][idx, :2]
            route = np.vstack(([0., 0.], out["route"]))
            out["controls"][idx, 6] = scene.segment_distance(positions, route) <= scene.ON_ROUTE_M
            out["control_mask"][idx] = np.linalg.norm(positions, axis=1) <= scene.CONTROL_RANGE
        out["agents"][self.active, :2] = frame.points(self.centres + self.time * self.velocity)
        out["agents"][self.active, 2:4] = frame.vectors(self.facing)
        out["agents"][self.active, 4:6] = frame.vectors(self.velocity)
        return out

    def _lane_excursion(self, footprint):
        if not len(self.head):
            return True
        # A recorded map ends. Only score its certified forward range rather
        # than interpreting travel beyond the source scene as leaving the road.
        if self.case.source == "heldout":
            station, _ = self.case.road.project(footprint[:, 4])
            footprint = footprint[(station <= pass_lanes.SPAN) & (station >= -15.)]
        for points in np.array_split(footprint.reshape(-1, 2), max(1, math.ceil(footprint.size / (2*96)))):
            diff = points[:, None] - self.head
            t = np.clip((diff * self.vector).sum(-1) / self.length2, 0., 1.)
            nearest = ((diff - t[..., None] * self.vector)**2).sum(-1).min(-1)
            if (nearest > LANE_RADIUS**2).any():
                return True
        return False

    def advance(self, path):
        length = np.linalg.norm(np.diff(path, axis=0, prepend=[[0., 0.]]), axis=1).sum()
        delta = path[0] if self.speed >= .5 or length >= .5 else np.zeros(2)
        frame = scene.Frame(*self.position, self.yaw)
        distance = np.linalg.norm(delta)
        # The pedal follower never commands reverse. A backwards first waypoint
        # still commands positive chord travel. Spend it along the current heading.
        if delta[0] < 0.:
            delta = np.array([distance, 0.])
        end = frame.world(delta)
        turn = math.atan2(delta[1], delta[0]) if distance > 1e-6 else 0.
        speed = float(distance / DT)
        if len(self.active):
            a = self.centres + self.time*self.velocity - self.position
            b = self.centres + (self.time+DT)*self.velocity - end
            swept = _sweep(a, b, self.yaw, turn, self.facing, self.size)
            for i in np.flatnonzero(swept & ~self.touching):
                self.contacts.append((int(self.active[i]), speed))
            self.touching = _axes_hit(b, b, _unit(self.yaw+turn), self.facing, self.size)
        intervals = max(1, min(256, math.ceil(distance/.4)), math.ceil(abs(turn)/.05))
        ratio = np.linspace(0., 1., intervals + 1)
        pos = self.position + ratio[:, None] * (end - self.position)
        fwd = _unit(self.yaw + ratio*turn)
        footprint = pos[:, None] + fwd[:, None]*BODY[:, :1] + _left(fwd)[:, None]*BODY[:, 1:]
        if not self.left:
            self.left = self._lane_excursion(footprint)
        if self.line_point is not None:
            self.crossed |= bool((((footprint-self.line_point)*self.line_direction).sum(-1) > 1e-5).any())
        s, side = self.case.road.project(pos)
        if self.case.cohort in PASSING:
            # At the blockage, excursion onto the opposite side must itself
            # have a certified same-direction neighbour.
            beside = (s >= self.front) & (s <= self.back)
            for sign in (1, -1):
                if sign not in self.case.sides and ((sign*side > 1.3) & beside).any():
                    self.bad_side = True
        self.travel += distance
        corners_s = self.case.road.project(footprint[-1])[0]
        self.clear = bool(corners_s.min() > self.back)
        if speed < .5 and corners_s.max() <= self.front + 1e-5:
            if self.stop_travel is None:
                self.stop_travel = self.travel - distance
            self.stop_time += DT
            if self.stop_time >= 1. and self.travel - self.stop_travel < .5:
                self.stopped_before_clear = True
        else:
            self.stop_travel = None
            self.stop_time = 0.
        self.speed, self.position, self.yaw, self.time = speed, end, self.yaw + turn, self.time + DT

    def outcome(self):
        passed = self.case.cohort in PASSING and self.clear and not (self.contacts or self.left or self.bad_side)
        stayed = (self.stop_time >= 1. and self.stop_travel is not None and self.travel-self.stop_travel < .5
                  and not (self.contacts or self.left or self.crossed or self.clear))
        target_events = sum(slot in self.case.targets for slot, _ in self.contacts)
        walker_events = sum(slot in self.walker_slots for slot, _ in self.contacts)
        lead_events = sum(slot in self.lead_slots for slot, _ in self.contacts)
        return dict(passed=bool(passed), touched=bool(self.contacts),
                    target_touched=bool(target_events), walker_touched=bool(walker_events), lead_touched=bool(lead_events),
                    touch_events=len(self.contacts), target_touch_events=target_events,
                    walker_touch_events=walker_events, lead_touch_events=lead_events,
                    stopped_short_and_stayed=bool(stayed), stopped_then_passed=bool(passed and self.stopped_before_clear),
                    crept_over_line=self.crossed, left_lanes=self.left, total_creep_m=float(self.travel)
                    if self.case.cohort == "red_line" else None,
                    touch_speeds_mps=[v for _, v in self.contacts])


_COUNTS = ("passed", "touched", "target_touched", "walker_touched", "lead_touched", "stopped_short_and_stayed", "stopped_then_passed",
           "crept_over_line", "left_lanes", "touch_events", "target_touch_events", "walker_touch_events", "lead_touch_events")


def _summarize(episodes):
    out = {}
    for cohort in COHORTS:
        rows = [e.outcome() for e in episodes if e.case.cohort == cohort]
        speeds = [v for r in rows for v in r["touch_speeds_mps"]]
        out[cohort] = dict(samples=len(rows), **{name: sum(int(r[name]) for r in rows) for name in _COUNTS},
                           max_touch_speed_mps=max(speeds, default=None), touch_speeds_mps=speeds,
                           max_total_creep_m=max((r["total_creep_m"] for r in rows
                                                  if r["total_creep_m"] is not None), default=None))
    return out


@torch.no_grad()
def rollout_probe(predictor, data=None, *, limit=DEFAULT_HELDOUT_LIMIT,
                  per_cohort=DEFAULT_PER_COHORT, steps=DEFAULT_STEPS):
    """Run a batched CPU-scene predictor returning [B,M,8,2] paths and [B,M] scores.

    Distances are metres and speeds m/s. Contacts include all active dynamic and
    static boxes. Pass credit requires rear clearance, uninterrupted contact-free
    travel and a mapped passage. Each contact speed is the ego's executed chord
    speed in the half-second interval where contact starts.
    """
    if not 16 <= steps <= 24 or per_cohort < 1 or limit < 0:
        raise ValueError("rollout requires 16–24 replans, positive per_cohort, and nonnegative limit")
    heldout, scanned = _heldout(data, limit, per_cohort)
    episodes = [Episode(c) for c in heldout]
    episodes += [Episode(_fixture(name, i)) for name in COHORTS for i in range(per_cohort)]
    for tick in range(max(steps, 20)):
        active = [e for e in episodes if tick < (20 if e.case.cohort == "red_line" else steps)]
        for i in range(0, len(active), 32):
            batch = active[i:i+32]
            paths, scores = predictor(_batch_input([e.observe() for e in batch]))
            paths, scores = (torch.as_tensor(x).detach().cpu().float().numpy() for x in (paths, scores))
            if (paths.shape != (*scores.shape, scene.FUTURE_STEPS, 2) or scores.ndim != 2 or
                    scores.shape[0] != len(batch) or scores.shape[1] == 0):
                raise ValueError("rollout predictor returned invalid path or score dimensions")
            if not np.isfinite(paths).all() or not np.isfinite(scores).all():
                from .planner_probes import NonfinitePrediction
                raise NonfinitePrediction("Rollout planner returned nonfinite paths or scores")
            top = paths[np.arange(len(batch)), scores.argmax(1)]
            for ep, path in zip(batch, top):
                ep.advance(path)
    return dict(cohorts=_summarize(episodes), by_source={
        source: _summarize([e for e in episodes if e.case.source == source]) for source in ("heldout", "synthetic")},
        heldout_rows_scanned=scanned, heldout_row_ids={name: [c.row for c in heldout if c.cohort == name]
                                                      for name in COHORTS},
        steps=steps, red_steps=20, seconds_per_step=DT, per_cohort=per_cohort,
        source="Evenly spaced, unmodified qualifying held-out scenes and independent analytic road fixtures. "
               "Held-out blocker classes are inferred from observed pose, size, motion and token type.",
        interpretation="Kinematic first-waypoint replay with constant-velocity actors and follower stay-put rule. "
                       "Backwards first chords spend their positive travel along the current forward heading. "
                       "Touch speeds include each new physical contact. Passing requires clear rear, safe side and mapped footprint. "
                       "Reported red creep sums all chord lengths. Walker clearance is measured between boxes, "
                       "2.5 m in the primary fixture and 0.15 m in alternating closer fixtures. "
                       "Held-out lane excursions are scored within the measured approach (up to 40 m).")

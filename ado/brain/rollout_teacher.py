"""Certify imitation labels at the pose actually reached by a closed-loop rollout."""
from dataclasses import dataclass
from copy import copy
import math
from weakref import WeakKeyDictionary

import numpy as np
import torch

from . import pass_targets, rollout_probe as rp, scene
from .pass_continuation import _certify

DT = scene.FUTURE_DT
SUB = 4
TIMES = np.arange(SUB * scene.FUTURE_STEPS + 1) * DT / SUB


@dataclass
class TeacherLabel:
    path: np.ndarray
    kind: str


@dataclass
class _Reference:
    road: rp.Road
    stations: np.ndarray
    speeds: np.ndarray
    joined: float


@dataclass
class _Plan:
    reference: _Reference = None
    stop: float = None
    restart: bool = False
    stopped_at: float = None
    waiting: bool = False
    hazard: bool = False
    terminal: bool = False


def _inputs(obs):
    # Retain every actor and lane. Drop only padding, keeping one slot when empty.
    data = rp._batch_input([obs])
    for name, mask in (("agents", "agent_mask"), ("lanes", "lane_mask"), ("controls", "control_mask")):
        slots = data[mask][0].clone()
        if not slots.any():
            slots[0] = True
        data[name], data[mask] = data[name][:, slots], data[mask][:, slots]
    return data


def _geometry(episode, obs):
    road = episode.case.road
    here = road.project(episode.position)[0]
    now = episode.centres + episode.time * episode.velocity
    at, offset = road.project(now)
    tangent = road.at(at)[1]
    face = episode.facing
    along = abs((face * tangent).sum(-1))
    across = abs((face * rp._left(tangent)).sum(-1))
    extent = along * episode.size[:, 0] + across * episode.size[:, 1]
    width = across * episode.size[:, 0] + along * episode.size[:, 1]
    tokens = obs["agents"][episode.active]
    walker = tokens[:, 9:11].max(-1) > .5
    small = (tokens[:, 6:8].max(-1) <= 1.35) & ~walker
    slow = (episode.velocity * tangent).sum(-1) <= 3.1
    overlaps = abs(offset) < width + rp.W + np.where(small, .36, .12)
    ahead = (at + extent >= here - rp.L) & (at <= here + 45.)
    blockers = np.flatnonzero(ahead & slow & overlaps & ~walker & ((tokens[:, 8] > .5) | small))
    stop = np.inf
    if walker.any():
        times = np.arange(0., 4.5, .5)
        track = now[walker, None] + times[None, :, None] * episode.velocity[walker, None]
        s, d = road.project(track)
        relevant = (s >= here - rp.L) & (s < here + 45.) & (abs(d) < width[walker, None] + rp.W + .6)
        near = s - extent[walker, None] - rp.L - .65
        stop = np.min(near[relevant], initial=np.inf)
    controls = obs["controls"]
    active = obs["control_mask"] & (controls[:, 6] > .5) & (controls[:, [2, 3, 5]].max(-1) > .5)
    frame = scene.Frame(*episode.position, episode.yaw)
    signals, _ = road.project(frame.world(controls[active, :2]))
    relevant = signals[(signals >= here - rp.L) & (signals < here + 45.)]
    stop = min(stop, np.min(relevant - rp.L - .5, initial=np.inf))
    return here, at, extent, blockers, stop


def _reference(episode, poses, travel, joined):
    # The stored samples describe the geometry and its speed envelope. The label
    # window is always integrated again from measured speed and projected pose.
    world = scene.Frame(*episode.position, episode.yaw).world(poses)
    use = np.r_[True, np.linalg.norm(np.diff(world, axis=0), axis=-1) > 1.e-5]
    line = world[use]
    speed = np.gradient(travel, DT / SUB)[use]
    speed[0] = episode.speed
    last = episode.case.road.project(line[-1])[0]
    extension = episode.case.road.at(last + np.arange(1., 85., 1.))[0]
    road = rp.Road(np.concatenate((line, extension)))
    return _Reference(road, road.stations[:len(line)], speed, float(joined))


def _design(episode, obs, geometry=None):
    here, station, extent, blockers, stop = geometry or _geometry(episode, obs)
    if np.isfinite(stop):
        return _Plan(stop=float(stop), hazard=True)
    if not len(blockers):
        return _Plan()
    index = blockers[np.argmin(station[blockers])]
    inputs = _inputs(obs)
    future = torch.zeros((1, scene.FUTURE_STEPS, 2))
    trace, outcomes = [], {}
    def record(rows, poses, yaw, travel, end, joined, lead):
        trace.append(_reference(episode, poses[0].numpy(), travel[0].numpy(), joined[0]))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        changed, path, go, wait = pass_targets.design(
            inputs, future, 1., occupied=0., crawling=0., kind=0, blocker_index=int(index),
            stop_short=True, outcomes=outcomes, continuation=record)
    if not (torch.equal(inputs["agents"], changed["agents"]) and
            torch.equal(inputs["agent_mask"], changed["agent_mask"])):
        return _Plan(stop=float("nan"))
    if go[0]:
        return _Plan(reference=trace[0])
    if outcomes["stop_short"][0]:
        endpoint = scene.Frame(*episode.position, episode.yaw).world(path[0, -1].numpy())
        return _Plan(stop=float(episode.case.road.project(endpoint)[0]), restart=True)
    if wait[0]:
        return _Plan(stop=float(station[index] - extent[index] - rp.L - 2.), waiting=True)
    # Stop only if the mapped road is certified as single-lane and a visible
    # vehicle physically blocks it. Other design rejections are unknown.
    from .pass_lanes import find_lanes
    if find_lanes(inputs, future).single_lane[0] and obs["agents"][episode.active[index], 8] > .5:
        return _Plan(stop=float(station[index] - extent[index] - rp.L - 2.))
    return _Plan(stop=float("nan"))


def _distances(speed, ref, start, limit, times=TIMES):
    distance = [0.]
    dt = DT / SUB
    for _ in times[1:]:
        at = start + distance[-1]
        # Look ahead by one integration step, including the first launch from
        # zero speed. The stored envelope already slows before curvature peaks.
        if ref is None:
            desired = min(limit, 5.4)
        else:
            desired = min(limit, np.interp(at + speed * dt + .5 * 2. * dt**2, ref.stations, ref.speeds))
        end = speed + np.clip(desired - speed, -6. * dt, 2.35 * dt)
        distance.append(distance[-1] + .5 * (speed + end) * dt)
        speed = end
    return np.array(distance)


def _anchored(episode, road, station, distance, span):
    """Hermite correction in world coordinates pins both measured pose and heading."""
    base, direction = road.at(station + distance)
    origin, tangent = road.at(station)
    u = np.clip(distance / span, 0., 1.)
    p = (1. - 3.*u**2 + 2.*u**3)[:, None]
    h = (distance * (1. - u)**2)[:, None]
    desired = rp._unit(episode.yaw)
    world = base + p * (episode.position - origin) + h * (desired - tangent)
    points = scene.Frame(*episode.position, episode.yaw).points(world)
    velocity = np.gradient(points, axis=0)
    yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
    yaw[0] = 0.
    for i in range(1, len(yaw)):
        if np.linalg.norm(velocity[i]) < 1.e-6:
            yaw[i] = yaw[i-1]
    return points, rp._unit(yaw)


def _stop_lines(episode, obs):
    controls = obs["controls"]
    red = obs["control_mask"] & (controls[:, 6] > .5) & (controls[:, [2, 3, 5]].max(-1) > .5)
    frame = scene.Frame(*episode.position, episode.yaw)
    world = frame.world(controls[red, :2])
    road = episode.case.road
    at = road.project(world)[0]
    ahead = at >= road.project(episode.position)[0] - rp.L
    return world[ahead], road.at(at[ahead])[1]


def _safe_step(episode, path, lines):
    """Use the deployed probe's actual actuation and swept rotating boxes."""
    step = episode.preview_step(path)
    frame = scene.Frame(*episode.position, episode.yaw)
    last, before, bearing = episode.position, 0., episode.yaw
    for elapsed, local, local_yaw in step.legs:
        end, yaw = frame.world(local), episode.yaw + local_yaw
        turn = scene.wrap(yaw - bearing)
        if len(episode.active):
            a = episode.centres + (episode.time + before) * episode.velocity - last
            b = episode.centres + (episode.time + elapsed) * episode.velocity - end
            if rp._sweep(a, b, bearing, turn, episode.facing, episode.size).any():
                return False
        n = max(1, math.ceil(np.linalg.norm(end-last)/.4), math.ceil(abs(turn)/.05))
        u = np.linspace(0., 1., n+1)
        pos = last + u[:, None]*(end-last)
        head = rp._unit(bearing + turn*u)
        body = pos[:, None] + head[:, None]*rp.BODY[:, :1] + rp._left(head)[:, None]*rp.BODY[:, 1:]
        if episode._lane_excursion(body):
            return False
        stops, axis = lines
        if len(stops) and ((body[:, :, None]-stops)*axis).sum(-1).max() > 1.e-5:
            return False
        last, before, bearing = end, elapsed, yaw
    return True


def _validate(episode, obs, points, heading, *, holding, cruising=False):
    path = points[SUB::SUB].astype(np.float32)
    # Bound Cartesian acceleration of the actual training chords, including
    # the half interval from the measured heading/speed to the first chord.
    velocity = np.diff(path, axis=0, prepend=[[0., 0.]]) / DT
    bound = 8.05 if holding else 6.05
    if (np.linalg.norm(velocity[0] - [episode.speed, 0.]) > .5*DT*bound
            or np.linalg.norm(np.diff(velocity, axis=0), axis=1).max() > DT*bound):
        return None
    tensors = [torch.from_numpy(a.astype(np.float32))[None] for a in (path, points, heading)]
    if not _certify(_inputs(obs), *tensors, holding=holding, cruising=cruising)[0]:
        return None
    lines = _stop_lines(episode, obs)
    if holding and len(lines[0]):
        # Enforce the front bumper at every stop control using its local road
        # tangent. This permits a stand already within one metre of the line.
        frame = scene.Frame(*episode.position, episode.yaw)
        corners = points[:, None] + heading[:, None]*rp.BODY[:, :1] + rp._left(heading)[:, None]*rp.BODY[:, 1:]
        if ((frame.world(corners)[:, :, None]-lines[0])*lines[1]).sum(-1).max() > 1.e-5:
            return None
    return path if _safe_step(episode, path, lines) else None


def _traffic_to_return(episode, obs, plan, station, span, limit):
    """Re-evaluate moving boxes to rear re-entry using the current arrival time."""
    ref = plan.reference
    moving = np.linalg.norm(episode.velocity, axis=-1) > .05
    if not moving.any() or ref is None or station >= ref.joined + rp.L:
        return True
    times = np.arange(0., 14.01, DT / SUB)
    travel = _distances(episode.speed, ref, station, limit, times)
    until = np.searchsorted(travel, ref.joined + rp.L - station)
    if until == len(travel):
        return False
    travel, times = travel[:until+1], times[:until+1]
    points, heading = _anchored(episode, ref.road, station, travel, span)
    tensors = [torch.from_numpy(a.astype(np.float32)) for a in (points[None], heading[None], times)]
    boxes = torch.from_numpy(obs["agents"][episode.active[moving]].astype(np.float32))[None]
    return bool((pass_targets.box_separation(*tensors, boxes) >= .05).all())


class RolloutTeacher:
    """Retain observable geometric reference plans while each episode is alive."""
    def __init__(self):
        self.plans = WeakKeyDictionary()
        self._attempt = WeakKeyDictionary()

    def _refresh(self, episode, obs, geometry):
        self.plans[episode] = _design(episode, obs, geometry)
        self._attempt[episode] = (episode.time, *episode.position, episode.yaw, episode.speed)
        return self.plans[episode]

    @torch.no_grad()
    def prepare(self, episode, observation=None):
        if episode not in self.plans:
            self._refresh(episode, episode.observe() if observation is None else observation, None)

    def label_batch(self, episodes, observations=None):
        if observations is None:
            observations = [None] * len(episodes)
        if len(episodes) != len(observations):
            raise ValueError("One observation is required per episode")
        return [self.label(e, obs) for e, obs in zip(episodes, observations)]

    @torch.no_grad()
    def label(self, episode, observation=None):
        if episode.contacts or episode.left or episode.crossed or episode.bad_side:
            return None
        obs = episode.observe() if observation is None else observation
        geometry = _geometry(episode, obs)
        here, at, extent, blockers, stop = geometry
        key = (episode.time, *episode.position, episode.yaw, episode.speed)
        if episode not in self.plans:
            self._refresh(episode, obs, geometry)
        plan = self.plans[episode]
        if np.isfinite(stop):
            plan = self.plans[episode] = _Plan(stop=stop, hazard=True)
        elif plan.terminal and episode.speed < .05 and self._attempt[episode] != key:
            new = self._refresh(episode, obs, geometry)
            if new.reference is not None or not len(blockers):
                plan = new
            else:
                self.plans[episode] = plan
        elif self._attempt[episode] != key and (
                plan.hazard or plan.waiting or (plan.stop is not None and not np.isfinite(plan.stop))
                or (plan.reference is None and plan.stop is None and len(blockers))
                or (plan.stop is not None and not len(blockers))):
            plan = self._refresh(episode, obs, geometry)
        label = self._from_plan(episode, obs, plan, geometry)
        if label is not None:
            return label
        # After a pupil's late pull-out, the original spline may no longer be
        # reachable. First ask for a fresh design from this exact state. Only
        # assign a fallback brake if it actually clears the observed obstacle.
        if self._attempt[episode] != key:
            plan = self._refresh(episode, obs, geometry)
            label = self._from_plan(episode, obs, plan, geometry)
            if label is not None:
                return label
        if len(blockers) and not np.isfinite(stop) and episode.speed > .05:
            return self._brake_and_restart(episode, obs, geometry)
        return None

    def _brake_and_restart(self, episode, obs, geometry):
        """Stage the complete physical stop and certify its actual restart."""
        from .pass_lanes import find_lanes
        inputs = _inputs(obs)
        lanes = find_lanes(inputs, torch.zeros(1, scene.FUTURE_STEPS, 2))
        if not bool((lanes.eligible & lanes.usable.any(1))[0]):
            return None
        here, at, extent, blockers, _ = geometry
        lead = blockers[np.argmin(at[blockers] - extent[blockers])]
        actor = obs["agents"][episode.active[lead]]
        gap = 2.
        if actor[8] > .5:
            compact = actor[6] <= 3.2 and actor[7] <= 1.71
            distance = 6.5 if compact else (9.5 if actor[6] > 5. else 8.5)
            gap = max(gap, distance - rp.L - extent[lead])
        stand = None
        for room in dict.fromkeys((gap, 2., 1.5, .8)):
            stop = at[lead] - extent[lead] - rp.L - room
            if here >= stop:
                continue
            braking = _Plan(stop=stop)
            # The follower uses the second waypoint interval for its next speed,
            # so the physical stop need not coincide with the last label point.
            trial = copy(episode)
            trial.contacts = list(episode.contacts)
            first = None
            for _ in range(16):
                seen = trial.observe()
                label = self._from_plan(trial, seen, braking, geometry)
                if label is None:
                    break
                if trial.speed < .05:
                    if _design(trial, seen).reference is not None:
                        braking.restart = True
                        self.plans[episode] = braking
                        return first
                    # A verified stationary alternative is appropriate if the
                    # current heading would otherwise sweep into this box.
                    position = episode.centres[lead] + episode.time * episode.velocity[lead]
                    relative = position - episode.position
                    duration = min(4., max(DT, (at[lead]-here)/episode.speed))
                    end = relative + duration * (episode.velocity[lead] - episode.speed*rp._unit(episode.yaw))
                    if stand is None and rp._axes_hit(relative[None], end[None], rp._unit(episode.yaw),
                                                      episode.facing[lead:lead+1], episode.size[lead:lead+1])[0]:
                        braking.terminal = True
                        stand = braking, first
                    break
                if first is None:
                    first = label
                trial.advance(label.path)
        if stand is not None:
            self.plans[episode], first = stand
            return first
        return None

    def _from_plan(self, episode, obs, plan, geometry):
        if plan.stop is not None and not np.isfinite(plan.stop):
            return None
        road = plan.reference.road if plan.reference is not None else episode.case.road
        station, offset = road.project(episode.position)
        axis = road.at(station)[1]
        angle = scene.wrap(episode.yaw - math.atan2(axis[1], axis[0]))
        if abs(angle) > 1. or abs(offset) > 4.5:
            return None
        holding = plan.stop is not None
        if holding:
            remaining = max(0., plan.stop - station)
            if episode.speed < .05:
                if plan.restart:
                    if plan.stopped_at is None:
                        plan.stopped_at = episode.time
                    if episode.time - plan.stopped_at >= 1.:
                        new = self._refresh(episode, obs, geometry)
                        if new.reference is not None:
                            return self._from_plan(episode, obs, new, geometry)
                        self.plans[episode] = plan
                distance = np.zeros_like(TIMES)
                kind = "wait" if plan.waiting else "stand"
            else:
                # At most the measured distance remains. A plan demanding more
                # than the physical follower's maximum deceleration is skipped.
                if remaining + .03 < episode.speed**2/16.:
                    return None
                decel = min(8., max(1.5, episode.speed**2 / max(.01, 2.*remaining)))
                t = np.minimum(TIMES, episode.speed / decel)
                distance = t*(episode.speed - .5*decel*t)
                kind = "brake"
        else:
            limit = obs["ego"][1] if obs["ego"][2] > .5 else np.inf
            distance = _distances(episode.speed, plan.reference, station, limit)
            if plan.reference is None or station >= plan.reference.joined:
                kind = "recover" if abs(offset) > .35 else "cruise"
            else:
                kind = "continuation" if station > 1. else "pass"
        span = max(2., min(14., 2. + 3.*abs(offset) + episode.speed*abs(angle)*1.5))
        if not holding and not _traffic_to_return(episode, obs, plan, station, span, limit):
            return None
        points, heading = _anchored(episode, road, station, distance, span)
        home = not holding and (plan.reference is None or station >= plan.reference.joined)
        path = _validate(episode, obs, points, heading, holding=holding, cruising=home)
        if path is None and not holding and (plan.reference is None or station >= plan.reference.joined):
            # On a finite map the complete next 4 s may no longer be visible at
            # cruise. Only teach a slower positive speed if its actual swept
            # footprint and full label still fit the independently measured map.
            for slower in (3.5, 2.):
                distance = _distances(episode.speed, plan.reference, station, min(limit, slower))
                points, heading = _anchored(episode, road, station, distance, span)
                path = _validate(episode, obs, points, heading, holding=False, cruising=True)
                if path is not None:
                    break
        return None if path is None else TeacherLabel(path, kind)

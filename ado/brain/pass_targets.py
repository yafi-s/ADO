"""Designed overtakes in route coordinates. All distances are metres in the scene's ego frame."""
import math

import torch

from . import losses, scene
from .losses import box_separation


_RETURN_SPANS = (48., 56., 60.)


def _normal(direction):
    return torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)


def _smooth(fraction):
    fraction = fraction.clamp(0, 1)
    return fraction.square() * (3 - 2 * fraction)


def _tight_entry(station, width, radius):
    """Two tangent circular steering arcs at walking speed."""
    half_run = (radius * width - .25 * width.square()).clamp_min(.01).sqrt()
    x = torch.minimum(station.clamp_min(0), 2 * half_run)
    near = torch.minimum(x, 2 * half_run - x)
    rise = radius - (radius ** 2 - near.square()).clamp_min(0).sqrt()
    return torch.where(x <= half_run, rise, width - rise)


def _lane_change(fraction):
    """Symmetric lane change with a nearly constant lateral acceleration each half.

    Ramp acceleration up and down over the first/last eighth of each half.
    Twice integrating that trapezoid gives continuous curvature, zero lateral
    speed at both ends and a peak acceleration of 4.57 * width / duration².
    """
    f = fraction.clamp(0., 1.)
    x = torch.minimum(f, 1. - f)
    ramp = 1. / 16.
    rise = (x.pow(3) - (x - ramp).clamp_min(0).pow(3)
            - (x - (.5 - ramp)).clamp_min(0).pow(3)) / (6 * ramp * .25 * (1 - 2 * ramp))
    return torch.where(f < .5, rise, 1. - rise)


def _arg(value, default):
    if value is None:
        return default
    return torch.as_tensor(value, device=default.device, dtype=default.dtype).expand_as(default)


def _profile(speed, cruise, time):
    """Travel from the observed speed, ramping toward cruise at +1.6 or -2.0 m/s²."""
    acceleration = torch.where(cruise >= speed, 1.6, -2.)
    to_cruise = (cruise - speed) / acceleration
    rising = torch.minimum(time, to_cruise[:, None])
    return speed[:, None] * rising + 0.5 * acceleration[:, None] * rising.square() + cruise[:, None] * (time - rising)


def _arrival(speed, cruise, station):
    acceleration = torch.where(cruise >= speed, 1.6, -2.)
    to_cruise = (cruise - speed) / acceleration
    rising_distance = 0.5 * (speed + cruise) * to_cruise
    v = (speed[:, None].square() + 2 * acceleration[:, None] * station).clamp_min(0).sqrt()
    rising_time = 2 * station / (speed[:, None] + v).clamp_min(1e-4)
    return torch.where(station < rising_distance[:, None], rising_time,
                       to_cruise[:, None] + (station - rising_distance[:, None]) / cruise[:, None].clamp_min(.1))


def _spline(line, *, round_joins=True):
    """Cubic Hermite segments with a shared unit derivative at every join."""
    # Round the curvature transitions where the two steering arcs meet or end.
    # A short local average preserves endpoints and straight portions.
    if round_joins:
        original = line
        for _ in range(3):
            middle = .25 * line[:, :-2] + .5 * line[:, 1:-1] + .25 * line[:, 2:]
            line = torch.cat((line[:, :1], middle, line[:, -1:]), dim=1)
        # Pinned first positions and full-strength averaging of their immediate
        # neighbours would introduce a spurious steering spike at the ego pose.
        weight = _smooth(torch.arange(line.shape[1], device=line.device, dtype=line.dtype) / 12.)
        line = original.lerp(line, weight[None, :, None])
    delta = line.diff(dim=1)
    ds = delta.norm(dim=-1).clamp_min(1e-4)
    s = torch.nn.functional.pad(ds.cumsum(1), (1, 0))
    tangent = delta / ds[..., None]
    initial = torch.zeros_like(tangent[:, :1])
    initial[..., 0] = 1.
    vertex = torch.cat((initial, torch.nn.functional.normalize(tangent[:, :-1] + tangent[:, 1:], dim=-1),
                        tangent[:, -1:]), dim=1)
    h, end = vertex[:, :-1], vertex[:, 1:]
    # p(u) = p0 + ds*(h*u + a*u² + b*u³), where u ranges from 0 to 1.
    a = 3 * tangent - 2 * h - end
    b = h + end - 2 * tangent
    # Bernstein coefficients bound the first and second derivatives wrt s
    # everywhere inside a segment by their convex hull.
    first = torch.stack((h, h + a, end), dim=2)
    second = torch.stack((2 * a, 2 * a + 6 * b), dim=2) / ds[..., None, None]
    return s, ds, tangent, h, a, b, first, second, line


def _spline_pose(spline, travel):
    s, ds, _, h, a, b, _, _, line = spline
    ix = (torch.searchsorted(s.contiguous(), travel.contiguous(), right=True) - 1).clamp(0, ds.shape[1] - 1)
    rows = torch.arange(len(line), device=line.device)[:, None]
    span = ds[rows, ix, None]
    u = ((travel - s[rows, ix])[..., None] / span).clamp(0, 1)
    h, a, b = h[rows, ix], a[rows, ix], b[rows, ix]
    return (line[rows, ix] + span * u * (h + u * (a + u * b)),
            torch.nn.functional.normalize(h + u * (2 * a + 3 * u * b), dim=-1))


def _curve_travel(line, speed, cruise, time, *, spline=None, emergency=False):
    """Time a launch or fast approach on a continuously differentiable curve.

    For every interval, bound p''(s)*v² + p'(s)*a separately on its chord
    and normal. Launch bounds of 2.55 and 3.05 m/s² give <4 in combination.
    Moving traffic may brake at 3 m/s². Keep the observed initial velocity.
    """
    from .pass_kinematics import REST_MPS
    if spline is None:
        spline = _spline(line)
    s, ds, tangent, _, _, _, first, second, _ = spline
    launch = speed < REST_MPS
    accel_bound = torch.where(launch, 2.35, 3.)[:, None]
    brake_bound = torch.where(launch[:, None], accel_bound, 5.9) if emergency else accel_bound
    cap = torch.maximum(cruise[:, None].square(), speed[:, None].square() - 4. * s)
    lateral_bound = torch.where(launch, 3.05, 2.15)[:, None]
    for axis, limit in ((tangent, brake_bound + (.1 if emergency else .2)), (_normal(tangent), lateral_bound)):
        d1 = (first * axis[:, :, None]).sum(-1).abs().amax(2)
        d2 = (second * axis[:, :, None]).sum(-1).abs().amax(2)
        segment_cap = (limit - brake_bound * d1) / d2.clamp_min(1e-6)
        cap = torch.minimum(cap, torch.minimum(torch.nn.functional.pad(segment_cap, (1, 0), value=float("inf")),
                                               torch.nn.functional.pad(segment_cap, (0, 1), value=float("inf"))))
    speed_gain = 3.2 * s.clamp_max(.30) + 4.7 * (s - .30).clamp_min(0)
    cap = torch.minimum(cap, speed[:, None].square() + speed_gain)
    # In v² space the acceleration bound is a constant slope in arc length.
    rise = 4.7 * s
    forward = (cap - rise).cummin(1).values + rise
    brake = 2 * brake_bound * s
    v2 = (forward + brake).flip((1,)).cummin(1).values.flip((1,)) - brake
    # A turn may require stronger braking than the posted-limit approach.
    # Keep that reduction while still overspeed, even as the turn straightens.
    v2 = torch.minimum(v2, torch.maximum(cruise[:, None].square(), v2.cummin(1).values))
    feasible = (v2[:, 0] >= speed.square() - .01) & (cap >= 0.).all(1)
    v = v2.clamp_min(0).sqrt()
    interval = 2 * ds / (v[:, :-1] + v[:, 1:]).clamp_min(.01)
    stamps = torch.nn.functional.pad(interval.cumsum(1), (1, 0))
    t = time[None].expand(len(line), -1).contiguous()
    index = (torch.searchsorted(stamps.contiguous(), t, right=True) - 1).clamp(0, ds.shape[1] - 1)
    elapsed = t - stamps.gather(1, index)
    accel = v.diff(dim=1) / interval
    travel = s.gather(1, index) + elapsed * (v.gather(1, index) + .5 * elapsed * accel.gather(1, index))
    # Beyond the designed road, extrapolate distance at the exit speed.
    # Extrapolating the *last interval's acceleration* can reverse travel and
    # incorrectly re-activate traffic checks on a car that already returned.
    travel = torch.where(t > stamps[:, -1:], s[:, -1:] + (t - stamps[:, -1:]) * v[:, -1:], travel)
    points, heading = _spline_pose(spline, travel)
    return travel, points, heading, feasible


def _slot(mask):
    slots = torch.arange(mask.shape[1], device=mask.device)
    return torch.where(mask, -1, slots).amax(dim=1)


class _DonorSlots:
    """Cache original actors' swept corridor occupancy across insertions in this draw."""

    def __init__(self, inputs):
        self.inputs = inputs
        seen = inputs["agent_mask"]
        self.scored = torch.zeros_like(seen[:, 0])
        self.scores = torch.full(seen.shape, -float("inf"), device=seen.device)

    def select(self, seen, needed, protected=None):
        slot = _slot(seen)
        full = needed & (slot < 0)
        todo = (full & ~self.scored).nonzero(as_tuple=True)[0]
        for ix in todo.split(32):
            if len(ix):
                self.scores[ix] = self._score(ix)
                self.scored[ix] = True
        scores = self.scores if protected is None else self.scores.masked_fill(protected, -float("inf"))
        best, index = scores.max(1)
        return torch.where(full & best.isfinite(), index, slot)

    def _score(self, ix):
        from .train import _pass_coordinates
        actor = self.inputs["agents"][ix].float()
        route = self.inputs["route"][ix].float()
        path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
        velocity = actor[..., 4:6]
        buffer = (actor[..., 6:8].norm(dim=-1) / 2 + .5 * velocity.norm(dim=-1)
                  + math.hypot(scene.EGO_HALF_LENGTH, scene.EGO_HALF_WIDTH) + .5)
        def in_corridor(station, offset):
            return ((station >= -buffer[..., None]) & (station <= 64. + buffer[..., None])
                    & (offset.abs() <= 4.6 + buffer[..., None]))
        station, offset = _pass_coordinates(actor[..., :2], path)
        essential = in_corridor(station[..., None], offset[..., None]).squeeze(-1)
        essential |= ~torch.isfinite(actor[..., :8]).all(-1)
        moving = ~essential & (velocity != 0).any(-1)
        count = int(moving.sum(1).max())
        if count:
            # Parked actors have identical footprints at all fifteen samples.
            slots = moving.long().argsort(1, descending=True)[:, :count]
            tracks = actor.gather(1, slots[..., None].expand(-1, -1, actor.shape[-1]))
            time = torch.arange(1, 15, device=actor.device)
            track = tracks[:, :, None, :2] + time[None, None, :, None] * tracks[:, :, None, 4:6]
            buffer = buffer.gather(1, slots)
            station, offset = _pass_coordinates(track.flatten(1, 2), path)
            swept = in_corridor(station.reshape(track.shape[:-1]), offset.reshape(track.shape[:-1])).any(2)
            essential.scatter_(1, slots, essential.gather(1, slots) | swept)
        return actor[..., :2].norm(dim=-1).masked_fill(essential, -float("inf"))


def actor_slot(inputs, protected=None):
    """Prefer padding, otherwise evict the farthest actor clear of both swept corridors."""
    seen = inputs["agent_mask"]
    return _DonorSlots(inputs).select(seen, torch.ones_like(seen[:, 0]), protected)


def _put(agents, mask, rows, slot, box):
    # Slots may be occupied on rows that will not be written.
    which = torch.arange(len(rows), device=rows.device)[rows]
    agents[which, slot[rows]] = box[rows].to(agents.dtype)
    mask[which, slot[rows]] = True


def _on_road(centres, inputs, rows):
    return losses.footprint_on_lanes(centres, inputs["lanes"][rows], inputs["lane_mask"][rows])[:, 0]


def _obeys_limit(labels, speed, posted):
    """Validate the speeds represented by actual half-second training chords."""
    motion = labels.diff(dim=1, prepend=torch.zeros_like(labels[:, :1])).norm(dim=-1) / scene.FUTURE_DT
    previous = torch.cat((speed[:, None], motion[:, :-1]), dim=1)
    return (motion <= torch.maximum(posted[:, None], previous) + 1.e-3).all(1)


def label_box_gaps(labels, times, agents):
    """Separating-axis gaps [B,T,A] on the linearly interpolated labels, including rest.

    Supply sample times in seconds from zero through the last label inclusive.
    Actors keep their observed pose orientation and constant velocity.
    """
    path = torch.cat((torch.zeros_like(labels[:, :1]), labels), dim=1)
    steps = path[:, 1:] - path[:, :-1]
    forward = torch.zeros_like(path[:, :1])
    forward[..., 0] = 1
    bearings = torch.cat((forward, torch.nn.functional.normalize(steps, dim=-1)), dim=1)
    ticks = torch.arange(1, path.shape[1], device=path.device)
    last = torch.where(steps.norm(dim=-1) > .02, ticks, 0).cummax(1).values
    bearings = torch.cat((forward, bearings.gather(1, last[..., None].expand_as(steps))), dim=1)
    t = times / scene.FUTURE_DT
    start = t.long().clamp_max(len(ticks) - 1)
    fraction = (t - start)[None, :, None]
    poses = path[:, start] * (1 - fraction) + path[:, start + 1] * fraction
    return box_separation(poses, bearings[:, t.ceil().long()], times, agents)


def _static_taper_clear(spline, end_index, agents, group):
    """Certify positive box clearance between spatial samples through lane return.

    On the timed cubic, centre displacement plus corner travel bounds motion from the
    preceding sample. A positive residual rules out contact with a static cone
    anywhere between samples, including during the first turn from rest.
    """
    s, ds, tangent, _, _, _, first, second, line = spline
    parts = 10
    step = torch.arange(parts, device=line.device) / parts
    last = int(end_index.max())
    grid = (s[:, :last, None] + step * ds[:, :last, None]).flatten(1)
    p, h = _spline_pose(spline, grid)
    slots = group.long().argsort(dim=1, descending=True)[:, :int(group.sum(1).max())]
    agents = agents.gather(1, slots[..., None].expand(-1, -1, agents.shape[-1]))
    group = group.gather(1, slots)
    gap = box_separation(p, h, p.new_zeros(p.shape[1]), agents)
    gap = gap.masked_fill(~group[:, None], float("inf")).amin(-1)
    # |change in heading| per metre is <= |p''| / |p'|. Lower-bound the
    # denominator by the smallest chord projection of the derivative controls.
    min_rate = (first * tangent[:, :, None]).sum(-1).amin(2).clamp_min(1.e-5)
    angular_rate = second.norm(dim=-1).amax(2) / min_rate
    corner_rate = math.hypot(scene.EGO_HALF_LENGTH, scene.EGO_HALF_WIDTH) * angular_rate
    motion = (first.norm(dim=-1).amax(2) + corner_rate) * ds / parts
    residual = gap - motion[:, :last].repeat_interleave(parts, dim=1)
    active = torch.arange(residual.shape[1], device=p.device) < (parts * end_index[:, None])
    return ~((residual <= 0.) & active).any(1)


def _curve(path, station):
    from .train import _pass_point
    point, _ = _pass_point(path, station)
    before, _ = _pass_point(path, station - .75)
    after, _ = _pass_point(path, station + .75)
    return point, torch.nn.functional.normalize(after - before, dim=-1)


def _road_curve(path, grid, speed):
    """Fit the measured route ahead with a smooth initial alignment to ego yaw.

    The first route tangent can differ from the measured ego heading. Imposing
    both within the first map chord creates artificial curvature at launch.
    Smooth the packed three-metre chords before deriving a tangent, then absorb the
    heading difference over a two-second approach. The footprint is certified
    against the original lane observations after this fit.
    """
    from .train import _pass_point
    line, _ = _pass_point(path, grid)
    # Each averaging window covers a whole nominal map chord. A shorter
    # window leaves a periodic spike in curvature at every observed vertex,
    # even on a constant-radius road. Three windows give a C2 tangent fit.
    radius = math.ceil(scene.ROUTE_SPACING / (.25 * 2))
    pad = torch.arange(1, 3 * radius + 1, device=line.device, dtype=line.dtype)[None, :, None]
    before = line[:, :1] - pad.flip((1,)) * (line[:, 1:2] - line[:, :1])
    after = line[:, -1:] + pad * (line[:, -1:] - line[:, -2:-1])
    padded = torch.cat((before, line, after), dim=1).transpose(1, 2)
    # Three box convolutions have continuous first and second derivatives
    # on the underlying piecewise-linear map. This matters for an offset
    # curve, whose curvature also depends on the home tangent's derivatives.
    for _ in range(3):
        padded = torch.nn.functional.avg_pool1d(padded, 2 * radius + 1, stride=1)
    smooth = padded.transpose(1, 2)
    slope = (smooth[:, 1] - smooth[:, 0]) / .25
    slope[:, 0] -= 1.
    length = (2.8 * speed).clamp(7., 38.)[:, None]
    phase = (grid / length).clamp(0., 1.)
    weight = 1 - phase
    # Match position, tangent and curvature at the rejoin, with zero added
    # curvature at the ego so that any braking starts at its observed speed.
    point = (smooth - smooth[:, :1] * _smooth(weight)[..., None]
             - (grid * weight.pow(3) * (1 + 3 * phase))[..., None] * slope[:, None])
    delta = point.diff(dim=1)
    tangent = torch.cat((delta[:, :1], delta[:, 1:] + delta[:, :-1], delta[:, -1:]), dim=1)
    return point, torch.nn.functional.normalize(tangent, dim=-1)


def _extend_lanes(inputs, future, lanes, end, allowed, cache=None, source_rows=None, source_count=None):
    """Measure beyond the admission span only where the proposed return needs it."""
    from .pass_lanes import STATION_SPACING, find_lanes
    offsets = lanes.offsets
    coverage = torch.ones_like(lanes.usable, dtype=offsets.dtype) * lanes.stations[-1]
    indices = torch.arange(len(future), device=future.device)
    if cache is None:
        cache, source_rows, source_count = {}, indices, len(future)
    start = lanes.stations[-1]
    for span in _RETURN_SPANS:
        if span <= lanes.stations[-1]:
            continue
        rows = indices[allowed & (end > start) & (end <= span)]
        start = span
        if not len(rows):
            continue
        # A retry changes only invented actors. Cache exact positive and
        # negative certificates per original row and requested span.
        if span not in cache:
            count = math.ceil(span / STATION_SPACING) + 1
            cache[span] = (allowed.new_zeros(source_count), allowed.new_zeros((source_count, 2)),
                           offsets.new_zeros((source_count, 2, count)))
        tested, sides, stored = cache[span]
        missing = rows[~tested[source_rows[rows]]]
        if len(missing):
            longer = find_lanes({k: v[missing] for k, v in inputs.items()}, future[missing],
                                span=span, fallback=lanes.fallback)
            key = source_rows[missing]
            sides[key] = longer.usable & (longer.same_way == lanes.same_way[missing])
            stored[key] = longer.offsets
            tested[key] = True
        same = sides[source_rows[rows]]
        coverage[rows] = torch.where(same, span, coverage[rows])
        count = stored.shape[-1]
        extra = count - offsets.shape[-1]
        if extra > 0:
            offsets = torch.cat((offsets, offsets[..., -1:].expand(-1, -1, extra)), dim=-1)
        offsets[rows, :, :count] = torch.where(same[..., None], stored[source_rows[rows]], offsets[rows, :, :count])
    return offsets, coverage


def _rest_pass(inputs, future, path, origin, heading, elapsed, lead, fallback):
    """Recheck the actual stopped pose, moving traffic and remaining measured road."""
    from .pass_lanes import find_lanes
    from .train import _along, _pass_coordinates

    def rotate(v):
        axis = heading.view(len(heading), *([1] * (v.ndim - 2)), 2)
        return torch.stack(((v * axis).sum(-1), (v * _normal(axis)).sum(-1)), dim=-1)

    station, _ = _pass_coordinates(origin[:, None], path)
    remaining = path.diff(dim=1).norm(dim=-1).sum(1, keepdim=True) - station
    samples = torch.arange(1, path.shape[1], device=path.device)
    step = (remaining / len(samples)).clamp(0., scene.ROUTE_SPACING)
    route, _ = _along(path, station + step * samples)
    stopped = dict(inputs, route=rotate(route - origin[:, None]), ego=inputs["ego"].clone())
    stopped["ego"][:, 0] = 0.
    for key in ("agents", "controls", "lanes"):
        data = inputs[key].float().clone()
        if key == "agents":
            data[..., :2] += data[..., 4:6] * elapsed[:, None, None]
            data[..., 2:4] = rotate(data[..., 2:4])
            data[..., 4:6] = rotate(data[..., 4:6])
        delta = origin.view(len(origin), *([1] * (data.ndim - 2)), 2)
        data[..., :2] = rotate(data[..., :2] - delta)
        stopped[key] = data
    stationary = torch.zeros_like(future)
    lanes = find_lanes(stopped, stationary, fallback=fallback)
    rows = torch.arange(len(future), device=path.device)
    # Force reuse of the staged lead. No retry, replacement or new conflict.
    return _draw(stopped, stationary, lanes, 0., 0., 0., 0., None, 0, None, None, lead, False,
                 requested_flank=torch.zeros_like(lead, dtype=torch.bool), cache={},
                 source_rows=rows, source_count=len(rows))[3]


def _brake_to_pass(inputs, future, lanes, path, home, actors, seen, own, lead, compact, speed, posted, seconds):
    """Prefer 3 m/s². Use at most 6, and certify a clear launch from the resulting stop."""
    from .pass_kinematics import within_launch_bound

    rows = torch.arange(len(future), device=path.device)
    spline = _spline(home)
    arc = spline[0]
    p, h = spline[-1], torch.cat((spline[3], spline[2][:, -1:]), dim=1)
    v = speed[:, None]
    # At each possible stop station, compute arrival after coasting at the
    # observed speed and braking at 3, or braking immediately if it is closer.
    rate = torch.maximum(torch.full_like(arc, 3.), v.square() / (2 * arc.clamp_min(.001)))
    arrival = arc / v + .5 * v / rate
    slots = own.any(0)
    boxes = actors[:, slots].float()
    facing = boxes[..., 2:4]
    norm = facing.norm(dim=-1, keepdim=True)
    axis = torch.where(norm > 1e-5, facing / norm.clamp_min(1e-5), boxes.new_tensor((1., 0.)))
    relative = boxes[:, None, :, :2] + boxes[:, None, :, 4:6] * arrival[..., None, None] - p[:, :, None]
    facing = (h[:, :, None] * axis[:, None]).sum(-1).abs()
    across = (_normal(h)[:, :, None] * axis[:, None]).sum(-1).abs()
    near_edge = ((relative * h[:, :, None]).sum(-1) - scene.EGO_HALF_LENGTH
                 - .5 * (boxes[:, None, :, 6] * facing + boxes[:, None, :, 7] * across))
    gap = near_edge.masked_fill(~own[:, None, slots], float("inf")).amin(-1)
    obstacle = actors[rows, lead]
    # Centred cars launch from 8 m, half-parked vans from 9 m and parked
    # compacts from 6 m on the measured fixture. Add half a metre, and
    # verify this particular launch with the full pass admission checks.
    start = torch.where(compact, 6.5, torch.where(obstacle[:, 6] > 5., 9.5, 8.5))
    desired = torch.where(obstacle[:, 8] > 0,
                          (start - scene.EGO_HALF_LENGTH - obstacle[:, 6] / 2).clamp_min(2.), 2.)
    reach = gap <= desired[:, None]
    end = reach.long().argmax(1).clamp_min(1)
    before, after = gap[rows, end - 1], gap[rows, end]
    fraction = ((before - desired) / (before - after).clamp_min(1e-5)).clamp(0., 1.)
    goal = torch.lerp(arc[rows, end - 1], arc[rows, end], fraction)
    shortest = speed.square() / 12.
    stop = torch.maximum(goal, shortest)
    brake = (speed.square() / (2 * stop.clamp_min(.001))).clamp(3., 6.)
    duration = speed / brake
    coast = (stop / speed - .5 * duration).clamp_min(0.)
    elapsed = coast + duration
    t = seconds[None].expand(len(speed), -1)
    braking = torch.minimum((t - coast[:, None]).clamp_min(0), duration[:, None])
    travel = v * torch.minimum(t, coast[:, None]) + braking * (v - .5 * brake[:, None] * braking)
    poses, yaw = _spline_pose(spline, travel)
    target = poses[:, 4:4 * scene.FUTURE_STEPS + 1:4]
    active = t <= torch.maximum(elapsed[:, None] + seconds[1], t.new_tensor(scene.FUTURE_DT * scene.FUTURE_STEPS))
    slots = seen.any(0)
    boxes, mask = actors[:, slots], seen[:, slots]
    clearance = box_separation(poses, yaw, seconds, boxes)
    contact = ((clearance <= .05) & mask[:, None] & active[:, :, None]).any((1, 2))
    impossible = (goal < shortest) & ((clearance <= 0.) & own[:, None, slots] & active[:, :, None]).any((1, 2))
    physical = (reach.any(1) & (elapsed <= seconds[-1]) & (stop < arc[:, -1]) & ~contact
                & within_launch_bound(target, speed) & _obeys_limit(target, speed, posted))
    # The curve parameter is arc length to spline accuracy. Bound the actual
    # Cartesian acceleration as well, including the first interval at ego yaw.
    dt = seconds[1]
    velocity = poses.diff(dim=1) / dt
    initial = torch.stack((speed, torch.zeros_like(speed)), dim=-1)
    physical &= ((velocity[:, 0] - initial).norm(dim=-1) <= 6.01 * dt / 2)
    physical &= (velocity.diff(dim=1).norm(dim=-1) <= 6.01 * dt).all(1)
    idx = rows[physical]
    if len(idx):
        along = losses.EGO_CELL_LENGTH * yaw[idx]
        probes = torch.stack((poses[idx] - along, poses[idx], poses[idx] + along), dim=-2)
        centres = losses.ego_circle_centres(target[idx, None])
        paved = _on_road(torch.cat((centres, probes[:, None]), dim=2), inputs, idx)
        dense = seconds[:4 * scene.FUTURE_STEPS + 1]
        chord_gaps = label_box_gaps(target[idx], dense, boxes[idx])
        ok = ((paved[:, scene.FUTURE_STEPS:] | ~active[idx]).all(1) & paved[:, :scene.FUTURE_STEPS].all(1)
              & ~((chord_gaps < .05) & mask[idx, None]).any((1, 2))
              & (losses.collision_penalty(centres, boxes[idx], mask[idx], pass_v2=True).amax((1, 2)) <= .005))
        physical[idx] = ok
    idx = rows[physical]
    if len(idx):
        stop_pose, stop_heading = _spline_pose(tuple(part[idx] for part in spline), stop[idx, None])
        staged = {key: value[idx] for key, value in dict(inputs, agents=actors, agent_mask=seen).items()}
        physical[idx] = _rest_pass(staged, future[idx], path[idx], stop_pose[:, 0], stop_heading[:, 0],
                                   elapsed[idx], lead[idx], lanes.fallback)
    return target, physical, impossible


def _draw(inputs, future, lanes, occupied, crawling, stand_off, ease, distance, kind, pace, park,
          blocker_index, cone_taper, requested_flank=None, *, cache, source_rows, source_count,
          stop_short=False, outcomes=None, continuation=None, target_mask=None):
    from .pass_kinematics import within_launch_bound
    from .train import PASS_ROOM, _ease_to, _obstacle_limit, _pass_coordinates, _pass_point

    n, device = len(future), future.device
    rows = torch.arange(n, device=device)
    if stop_short:
        room_failure = torch.zeros(n, dtype=torch.bool, device=device)
        short = torch.zeros_like(room_failure)
        impossible = torch.zeros_like(room_failure)
        emergency_pass = torch.zeros_like(room_failure)
        if outcomes is not None:
            outcomes.update(stop_short=short, stop_short_impossible=impossible, emergency_pass=emergency_pass)
    route = inputs["route"].float()
    path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    speed = inputs["ego"][:, 0].float().clamp_min(0.)
    def rand():
        return torch.rand(n, device=device)
    preferred = (2 * lanes.same_way.long() + lanes.usable.long()).masked_fill(~lanes.usable, -1).argmax(1)
    side = torch.where(preferred == 0, 1., -1.)
    # Detect who is actually in the ego's way. A recorded lead keeps its exact
    # dimensions, orientation and world-frame velocity throughout both candidate draws.
    if "actors" not in cache:
        at, lateral = _pass_coordinates(agents[..., :2], path)
        _, lane_heading = _curve(path, at)
        cache["actors"] = at, lateral, lane_heading
    else:
        at, lateral, lane_heading = (part[source_rows] for part in cache["actors"])
    original_offset = lateral
    velocity = agents[..., 4:6].float()
    forward = (velocity * lane_heading).sum(-1)
    cross = (velocity * _normal(lane_heading)).sum(-1)
    follows = (mask & (agents[..., 8] > 0) & (at < 0) & (at > -18.) & (lateral.abs() < 1.4)
               & ((forward - speed[:, None]).abs() < 1.5) & (cross.abs() < .5)).any(1) & (speed > 4.)
    facing = torch.nn.functional.normalize(agents[..., 2:4].float(), dim=-1)
    heading_cos = (facing * lane_heading).sum(-1).abs()
    heading_sin = (facing * _normal(lane_heading)).sum(-1).abs()
    half_across = (agents[..., 6] * heading_sin + agents[..., 7] * heading_cos) / 2
    small = (agents[..., 6:8].amax(-1) <= 1.35) & (agents[..., 9:11].amax(-1) == 0)
    valid = (mask & (agents[..., 6:8] > 0).all(-1) & torch.isfinite(agents[..., :8]).all(-1)
             & ((agents[..., 8] > 0) | small) & (forward >= -.3) & (forward <= 3.1) & (cross.abs() <= .5)
             & (at >= torch.where(small, 2.85, 5.)) & (at <= 45.)
             & (lateral.abs() < half_across + scene.EGO_HALF_WIDTH + torch.where(small, .36, .12)))
    forced = _arg(blocker_index, torch.full_like(rows, -1))
    nearest = at.masked_fill(~valid, float("inf")).argmin(1)
    lead = torch.where(forced >= 0, forced, nearest).clamp(0, mask.shape[1] - 1)
    existing = valid[rows, lead]
    donors = _DonorSlots(inputs)
    allowed = lanes.eligible & lanes.usable.any(1) & ((forced < 0) | ((forced == lead) & existing))
    free = donors.select(mask, allowed & ~existing)
    allowed &= existing | (free >= 0)
    vulnerable = mask & (agents[..., 9:11].amax(-1) > 0)
    if vulnerable.any():
        # A synthetic overtake must never commandeer a pedestrian/cyclist yield.
        # Check their CV track for an approach to the home lane during the label.
        t = torch.arange(0, 4.5, .5, device=device)
        selected = rows[vulnerable.any(1)]
        slots = vulnerable[selected].long().argsort(1, descending=True)[:, :int(vulnerable.sum(1).max())]
        tokens = agents[selected[:, None], slots].float()
        vru = tokens[:, :, None, :2] + t[None, None, :, None] * tokens[:, :, None, 4:6]
        places, sides = _pass_coordinates(vru.flatten(1, 2), path[selected])
        crossing = (places >= 0) & (places <= 40) & (sides.abs() < 2)
        allowed[selected] &= ~(vulnerable[selected[:, None], slots] & crossing.reshape(vru.shape[:-1]).any(-1)).any(1)
    lead = torch.where(existing, lead, free.clamp_min(0))
    retryable = allowed & ~existing
    if not allowed.any():
        flank = rand() < occupied if requested_flank is None else requested_flank
        return agents, mask, future, allowed, allowed, retryable, flank

    draw = rand()
    controlled_kind = kind is not None
    default_obstacle = all(value is None for value in (kind, distance, park, pace))
    kind = _arg(kind, torch.where(draw < .4, 0, torch.where(draw < .7, 1, 2)))
    length = torch.where(kind == 0, 4.6, torch.where(kind == 1, 5.5, .6))
    width = torch.where(kind == 0, 1.95, torch.where(kind == 1, 2.1, .6))
    # Retain the full 5–28 m support, with most synthetic leads placed where
    # there is steering room at the current speed and a visible four-second label.
    nearest_station = torch.where(kind == 2, 5. + .5 * speed, 8. + .75 * speed)
    reachable = (nearest_station + (4.5 + .7 * speed) * rand()).clamp_max(28.)
    distance = _arg(distance, torch.where(rand() < .2, 5. + 23. * rand(), reachable))
    if default_obstacle:
        meeting_time = 2.3 + .65 * rand()
    park = _arg(park, torch.where(kind == 1, 1. + .75 * rand(), torch.where(kind == 2, .8 * rand(), 0.)))
    taper = _arg(cone_taper, (rand() < .7) & (not controlled_kind))
    taper = taper & (kind == 2) & ~existing
    if default_obstacle:
        near_taper = taper & (speed <= .1) & (rand() < .45)
        distance = torch.where(near_taper, 3. + 4. * rand(), distance)
    # Town10's fixed taper traverses .45 lane widths on each side of centre.
    taper_offset = .45 * lanes.offsets[rows, preferred, 0].abs()
    park = torch.where(taper, taper_offset, park)
    length = torch.where(taper, .95, length)
    width = torch.where(taper, .95, width)
    pace = _arg(pace, torch.where((kind != 2) & (rand() < crawling), .4 + 1.8 * rand(), 0.))
    if default_obstacle:
        # Place the midpoint of a moving obstruction in the pull-out window.
        # A crawler advances before the ego draws alongside; a three-cone
        # taper's midpoint is 2.5 m beyond its first cone.
        limit = torch.where(inputs["ego"][:, 2] > 0, inputs["ego"][:, 1].float().clamp_min(0.), speed)
        travel_at_meeting = _profile(speed, torch.minimum(limit, speed), meeting_time[:, None])[:, 0]
        approach_distance = travel_at_meeting - pace * meeting_time - 2.5 * taper
        distance = torch.where(speed > 4., approach_distance.clamp(5., 40.), distance)
    # Include short parked city cars protruding partway into the ego footprint.
    # Bigger vehicles retain their actual dimensions and approach distances.
    short_parked = (default_obstacle & ~existing & (draw < .12) & (speed <= 1.5) & (pace == 0))
    if short_parked.any():
        length = torch.where(short_parked, 2.7 + .5 * rand(), length)
        width = torch.where(short_parked, 1.52 + .18 * rand(), width)
        park = torch.where(short_parked, 1.27 + .28 * rand(), park)
        distance = torch.where(short_parked, 5.8 + 2.4 * rand(), distance)
    point, heading = _curve(path, distance[:, None])
    heading = heading[:, 0]
    box = torch.zeros_like(agents[:, 0])
    box[:, :2] = point[:, 0] - (side * park)[:, None] * _normal(heading)
    box[:, 2:4], box[:, 4:6] = heading, pace[:, None] * heading
    box[:, 6], box[:, 7], box[:, 8] = length, width, (kind != 2).float()
    # Do not materialize a lead inside a genuine actor.
    zero = speed.new_zeros(1)
    placing = rows[allowed & ~existing & mask.any(1)]
    if len(placing):
        placement_gap = box_separation(box[placing, None, :2], heading[placing, None], zero, agents[placing],
                                       half_length=length[placing, None, None] / 2, half_width=width[placing, None, None] / 2)
        allowed[placing] &= ~((placement_gap[:, 0] < .2) & mask[placing]).any(1)
    _put(agents, mask, allowed & ~existing, lead, box)
    protected = mask & (torch.arange(mask.shape[1], device=device) == lead[:, None])
    for step in (1, 2):
        if not taper.any():
            break
        cone = box.clone()
        centre, tangent = _curve(path, (distance + 2.5 * step)[:, None])
        cone[:, :2] = centre[:, 0] + ((step - 1) * side * park)[:, None] * _normal(tangent[:, 0])
        cone[:, 2:4], cone[:, 4:6] = tangent[:, 0], 0.
        gap = box_separation(cone[:, None, :2], tangent, zero, agents, half_length=.475, half_width=.475)
        slot = donors.select(mask, allowed & taper, protected)
        allowed &= ~taper | ((slot >= 0) & ~((gap[:, 0] < .15) & mask).any(1))
        _put(agents, mask, allowed & taper, slot, cone)
        protected |= (allowed & taper)[:, None] & (torch.arange(mask.shape[1], device=device) == slot[:, None])
    lead_boxes = agents[rows, lead].float()
    distance = torch.where(existing, at[rows, lead], distance)
    lateral = torch.where(existing, lateral[rows, lead], -side * park)
    pace = torch.where(existing, forward[rows, lead].clamp_min(0), pace)
    length, width = lead_boxes[:, 6], lead_boxes[:, 7]
    # For an angled parked box the swept projection along the road can exceed its width.
    half_across = torch.where(existing, half_across[rows, lead], width / 2)
    half_along = torch.where(existing, (length * heading_cos[rows, lead] + width * heading_sin[rows, lead]) / 2, length / 2)
    lead_axis = torch.where(existing[:, None], lane_heading[rows, lead], heading)
    compact = (lead_boxes[:, 8] > 0) & (length <= 3.2) & (width <= 1.71) & (lateral.abs() >= .75)
    van = (half_across >= .8) & (lateral.abs() >= .75) & ~compact
    lead_mask = mask & (torch.arange(mask.shape[1], device=device) == lead[:, None])
    # A recorded or designed taper is one obstruction. Wait validity must
    # depend on traffic in the passing corridor, never on a second cone.
    cone_station, cone_side = at.clone(), original_offset.clone()
    is_cone = (agents[..., 6:8].amax(-1) <= 1.35) & (agents[..., 8:11].amax(-1) == 0)
    is_cone &= mask & (agents[..., 4:6].float().norm(dim=-1) < .1)
    added = is_cone & protected & ~existing[:, None]
    if added.any():
        selected = rows[added.any(1)]
        slots = added[selected].long().argsort(1, descending=True)[:, :int(added.sum(1).max())]
        xy = agents[selected[:, None], slots, :2]
        station, offset = _pass_coordinates(xy, path[selected])
        cone_station[selected[:, None], slots], cone_side[selected[:, None], slots] = station, offset
    group = (is_cone & is_cone[rows, lead, None] & (cone_station >= distance[:, None] - 1.)
             & (cone_station <= distance[:, None] + 8.) & (cone_side.abs() <= 2.))
    lead_mask |= group
    if target_mask is not None:
        target_mask[source_rows] = lead_mask
    last_cone = (cone_station + agents[..., 6] / 2).masked_fill(~group, -float("inf")).amax(1)
    posted = torch.where(inputs["ego"][:, 2] > 0, inputs["ego"][:, 1].float(), float("inf"))
    allowed &= posted > .5
    cruise = torch.minimum(posted, torch.maximum(speed, torch.maximum(5.4 * torch.ones_like(pace), pace + 3.5)))
    # Continue checking until the rear has returned to the original lane. A car
    # can be outside today's four-second labels and still arrive before re-entry.
    dt = scene.FUTURE_DT / 4
    seconds = torch.arange(0, 14. + dt / 2, dt, device=device)
    training_steps = torch.arange(4, 4 * scene.FUTURE_STEPS + 1, 4, device=device)
    grid = torch.arange(0, 64.25, .25, device=device).expand(n, -1)
    if "road" not in cache:
        point, direction = _road_curve(path, grid, speed)
        cache["road"] = point, direction
    else:
        point, direction = (part[source_rows] for part in cache["road"])
    age = _arrival(speed, cruise, grid)
    relative = grid - pace[:, None] * age
    lane_spacing = lanes.stations[1] - lanes.stations[0]
    # Broad entries for speed, a bounded steering radius for short gaps. Close
    # entries finish after the nose reaches the lead and are accepted only when
    # the actual oriented boxes do clear. No lateral teleport at t=0.
    rolling = speed > 0.
    width = lanes.offsets[rows, preferred, 0].abs()
    # A curved road already consumes part of the lateral acceleration budget.
    # Reserve some turn authority for it while sizing the nominal pull-out;
    # the interval certificate below accounts for the entire combined curve.
    curvature = direction.diff(dim=1).norm(dim=-1) / .25
    on_approach = grid[:, :-1] <= distance[:, None]
    bend_load = curvature.masked_fill(~on_approach, 0.).amax(1) * speed.square()
    # Initially the outward steering and the mapped turn may point in the
    # same direction. Reserve the normal acceleration already in use there
    # at an ordinary braking pace; the symmetric return can be timed later.
    signed_turn = (direction.diff(dim=1) * _normal(direction[:, :-1])).sum(-1) / .25
    braking_speed2 = (speed[:, None].square() - 5. * grid[:, :-1]).clamp_min(0.)
    entry_load = (side[:, None] * signed_turn * braking_speed2).masked_fill(~on_approach, 0.).amax(1)
    nominal = torch.minimum(1.65 - (.25 * bend_load).clamp_max(.55), 2.05 - entry_load).clamp_min(1.)
    duration = (4.57 * width / nominal).sqrt()
    # Allow an ordinary deceleration on a short approach. On a long approach
    # the driver can take the full lane-change duration at the observed speed.
    approach = (torch.maximum(speed, torch.minimum(cruise, torch.full_like(cruise, 5.4))) - pace).clamp_min(1.)
    comfortable = (duration * approach).clamp_min(12.)
    entry_end = distance - half_along - 1.
    # The ego can finish centring in the neighbour while alongside the lead.
    # Requiring the entire lateral displacement before reaching its near end
    # unnecessarily concentrates curvature on short approaches. The swept
    # boxes below determine whether its front corner actually clears.
    margin = torch.where(van, PASS_ROOM, torch.where(compact, .5, .45))
    need = (scene.EGO_HALF_WIDTH + half_across + margin + side * lateral).clamp_min(0.)
    shift_width = torch.where(van & (distance > 14 + .5 * speed),
                              torch.minimum(width, (need + .18).clamp_min(1.5)), width)
    phases = torch.linspace(0., 1., 33, device=device)
    phase = torch.searchsorted(_lane_change(phases), (need / shift_width).clamp(0., 1.)).clamp(1, 32)
    crossing_time = duration * phases[phase]
    contact_run = (distance - half_along - scene.EGO_HALF_LENGTH - .2).clamp_min(0.)
    decel = (2 * (approach * crossing_time - contact_run) / crossing_time.square()).clamp(.001, 2.5)
    floor = torch.minimum(approach, torch.full_like(speed, 3.2))
    brake_time = torch.minimum((approach - floor) / decel, duration)
    brake_end = approach - decel * brake_time
    brake_run = .5 * (approach + brake_end) * brake_time
    out_length = torch.where(rolling, brake_run + (duration - brake_time) * brake_end, 9.)
    begin = (entry_end - out_length).clamp_min(0)
    entry = _smooth((relative - begin[:, None]) / out_length[:, None])
    run = (relative - begin[:, None]).clamp_min(0)
    braking_run = torch.minimum(run, brake_run[:, None])
    v = (approach[:, None].square() - 2 * decel[:, None] * braking_run).clamp_min(0).sqrt()
    elapsed = 2 * braking_run / (v + approach[:, None]) + (run - braking_run) / brake_end[:, None]
    f = elapsed / duration[:, None]
    entry = torch.where(rolling[:, None], _lane_change(f), entry)
    leave = torch.maximum(distance + half_along, last_cone) + scene.EGO_HALF_LENGTH + 1.5
    return_length = (9. + .45 * speed).clamp(10.5, 21.)
    # A matched-speed follower may catch a needlessly sharp, slow return.
    # Use measured room for a longer merge before testing both moving boxes.
    # A bend can shorten the route's measured arc below its nominal 60 m.
    # Choose a span the map can certify before budgeting the return distance.
    observed = path.diff(dim=1).norm(dim=-1).sum(1)
    max_span = torch.zeros_like(speed) + lanes.stations[-1]
    for span in _RETURN_SPANS:
        max_span = torch.where(observed >= span, span, max_span)
    room = relative.masked_fill(grid > max_span[:, None], -float("inf")).amax(1) - leave - .5
    stop_station = lanes.green_at - scene.EGO_HALF_LENGTH - 1.
    room = torch.minimum(room, relative.masked_fill(grid > stop_station[:, None], -float("inf")).amax(1) - leave)
    # When borrowing an opposing lane, limit exposure once the lead clears.
    # Time the shorter return using the same steering and braking envelope.
    desired = torch.where(lanes.same_way[rows, preferred], duration * brake_end, return_length)
    desired = torch.where(follows, torch.maximum(desired, comfortable), desired)
    moving_return = torch.minimum(desired, room).clamp_min(10.5)
    return_length = torch.where(speed > 4, moving_return, return_length)
    f = ((relative - leave[:, None]) / return_length[:, None]).clamp(0, 1)
    returning = 1 - torch.where((speed > 4)[:, None], _lane_change(f), _smooth(f))
    blend = entry * returning
    merged = relative >= (leave + return_length)[:, None]
    end_index = merged.long().argmax(1)
    end_station = grid[rows, end_index]
    measured, coverage = _extend_lanes(inputs, future, lanes, end_station, allowed & merged.any(1),
                                       cache, source_rows, source_count)
    coord = ((grid - lanes.stations[0]) / lane_spacing).clamp(0, measured.shape[-1] - 1)
    lower = coord.long().clamp_max(measured.shape[-1] - 2)
    fraction = coord - lower
    # A synthetic flank actor is placed at an actual time on the best lane.
    # Validation below decides whether the alternative side still works.
    if requested_flank is None:
        requested_flank = rand() < occupied
    inject = allowed & requested_flank
    if inject.any():
        conflict_slot = donors.select(mask, inject, protected | lead_mask)
        inject = allowed & (conflict_slot >= 0) & requested_flank
        contact_at = torch.maximum(distance, begin + out_length * .85)
        t_hit = _arrival(speed, cruise, contact_at[:, None])[:, 0]
        contact_at = contact_at + pace * t_hit
        t_hit = _arrival(speed, cruise, contact_at[:, None])[:, 0]
        meet, tangent = _curve(path, contact_at[:, None])
        tangent = tangent[:, 0]
        offsets = measured[rows, preferred]
        meet_index = (contact_at / lane_spacing).round().long().clamp(0, offsets.shape[1] - 1)
        flank_offset = offsets[rows, meet_index]
        flank_velocity = torch.where(lanes.same_way[rows, preferred], .4 + rand(), -6. - 3. * rand())
        start_station = contact_at - flank_velocity * t_hit
        start_point, start_heading = _curve(path, start_station[:, None])
        start_index = (start_station / lane_spacing).round().long().clamp(0, offsets.shape[1] - 1)
        start_point = start_point[:, 0] + offsets[rows, start_index, None] * _normal(start_heading[:, 0])
        destination = meet[:, 0] + flank_offset[:, None] * _normal(tangent)
        flank = torch.zeros_like(box)
        flank[:, :2] = start_point
        flank[:, 4:6] = (destination - start_point) / t_hit[:, None].clamp_min(.1)
        flank[:, 2:4] = torch.nn.functional.normalize(flank[:, 4:6].float(), dim=-1)
        flank[:, 6], flank[:, 7], flank[:, 8] = 4.6, 2., 1.
        flank_gap = box_separation(flank[:, None, :2], flank[:, None, 2:4], zero, agents,
                                   half_length=2.3, half_width=1.)
        inject &= ~((flank_gap[:, 0] < .2) & mask).any(1) & (flank[:, :2].norm(dim=-1) <= scene.AGENT_RANGE)
        course = flank[:, 2:4].float() * flank_velocity.sign()[:, None]
        inject &= (course * start_heading[:, 0]).sum(-1) >= math.cos(math.radians(18))
        # A constant-velocity chord on a bend can cut across the verge. Verify its
        # observed pose and its approach to the conflict before using it as traffic.
        ratio = torch.linspace(0., 1., 9, device=device)[None, :, None]
        flank_path = start_point[:, None] * (1 - ratio) + destination[:, None] * ratio
        along = losses.EGO_CELL_LENGTH * flank[:, None, 2:4].float()
        footprint = torch.stack((flank_path - along, flank_path, flank_path + along), dim=-2)
        if inject.any():
            inject[inject.clone()] &= _on_road(footprint[inject, None], inputs, inject).all(1)
        _put(agents, mask, inject, conflict_slot, flank)

    passed = torch.zeros_like(allowed)
    conflicted = torch.zeros_like(allowed)
    result = future.clone()
    for attempt in range(4 if stop_short else 2):
        emergency = attempt >= 2
        if attempt == 2:
            ix = rows[allowed & room_failure & ~passed & ~conflicted & (speed > 0.)]
            if not len(ix):
                break
            staged = {key: value[ix] for key, value in inputs.items()}
            target, ok, cannot_stop = _brake_to_pass(staged, future[ix], lanes.select(ix), path[ix], point[ix],
                                                      agents[ix], mask[ix], lead_mask[ix], lead[ix], compact[ix],
                                                      speed[ix], posted[ix], seconds)
            result[ix[ok]] = target[ok].to(result.dtype)
            short[ix], impossible[ix] = ok, cannot_stop
        lane = preferred if attempt % 2 == 0 else 1 - preferred
        possible = allowed & lanes.usable[rows, lane] & ~passed
        if emergency:
            possible &= room_failure & ~short & ~conflicted & (speed > 0.)
        if not possible.any():
            continue
        side_offsets = measured[rows, lane]
        offset = side_offsets.gather(1, lower) * (1 - fraction) + side_offsets.gather(1, lower + 1) * fraction
        sign = torch.where(lane == 0, 1., -1.)
        needed = scene.EGO_HALF_WIDTH + half_across + PASS_ROOM + .18 + sign * lateral
        # Full lane changes for centred vehicles. A half-parked van needs only
        # enough of its neighbor to give the physical box its requested margin.
        partial = van & (distance > 14 + .5 * speed)
        shift = torch.where(partial[:, None], sign[:, None] * torch.minimum(needed.clamp_min(1.5)[:, None], offset.abs()),
                            offset) * blend
        tight = (speed <= 1.5) & (distance <= 11) & (pace <= .5)
        radius = torch.where(group.sum(1) >= 3, 5.15, 4.8)[:, None]
        shift = torch.where(tight[:, None], sign[:, None] * _tight_entry(relative, offset.abs(), radius) * returning, shift)
        permitted = lanes.same_way[rows, lane].clone()
        opposing = rows[possible & ~permitted]
        if len(opposing):
            # A modest bend is usable if the straight sight chord remains on
            # the measured opposing lane. Packed centrelines cannot establish
            # visibility around a corner or through roadside occluders.
            sight_end = torch.maximum(end_station[opposing], lanes.stations[-1])
            until_return = grid[opposing] <= sight_end[:, None]
            # Use the original surveyed road for visibility, independently
            # of the curve fitted for the travelling vehicle.
            road, axis = _pass_point(path[opposing], grid[opposing])
            heading_cosine = torch.minimum((axis * axis[:, :1]).sum(-1), axis[..., 0])
            bent = ((heading_cosine < math.cos(math.radians(12))) & until_return).any(1)
            neighbour = road + offset[opposing, :, None] * _normal(axis)
            chord = neighbour[torch.arange(len(opposing), device=device), (sight_end * 4).long()] - neighbour[:, 0]
            sight_normal = _normal(torch.nn.functional.normalize(chord, dim=-1))
            deviation = ((neighbour - neighbour[:, :1]) * sight_normal[:, None]).sum(-1).abs()
            visible_chord = ~((deviation > losses.LANE_HALF_WIDTH - .5) & until_return).any(1)
            permitted[opposing] = ~bent & visible_chord
        possible &= (permitted & merged.any(1) & (end_station <= coverage[rows, lane])
                     & (end_station + scene.EGO_HALF_LENGTH < lanes.green_at))
        ix = rows[possible]
        if not len(ix):
            continue
        line = point[ix] + shift[ix, :, None] * _normal(direction[ix])
        spline = _spline(line)
        arc = spline[0]
        if emergency:
            travel, poses, yaw, can_steer = _curve_travel(line, speed[ix], cruise[ix], seconds,
                                                          spline=spline, emergency=True)
        else:
            travel, poses, yaw, can_steer = _curve_travel(line, speed[ix], cruise[ix], seconds, spline=spline)
        end_arc = arc.gather(1, end_index[ix, None])
        rear_return = end_arc + scene.EGO_HALF_LENGTH
        active = (travel <= rear_return) | (seconds <= scene.FUTURE_DT * scene.FUTURE_STEPS)
        # Include the first dense sample after the rear clears, as well as the
        # complete four-second label. Require actual arrival inside the horizon.
        active[:, 1:] |= (travel[:, :-1] < rear_return)
        if stop_short and not emergency and (~can_steer).any():
            bad = ~can_steer
            before = ix[bad]
            others = mask[before] & ~lead_mask[before]
            slots = others.any(0)
            clear = torch.ones_like(before, dtype=torch.bool)
            if slots.any():
                gaps = box_separation(poses[bad], yaw[bad], seconds, agents[before][:, slots])
                clear &= ~((gaps < .45) & others[:, None, slots] & active[bad, :, None]).any((1, 2))
            room_failure[before] |= clear
        returned = (travel >= end_arc).long().argmax(1)
        lead_at_return = lead_boxes[ix, :2] + seconds[returned, None] * lead_boxes[ix, 4:6]
        position = poses[torch.arange(len(ix), device=device), returned]
        ahead = ((position - lead_at_return) * direction[ix, end_index[ix]]).sum(-1)
        path_target = poses[:, training_steps]
        finish = (can_steer & (travel[:, -1] >= rear_return[:, 0]) & (travel[:, training_steps[-1]] <= arc[:, -1])
                  & (ahead > scene.EGO_HALF_LENGTH + half_along[ix]) & within_launch_bound(path_target, speed[ix])
                  & _obeys_limit(path_target, speed[ix], posted[ix]))
        _, off = _pass_coordinates(path_target, path[ix])
        finish &= off.abs().amax(1) >= .65
        if not finish.any():
            continue
        # Only reachable candidates need the dense actor and footprint checks.
        ix = ix[finish]
        poses, yaw, active, path_target = poses[finish], yaw[finish], active[finish], path_target[finish]
        spline = tuple(part[finish] for part in spline)
        slots = mask[ix].any(0)
        boxes = agents[ix][:, slots]
        own = lead_mask[ix][:, slots]
        others = mask[ix][:, slots] & ~own
        separation = box_separation(poses, yaw, seconds, boxes)
        own_gap = separation.masked_fill(~own[:, None], float("inf")).amin(-1)
        # Some pulled-up egos already have less than the nominal .2m gap to
        # one cone. Protect that cone continuously on the spatial spline.
        cones = group[ix][:, slots]
        near_cone = cones & (separation[:, 0] > .05) & (separation[:, 0] < .20) & (speed[ix, None] <= .1)
        nominal = own & ~near_cone
        minimum = torch.where(van[ix], PASS_ROOM, torch.where(compact[ix], .5, .20))
        nominal_gap = separation.masked_fill(~nominal[:, None], float("inf")).amin(-1)
        safe = ((~active) | ((own_gap >= .05) & (nominal_gap >= minimum[:, None]))).all(1)
        lead_centre = lead_boxes[ix, None, :2] + seconds[None, :, None] * lead_boxes[ix, None, 4:6]
        along_lead = ((poses - lead_centre) * lead_axis[ix, None]).sum(-1)
        abreast = along_lead.abs() <= half_along[ix, None] * .7
        safe &= ~((own_gap < PASS_ROOM) & compact[ix, None] & abreast & active).any(1)
        traffic = ((separation < .45) & others[:, None]).any(-1) & active
        blocked = traffic.any(1)
        coarse_gap = label_box_gaps(path_target, seconds[:4 * scene.FUTURE_STEPS + 1], boxes)
        coarse_lead = coarse_gap.masked_fill(~nominal[:, None], float("inf")).amin(-1)
        safe &= (coarse_lead >= torch.where(van[ix], PASS_ROOM, torch.where(compact[ix], .5, .15))[:, None]).all(1)
        safe &= ~((coarse_gap < .05) & near_cone[:, None]).any((1, 2))
        close_taper = safe & (speed[ix] == 0) & (distance[ix] < 9.) & (cones.sum(1) >= 2)
        if close_taper.any():
            close_spline = tuple(part[close_taper] for part in spline)
            safe[close_taper] &= _static_taper_clear(close_spline, end_index[ix[close_taper]],
                                                     boxes[close_taper], cones[close_taper])
        # Only conflicts in the actual borrowed lane justify a wait.
        beside = torch.zeros_like(safe)
        check = safe & blocked
        if check.any():
            _, off = _pass_coordinates(poses[check], path[ix[check]])
            beside[check] = (traffic[check] & (sign[ix[check], None] * off > .7)).any(1)
        # A requested flank actor can fail placement on the measured road.
        # Only the actors actually present can obstruct this trajectory.
        clear = ~blocked & ~((coarse_gap < .2) & others[:, None]).any((1, 2))
        if stop_short and not emergency:
            room_failure[ix] |= ~safe & clear
        centres = losses.ego_circle_centres(path_target[:, None])
        check = clear & safe & others.any(1)
        if check.any():
            clear[check] &= losses.collision_penalty(centres[check], boxes[check], others[check],
                                                     pass_v2=True).amax((1, 2)) <= .005
        check = safe & (clear | beside)
        if not check.any():
            continue
        # Use the same collision loss on coarse labels as the training path.
        own_slots = own[check].any(0)
        safe[check] &= losses.collision_penalty(centres[check], boxes[check][:, own_slots], own[check][:, own_slots],
                                                pass_v2=True).amax((1, 2)) <= .005
        if stop_short and not emergency:
            room_failure[ix] |= check & clear & ~safe
        check &= safe
        if not check.any():
            continue
        # At spline knots the pose and heading are the stored vertex and
        # tangent. Certify all nine footprint probes every metre to return,
        # plus the eight training poses with their own chord headings.
        selected = ix[check]
        last = int(end_index[selected].max()) + 1
        samples = spline[-1][check, :last:4]
        vertex = torch.cat((spline[3][check], spline[2][check, -1:]), dim=1)
        along = losses.EGO_CELL_LENGTH * vertex[:, :last:4]
        footprint = torch.stack((samples - along, samples, samples + along), dim=-2)
        both = torch.cat((centres[check], footprint[:, None]), dim=2)
        paved = _on_road(both, inputs, selected)
        until_return = grid[selected, :last:4] <= end_station[selected, None]
        road_ok = paved[:, :scene.FUTURE_STEPS].all(1) & (paved[:, scene.FUTURE_STEPS:] | ~until_return).all(1)
        safe[check] &= road_ok
        take = clear & safe
        result[ix[take]] = path_target[take].to(future.dtype)
        passed[ix[take]] = True
        if emergency:
            emergency_pass[ix[take]] = True
            impossible[ix[take]] = False
        if continuation is not None and take.any():
            continuation(source_rows[ix[take]], poses[take], yaw[take], travel[finish][take],
                         spline[0][take, -1], end_arc[finish][take, 0], lead[ix[take]])
        if not emergency:
            conflicted[ix[beside & safe]] = True

    waiting = allowed & conflicted & ~passed & (lanes.green_at > lanes.stations[-1] + 5.)
    if not waiting.any():
        return agents, mask, result, passed, waiting, retryable, requested_flank
    ix = rows[waiting]
    times = seconds[training_steps]
    limit = _obstacle_limit(distance[ix], half_along[ix], pace[ix], stand_off, times)
    hold_station = _ease_to(_profile(speed[ix], cruise[ix], times[None]), speed[ix], limit, max(ease, 2.))
    hold, _ = _curve(path[ix], hold_station)
    centres = losses.ego_circle_centres(hold[:, None])
    slots = mask[ix].any(0)
    boxes, seen = agents[ix][:, slots], mask[ix][:, slots]
    hold_ok = (_on_road(centres, inputs, ix).all(1)
               & (losses.collision_penalty(centres, boxes, seen, pass_v2=True).amax((1, 2)) <= .005)
               & within_launch_bound(hold, speed[ix]) & _obeys_limit(hold, speed[ix], posted[ix]))
    gap = label_box_gaps(hold, seconds[:4 * len(times) + 1], boxes)
    hold_ok &= ~((gap < .05) & seen[:, None]).any((1, 2))
    waiting[ix] = hold_ok
    result[ix[hold_ok]] = hold[hold_ok].to(future.dtype)
    return agents, mask, result, passed, waiting, retryable, requested_flank


@torch.no_grad()
def design(inputs, future, share, occupied=.3, crawling=.3, *, lanes=None, stand_off=3., ease=0.,
           available=None, distance=None, kind=None, pace=None, park=None, blocker_index=None, cone_taper=None,
           stop_short=False, outcomes=None, continuation=None, target_mask=None):
    """Return inputs, future, passing and waiting masks. Claim only successful rows.

    Reuse the nearest slow on-route vehicle/cone, or specify blocker_index. -1
    selects automatically. For made-up obstacles, optional scalar or per-row
    distance, kind (0 car, 1 van, 2 cone), pace and park (offset away from the
    preferred passing side) support matched counterfactuals. Set cone_taper to
    request three cones across the lane. Rejected rows
    retain every recorded tensor. Full rows may donate distant non-conflicting actors.
    With stop_short, outcomes records stop_short, stop_short_impossible and
    emergency_pass (a subset of passing). Accepted stops consume available rows.
    An optional output mask identifies the actual lead and every member of its taper on accepted rows.
    """
    from .pass_lanes import find_lanes

    n, device = len(future), future.device
    wanted = min(n, max(0, round(n * share)))
    passing = torch.zeros(n, device=device, dtype=torch.bool)
    waiting = torch.zeros_like(passing)
    if target_mask is not None:
        target_mask.zero_()
    if stop_short:
        stopped, impossible, emergency_pass = (torch.zeros_like(passing) for _ in range(3))
        if outcomes is not None:
            outcomes.update(stop_short=stopped, stop_short_impossible=impossible, emergency_pass=emergency_pass)
    if wanted == 0:
        return inputs, future, passing, waiting
    lanes = find_lanes(inputs, future) if lanes is None else lanes
    eligible = lanes.eligible & lanes.usable.any(1)
    if available is not None:
        eligible &= available
    indices = torch.rand(n, device=device).masked_fill(~eligible, -1.).topk(wanted).indices
    indices = indices[eligible[indices]]
    agents, mask, target = inputs["agents"].clone(), inputs["agent_mask"].clone(), future.clone()
    for ix in indices.split(64):
        if ix.numel() == 0:
            continue
        selected = {k: v[ix] for k, v in inputs.items()}
        kept_lanes = selected["lane_mask"].any(0)
        selected["lanes"] = selected["lanes"][:, kept_lanes]
        selected["lane_mask"] = selected["lane_mask"][:, kept_lanes]
        corridor = lanes.select(ix)
        cache = {}
        source_rows = torch.arange(len(ix), device=device)
        args = [x[ix] if torch.is_tensor(x) and x.ndim else x
                for x in (distance, kind, pace, park, blocker_index, cone_taper)]
        run = {}
        if target_mask is not None:
            run["target_mask"] = torch.zeros_like(selected["agent_mask"])
        if stop_short:
            run.update(stop_short=True, outcomes={})
        if continuation is not None:
            def record(local, *trajectory):
                continuation(ix[local], *trajectory)
            run["continuation"] = record
        actors, seen, labels, go, wait, synthetic, flank = _draw(
            selected, future[ix], corridor, occupied, crawling, stand_off, ease, *args,
            cache=cache, source_rows=source_rows, source_count=len(ix), **run)
        # An impossible invented placement need not waste a training row.
        # Try once more on the *original* scene with the same traffic intent.
        # An observed lead or an explicitly requested geometry never moves.
        retry = synthetic & ~(go | wait)
        if stop_short:
            short = run["outcomes"]["stop_short"]
            missed = run["outcomes"]["stop_short_impossible"]
            escaped = run["outcomes"]["emergency_pass"]
            retry &= ~(short | missed)
        if all(arg is None for arg in args) and retry.any():
            original = {key: value[retry] for key, value in selected.items()}
            second = _draw(original, future[ix[retry]], corridor.select(retry), occupied, crawling,
                           stand_off, ease, *args, requested_flank=flank[retry], cache=cache,
                           source_rows=source_rows[retry], source_count=len(ix), **run)
            actors[retry], seen[retry], labels[retry], go[retry], wait[retry] = second[:5]
            if stop_short:
                short[retry], missed[retry] = run["outcomes"]["stop_short"], run["outcomes"]["stop_short_impossible"]
                escaped[retry] = run["outcomes"]["emergency_pass"]
        made = go | wait
        if stop_short:
            stopped[ix], impossible[ix], emergency_pass[ix] = short, missed, escaped
            made |= short
        agents[ix[made]], mask[ix[made]], target[ix[made]] = actors[made], seen[made], labels[made]
        if target_mask is not None:
            target_mask[ix[made]] = run["target_mask"][made]
        passing[ix], waiting[ix] = go, wait
    if available is not None:
        available.logical_and_(~(passing | waiting))
        if stop_short:
            available.logical_and_(~stopped)
    return dict(inputs, agents=agents, agent_mask=mask), target, passing, waiting

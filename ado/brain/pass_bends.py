"""Bend a measured same-direction passing corridor in the ego's metric frame."""
import math

import torch

from . import pass_lanes, scene


def _left(vector):
    return torch.stack((-vector[..., 1], vector[..., 0]), dim=-1)


def _turn(route):
    """Heading excursion over the probe's first 40 metres, ignoring the ego-to-route connector."""
    from .train import _along

    path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
    stations = torch.arange(41, device=route.device, dtype=route.dtype).expand(len(route), -1)
    _, heading = _along(path, stations)
    initial = torch.nn.functional.normalize(route[:, 1] - route[:, 0], dim=-1)
    heading[:, :3] = initial[:, None]
    delta = torch.atan2((_left(heading[:, :-1]) * heading[:, 1:]).sum(-1),
                        (heading[:, :-1] * heading[:, 1:]).sum(-1))
    yaw = torch.nn.functional.pad(delta.cumsum(1), (1, 0))
    return yaw.amax(1) - yaw.amin(1), initial


def _warp(points, forward, angle, *, vectors=()):
    """Map points and their local tangent vectors using the same analytic Jacobian.

    A quintic blend rotates the centreline tangent from +x to its final
    direction over 38 metres. Its integral gives the centreline. Within six
    metres of it, map lateral offsets along its exact unit normal. Farther
    out, smoothly limit this normal displacement while extending the rest
    along the original lateral axis. This keeps even distant map points on
    a one-to-one chart without folding the inside of the turn.
    """
    shape = (len(points),) + (1,) * (points.ndim - 2)
    axis = forward.reshape(*shape, 2)
    left = _left(axis)
    x, y = (points * axis).sum(-1), (points * left).sum(-1)
    angle = angle.reshape(shape)
    length = 38.
    t = (x / length).clamp(0., 1.)
    blend = t ** 3 * (10. + t * (-15. + 6. * t))
    integral = length * t ** 4 * (2.5 + t * (-3. + t)) + (x - length).clamp_min(0.)
    dx, dy = angle.cos() - 1., angle.sin()
    tx, ty = 1. + dx * blend, dy * blend
    speed = (tx.square() + ty.square()).sqrt()
    tangent = (tx[..., None] * axis + ty[..., None] * left) / speed[..., None]
    normal = _left(tangent)
    tail = ((y.abs() - 6.).clamp_min(0.) / 8.).tanh()
    offset = torch.where(y.abs() <= 6., y, y.sign() * (6. + 8. * tail))
    centre = (x + dx * integral)[..., None] * axis + (dy * integral)[..., None] * left
    result = centre + offset[..., None] * normal + (y - offset)[..., None] * left
    if not vectors:
        return result, []

    # dF/dx is a positive multiple of the tangent. For |angle| <= 42 degrees,
    # speed >= cos(21 degrees) and |offset*dtheta/dx| < .54. dF/dy is between
    # the two unit normals. Hence det(J)>0 and F_x is strictly increasing in x.
    # At fixed output x, output y is strictly increasing and unbounded both ways.
    slope = 30. / length * t.square() * (1. - t).square()
    yaw_rate = dy * slope / speed.square()
    column_x = (speed - offset * yaw_rate)[..., None] * tangent
    column_y = (1. - tail.square())[..., None] * normal + tail.square()[..., None] * left
    pushed = [(v * axis).sum(-1, keepdim=True) * column_x + (v * left).sum(-1, keepdim=True) * column_y
              for v in vectors]
    return result, pushed


def _feasible(ego, future):
    dt = scene.FUTURE_DT
    first = future[:, 0]
    velocity = torch.nn.functional.pad(future, (0, 0, 1, 0)).diff(dim=1) / dt
    initial = torch.stack((ego[:, 0], torch.zeros_like(ego[:, 0])), dim=-1)
    launch = 2. * (velocity[:, 0] - initial).norm(dim=-1) / dt
    later = velocity.diff(dim=1).norm(dim=-1).amax(1) / dt
    return ((launch <= 4.) & (later <= 4.) & ((ego[:, 0] > 0.) | (first.norm(dim=-1) <= .21)))


def _bend_rows(inputs, future, rows, strict=None, *, span=pass_lanes.SPAN):
    """Warp selected rows and return only those that retain a strictly certified side."""
    turn, forward = _turn(inputs["route"][rows].float())
    straight = turn <= math.radians(6.)
    rows, forward = rows[straight], forward[straight]
    if not len(rows):
        return None
    if strict is None:
        selected = {name: value[rows] for name, value in inputs.items()}
        source = pass_lanes.find_lanes(selected, future[rows], span=span).same_way
    else:
        source = strict.same_way[rows]
    keep = source.any(1)
    rows, forward, source = rows[keep], forward[keep], source[keep]
    if not len(rows):
        return None

    draw = torch.rand(len(rows), device=future.device)
    magnitude = torch.deg2rad(25. + 17. * (2. * draw - 1.).abs())
    angle = torch.where(draw < .5, -magnitude, magnitude)
    route = _warp(inputs["route"][rows].float(), forward, angle)[0].to(inputs["route"].dtype)
    target = _warp(future[rows].float(), forward, angle)[0].to(future.dtype)
    turn, _ = _turn(route.float())
    keep = ((turn >= math.radians(20.)) & (turn <= math.radians(45.))
            & _feasible(inputs["ego"][rows].float(), target.float()))
    rows, source, target = rows[keep], source[keep], target[keep]
    if not len(rows):
        return None
    route, forward, angle = route[keep], forward[keep], angle[keep]

    selected = {name: value[rows] for name, value in inputs.items()}
    lanes = _warp(selected["lanes"].float(), forward, angle)[0].to(selected["lanes"].dtype)
    lanes = torch.where(selected["lane_mask"][..., None, None], lanes, selected["lanes"])
    agents = selected["agents"].clone()
    token = agents.float()
    position, (heading, velocity) = _warp(token[..., :2], forward, angle,
                                           vectors=(token[..., 2:4], token[..., 4:6]))
    motion = torch.cat((position, torch.nn.functional.normalize(heading, dim=-1), velocity), dim=-1)
    agents[..., :6] = torch.where(selected["agent_mask"][..., None], motion.to(agents.dtype), agents[..., :6])
    controls = selected["controls"].clone()
    position = _warp(controls[..., :2].float(), forward, angle)[0].to(controls.dtype)
    controls[..., :2] = torch.where(selected["control_mask"][..., None], position, controls[..., :2])
    proposed = dict(selected, route=route, lanes=lanes, agents=agents, controls=controls)
    # Re-certify the same side using the precision and sampling the model will see.
    corridors = pass_lanes.find_lanes(proposed, target, span=span)
    keep = (source & corridors.same_way).any(1)
    if not keep.any():
        return None
    return rows[keep], {name: value[keep] for name, value in proposed.items()}, target[keep], corridors.select(keep)


def _commit(inputs, future, rows, proposed, target):
    warped = torch.zeros(len(future), device=future.device, dtype=torch.bool)
    warped[rows] = True
    out = dict(inputs)
    for name in ("route", "lanes", "agents", "controls"):
        out[name] = inputs[name].index_copy(0, rows, proposed[name])
    return out, future.index_copy(0, rows, target), warped


def bend_scenes(inputs, future, share, *, available=None):
    """Return proposed scenes, logged futures and a mask. The caller commits successful pass designs."""
    warped = torch.zeros(len(future), device=future.device, dtype=torch.bool)
    if share <= 0. or not len(future):
        return inputs, future, warped
    draw = torch.rand(len(future), device=future.device) < share
    if available is not None:
        draw &= available
    rows = draw.nonzero(as_tuple=True)[0]
    result = _bend_rows(inputs, future, rows) if len(rows) else None
    return _commit(inputs, future, *result[:3]) if result is not None else (inputs, future, warped)


def bend_proposals(inputs, future, available, count, lanes):
    """Sample certified bends without replacement and splice in the changed geometry."""
    empty = torch.zeros_like(available)
    if count <= 0:
        return inputs, future, empty, lanes
    rows = (available & lanes.same_way.any(1)).nonzero(as_tuple=True)[0]
    if not len(rows):
        return inputs, future, empty, lanes
    order = rows[torch.randperm(len(rows), device=rows.device)]
    accepted = []
    span = float(lanes.stations[-1])
    strict = None if lanes.fallback else lanes
    start = 0
    size = count
    while start < len(order) and count:
        # A uniformly shuffled order makes the first valid proposals a uniform
        # sample. Batch retries to avoid many single-row certification calls.
        end = start + min(size, 128)
        result = _bend_rows(inputs, future, order[start:end], strict, span=span)
        start = end
        if result is not None:
            index, proposed, target, corridors = result
            take = slice(count)
            accepted.append((index[take], {name: value[take] for name, value in proposed.items()},
                             target[take], corridors.select(take)))
            count -= min(count, len(index))
        size = max(count, 16)
    if not accepted:
        return inputs, future, empty, lanes

    indices, proposals, targets, certificates = zip(*accepted)
    changed = torch.cat(indices)
    proposed = {name: torch.cat([batch[name] for batch in proposals]) for name in inputs}
    target = torch.cat(targets)
    if lanes.fallback:
        replacement = pass_lanes.find_lanes(proposed, target, span=span, fallback=True)
    else:
        row_fields = zip(*(proof[1:-1] for proof in certificates))
        replacement = pass_lanes.LaneCorridors(lanes.stations, *(torch.cat(fields) for fields in row_fields))
    out, labels, warped = _commit(inputs, future, changed, proposed, target)
    return out, labels, warped, lanes.with_rows(changed, replacement)

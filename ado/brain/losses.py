"""Training-only footprint penalties on raw scene tensors in metres."""
import math

import torch

from . import scene


# Each ego disc circumscribes one of three equal rectangular cells, including its corners.
EGO_CELL_LENGTH = 2 * scene.EGO_HALF_LENGTH / 3
EGO_RADIUS = math.hypot(EGO_CELL_LENGTH / 2, scene.EGO_HALF_WIDTH)
COLLISION_MARGIN = 0.2              # m of clearance beyond the two footprints
CONE_MARGIN = 0.05                  # m of separating-axis clearance around a small static box
HEADING_MIN_STEP = 0.1              # m per waypoint before trusting its bearing
STILLNESS_MAX_TRAVEL = 0.5          # m between the first and last target waypoints, along the path
LANE_HALF_WIDTH = 1.75              # the scene contains centrelines, not boundaries
LANE_MARGIN = 0.5                   # m of tolerance for variable width and map alignment
MAX_PACKED_SEGMENT = 2 * scene.LANE_SPACING  # allow stretched augmentation, reject discontinuities
_PAIR_BUDGET = 1 << 22              # bound query x segment temporaries per search chunk


def waypoint_steps(paths, *, perturbed=None):
    """Per-waypoint displacement. A translated target starts on its own first segment."""
    steps = torch.diff(paths, dim=2, prepend=torch.zeros_like(paths[:, :, :1]))
    if perturbed is None:
        return steps
    next_step = steps[:, :, 1:2] if paths.shape[2] > 1 else torch.zeros_like(steps[:, :, :1])
    first = torch.where(perturbed[:, None, None, None], next_step, steps[:, :, :1])
    return torch.cat((first, steps[:, :, 1:]), dim=2)


def stillness_penalty(chosen, future):
    """Sum displacement errors on hold targets and average over the whole batch."""
    chosen = chosen.to(dtype=torch.promote_types(chosen.dtype, torch.float32))
    target = future.detach().to(dtype=torch.promote_types(future.dtype, torch.float32))
    travel = torch.linalg.vector_norm(target.diff(dim=1), dim=-1).sum(dim=1)
    hold = travel < STILLNESS_MAX_TRAVEL
    step_error = waypoint_steps(chosen[:, None]) - waypoint_steps(target[:, None])
    errors = torch.linalg.vector_norm(step_error[:, 0], dim=-1).sum(dim=1)
    return errors.masked_fill(~hold, 0).mean()


def ego_circle_centres(paths, *, perturbed=None, perturb_pose=None, stable_heading=False):
    """(B,M,T,2) predicted box centres -> (B,M,T,3,2) disc centres, in float32.

    Use the bearing from the previous waypoint. A logged target with a known
    transform starts at its original position and heading expressed in the new
    frame. Predictions start at the current ego origin facing +x. While stopped
    keep the last moving heading. Stable heading also stops gradients through
    the reused heading at those waypoints.
    """
    paths = paths.float()
    if perturb_pose is None:
        steps = waypoint_steps(paths, perturbed=perturbed)
        forward = torch.zeros_like(paths[:, :, :1])
        forward[..., 0] = 1
    else:
        offset, angle = perturb_pose.float().unbind(-1)
        c, s = angle.cos(), angle.sin()
        origin = torch.stack((-offset * s, -offset * c), dim=-1)[:, None, None].expand_as(paths[:, :, :1])
        forward = torch.stack((c, -s), dim=-1)[:, None, None].expand_as(origin)
        steps = torch.diff(paths, dim=2, prepend=origin)
    lengths = torch.linalg.vector_norm(steps, dim=-1)
    directions = steps / lengths.clamp_min(HEADING_MIN_STEP)[..., None]
    directions = torch.cat((forward, directions), dim=2)
    times = torch.arange(1, paths.shape[2] + 1, device=paths.device)
    reliable = lengths >= HEADING_MIN_STEP
    last = torch.where(reliable, times, 0).cummax(dim=2).values
    heading = directions.gather(2, last[..., None].expand_as(paths))
    if stable_heading:
        heading = torch.where(reliable[..., None], heading, heading.detach())
    offset = EGO_CELL_LENGTH * heading
    return torch.stack((paths - offset, paths, paths + offset), dim=-2)


def _original_frame(xy, perturb_pose, *, position=True):
    """Undo train.perturb's applied (lateral offset, turn) for positions or vectors."""
    if perturb_pose is None:
        return xy
    shape = (len(xy),) + (1,) * (xy.ndim - 2)
    offset, angle = perturb_pose.float().unbind(-1)
    c, s = angle.cos().view(shape), angle.sin().view(shape)
    x, y = xy.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y + (offset.view(shape) if position else 0)), -1)


def following_agent_mask(agents, agent_mask, *, perturb_pose=None):
    """Moving agents wholly behind ego whose centre and motion stay in its lane's central strip.

    The unreactive velocity forecast can run a follower into a yielding ego. Keep
    adjacent and crossing traffic, initially overlapping vehicles, and static boxes.
    Classify in the original traffic frame even when augmentation moved the ego.
    """
    boxes = agents.float()
    x, y = _original_frame(boxes[..., :2], perturb_pose).unbind(-1)
    cos, sin = _original_frame(boxes[..., 2:4], perturb_pose, position=False).unbind(-1)
    vx, vy = _original_frame(boxes[..., 4:6], perturb_pose, position=False).unbind(-1)
    length, width = boxes[..., 6:8].unbind(-1)
    norm = torch.hypot(cos, sin).clamp_min(1e-6)
    cos, sin = cos / norm, sin / norm
    front_x = x + .5 * (length * cos.abs() + width * sin.abs())
    side_limit = scene.EGO_HALF_WIDTH
    end_y = y + vy * (scene.FUTURE_DT * scene.FUTURE_STEPS)
    # Float32 rotation and its inverse can move a point on the strip edge by
    # several micrometres. Preserve inclusive and strict ties respectively.
    eps = 0. if perturb_pose is None else perturb_pose.ne(0).any(-1, keepdim=True).float() * 1e-5
    return (agent_mask.bool() & torch.isfinite(boxes[..., :8]).all(-1)
            & (length > 0) & (width > 0) & (cos >= math.cos(math.radians(15)) - eps)
            & (vx > .5 + eps) & (vy.abs() <= vx * math.tan(math.radians(15)) + eps)
            & (front_x < -scene.EGO_HALF_LENGTH - COLLISION_MARGIN - eps)
            & (y.abs() <= side_limit + eps) & (end_y.abs() <= side_limit + eps))


def saturated_lane_mask(lane_mask):
    """Packed rows at the 48-piece capacity can omit reachable drivable lanes."""
    return lane_mask.bool().sum(dim=-1) >= scene.LANES


def _nearest_lane_distance(points, starts, ends, valid):
    """Distance to the nearest valid lane segment for each footprint probe.

    Searching all pairs outside the gradient tape leaves one point-to-foot distance
    per query for backward. At a closest point on a fixed segment, its displacement
    is perpendicular to the segment or its projection is clamped at an endpoint,
    so holding the selected foot fixed gives the distance gradient w.r.t. the query.
    """
    batch, queries = points.shape[:2]
    segments = starts.shape[1]
    chunk = max(1, _PAIR_BUDGET // max(1, queries * segments))
    distances = []
    for begin in range(0, batch, chunk):
        rows = slice(begin, begin + chunk)
        query = points[rows]
        with torch.no_grad():
            active = valid[rows]
            # Mask before arithmetic. Padded coordinates may contain arbitrary values.
            start = starts[rows].masked_fill(~active[..., None], 0)
            axis = ends[rows].masked_fill(~active[..., None], 0) - start
            dx = query[:, :, None, 0] - start[:, None, :, 0]
            dy = query[:, :, None, 1] - start[:, None, :, 1]
            ax, ay = axis[:, None, :, 0], axis[:, None, :, 1]
            fraction = ((dx * ax + dy * ay) / (ax.square() + ay.square()).clamp_min(1e-12)).clamp_(0, 1)
            distance2 = (dx - fraction * ax).square() + (dy - fraction * ay).square()
            index = distance2.masked_fill_(~active[:, None], float("inf")).argmin(-1)
            xy = index[..., None].expand(-1, -1, 2)
            direction = axis.gather(1, xy)
            foot = start.gather(1, xy) + fraction.gather(2, index[..., None]) * direction

        distances.append(torch.linalg.vector_norm(query - foot, dim=-1))
    return torch.cat(distances, dim=0)


def box_separation(points, heading, time, agents, *, half_length=scene.EGO_HALF_LENGTH,
                   half_width=scene.EGO_HALF_WIDTH):
    """Largest separating-axis gap between each ego pose and each constant-velocity box.

    points and unit heading are [B,T,2], time is [T] or [B,T] seconds and agents
    are [B,A,F]. Positive metres certify separation. Nonpositive means contact.
    Parallel boxes measure their exact side gap when abreast.
    """
    agents = agents.float()
    if time.ndim == 1:
        time = time[None]
    facing = agents[..., 2:4]
    norm = facing.norm(dim=-1, keepdim=True)
    facing = torch.where(norm > 1e-5, facing / norm.clamp_min(1e-5), facing.new_tensor((1., 0.)))
    actor = agents[:, None, :, :2] + time[:, :, None, None] * agents[:, None, :, 4:6]
    delta = points[:, :, None] - actor
    heading = heading[:, :, None]
    facing = facing[:, None]
    ego_side = torch.stack((-heading[..., 1], heading[..., 0]), dim=-1)
    actor_side = torch.stack((-facing[..., 1], facing[..., 0]), dim=-1)
    cosine = (heading * facing).sum(-1).abs()
    sine = (ego_side * facing).sum(-1).abs()
    el, ew = half_length, half_width
    half_length, half_width = agents[:, None, :, 6] / 2, agents[:, None, :, 7] / 2

    def projected_distance(axis):
        signed = (delta * axis).sum(-1)
        if not signed.requires_grad:
            return signed.abs()
        # At centreline coincidence, collinear separating axes must agree on a
        # direction even if the two boxes encode opposite headings.
        x, y = axis.unbind(-1)
        positive = torch.where(x.abs() >= y.abs(), x, y) >= 0
        return torch.where((signed > 0) | ((signed == 0) & positive), signed, -signed)

    along_ego = projected_distance(heading) - el - half_length * cosine - half_width * sine
    across_ego = projected_distance(ego_side) - ew - half_length * sine - half_width * cosine
    along_actor = projected_distance(facing) - half_length - el * cosine - ew * sine
    across_actor = projected_distance(actor_side) - half_width - el * sine - ew * cosine
    return torch.stack((along_ego, across_ego, along_actor, across_actor)).amax(0)


def _cone_penalty(centres, agents, cone_mask, time):
    """Signed box gaps for active small props, summed per (batch, mode, waypoint)."""
    batch, modes, steps = centres.shape[:3]
    rows, slots = cone_mask.nonzero(as_tuple=True)
    middle = centres[rows, ..., 1, :]
    heading = (centres[rows, ..., 2, :] - centres[rows, ..., 0, :]) / (2 * EGO_CELL_LENGTH)
    gaps = box_separation(middle.reshape(len(rows), modes * steps, 2),
                          heading.reshape(len(rows), modes * steps, 2),
                          time.repeat(modes), agents[rows, slots, None])
    depth = (CONE_MARGIN - gaps).relu().reshape(len(rows), modes, steps)
    return centres.new_zeros((batch, modes, steps)).index_add(0, rows, depth)


def collision_penalty(centres, agents, agent_mask, *, pass_v2=False, perturb_pose=None):
    """Sum each valid agent's deepest intrusion at a waypoint, in metres per (B,M,T).

    Split the longer box axis into equal cells no longer than the shorter side.
    Circumscribe each cell by a disc, so even long vehicles and sideways boards
    are covered without gaps. Velocity is absolute in the current ego frame.
    Hold it and the current orientation fixed for the prediction horizon. Pass v2
    uses oriented boxes for small stationary untyped props and excludes a same-stream
    follower's forecast while ego stays ahead in the same traffic stream.
    """
    batch, modes, steps, circles, _ = centres.shape
    if agents.shape[1] == 0:
        return centres.float()[..., 0, 0] * 0
    with torch.no_grad():
        boxes = agents[..., :8].float()
        valid = agent_mask.bool() & torch.isfinite(boxes).all(-1) & (boxes[..., 6:8] > 0).all(-1)
        boxes = boxes.masked_fill(~valid[..., None], 0)
        length, width = boxes[..., 6], boxes[..., 7]
        major, minor = torch.maximum(length, width), torch.minimum(length, width)
        count = (major / minor.clamp_min(1e-6)).ceil().clamp_min(1)
        cell = major / count
        radius = torch.sqrt(cell.square() + minor.square()) / 2
        facing = boxes[..., 2:4]
        norm = torch.linalg.vector_norm(facing, dim=-1, keepdim=True)
        facing = torch.where(norm > 1e-6, facing / norm.clamp_min(1e-6), facing.new_tensor((1., 0.)))
        across = torch.stack((-facing[..., 1], facing[..., 0]), dim=-1)
        axis = torch.where((length >= width)[..., None], facing, across)
        normal = torch.stack((-axis[..., 1], axis[..., 0]), dim=-1)
        time = torch.arange(1, steps + 1, device=boxes.device, dtype=torch.float32) * scene.FUTURE_DT
        pos = boxes[:, None, :, :2] + time[None, :, None, None] * boxes[:, None, :, 4:6]
        if pass_v2:
            followers = following_agent_mask(agents, valid, perturb_pose=perturb_pose)
            cones = (valid & (major <= 1.35) & (agents[..., 8:11] == 0).all(-1)
                     & (boxes[..., 4:6].norm(dim=-1) < .1))

    chunk = max(1, _PAIR_BUDGET // (modes * steps * circles * agents.shape[1]))
    penalties = []
    for begin in range(0, batch, chunk):
        rows = slice(begin, begin + chunk)
        points = centres[rows].float()
        with torch.no_grad():
            # Project each ego disc onto each agent's axis and snap to its nearest
            # disc. Keep just the closest ego/agent disc pair per actor for backward.
            actor = pos[rows, None]                # (B,1,T,A,2)
            direction = axis[rows, None, None]     # (B,1,1,A,2)
            relative = points.unsqueeze(-2) - actor.unsqueeze(3)
            along = (relative * direction.unsqueeze(3)).sum(-1)
            size = cell[rows, None, None, None]
            last = count[rows, None, None, None] - 1
            disc = (along / size.clamp_min(1e-6) + last / 2).round_().clamp_min_(0)
            station = (torch.minimum(disc, last) - last / 2) * size
            delta = relative - station[..., None] * direction.unsqueeze(3)
            best = delta.square().sum(-1).argmin(3)    # ego disc per (B,M,T,A)
            nearest = station.gather(3, best.unsqueeze(3)).squeeze(3)
            foot = actor + nearest[..., None] * direction

        delta = points.gather(3, best[..., None].expand(-1, -1, -1, -1, 2)) - foot
        distance = torch.linalg.vector_norm(delta, dim=-1)
        # At exact coincidence choose a normal subgradient so the planner can move.
        distance = torch.where(distance == 0, (delta * normal[rows, None, None]).sum(-1), distance)
        depth = (EGO_RADIUS + COLLISION_MARGIN + radius[rows, None, None] - distance).relu()
        if pass_v2:
            # A backing path or a cut back into the original lane can initiate
            # contact with a follower. Restore its forecast after either departure.
            pose = None if perturb_pose is None else perturb_pose[rows]
            x, y = _original_frame(points[..., 1, :].detach(), pose).unbind(-1)
            eps = 0. if pose is None else pose.ne(0).any(-1)[:, None, None].float() * 1e-5
            backing = x.cummax(-1).values.clamp_min(0) - x > .25 + eps
            departed = (backing | (y.abs() > LANE_HALF_WIDTH + eps)).cummax(-1).values
            ignore = followers[rows, None, None] & ~departed[..., None]
            active = (valid & ~cones)[rows, None, None] & ~ignore
            prop_depth = _cone_penalty(points, agents[rows], cones[rows], time)
            penalties.append(depth.masked_fill(~active, 0).sum(-1) + prop_depth)
        else:
            penalties.append(depth.masked_fill(~valid[rows, None, None], 0).sum(-1))
    return torch.cat(penalties, dim=0)


def _footprint_probes(centres):
    centres = centres.float()
    middle = centres[..., 1:2, :]
    ahead = (centres[..., -1:, :] - centres[..., :1, :]) / (2 * EGO_CELL_LENGTH)
    side = scene.EGO_HALF_WIDTH * torch.stack((-ahead[..., 1], ahead[..., 0]), dim=-1)
    bumper = scene.EGO_HALF_LENGTH * ahead
    stations = torch.cat((middle - bumper, middle, middle + bumper), dim=-2)
    return torch.cat((stations, stations + side, stations - side), dim=-2)


@torch.no_grad()
def footprint_on_lanes(centres, lanes, lane_mask, *, tol=.005):
    """Check the nine probes against the measured segment union for label construction.

    First find pieces whose bounding boxes can touch each waypoint's footprint.
    Project every probe onto every valid segment of those pieces before accepting
    it. A waypoint with a missing map or an unsupported probe fails the check.
    """
    batch, modes, steps = centres.shape[:3]
    if not lanes.shape[1] or lanes.shape[2] < 2:
        return torch.zeros((batch, modes, steps), dtype=torch.bool, device=centres.device)
    lanes = lanes.float()
    start, end = lanes[:, :, :-1], lanes[:, :, 1:]
    axis = end - start
    square = axis.square().sum(-1)
    valid = lane_mask.bool()[..., None] & torch.isfinite(square) & (square > 1e-8)
    low = torch.minimum(start, end).masked_fill(~valid[..., None], float("inf")).amin(2)
    high = torch.maximum(start, end).masked_fill(~valid[..., None], -float("inf")).amax(2)
    probes = _footprint_probes(centres).reshape(batch, modes * steps, 9, 2)
    # The broad phase only rejects disjoint AABBs. Give its rounded bounds
    # an extra millimetre; the final distance test uses the original tolerance.
    reach = LANE_HALF_WIDTH + LANE_MARGIN + tol + .001
    upper = probes.amax(2) + reach
    lower = probes.amin(2) - reach
    possible = ((lower[:, :, None] <= high[:, None]) & (low[:, None] <= upper[:, :, None])).all(-1)
    row, knot, piece = possible.nonzero(as_tuple=True)
    # uint8, not bool: CUDA has no "amax" scatter-reduce for bool tensors.
    accepted = torch.zeros((batch * modes * steps, 9), dtype=torch.uint8, device=centres.device)
    chunk = max(1, _PAIR_BUDGET // (9 * (lanes.shape[2] - 1)))
    for first in range(0, len(row), chunk):
        selected = slice(first, first + chunk)
        b, k, p = row[selected], knot[selected], piece[selected]
        x, y = probes[b, k, :, None].unbind(-1)
        sx, sy = start[b, p, None].unbind(-1)
        ax, ay = axis[b, p, None].unbind(-1)
        fraction = (((x - sx) * ax + (y - sy) * ay) / square[b, p, None].clamp_min(1e-12)).clamp_(0, 1)
        displacement = torch.stack((x - (sx + fraction * ax), y - (sy + fraction * ay)), dim=-1)
        depth = torch.linalg.vector_norm(displacement, dim=-1) - (LANE_HALF_WIDTH + LANE_MARGIN)
        inside = ((depth <= tol) & valid[b, p, None]).any(-1)
        index = (b * (modes * steps) + k)[:, None].expand_as(inside)
        accepted.scatter_reduce_(0, index, inside.to(torch.uint8), "amax")
    return accepted.bool().all(-1).reshape(batch, modes, steps)


def _inside_measured_polygon(x, y, vertices, valid):
    """Test probes against an inscribed polygon of up to eight measured lane endpoints."""
    # Only endpoints of usable segments can enlarge the polygon. Select actual
    # vertices furthest in eight compass directions. Their cyclic order traces
    # a convex polygon inside the measured hull, even when a vertex repeats.
    endpoints = torch.nn.functional.pad(valid, (1, 0)) | torch.nn.functional.pad(valid, (0, 1))
    points = vertices.flatten(1, 2).masked_fill(~endpoints.flatten(1)[..., None], 0)
    px, py = points.unbind(-1)
    projection = torch.stack((px, px + py, py, py - px, -px, -px - py, -py, px - py), dim=-1)
    index = projection.masked_fill(~endpoints.flatten(1)[..., None], -float("inf")).argmax(1)
    polygon = points.gather(1, index[..., None].expand(-1, -1, 2))
    vx, vy = polygon[:, None, None, None].unbind(-1)
    dx, dy = (polygon.roll(-1, dims=1) - polygon)[:, None, None, None].unbind(-1)
    left = dx * (y[..., None] - vy) - dy * (x[..., None] - vx)
    area2 = (vx * dy - vy * dx).sum(-1)
    return (area2 > 1e-5) & (left >= 0).all(-1)


def _packed_map_coverage(probes, lanes, valid, distance, perturb_pose):
    """All footprint probes must be inside the measured nearest-piece cutoff and packing window."""
    # pack_lanes orders pieces by their closest vertex to the *original* ego.
    # Reserve half a sample interval, the full road tolerance and float16 rounding
    # so an omitted segment cannot supply a valid corridor inside the cutoff.
    margin = MAX_PACKED_SEGMENT / 2 + LANE_HALF_WIDTH + LANE_MARGIN + .1
    vertices = _original_frame(lanes, perturb_pose)
    radius = vertices.norm(dim=-1).masked_fill(~torch.isfinite(vertices).all(-1), float("inf")).amin(-1)
    radius = radius.masked_fill(~valid.any(-1), 0).amax(-1) - margin
    x, y = _original_frame(probes.detach(), perturb_pose).unbind(-1)
    behind, ahead, side = scene.LANE_WINDOW
    # Inside the measured polygon, an empty area is evidence of a road gap,
    # regardless of its width. Outside it use only a two-lane-width band around
    # actual segments, so an isolated distant cluster cannot certify the origin.
    nearby = distance.detach().reshape_as(x) <= 4 * LANE_HALF_WIDTH
    enclosed = _inside_measured_polygon(x, y, vertices, valid)
    inside = ((x >= behind + margin) & (x <= ahead - margin) & (y.abs() <= side - margin)
              & (torch.hypot(x, y) <= radius[:, None, None, None]) & (nearby | enclosed))
    return inside.all(-1)


def offroad_penalty(centres, lanes, lane_mask, *, skip_full=False, perturb_pose=None, return_coverage=False):
    """Deepest sampled footprint excursion beyond the lane corridors, in metres per (B,M,T).

    Sample the left, middle and right of the physical box at front, middle and rear.
    Each point may belong to a different valid lane during a lane change.
    Repeated endpoints are padding. With no usable segment the penalty is zero.
    skip_full enables measured coverage on capacity-limited maps. return_coverage
    also returns the boolean [B,M,T] mask actually applied to the loss.
    """
    batch, modes, steps = centres.shape[:3]
    if lanes.shape[1] == 0 or lanes.shape[2] < 2:
        zero = centres.float()[..., 0, 0] * 0
        return (zero, torch.zeros_like(zero, dtype=torch.bool)) if return_coverage else zero
    with torch.no_grad():
        lanes = lanes.float()
        starts, ends = lanes[:, :, :-1], lanes[:, :, 1:]
        squared = (ends - starts).square().sum(-1)
        valid = lane_mask.bool()[..., None] & torch.isfinite(squared) & (squared > 1e-8)
        if skip_full:
            full = saturated_lane_mask(lane_mask)
            # Packed centrelines are resampled at 2 m. Do not interpolate a
            # phantom corridor across a discontinuity in a capped map.
            valid &= ~full[:, None, None] | (squared <= MAX_PACKED_SEGMENT ** 2)
    probes = _footprint_probes(centres)
    points = probes.reshape(batch, -1, 2)
    distance = _nearest_lane_distance(points, starts.flatten(1, 2), ends.flatten(1, 2), valid.flatten(1))
    depth = (distance - (LANE_HALF_WIDTH + LANE_MARGIN)).relu()
    covered = valid.flatten(1).any(-1)[:, None, None].expand(batch, modes, steps)
    if skip_full:
        with torch.no_grad():
            measured = _packed_map_coverage(probes, lanes, valid, distance, perturb_pose)
            covered = covered & (~full[:, None, None] | measured)
    result = depth.reshape(batch, modes, steps, probes.shape[-2]).amax(-1).masked_fill(~covered, 0)
    return (result, covered) if return_coverage else result

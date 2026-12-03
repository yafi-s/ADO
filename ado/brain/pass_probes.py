"""Training-only recovery examples and counterfactual probes on held-out map geometry."""
import math

import torch

from . import losses, scene, train
from .pass_kinematics import within_launch_bound
from .pass_lanes import find_lanes
from .pass_targets import box_separation


def _slice(inputs, index):
    return {name: value[index] for name, value in inputs.items()}


def _normal(tangent):
    return torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)


def _sample_path(path, parts):
    """Interpolate from the true ego origin, retaining both endpoints."""
    start = torch.cat((torch.zeros_like(path[:, :1]), path[:, :-1]), dim=1)
    fraction = torch.arange(1, parts + 1, device=path.device) / parts
    points = start[:, :, None] + (path - start)[:, :, None] * fraction[None, None, :, None]
    return torch.cat((torch.zeros_like(path[:, :1]), points.flatten(1, 2)), dim=1)


def _valid_path(inputs, target):
    """Reject unmapped footprints, stop controls in the manoeuvre, and timed box conflicts."""
    dense = _sample_path(target.float(), 8)
    steps = torch.diff(dense, dim=1, prepend=dense[:, :1])
    facing = torch.nn.functional.normalize(steps, dim=-1)
    facing[:, 0] = facing.new_tensor((1., 0.))
    index = torch.arange(dense.shape[1], device=dense.device)
    moving = (steps.norm(dim=-1) > 1e-4)
    last = torch.where(moving, index, 0).cummax(1).values
    facing = facing.gather(1, last[..., None].expand_as(facing))
    time = index * (scene.FUTURE_DT / 8)
    agents = inputs["agents"].float()
    gap = box_separation(dense, facing, time, agents)
    clear = ~((gap <= 0.15) & inputs["agent_mask"][:, None]).any(dim=(1, 2))
    valid_actor = torch.isfinite(agents[..., :8]).all(-1) & (agents[..., 6:8] > 0).all(-1)
    clear &= (~inputs["agent_mask"] | valid_actor).all(1)
    # Controls may be tagged for the original route or for the neighboring lane.
    controls = inputs["controls"].float()
    stop = (controls[..., 2] + controls[..., 3] + controls[..., 5] > 0) & inputs["control_mask"]
    near = torch.cdist(dense, controls[..., :2]) < (scene.EGO_HALF_LENGTH + 1.5)
    clear &= ~(near & stop[:, None]).any(dim=(1, 2))
    # Check the full width at the nose, centre and tail, including the initial placement.
    centres = losses.ego_circle_centres(dense[:, None, ::4])
    on_lanes = losses.footprint_on_lanes(centres, inputs["lanes"], inputs["lane_mask"], tol=.01)
    return clear & on_lanes.all(dim=(1, 2)) & torch.isfinite(target).all(dim=(1, 2))


def _translated(inputs, origin):
    """Express all active geometry in a parallel ego frame based on the other lane."""
    out = dict(inputs, route=inputs["route"] - origin[:, None])
    for name in ("agents", "controls", "lanes"):
        values = inputs[name].clone()
        delta = origin.view(len(origin), *([1] * (values.ndim - 2)), 2)
        mask = inputs[train.MASKS[name]].view(*values.shape[:2], *([1] * (values.ndim - 2)))
        values[..., :2] = torch.where(mask, values[..., :2] - delta, values[..., :2])
        out[name] = values
    return out


def _further_lane(inputs, future, route, origin, offsets, lanes, prefer, span):
    """Certify any second same-direction neighbor using the first as the new home lane."""
    path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
    station = path.diff(dim=1).norm(dim=-1).cumsum(1)
    _, tangent = train._along(path, station)
    bins = ((station - lanes.stations[0]) / (lanes.stations[1] - lanes.stations[0])).clamp(0, len(lanes.stations) - 1)
    lo = bins.long().clamp_max(len(lanes.stations) - 2)
    side = offsets.gather(1, lo).lerp(offsets.gather(1, lo + 1), bins - lo)
    next_route = route + side[..., None] * _normal(tangent)
    shifted = _translated(inputs, origin)
    shifted["route"] = next_route - origin[:, None]
    farther = find_lanes(shifted, future - origin[:, None], span=span, fallback=True)
    return (farther.usable & farther.same_way).gather(1, prefer[:, None]).flatten()


def _recover(inputs, future, speed, limit, span, *, generator=None):
    route = inputs["route"].float()
    first_heading = torch.nn.functional.normalize(route[:, 1] - route[:, 0], dim=-1)
    foot = route[:, 0] - (route[:, 0] * first_heading).sum(-1, keepdim=True) * first_heading
    # Reconstruct the physical centreline origin when the recorded ego was already offset.
    centred = _translated(inputs, foot)
    lanes = find_lanes(centred, future - foot[:, None], span=span, fallback=True)
    legal = lanes.usable & lanes.same_way
    if not legal.any():
        return inputs, future, legal.any(1)
    rows = torch.arange(len(future), device=future.device)
    prefer = torch.rand(legal.shape, device=future.device, generator=generator).masked_fill(~legal, -1).argmax(1)
    offsets = lanes.offsets[rows, prefer]
    # Every point between the two certified lanes can be a start. Extension
    # beyond them requires evidence of another continuous same-way lane.
    lane_room = losses.LANE_HALF_WIDTH + losses.LANE_MARGIN - scene.EGO_HALF_WIDTH
    high = (offsets[:, 0].abs() + lane_room).clamp(2., 6.)
    # Look for mapped geometry outside the first neighbor before doing a second corridor search.
    pieces = inputs["lanes"].float()
    local = pieces - foot[:, None, None]
    station = (local * first_heading[:, None, None]).sum(-1)
    side = (local * _normal(first_heading)[:, None, None]).sum(-1) * offsets[:, :1, None].sign()
    outer = ((station.abs() <= 4.) & (side > offsets[:, :1, None].abs() + 2.5)
             & (side < 10.) & inputs["lane_mask"][..., None]).any((1, 2)) & legal.any(1)
    if outer.any():
        neighbour = foot + offsets[:, :1] * _normal(first_heading)
        farther = _further_lane(_slice(inputs, outer), future[outer], route[outer], neighbour[outer],
                                offsets[outer], lanes.select(outer), prefer[outer], span)
        high[outer] = torch.where(farther, 6., high[outer])
    draw = torch.rand(high.shape, device=high.device, dtype=high.dtype, generator=generator)
    displacement = offsets[:, 0].sign() * (2. + draw * (high - 2.))
    jitter = displacement - offsets[:, 0]
    origin = foot + displacement[:, None] * _normal(first_heading)
    path = torch.cat((foot[:, None], route), dim=1)
    shifted = _translated(inputs, origin)
    ego = inputs["ego"].clone()
    ego[:, 0] = speed
    shifted["ego"] = ego
    cruise = torch.minimum(torch.maximum(speed, torch.full_like(speed, 6.)), limit)
    times = scene.FUTURE_DT * torch.arange(1, future.shape[1] + 1, device=future.device)
    pull = torch.minimum(times, ((cruise - speed).clamp_min(0) / train.PULL_AWAY)[:, None])
    station = speed[:, None] * pull + 0.5 * train.PULL_AWAY * pull.square() + cruise[:, None] * (times - pull)
    centre, heading = train._along(path, station)
    # The corridor samples track the adjacent centre through bends and width changes.
    grid = lanes.stations.contiguous()
    upper = torch.searchsorted(grid, station.contiguous()).clamp(1, len(grid) - 1)
    frac = ((station - grid[upper - 1]) / (grid[upper] - grid[upper - 1])).clamp(0, 1)
    side = offsets.gather(1, upper - 1).lerp(offsets.gather(1, upper), frac)
    join_length = (12. + 0.8 * speed).clamp(12., 22.)
    progress = (station / join_length[:, None]).clamp(0, 1)
    blend = 1. - progress.square() * (3. - 2. * progress)
    # With zero initial speed use vanishing lateral acceleration at both
    # endpoints. The lateral jerk of arc-length easing near the merge otherwise
    # makes some wide, fully mapped recovery starts physically impossible.
    u = times / times[-1]
    rest_blend = 1. - u ** 3 * (10. + u * (-15. + 6. * u))
    blend = torch.where(speed[:, None] < .5, rest_blend, blend)
    target = centre + ((side + jitter[:, None]) * blend)[..., None] * _normal(heading) - origin[:, None]
    route_length = path.diff(dim=1).norm(dim=-1).sum(1)
    eligible = (lanes.eligible & legal.any(1) & (first_heading[:, 0] > 0.9)
                & (station[:, -1] + scene.EGO_HALF_LENGTH < lanes.green_at)
                & (station[:, -1] <= route_length) & (station[:, -1] > 7.)
                & within_launch_bound(target, speed))
    candidates = eligible.nonzero().flatten()
    if len(candidates):
        eligible[candidates] = _valid_path(_slice(shifted, candidates), target[candidates])
    return shifted, target, eligible


def _possible_recovery(inputs, spans):
    """Broad rejection of impossible starts and joins on straight physical routes."""
    route = inputs["route"].float()
    tangent = torch.nn.functional.normalize(route[:, 1] - route[:, 0], dim=-1)
    normal = _normal(tangent)
    steps = route.diff(dim=1)
    along = (steps * tangent[:, None]).sum(-1)
    across = (steps * normal[:, None]).sum(-1)
    straight = ((along > 0) & (across.abs() <= .001 * along)).all(1)
    possible = tangent[:, 0] > .9  # also required after constructing a target
    rows = possible & straight
    if rows.any():
        # A certified same-way chain must have a forward measured segment
        # within JOIN of both endpoints, on the same side. Widen the bands
        # for the slight heading variation allowed by the straightness test.
        pieces = inputs["lanes"][rows].float()
        station = (pieces * tangent[rows, None, None]).sum(-1)
        side = ((pieces - route[rows, :1, None]) * normal[rows, None, None]).sum(-1)
        a, b = station[..., :-1], station[..., 1:]
        active = inputs["lane_mask"][rows, :, None] & (b > a)
        starts = active & (a <= .55) & (b >= -.55)
        ends = active & (a <= spans[rows, None, None] + .55) & (b >= spans[rows, None, None] - .55)
        joins = torch.zeros(len(pieces), dtype=torch.bool, device=route.device)
        for sign in (-1, 1):
            c, d = sign * side[..., :-1], sign * side[..., 1:]
            band = (torch.maximum(c, d) >= 2.4) & (torch.minimum(c, d) <= 4.8)
            joins |= (starts & band).any((1, 2)) & (ends & band).any((1, 2))
        possible[rows] = joins
    return possible


def offset_rows(inputs, future, share, *, available=None, stats=None, generator=None, protect_blockers=False):
    """Uniformly draw the requested fraction of the whole batch from certified recoveries.

    Shuffle available sources before certification and stop after filling the
    quota. 'checked' and 'eligible' count inspected placements and valid ones
    among them. Exhausting the candidates gives the exact eligible count.
    """
    selected = torch.zeros(len(future), dtype=torch.bool, device=future.device)
    wanted = max(0, min(len(future), round(share * len(future))))
    if stats is not None:
        stats.update(requested=wanted, checked=0, eligible=0, selected=0)
    if not wanted:
        return inputs, future, selected
    ego = inputs["ego"].float()
    original = ego[:, 0]
    limit = torch.where(ego[:, 2] > 0, ego[:, 1], torch.maximum(original, torch.full_like(original, 12.)))
    draw = torch.rand(original.shape, device=original.device, dtype=original.dtype, generator=generator)
    speed = torch.where((original >= .5) & (draw < .4), 0., original)
    possible = (original >= 0) & (speed <= limit) & (limit >= 3.) & inputs["lane_mask"].any(1)
    if available is not None:
        possible &= available
    if protect_blockers:
        from .pass_continuation import recovery_clear
        possible &= recovery_clear(inputs)
    # Only the lane change needs a joined neighbour. The entire four-second target
    # still undergoes mapped-footprint, timed traffic and control checks.
    duration = scene.FUTURE_DT * future.shape[1]
    merge = torch.where(speed < .5, speed * duration + .5 * train.PULL_AWAY * duration ** 2,
                        (12. + .8 * speed).clamp(12., 22.))
    spans = (merge / 2).ceil() * 2
    sources = (possible & (spans >= 12) & (spans <= 22)).nonzero().flatten()
    if len(sources):
        sources = sources[_possible_recovery(_slice(inputs, sources), spans[sources])]
    if len(sources) > wanted:
        sources = sources[torch.randperm(len(sources), device=future.device, generator=generator)]
    names = ("ego", "route", "agents", "controls", "lanes")
    out, result = None, None
    checked = eligible = count = 0
    while checked < len(sources) and count < wanted:
        # A modest minimum panel amortizes sparse-map checks near the end.
        # Grouping by span inside the panel does not change selection order.
        needed = wanted - count
        estimate = math.ceil(needed * checked / max(eligible, 1)) if checked else needed
        panel = sources[checked:checked + min(64, max(8, estimate))]
        checked += len(panel)
        keep = torch.zeros_like(panel, dtype=torch.bool)
        placements = []
        for span in spans[panel].unique().tolist():
            group = (spans[panel] == span).nonzero().flatten()
            index = panel[group]
            changed, target, valid = _recover(_slice(inputs, index), future[index], speed[index], limit[index], span,
                                              generator=generator)
            keep[group] = valid
            placements.append((group, changed, target))
        eligible += int(keep.sum())
        picked = panel[keep][:wanted - count]
        count += len(picked)
        selected[picked] = True
        if not len(picked):
            continue
        if out is None:
            out = {name: value.clone() if name in names else value for name, value in inputs.items()}
            result = future.clone()
        for group, changed, target in placements:
            index = panel[group]
            use = selected[index]
            rows = index[use]
            for name in names:
                out[name][rows] = changed[name][use].to(out[name].dtype)
            result[rows] = target[use].to(result.dtype)
    if stats is not None:
        stats.update(checked=checked, eligible=eligible, selected=count)
    if out is None:
        return inputs, future, selected
    return out, result, train._claim_rows(selected, available)


def _bends(route):
    path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
    stations = torch.arange(0., 40.1, 1., device=route.device)[None].expand(len(route), -1)
    _, headings = train._along(path, stations)
    # Use the physical route's first heading, not the ego-to-first-point connector.
    headings[:, :3] = torch.nn.functional.normalize(route[:, 1:2] - route[:, :1], dim=-1)
    turn = (headings[:, 1:, 1] * headings[:, :-1, 0] - headings[:, 1:, 0] * headings[:, :-1, 1])
    angles = torch.atan2(turn, (headings[:, 1:] * headings[:, :-1]).sum(-1)).cumsum(1)
    angles = torch.cat((torch.zeros_like(angles[:, :1]), angles), dim=1)
    return (angles.amax(1) - angles.amin(1)) >= math.radians(20)


def _pass_corridors(corridors, rows):
    subset = corridors.select(rows)
    return subset._replace(usable=subset.usable & subset.same_way)


def _score_pass(inputs, prediction, actor, corridors, rear, margin, *, report_launch=False):
    """Measure rear-clear completions and safe starts into a mapped overtaking lane."""
    route = inputs["route"].float()
    path = torch.cat((torch.zeros_like(route[:, :1]), route), dim=1)
    dense = _sample_path(prediction.float(), 8)
    along, lateral = train._pass_coordinates(dense, path)
    station, offset = train._pass_coordinates(actor[:, None, :2], path)
    nearest = (along - station).abs().argmin(1, keepdim=True)
    separation = (lateral.gather(1, nearest) - offset).squeeze(1)
    side = (separation < 0).long()
    legal = corridors.usable & corridors.same_way
    legal_side = legal.gather(1, side[:, None]).squeeze(1)
    # A third lane farther out may be opposing traffic. Keep the manoeuvre inside
    # the measured pair of neighboring lanes throughout the four-second horizon.
    fractions = ((along - corridors.stations[0]) / (corridors.stations[1] - corridors.stations[0]))
    fractions = fractions.clamp(0., len(corridors.stations) - 1)
    lo = fractions.long().clamp_max(len(corridors.stations) - 2)
    sample = lo[:, None].expand(-1, 2, -1)
    offsets = corridors.offsets.masked_fill(~legal[..., None], 0.)
    centre = offsets.gather(2, sample).lerp(offsets.gather(2, sample + 1), (fractions - lo)[:, None])
    room = losses.LANE_HALF_WIDTH + losses.LANE_MARGIN - scene.EGO_HALF_WIDTH
    within = ((lateral <= centre[:, 0] + room) & (lateral >= centre[:, 1] - room)).all(1)
    past = along[:, -1] > rear + scene.EGO_HALF_LENGTH
    clear = separation.abs() >= scene.EGO_HALF_WIDTH + actor[:, 7] / 2 + margin
    # Keep the launch check separate so its rejected completions remain measurable.
    launch_ok = within_launch_bound(prediction, inputs["ego"][:, 0])
    front = along.amax(1) + scene.EGO_HALF_LENGTH
    safe = within & (front < corridors.green_at) & (front <= corridors.stations[-1]) & _valid_path(inputs, prediction)
    otherwise_finished = past & clear & legal_side & safe
    finished = otherwise_finished & launch_ok
    # A car may still be drawing alongside at t=4. Count a start only after
    # measurable progress towards the obstruction and sustained lateral departure.
    final_side = (lateral[:, -1] < 0).long()
    approach = (station[:, 0] - actor[:, 6] / 2 - scene.EGO_HALF_LENGTH - 3.).clamp_min(2.)
    started = (along[:, -1] >= approach) & (along[:, -1] >= along.amax(1) - .5) & (lateral[:, -1].abs() >= 1.2)
    started &= legal.gather(1, final_side[:, None]).flatten() & ~past & safe & launch_ok
    if report_launch:
        return finished, finished | started, otherwise_finished & ~launch_ok
    return finished, finished | started


BLOCKERS = ("stalled_car", "double_parked_van", "cone_closure")
COHORTS = ("bend", "close", "from_rest")


def _clear_corridors(inputs, corridors):
    """Certify empty approach and adjacent space independently of any designed trajectory."""
    route = inputs["route"].float()
    path = torch.cat((torch.zeros_like(route[:, :1]), route), 1)
    actors = inputs["agents"].float()
    time = torch.arange(0., 4.01, .25, device=route.device)
    places = actors[:, :, None, :2] + actors[:, :, None, 4:6] * time[None, None, :, None]
    along, lateral = train._pass_coordinates(places.flatten(1, 2), path)
    shape = places.shape[:-1]
    along, lateral = along.reshape(shape), lateral.reshape(shape)
    # Circumscribe each actor regardless of heading and include its movement between samples.
    radius = (.5 * actors[..., 6:8].norm(dim=-1) + .125 * actors[..., 4:6].norm(dim=-1))[..., None]
    nearby = ((along >= -scene.EGO_HALF_LENGTH - radius) & (along <= 32. + radius)
              & inputs["agent_mask"][..., None])
    controls = inputs["controls"].float()
    stop = inputs["control_mask"] & ((controls[..., 2] + controls[..., 3] + controls[..., 5]) > 0)
    at, offset = train._pass_coordinates(controls[..., :2], path)
    stop &= (at >= -2.) & (at < 32.)
    usable = corridors.usable & corridors.same_way
    for column, side in enumerate((1., -1.)):
        width = corridors.offsets[:, column].abs().amax(1)
        hits = nearby & (side * lateral >= -1.5 - radius) & (side * lateral <= width[:, None, None] + 1.5 + radius)
        signal = stop & (side * offset >= -2.) & (side * offset <= width[:, None] + 2.)
        usable[:, column] &= ~hits.any((1, 2)) & ~signal.any(1)
    parked = torch.zeros_like(route[:, :scene.FUTURE_STEPS])
    start_ok = _valid_path(inputs, parked)
    return corridors._replace(usable=usable & start_ok[:, None])


def _insert_blocker(inputs, corridors, distance, kind):
    """Overlay the fixed held-out blocker without erasing anything from the original scene."""
    mask, agents = inputs["agent_mask"].clone(), inputs["agents"].clone()
    route = inputs["route"].float()
    path = torch.cat((torch.zeros_like(route[:, :1]), route), 1)
    rows = torch.arange(len(route), device=route.device)
    preferred = torch.where(corridors.usable[:, 0], 1., -1.)
    if kind == "cone_closure":
        # The fixed Town10 taper runs from the far side towards the passing lane.
        spread = .45 * corridors.offsets[rows, (preferred < 0).long(), 0].abs()
        layout, length, width = ((0., -spread), (2.5, 0.), (5., spread)), .95, .95
    elif kind == "double_parked_van":
        layout, length, width = ((0., -1.35),), 5.5, 2.1
    else:
        layout, length, width = ((0., 0.),), 4.6, 1.95
    eligible = (~mask).sum(1) >= len(layout)
    for offset, side in layout:
        point, direction = train._along(path, distance + offset)
        box = torch.zeros_like(agents[:, 0])
        box[:, :2] = point + (side * preferred)[:, None] * _normal(direction)
        box[:, 2:4] = direction
        box[:, 6], box[:, 7], box[:, 8] = length, width, float(kind != "cone_closure")
        if offset == 0.:
            front = box
        gap = box_separation(box[:, None, :2], direction[:, None], distance.new_zeros(1), inputs["agents"],
                             half_length=length / 2, half_width=width / 2)
        eligible &= ~((gap[:, 0] < .2) & inputs["agent_mask"]).any(1)
        slot = (~mask).int().argmax(1)
        agents[rows[eligible], slot[eligible]], mask[rows[eligible], slot[eligible]] = box[eligible], True
    rear = distance + layout[-1][0] + length / 2
    eligible &= rear + 2 * scene.EGO_HALF_LENGTH < corridors.green_at
    zero = torch.zeros_like(route[:, :1])
    facing = torch.zeros_like(zero)
    facing[..., 0] = 1.
    initial_gap = box_separation(zero, facing, distance.new_zeros(1), agents)
    eligible &= ~((initial_gap[:, 0] <= .15) & mask).any(1)
    return dict(inputs, agents=agents, agent_mask=mask), front, rear, eligible


LAUNCH_METRIC = "from_rest_launch_violation_otherwise_pass"
LABELS = tuple(cohort + suffix for cohort in COHORTS for suffix in ("_pass", "_initiated")) + (LAUNCH_METRIC,)


def _counts():
    return ({name: [0, 0] for name in (*LABELS, "offroute_freeze")},
            {kind: {name: [0, 0] for name in LABELS} for kind in BLOCKERS})


def _probe_batch(model, inputs, future, amp, totals, by_kind, distinct, *, remaining=None):
    """Score distinct placements. A supplemental batch only fills its outstanding cells."""
    if remaining is None or remaining["offroute_freeze"] > 0:
        moved, _, picked = offset_rows(inputs, future, 1.)
        chosen = picked.nonzero().flatten()
        if remaining is not None:
            chosen = chosen[:remaining["offroute_freeze"]]
        if len(chosen):
            top, _ = train.predict(model, _slice(moved, chosen), amp=amp)
            travel = top.diff(dim=1, prepend=torch.zeros_like(top[:, :1])).norm(dim=-1).sum(1)
            totals["offroute_freeze"][0] += int((travel < 1.).sum())
            totals["offroute_freeze"][1] += len(top)
            distinct["offroute"] += len(top)

    if remaining is not None and not any(remaining[label, kind] for label in COHORTS for kind in BLOCKERS):
        return

    corridors = _clear_corridors(inputs, find_lanes(inputs, future))
    suitable = corridors.eligible & corridors.usable.any(1)
    bend = _bends(inputs["route"])
    for label, speed, distance in (("bend", 4., 14.), ("close", 1., None), ("from_rest", 0., 10.)):
        if remaining is not None and not any(remaining[label, kind] for kind in BLOCKERS):
            continue
        ego = inputs["ego"]
        rows = suitable & ((ego[:, 2] == 0) | (ego[:, 1] >= max(speed, 3.)))
        if label == "bend":
            rows &= bend
        if not rows.any():
            continue
        base = _slice(inputs, rows)
        ego = base["ego"].clone()
        ego[:, 0] = speed
        base["ego"] = ego
        lane = _pass_corridors(corridors, rows)
        if distance is None:
            ranks = torch.randperm(len(ego), device=ego.device)
            distance = 5. + 3. * (ranks + .5) / len(ego)
        else:
            distance = ego.new_full((len(ego),), distance)
        used = torch.zeros(len(ego), device=ego.device, dtype=torch.bool)
        for kind in BLOCKERS:
            if remaining is not None and remaining[label, kind] == 0:
                continue
            probe, actor, rear, valid = _insert_blocker(base, lane, distance, kind)
            chosen = valid.nonzero().flatten()
            if remaining is not None:
                chosen = chosen[:remaining[label, kind]]
            if not len(chosen):
                continue
            used[chosen] = True
            probe = _slice(probe, chosen)
            top, _ = train.predict(model, probe, amp=amp)
            margin = train.PASS_ROOM if kind == "double_parked_van" else .15
            completed, initiated, jump = _score_pass(probe, top, actor[chosen], _pass_corridors(lane, chosen),
                                                      rear[chosen], margin, report_launch=True)
            metrics = [(label + "_pass", completed), (label + "_initiated", initiated)]
            if label == "from_rest":
                metrics.append((LAUNCH_METRIC, jump))
            for name, success in metrics:
                hits = int(success.sum())
                for group in (totals, by_kind[kind]):
                    group[name][0] += hits
                    group[name][1] += len(top)
        distinct[label] += int(used.sum())


def _fixture_batch(first, size, device):
    """Independent analytic roads, with distinct curvature, signed adjacent width and initial speed."""
    n = torch.arange(first + 1, first + size + 1, device=device)
    # A permutation of 997 curvature/width combinations. Keep a straight-road
    # subgroup, alternating turning direction and traffic side independently.
    curvature = (.011 + .013 * ((37 * n) % 997) / 997) * torch.where(n % 2 == 0, 1., -1.)
    curvature = torch.where(n % 5 == 0, 0., curvature)
    width = (3.3 + .58 * ((139 * n) % 997) / 997) * torch.where(n % 4 < 2, 1., -1.)
    inputs = {name: torch.zeros((size, *shape), device=device,
                               dtype=torch.bool if name.endswith("_mask") else torch.float32)
              for name, (shape, _) in scene.ARRAYS.items()}

    def place(station, lateral):
        k = curvature.view(size, *([1] * station.ndim))
        angle = k * station
        # sinc gives exact straight segments and avoids cancellation on shallow arcs.
        x = station * torch.sinc(angle / math.pi) - lateral * angle.sin()
        y = station * .5 * angle * torch.sinc(angle / (2 * math.pi)).square() + lateral * angle.cos()
        return torch.stack((x, y), dim=-1)

    route_s = scene.ROUTE_SPACING * torch.arange(1, scene.ROUTE_POINTS + 1, device=device)
    inputs["route"] = place(route_s, 0.)
    pieces = torch.arange(-1, 4, device=device)[:, None] * (scene.LANE_POINTS - 1)
    lane_s = scene.LANE_SPACING * (pieces + torch.arange(scene.LANE_POINTS, device=device))
    inputs["lanes"][:, :5] = place(lane_s, 0.)
    inputs["lanes"][:, 5:10] = place(lane_s, width[:, None, None])
    inputs["lane_mask"][:, :10] = True
    inputs["ego"][:, 0] = 2. + 5. * ((89 * n) % 997) / 997
    times = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    future, _ = train._along(torch.cat((inputs["route"].new_zeros(size, 1, 2), inputs["route"]), 1),
                             inputs["ego"][:, :1] * times)
    return inputs, future


def _rates(counts):
    result = {}
    for name, (hits, samples) in counts.items():
        result[name + "_hits"] = hits
        result[name + "_samples"] = samples
        result[name + "_rate"] = hits / samples if samples else None
    return result


def _summarize(totals, by_kind):
    return dict(_rates(totals), by_blocker={k: _rates(v) for k, v in by_kind.items()})


@torch.no_grad()
def pass_probe(model, data, amp=False, limit=512, *, minimum=100):
    """Evaluate held-out rows once and fill sparse cells with independently generated analytic geometry."""
    real, synthetic, combined = _counts(), _counts(), _counts()
    distinct = {source: dict.fromkeys((*COHORTS, "offroute"), 0) for source in ("heldout", "synthetic")}
    device = data["ego"].device
    count = min(len(data["ego"]), max(0, limit))
    goal = max(0, min(minimum, limit))
    generated = 0
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(49183)
        if device.type == "cuda":
            torch.cuda.default_generators[device.index].manual_seed(49183)
        if count:
            indices = torch.linspace(0, len(data["ego"]) - 1, count, device=device).round().long()
            for rows in indices.split(32):
                _probe_batch(model, train.inputs_at(data, rows), data["future"][rows].float(), amp, *real,
                             distinct["heldout"])
        while goal:
            remaining = {(label, kind): max(0, goal - sum(group[1][kind][label + "_pass"][1]
                                                           for group in (real, synthetic)))
                         for label in COHORTS for kind in BLOCKERS}
            remaining["offroute_freeze"] = max(0, goal - sum(group[0]["offroute_freeze"][1]
                                                             for group in (real, synthetic)))
            gap = max(remaining.values())
            if not gap:
                break
            if generated >= 997:
                raise RuntimeError("Probe exhausted its 997 distinct fixture geometries before reaching the requested coverage")
            size = min(max(gap, 8), 32, 997 - generated)
            inputs, future = _fixture_batch(generated, size, device)
            generated += size
            _probe_batch(model, inputs, future, amp, *synthetic, distinct["synthetic"], remaining=remaining)
    for destination, first, second in [(combined[0], real[0], synthetic[0]),
                                       *((combined[1][k], real[1][k], synthetic[1][k]) for k in BLOCKERS)]:
        for name in destination:
            destination[name] = [a + b for a, b in zip(first[name], second[name])]
    return dict(_summarize(*combined), scanned_samples=count, synthetic_geometries_scanned=generated,
                by_source=dict(heldout=_summarize(*real), synthetic=_summarize(*synthetic)),
                distinct_rows_by_cohort=distinct,
                source="Evenly spaced held-out row indices without replacement, supplemented with unique analytic roads. "
                       "Each road can receive one placement per cohort and blocker kind.",
                denominator="Distinct eligible road/blocker placements. Initiated includes completed passes. "
                            "Launch-only failures count otherwise completed top plans over all eligible from-rest placements.")

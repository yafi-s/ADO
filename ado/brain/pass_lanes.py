"""Geometric evidence for a neighbouring lane in the packed training map."""

import math
from typing import NamedTuple

import torch


SPAN = 40.0
STATION_SPACING = 2.0
# Packed pieces normally share an endpoint. Allow for separately sampled
# connecting polylines and float16 coordinates, but never bridge a missing piece.
JOIN = 0.35
PARALLEL = math.cos(math.radians(17))
MIN_WIDTH, MAX_WIDTH = 2.7, 4.5


class LaneCorridors(NamedTuple):
    stations: torch.Tensor  # metres along the route [S]
    offsets: torch.Tensor   # measured signed centre separation [batch, left/right, S]
    same_way: torch.Tensor  # traffic direction for each usable side [batch, 2]
    usable: torch.Tensor    # connected geometry, independent of occupancy [batch, 2]
    eligible: torch.Tensor  # continuous home lane away from stop controls and geometric junctions
    green_at: torch.Tensor  # first on-route green stop line ahead, or +inf [batch]
    ambiguous: torch.Tensor # insufficient ordinary-road map evidence for a stop label [batch]
    ordinary_road: torch.Tensor  # measured, continuous home lane away from junctions and sharp turns
    single_lane: torch.Tensor    # ordinary uncontrolled road with no plausible neighbouring lane
    stop_at: torch.Tensor        # on-route red/stop stations on an ordinary approach, or +inf [batch, controls]
    fallback: bool = False  # use the same admission policy when extending to the return station

    def select(self, rows):
        return LaneCorridors(self.stations, *(field[rows] for field in self[1:-1]), self.fallback)

    def with_rows(self, index, replacement):
        """Splice freshly certified rows on the same station grid into a batch."""
        if self.fallback != replacement.fallback or not torch.equal(self.stations, replacement.stations):
            raise ValueError("replacement corridors must use the same span and admission policy")
        return LaneCorridors(self.stations, *(field.index_copy(0, index, update)
                             for field, update in zip(self[1:-1], replacement[1:-1])), self.fallback)


def _connected(at, lateral, inside, valid, span):
    """Union directed intervals by station, checking their measured centres at every join."""
    vertices = torch.nn.functional.pad(inside, (0, 1)) | torch.nn.functional.pad(inside, (1, 0))
    lo = at.masked_fill(~vertices, float("inf")).amin(-1).clamp(0, span)
    hi = at.masked_fill(~vertices, -float("inf")).amax(-1).clamp(0, span)
    order = lo.masked_fill(~valid, float("inf")).argsort(dim=1, stable=True)
    lo, hi, valid = (v.gather(1, order) for v in (lo, hi, valid))
    order = order[..., None].expand_as(at)
    at, lateral = at.gather(1, order), lateral.gather(1, order)
    edge = inside.gather(1, order[..., :-1])

    def offset(points, values, mask, station):
        a, b = points[..., :-1], points[..., 1:]
        miss = torch.maximum(torch.minimum(a, b) - station[..., None], station[..., None] - torch.maximum(a, b))
        index = miss.clamp_min(0).masked_fill(~mask, float("inf")).argmin(-1, keepdim=True)
        a, b = a.gather(-1, index), b.gather(-1, index)
        d = b - a
        t = ((station[..., None] - a) / torch.where(d.abs() > 1e-4, d, 1.)).clamp(0, 1)
        y = values[..., :-1].gather(-1, index)
        return (y + t * (values[..., 1:].gather(-1, index) - y)).squeeze(-1)

    # Sorting and keeping the furthest reached endpoint accepts nested pieces,
    # staggered sampling and repeated starts without spending a chain per copy.
    reach, previous = hi.masked_fill(~valid, -float("inf")).cummax(1)
    query = lo[:, 1:]
    previous = previous[:, :-1, None].expand(-1, -1, at.shape[-1])
    earlier = at.gather(1, previous), lateral.gather(1, previous), edge.gather(1, previous[..., :-1])
    current = at[:, 1:], lateral[:, 1:], edge[:, 1:]
    deviation = offset(*earlier, query) - offset(*current, query)
    gap = (query - reach[:, :-1]).clamp_min(0)
    joined = gap.square() + deviation.square() <= JOIN ** 2
    overlap_end = torch.minimum(reach[:, :-1], hi[:, 1:])
    end_deviation = offset(*earlier, overlap_end) - offset(*current, overlap_end)
    joined &= ((overlap_end - query < 1.) | ((deviation.abs() <= .18) & (end_deviation.abs() <= .18)))
    return (valid[:, 0] & (lo[:, 0] <= JOIN) & (reach[:, -1] >= span - JOIN)
            & (joined | ~valid[:, 1:]).all(1))


def _corridor(at, lateral, edge, inside, alignment, miss, local_offset, span, low, high, *, segments=False):
    """Certify direction-consistent segments, piece joins and local centre offsets."""
    a, b = at[..., :-1], at[..., 1:]
    y, z = lateral[..., :-1], lateral[..., 1:]
    # Consider only the portion inside the manoeuvre, including an edge straddling either end.
    delta = b - a
    signed_span = torch.where(delta.abs() > 1e-4, delta, 1.0)
    enter = ((a.clamp(0, span) - a) / signed_span).clamp(0, 1)
    leave = ((b.clamp(0, span) - a) / signed_span).clamp(0, 1)
    y0, y1 = y + enter * (z - y), y + leave * (z - y)
    within = (torch.minimum(y0, y1) >= low) & (torch.maximum(y0, y1) <= high)
    positive = (alignment >= PARALLEL) & (delta > 0.02)
    negative = (alignment <= -PARALLEL) & (delta < -0.02)
    if segments:
        # The stop-label fallback only traces measured same-way edges. A coarse
        # sample or one ragged end cannot invalidate the rest of a whole piece.
        used = inside & positive & within & edge
        conflict = (inside & negative & within).any((1, 2))
        ends = torch.stack((a, b), -1).flatten(1, 2)
        sides = torch.stack((y, z), -1).flatten(1, 2)
        ok = used.flatten(1)
        # Most packed segments are outside this lane or this span. Keep only
        # columns that could participate in a chain anywhere in this batch.
        active = ok.any(0)
        if active.any():
            ok = ok[:, active]
            continuous = _connected(ends[:, active], sides[:, active], ok[..., None], ok, span) & ~conflict
        else:
            continuous = torch.zeros_like(conflict)
        same_way = continuous
    else:
        forward = ((positive & within & edge) | ~inside).all(-1)
        backward = ((negative & within & edge) | ~inside).all(-1)
        valid = inside.any(-1) & (forward | backward)
        used = inside & valid[..., None]
        continuous = _connected(at, lateral, inside, valid, span)
        same_way = (valid & forward).any(1)
        # A second traversal in the other direction remains conflicting even
        # if a ragged end prevents accepting that entire piece as a corridor.
        positive_seen = (inside & within & edge & positive).any((1, 2))
        negative_seen = (inside & within & edge & negative).any((1, 2))
        continuous &= ~(positive_seen & negative_seen)

    # Interpolate each station from the measured centreline segment that covers it.
    distances = miss.masked_fill(~used[..., None], float("inf"))
    nearest, index = distances.flatten(1, 2).min(1)
    offsets = local_offset.flatten(1, 2).gather(1, index[:, None]).squeeze(1)
    continuous &= (nearest <= JOIN).all(-1)
    coincident = distances <= .02
    high_at = local_offset.masked_fill(~coincident, -float("inf")).amax((1, 2))
    low_at = local_offset.masked_fill(~coincident, float("inf")).amin((1, 2))
    continuous &= ((high_at - low_at) <= .18).all(1)
    return continuous, same_way, offsets


def _find(inputs, stations, span, fallback):
    from .train import _along, _pass_coordinates
    from . import losses, scene

    route = inputs["route"].float()
    path = torch.cat([torch.zeros_like(route[:, :1]), route], dim=1)
    steps = path[:, 1:] - path[:, :-1]
    route_length = steps.norm(dim=-1)
    near = (route_length.cumsum(-1) - route_length < span)
    directions = steps / route_length[..., None].clamp_min(1e-4)
    abrupt = (directions[:, :-1] * directions[:, 1:]).sum(-1) < math.cos(math.radians(23))
    route_ok = ((route_length.sum(1) >= span) & ~((route_length > 4.5) & near).any(1)
                & ~(abrupt & near[:, 1:]).any(1))
    controls = inputs["controls"]
    control_at, control_side = _pass_coordinates(controls[..., :2], path)
    ahead = (controls[..., 6] > 0) & inputs["control_mask"] & (control_at >= 0.)
    green_at = control_at.masked_fill(~(ahead & (controls[..., 4] > 0)), float("inf")).amin(1)
    controlled = (ahead & (control_at <= span + 5.)
                  & ((controls[..., 2:4] > 0).any(-1) | (controls[..., 5] > 0)))

    # Unused map slots contain padding. Retain one slot even in an empty map
    # so the geometry reductions also cover fully unmapped rows.
    slots = inputs["lane_mask"].any(0)
    slots[0] = True
    pieces = inputs["lanes"][:, slots].float()
    at, lateral = _pass_coordinates(pieces.flatten(1, 2), path)
    at, lateral = at.reshape(pieces.shape[:-1]), lateral.reshape(pieces.shape[:-1])
    mid = (at[..., 1:] + at[..., :-1]) / 2
    _, heading = _along(path, mid.flatten(1))
    vector = pieces[:, :, 1:] - pieces[:, :, :-1]
    lengths = vector.norm(dim=-1)
    alignment = (heading.reshape_as(vector) * vector).sum(-1) / lengths.clamp_min(1e-4)
    segment = inputs["lane_mask"][:, slots, None] & (lengths > 0.02)
    inside = (segment & (torch.maximum(at[..., 1:], at[..., :-1]) >= -0.01)
              & (torch.minimum(at[..., 1:], at[..., :-1]) <= span + 0.01))
    edge = lengths <= 3.25  # consecutive map samples are about two metres apart

    # Packed lane pieces lack graph IDs and junction flags. Reject transverse
    # traffic paths and centre lines merging through the space between lanes.
    min_side = torch.minimum(lateral[..., :-1], lateral[..., 1:])
    max_side = torch.maximum(lateral[..., :-1], lateral[..., 1:])
    crossing = (min_side < MAX_WIDTH + 0.7) & (max_side > -MAX_WIDTH - 0.7) & (alignment.abs() < PARALLEL)
    middle = ((lateral[..., :-1] + lateral[..., 1:]) / 2).abs()
    merge = (mid > 3.0) & (middle > 1.15) & (middle < MIN_WIDTH - 0.15)
    # A truncated or discontinuous route cannot establish a crossing by
    # comparing a road edge to a missing tangent or to a jump in the route.
    cumulative = route_length.cumsum(1)
    route_edge = torch.searchsorted(cumulative.contiguous(), mid.flatten(1).contiguous(), right=True)
    measured_step = route_length.gather(1, route_edge.clamp_max(route_length.shape[1] - 1)).reshape_as(mid)
    measured = ((mid <= cumulative[:, -1, None, None]) & (measured_step > .02) & (measured_step <= 4.5))
    junction = (inside & measured & (crossing | merge)).any(dim=(1, 2))

    near_piece = (at >= -.01) & (at <= span + .01) & inputs["lane_mask"][:, slots, None]
    hint = (near_piece & (lateral.abs() > 1.05) & (lateral.abs() <= MAX_WIDTH + 1.5)).any((1, 2))
    # Only pieces entering a candidate lane or the fork-detection band can
    # contribute to the station grids below. Keep complete pieces so direction
    # and join checks see their original measurements, including ragged ends.
    band = MAX_WIDTH + .85
    relevant = (inside & (min_side <= band) & (max_side >= -band)).any(-1)
    count = max(1, int(relevant.sum(1).max()))
    if count < relevant.shape[1]:
        index = (~relevant).int().argsort(dim=1, stable=True)[:, :count]
        def compact(value):
            return value.gather(1, index[..., None].expand(-1, -1, value.shape[-1]))
        at, lateral, lengths, edge, inside, alignment, measured, min_side, max_side = map(
            compact, (at, lateral, lengths, edge, inside, alignment, measured, min_side, max_side))
        inside &= relevant.gather(1, index)[..., None]

    a, b = at[..., :-1], at[..., 1:]
    miss = torch.maximum(torch.minimum(a, b)[..., None] - stations,
                         stations - torch.maximum(a, b)[..., None]).clamp_min(0)
    delta = b - a
    fraction = ((stations - a[..., None]) / torch.where(delta.abs() > 1e-4, delta, 1.0)[..., None]).clamp(0, 1)
    local_offset = lateral[..., :-1, None] + fraction * lateral.diff(dim=-1)[..., None]
    # A shallow off-ramp can run beside a continuing lane before departing
    # towards the outside of the road. Detect their distinct centres at the same
    # stations even if their headings remain almost identical.
    present = inside[..., None] & (miss <= 0.12)
    for side in (-1, 1):
        width = side * local_offset
        beside = present & measured[..., None] & (width > MIN_WIDTH - 0.25) & (width < MAX_WIDTH + 0.85)
        widest = width.masked_fill(~beside, -float("inf")).amax((1, 2))
        narrowest = width.masked_fill(~beside, float("inf")).amin((1, 2))
        split = widest - narrowest > 0.45
        junction |= (split[:, :-1] & split[:, 1:]).any(-1)
    args = (at, lateral, edge, inside, alignment, miss, local_offset, span)
    def certify(rows, arguments, low, high, *, segments=False):
        if rows.all():
            return _corridor(*arguments, low, high, segments=segments)
        valid = torch.zeros_like(rows)
        way = torch.zeros_like(rows)
        side_offset = at.new_zeros((len(at), len(stations)))
        if rows.any():
            portion = (arg[rows] for arg in arguments[:-1])
            valid[rows], way[rows], side_offset[rows] = _corridor(
                *portion, span, low, high, segments=segments)
        return valid, way, side_offset

    def at_both_ends(low, high):
        # Necessary for either certification policy, including coarse lanes.
        in_band = inside & (max_side >= low) & (min_side <= high)
        return ((in_band & (miss[..., 0] <= JOIN)).any((1, 2))
                & (in_band & (miss[..., -1] <= JOIN)).any((1, 2)))

    # The home lane must include the ego's position and continue ahead. The
    # recorded driver may already have steered out to pass in the logged future.
    road = route_ok & ~junction
    home, home_forward, _ = certify(road & at_both_ends(-1.05, 1.05), args, -1.05, 1.05)
    known_home = home & home_forward
    uncontrolled = ~controlled.any(1) & ~junction
    ordinary = route_ok & uncontrolled
    eligible = ordinary & known_home
    left, left_way, left_offset = certify(eligible & at_both_ends(MIN_WIDTH, MAX_WIDTH), args, MIN_WIDTH, MAX_WIDTH)
    right, right_way, right_offset = certify(eligible & at_both_ends(-MAX_WIDTH, -MIN_WIDTH), args, -MAX_WIDTH, -MIN_WIDTH)
    if fallback:
        # Use the legacy width/direction idea on individual segments, verifying
        # uninterrupted measured centres including the home lane. A fallback
        # never relaxes the veto for a signal or an actual junction.
        loose = (at, lateral, lengths <= 4.5, inside, alignment, miss, local_offset, span)
        may_extend = ordinary & (green_at > span + 5.)
        left_needed = may_extend & ~left & at_both_ends(2.60, 4.60)
        right_needed = may_extend & ~right & at_both_ends(-4.60, -2.60)
        # Segment-tracing sees fragments that the strict whole-piece policy
        # can discard. Prove its own home chain whenever a fallback side needs it.
        need_home = (left_needed | right_needed | (road & ~known_home)) & at_both_ends(-1.05, 1.05)
        fallback_home, _, _ = certify(need_home, loose, -1.05, 1.05, segments=True)
        known_home |= fallback_home
        can_trace = may_extend & fallback_home

        def try_side(needed, low, high, side, way, offset):
            extra, _, measured = certify(needed & fallback_home, loose, low, high, segments=True)
            return side | extra, way | extra, torch.where(extra[:, None], measured, offset)

        left, left_way, left_offset = try_side(left_needed, 2.60, 4.60, left, left_way, left_offset)
        right, right_way, right_offset = try_side(right_needed, -4.60, -2.60, right, right_way, right_offset)
        eligible |= can_trace & (left | right)
    usable = torch.stack((left, right), dim=1) & eligible[:, None]
    same_way = torch.stack((left_way, right_way), dim=1) & usable
    offsets = torch.stack((left_offset, right_offset), dim=1).masked_fill(~usable[..., None], 0.0)
    # A continuous but tight turn can be sampled without any abrupt route
    # vertex. Exclude a 60-degree heading excursion and turns sharper than
    # 35 degrees over ten metres from the ordinary-road stop-label regime.
    sharp = (((directions * directions[:, :1]).sum(-1) < .5) & near).any(1)
    start = cumulative - route_length
    _, later = _along(path, (start + 10.).clamp_max(span))
    sharp |= (((directions * later).sum(-1) < math.cos(math.radians(35))) & near).any(1)
    finite_map = (torch.isfinite(pieces).all((2, 3)) | ~inputs["lane_mask"][:, slots]).all(1)
    ordinary_road = road & known_home & ~sharp & finite_map
    # Even a disconnected or oppositely directed trace, or a singleton map
    # sample beside the home lane, invalidates a claim that no neighbour exists.
    full_map = inputs["lane_mask"].all(1)
    single_lane = ordinary_road & uncontrolled & (green_at > span + 5.) & ~hint & ~usable.any(1)
    packed = single_lane & full_map
    if packed.any():
        # At capacity, absence is evidence only inside the original packing
        # window and nearest-piece cutoff. Allow room for a candidate's first
        # measured vertex, up to half a coarse segment beyond its centreline.
        # This metadata is consumed only on source rows in the packed ego frame.
        radius = pieces[packed].norm(dim=-1).amin(-1)
        sorted_pack = (radius.diff(dim=1) >= -.1).all(1)
        reach = MAX_WIDTH + 1.5 + 4.5 / 2 + .10
        along = torch.minimum(cumulative[packed], torch.full_like(cumulative[packed], span))
        centres, _ = _along(path[packed], along)
        centres = torch.cat((torch.zeros_like(centres[:, :1]), centres), dim=1)
        x, y = centres.unbind(-1)
        rear_bound, forward_bound, side_bound = scene.LANE_WINDOW
        covered = ((x >= rear_bound + reach) & (x <= forward_bound - reach) & (y.abs() <= side_bound - reach)
                   & (centres.norm(dim=-1) <= radius[:, -1:] - reach)).all(1)
        single_lane[packed] = sorted_pack & covered
    red_or_stop = (controls[..., 2] > 0) | (controls[..., 5] > 0)
    stop_line = (ordinary_road[:, None] & ahead & red_or_stop & (control_side.abs() <= losses.LANE_HALF_WIDTH)
                 & (control_at <= cumulative[:, -1:]))
    stop_at = control_at.masked_fill(~stop_line, float("inf"))
    ambiguous = ~usable.any(1) & ~single_lane & ~stop_line.any(1)
    return offsets, same_way, usable, eligible, green_at, ambiguous, ordinary_road, single_lane, stop_at


def find_lanes(inputs, future, *, span=SPAN, fallback=False):
    """Find both usable neighbours through `span` route metres, including on bends.

    The packed map provides directed drivable centre lines. Their separation
    measures the available lateral positions. Boundary types, lane permissions
    and junction IDs are unavailable. A geometric crossing, fork, discontinuity
    or unconnected home lane prevents certification. Traffic is checked against
    the eventual candidate trajectory by the target generator. The first green
    line caps the finished manoeuvre. For obstacle correction, `fallback=True`
    also traces continuous same-direction segments on uncontrolled roads.
    """
    if not math.isfinite(span) or span <= 0:
        raise ValueError("pass corridor span must be positive and finite")
    station_count = math.ceil(span / STATION_SPACING) + 1
    stations = (torch.arange(station_count, device=future.device) * STATION_SPACING).clamp_max(span)
    chunks = []
    for start in range(0, len(future), 128):
        rows = slice(start, start + 128)
        chunks.append(_find({key: value[rows] for key, value in inputs.items()}, stations, span, fallback))
    return LaneCorridors(stations, *(torch.cat(values) for values in zip(*chunks)), fallback=fallback)


def make_passable(inputs, future, share, *, corridors=None):
    """Donate standing starts on existing same-direction corridors, keeping all recorded traffic."""
    from .train import STANDING_PASSES

    changed = torch.zeros(len(future), device=future.device, dtype=torch.bool)
    if share <= 0:
        return inputs, changed
    if corridors is None:
        corridors = find_lanes(inputs, future)
    can_donate = (corridors.usable & corridors.same_way).any(1) & (inputs["ego"][:, 0] > 0)
    changed = can_donate & (torch.rand(len(future), device=future.device) < share * STANDING_PASSES)
    ego = inputs["ego"].clone()
    ego[changed, 0] = 0.0
    return dict(inputs, ego=ego), changed

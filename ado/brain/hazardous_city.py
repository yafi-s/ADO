"""Deterministic, non-repeating Hazardous City Grand-Tour routes on Town05_Opt.

Provides three distinct ~1.55 km urban tours (variants 0, 1, 2) with zero repeated
non-junction (road_id, lane_id) stretches, clear 50 m departures, left and right turns,
signalized multi-lane intersections, and 8 well-spaced (140-230 m) guaranteed hazard sites
covering all six hazard kinds with both left-pass and right-pass lane changes.
"""
from collections import deque
from dataclasses import dataclass

from . import roam

DEFAULT_LENGTH = 1550.0
MIN_HAZARD_START_M = 120.0
MIN_HAZARD_END_MARGIN_M = 160.0
JUNCTION_CLEAR_BEFORE_M = 30.0
JUNCTION_CLEAR_AFTER_M = 40.0
MIN_SPACING_M = 140.0
MAX_SPACING_M = 230.0


@dataclass(frozen=True)
class TourSpec:
    """Deterministic Town05_Opt route and hazard schedule for one tour variant."""

    name: str
    start: tuple[int, int, float]
    plan: tuple[tuple[int, int], ...]
    sites: tuple[tuple[int, str], ...]


TOURS = {
    0: TourSpec(
        name="West-South Perimeter & East Boulevard",
        start=(42, -1, 0.5),
        plan=(
            (24, -1), (11, 1), (10, 1), (9, 1), (45, -1), (46, -1), (6, 1), (33, 1),
            (48, -1), (19, 1), (13, 2), (35, 4), (34, 4), (12, 4), (38, 4), (27, -2),
            (20, 1), (48, 1), (30, 1), (21, -1),
        ),
        sites=(
            (80, "stalled"),        # 160 m: R24 L-1 (right-pass)
            (175, "cones"),         # 350 m: R9  L1  (right-pass, +190 m)
            (274, "stalled"),       # 548 m: R46 L-1 (right-pass, +198 m)
            (372, "cones"),         # 744 m: R33 L1  (right-pass, +196 m)
            (456, "jaywalker"),     # 912 m: R19 L1  (oncoming, right sidewalk, +168 m)
            (528, "bystander"),     # 1056 m: R19 L1 (oncoming, right sidewalk, +144 m)
            (600, "double-parked"), # 1200 m: R34 L4 (left-pass kerbside, +144 m)
            (670, "slow-lead"),     # 1340 m: R34 L4 (left-pass, +140 m)
        ),
    ),
    1: TourSpec(
        name="East Boulevard, NE Residential & North Grid",
        start=(33, -2, 58.0),
        plan=(
            (15, 2), (14, 2), (13, 2), (35, 4), (34, 4), (12, 4), (38, 4), (27, -2),
            (20, 1), (48, 1), (30, 1), (21, -1), (41, -1), (42, -1), (24, -1), (11, 1),
            (10, 1), (9, 1), (8, 1), (4, 1), (45, 1),
        ),
        sites=(
            (100, "double-parked"), # 200 m: R34 L4  (left-pass kerbside)
            (185, "cones"),         # 370 m: R34 L4  (left-pass, +170 m)
            (275, "stalled"),       # 550 m: R38 L4  (left-pass, +180 m)
            (365, "cones"),         # 730 m: R38 L4  (left-pass, +180 m)
            (438, "jaywalker"),     # 876 m: R20 L1  (oncoming, right sidewalk, +146 m)
            (510, "bystander"),     # 1020 m: R20 L1 (oncoming, right sidewalk, +144 m)
            (590, "stalled"),       # 1180 m: R30 L1 (right-pass, +160 m)
            (688, "slow-lead"),     # 1376 m: R41 L-1 (right-pass, +196 m)
        ),
    ),
    2: TourSpec(
        name="Urban Core, East Avenue & West Arterial",
        start=(21, 2, 53.2),
        plan=(
            (30, -2), (33, -2), (15, 2), (14, 2), (19, -1), (48, 1), (30, 1), (21, -1),
            (41, -1), (42, -1), (24, -1), (11, 1), (10, 1), (9, 1), (8, 1), (4, 1),
            (45, 1), (44, 1), (2, 1), (1, 1), (0, 1),
        ),
        sites=(
            (68, "double-parked"),  # 136 m: R30 L-2 (left-pass kerbside)
            (141, "cones"),         # 282 m: R33 L-2 (left-pass, +146 m)
            (216, "jaywalker"),     # 432 m: R19 L-1 (oncoming, right sidewalk, +150 m)
            (288, "bystander"),     # 576 m: R19 L-1 (oncoming, right sidewalk, +144 m)
            (368, "stalled"),       # 736 m: R30 L1  (right-pass, +160 m)
            (471, "cones"),         # 942 m: R41 L-1 (right-pass, +206 m)
            (582, "stalled"),       # 1164 m: R24 L-1 (right-pass, +222 m)
            (668, "slow-lead"),     # 1336 m: R9  L1  (right-pass, +172 m)
        ),
    ),
}
VARIANTS = tuple(sorted(TOURS))


def _spec_for(variant):
    if isinstance(variant, bool) or not isinstance(variant, int) or variant not in TOURS:
        raise ValueError(f"Unknown hazardous-city variant {variant!r}; expected one of {VARIANTS}.")
    return TOURS[variant]


def has_right_sidewalk(wp):
    """True when `wp` has a valid right-hand sidewalk matching `roam.Hazard` placement rules."""
    carla = roam._carla()
    lane = wp.get_right_lane()
    for _ in range(6):
        if lane is None:
            return False
        if lane.lane_type == carla.LaneType.Sidewalk:
            return wp.transform.location.distance(lane.transform.location) > wp.lane_width / 2.0 + 1.0
        lane = lane.get_right_lane()
    return False


def _has_far_sidewalk(wp):
    carla = roam._carla()
    lane, count = wp.get_left_lane(), 0
    while lane is not None:
        count += 1
        if lane.lane_type == carla.LaneType.Sidewalk:
            return count <= 8
        lane = lane.get_right_lane() if lane.lane_id * wp.lane_id < 0 else lane.get_left_lane()
    return False


def _reaches_goal(option, src_key, goal, max_steps=35):
    """True when following `option` across the current junction enters `goal` directly."""
    queue = deque([(option, 0)])
    seen = set()
    while queue:
        wp, depth = queue.popleft()
        key = (wp.road_id, wp.lane_id)
        if not wp.is_junction and key != src_key:
            if key == goal:
                return True
            continue
        if depth >= max_steps:
            continue
        for nxt in wp.next(roam.STEP):
            tag = (nxt.road_id, nxt.lane_id, round(nxt.s, 1))
            if tag not in seen:
                seen.add(tag)
                queue.append((nxt, depth + 1))
    return False


def _non_junction_stretches(wps):
    stretches, i = [], 0
    while i < len(wps):
        if wps[i].is_junction:
            i += 1
            continue
        key = (wps[i].road_id, wps[i].lane_id)
        j = i
        while j < len(wps) and not wps[j].is_junction and (wps[j].road_id, wps[j].lane_id) == key:
            j += 1
        stretches.append(key)
        i = j
    return stretches


def hazardous_route(road_map, variant=0, length=DEFAULT_LENGTH):
    """Build one deterministic, non-repeating Town05_Opt tour of `carla.Waypoint`s spaced at `roam.STEP`."""
    if length <= 0:
        raise ValueError(f"Route length must be positive, got {length!r}.")
    spec = _spec_for(variant)
    start_wp = road_map.get_waypoint_xodr(*spec.start)
    if start_wp is None or start_wp.is_junction:
        raise RuntimeError(
            f"hazardous_route variant {variant} requires Town05_Opt OpenDRIVE geometry at {spec.start}."
        )
    wps = [start_wp]
    visited = {(start_wp.road_id, start_wp.lane_id)}
    target_idx = 0
    while (len(wps) - 1) * roam.STEP < length:
        cur = wps[-1]
        options = sorted(cur.next(roam.STEP), key=lambda w: (w.road_id, w.lane_id))
        if not options:
            raise RuntimeError(f"Route variant {variant} ended prematurely at {(len(wps) - 1) * roam.STEP:.1f} m.")
        if len(options) == 1:
            nxt = options[0]
        else:
            goal = spec.plan[target_idx] if target_idx < len(spec.plan) else None
            src_key = (cur.road_id, cur.lane_id)
            chosen = next((o for o in options if goal is not None and _reaches_goal(o, src_key, goal)), None)
            if chosen is None:
                unseen = [o for o in options if (o.road_id, o.lane_id) not in visited]
                chosen = unseen[0] if unseen else options[0]
            nxt = chosen
        wps.append(nxt)
        if not nxt.is_junction:
            visited.add((nxt.road_id, nxt.lane_id))
            if target_idx < len(spec.plan) and (nxt.road_id, nxt.lane_id) == spec.plan[target_idx]:
                target_idx += 1

    if any(wp.is_junction for wp in wps[:26]):
        raise RuntimeError(f"Route variant {variant} entered a junction within the first 50 m.")
    stretches = _non_junction_stretches(wps)
    if len(stretches) != len(set(stretches)):
        raise RuntimeError(f"Route variant {variant} repeated a non-junction (road_id, lane_id) stretch.")
    return wps


def _plain_road_clear(wps, index):
    before = int(round(JUNCTION_CLEAR_BEFORE_M / roam.STEP))
    after = int(round(JUNCTION_CLEAR_AFTER_M / roam.STEP))
    if index < before or index + after >= len(wps):
        return False
    return not any(wp.is_junction for wp in wps[index - before : index + after + 1])


def hazardous_sites(wps, variant=0):
    """Return sorted `(waypoint_index, hazard_kind)` pairs verified for `wps` and `variant`."""
    spec = _spec_for(variant)
    if not wps:
        raise ValueError("Route waypoints cannot be empty.")
    max_station = (len(wps) - 1) * roam.STEP - MIN_HAZARD_END_MARGIN_M
    sites = sorted(spec.sites, key=lambda item: item[0])
    pass_sides = set()
    kinds = set()
    for pos, (index, kind) in enumerate(sites):
        station = index * roam.STEP
        if station < MIN_HAZARD_START_M or station > max_station:
            raise ValueError(
                f"Variant {variant} site {index} ({station:.1f} m) outside [{MIN_HAZARD_START_M}, {max_station:.1f}] m."
            )
        if not _plain_road_clear(wps, index):
            raise ValueError(f"Variant {variant} site {index} ({kind}) is not clear of junctions (-30/+40 m).")
        wp = wps[index]
        if kind in roam.PASSING:
            beside = roam.lane_beside(wp)
            if beside not in ("left", "right"):
                raise ValueError(f"Variant {variant} site {index} ({kind}) has lane_beside={beside!r}.")
            if kind == "cones":
                ahead = wp.next(5.0)
                if not ahead or ahead[0].is_junction or roam.lane_beside(ahead[0]) != beside:
                    raise ValueError(f"Variant {variant} cones taper at {index} does not stay on plain multi-lane road.")
            pass_sides.add(beside)
        elif kind in ("jaywalker", "bystander"):
            if not has_right_sidewalk(wp):
                raise ValueError(f"Variant {variant} site {index} ({kind}) lacks a valid right sidewalk.")
            if kind == "jaywalker" and not _has_far_sidewalk(wp):
                raise ValueError(f"Variant {variant} jaywalker at {index} lacks a far-side sidewalk.")
        else:
            raise ValueError(f"Unknown hazard kind {kind!r}.")
        if pos > 0:
            gap = (index - sites[pos - 1][0]) * roam.STEP
            if not (MIN_SPACING_M <= gap <= MAX_SPACING_M):
                raise ValueError(
                    f"Variant {variant} hazard spacing {gap:.1f} m outside [{MIN_SPACING_M}, {MAX_SPACING_M}] m."
                )
        kinds.add(kind)
    if kinds != set(roam.HAZARDS):
        raise ValueError(f"Variant {variant} missing hazard kinds: {sorted(set(roam.HAZARDS) - kinds)}.")
    if pass_sides != {"left", "right"}:
        raise ValueError(f"Variant {variant} must include both left-pass and right-pass hazards, got {pass_sides}.")
    return sites

"""Per-transition replay scoring in CARLA world coordinates.

Contacts use the four separating axes of the physical boxes. At overlap onset
the previous separating axis identifies the impact face. Motion of each box's
support on that axis estimates which party closed the gap, including rotation.
A flank/rear impact dominated by the road user's motion stays suppressed for
the episode. Indistinguishable motion is reported separately. These estimates
describe sampled poses, not impulses or a continuous collision simulation.
"""

from bisect import bisect_right

import numpy as np

from ..contacts import PAIR_WINDOW_S
from ..roam import RED_PAST, RIGHT_ON_RED_PACE, RIGHT_ON_RED_STOP_WITHIN, RIGHT_TURN_DEG
from .data import DT


_BY_KIND = ("vehicle_contacts", "pedestrian_contacts", "cyclist_contacts", "object_contacts")
_SCORED = ("progress_m", "contacts", *_BY_KIND, "red_lights", "offroad", "oncoming")
_DIAGNOSTIC = ("right_on_red", "unknown_light_crossings", "ambiguous_contacts", "out_of_recording")


def outside_recording(ego, recorded_ego):
    """Vehicle-origin distance in metres, at the same recorded tick."""
    return np.hypot(ego[:, 0] - recorded_ego[:, 0], ego[:, 1] - recorded_ego[:, 1]) > 45.


def combine_reward(terms, weights):
    """Linear combination requested by the caller. A coverage cut always has zero reward.

    contacts is the sum of its four kind-specific terms, so using both adds
    their weights. Recorded diagnostics have no influence unless named.
    """
    reward = np.zeros_like(terms["progress_m"], dtype=np.float64)
    for key, weight in weights.items():
        if key not in terms:
            raise ValueError(f"unknown reward term {key!r}")
        if not np.isscalar(weight) or not np.isfinite(weight):
            raise ValueError(f"weight for {key!r} must be finite")
        reward += float(weight) * terms[key]
    return np.where(terms["out_of_recording"], 0., reward)


def _box(pose, offsets, half):
    angle = np.deg2rad(pose[..., 2].astype(np.float64))
    cos, sin = np.cos(angle), np.sin(angle)
    basis = np.stack((cos, sin, -sin, cos), axis=-1).reshape((*cos.shape, 2, 2))
    centre = pose[..., :2] + (offsets[..., None] * basis).sum(axis=-2)
    return centre, basis, half


def _radius(box, axes):
    projections = np.matmul(axes, box[1].swapaxes(-1, -2))
    return (np.abs(projections) * box[2][..., None, :]).sum(axis=-1)


def _gaps(ego, actor):
    axes = np.concatenate((ego[1], actor[1]), axis=-2)
    delta = ((actor[0] - ego[0])[..., None, :] * axes).sum(axis=-1)
    gaps = np.abs(delta) - _radius(ego, axes) - _radius(actor, axes)
    return gaps, axes * np.where(delta < 0, -1, 1)[..., None]


def _impact(old_ego, ego, old_actor, actor):
    """Return 'ego', 'passive', 'ambiguous', or 'ongoing'."""
    gaps, axes = _gaps(old_ego, old_actor)
    direction = int(np.argmax(gaps))
    if gaps[direction] <= 1e-7:
        return "ongoing"
    axis = axes[direction:direction + 1]
    ego_motion = ((ego[0] - old_ego[0]) @ axis[0] + (_radius(ego, axis) - _radius(old_ego, axis))[0])
    actor_motion = ((old_actor[0] - actor[0]) @ axis[0] + (_radius(actor, axis) - _radius(old_actor, axis))[0])
    # A corner contact can start through simultaneous motion on two axes. Avoid
    # charging a driver whose front is carried parallel to an incoming flank.
    if ego_motion <= 1e-5:
        return "passive" if actor_motion > 1e-5 else "ambiguous"
    if actor_motion <= 1e-5 or axis[0] @ old_ego[1][0] > 0.8:
        return "ego"
    if abs(ego_motion - actor_motion) <= 1e-4:
        return "ambiguous"
    return "ego" if ego_motion > actor_motion else "passive"


def _match_tracks(tracks, tick, poses, kinds, ids):
    """One-to-one recording associations, independent of source slot order.

    A track is (last observed tick, kind, known ID or -1, last pose). Exact ID
    wins. Anonymous matches use constant-velocity prediction, box dimensions,
    local box offset, heading and velocity. A near tie is ambiguous.
    """
    observed = np.flatnonzero(kinds)
    by_id = {ids[slot]: slot for slot in observed if ids[slot] >= 0}
    matches, pending = {}, []
    for key, track in tracks.items():
        previous_id = track[2]
        if previous_id >= 0 and previous_id in by_id:
            matches[by_id[previous_id]] = key
        else:
            pending.append((key, track))
    available = np.asarray([s for s in observed if s not in matches], dtype=np.intp)
    candidates = []
    for key, (last, kind, ident, old) in pending:
        slots = available[kinds[available] == kind]
        if ident >= 0:
            slots = slots[ids[slots] < 0]
        if not len(slots):
            continue
        elapsed = (tick - last) * DT
        new = poses[slots]
        error = np.linalg.norm(new[:, :2] - old[:2] - elapsed * old[3:5], axis=1)
        gate = (error <= min(4., 0.65 + 2.5 * elapsed)) & (np.max(np.abs(new[:, 5:9] - old[5:9]), axis=1) <= .25)
        angle = np.abs((new[:, 2] - old[2] + 180.) % 360. - 180.)
        velocity = np.linalg.norm(new[:, 3:5] - old[3:5], axis=1)
        cost = error + 0.02 * angle + 0.1 * velocity + min(elapsed, 5.) * 0.05
        candidates.extend((float(cost[i]), key, int(slots[i])) for i in np.flatnonzero(gate))
    used, ambiguous = set(), set()
    best_key, best_slot = {}, {}
    for cost, key, slot in sorted(candidates):
        if key not in used and slot not in matches:
            matches[slot] = key
            used.add(key)
            best_key[key], best_slot[slot] = (cost, slot), cost
        else:
            if slot in best_slot and cost - best_slot[slot] <= .05:
                ambiguous.add(slot)
            if key in best_key and cost - best_key[key][0] <= .05:
                ambiguous.update((slot, best_key[key][1]))
    return matches, ambiguous


def _red_state(stop, points, states):
    # Both coordinates record the stop waypoint. A half-metre tolerance admits
    # rounding while separating nearby approaches. Equidistant lights can be
    # multiple stop points or IDs: a conflicting state is unobservable.
    distance = np.square(points - stop).sum(axis=-1)
    occupied = states != 0
    if not np.any(occupied):
        return 0
    nearest = distance[occupied].min()
    if nearest > 0.5 ** 2:
        return 0
    tied = states[occupied & (np.abs(distance - nearest) < 1e-8)]
    return int(tied[0]) if np.all(tied == tied[0]) else 0


class ReplayScorer:
    """Independent episode history for a fixed-size batch. Counters are per tick.

    Progress is signed route metres. Offroad and oncoming are one-tick indicators.
    Contacts sum the four per-kind counts. Right-on-red, unobserved lights,
    ambiguous contacts, and exits beyond 45 m are diagnostics. A cut transition
    yields zero scored terms. Anonymous identities can be lost if an actor moves
    beyond the kinematic matching tolerance while absent from the recording.
    """

    def __init__(self, bank, map_pack, routes, size, margin=0.):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("margin must be finite and nonnegative")
        self.bank, self.map, self.routes, self.margin = bank, map_pack, routes, margin
        scenarios = bank.scenarios
        self.offsets = np.asarray([s.ego_offset for s in scenarios])
        self.halves = np.asarray([s.ego_half for s in scenarios])
        # Retain only touched actors. Stable-ID scenes need no track prediction.
        self.has_anonymous = {}
        self.tracks = {}
        self.next_key = -2
        self.recorded_approaches = {}
        self.turns = []
        for route, scene in zip(routes, scenarios):
            stops = scene.route_signals[:, 0]
            _, before = route.at(stops - 10.)
            _, after = route.at(stops + 30.)
            self.turns.append((after - before + 180.) % 360. - 180.)
        self.slow = np.zeros((size, max((len(t) for t in self.turns), default=0)), bool)
        self.history = [{} for _ in range(size)]

    def _recorded_slow(self, sid, signal, ticks):
        """Whether this recorded approach already slowed by each requested tick.

        Store state changes at their first tick, extending a signal's prefix
        only as far as requested. Earlier resets binary-search those changes.
        An invalid tick or exit from the approach begins a fresh history.
        """
        scene = self.bank.scenarios[sid]
        end = int(np.max(ticks)) + 1
        start, changes = self.recorded_approaches.get((sid, signal), (0, []))
        if end > start:
            front = scene.station[start:end].astype(np.float64) + self.halves[sid, 0]
            gap = scene.route_signals[signal, 0] + RED_PAST - front
            approach = scene.tick_ok[start:end] & (gap > 0.) & (gap < RIGHT_ON_RED_STOP_WITHIN)
            velocity = scene.ego[start:end, 3:5].astype(np.float64)
            slowed = approach & (np.hypot(velocity[:, 0], velocity[:, 1]) < RIGHT_ON_RED_PACE)
            index = np.arange(1, len(front) + 1)
            prior = bool(len(changes) % 2)
            last_slow = np.maximum.accumulate(np.where(slowed, index, 0 if prior else -2))
            last_exit = np.maximum.accumulate(np.where(approach, -1, index))
            state = last_slow > last_exit
            changes.extend((start + np.flatnonzero(state != np.r_[prior, state[:-1]])).tolist())
            self.recorded_approaches[sid, signal] = end, changes
        return np.fromiter((bisect_right(changes, tick) % 2 for tick in ticks), bool, count=len(ticks))

    def reset(self, slots, scenario_ids, ticks, ego, station, frames=None):
        slots, scenario_ids, ticks = np.asarray(slots), np.asarray(scenario_ids), np.asarray(ticks)
        self.slow[slots] = False
        for slot in slots:
            self.history[slot].clear()
            self.tracks.pop(slot, None)
        if frames is None:
            frames = self.bank.gather(scenario_ids, ticks)
        rows, actors, _, _ = self._overlaps(scenario_ids, ego, frames, np.ones(len(slots), bool))
        for row, actor in zip(rows, actors):
            slot, sid = slots[row], scenario_ids[row]
            tick = int(ticks[row])
            key = self._contact_key(slot, sid, tick, row, actor, frames, {})
            # Episode entry provides no impact history. Do not invent an onset.
            # A moving overlapping actor may already be passing through the ego.
            moving_actor = np.hypot(*frames.actors[row, actor, 3:5]) > 1e-5
            self.history[slot][key] = (tick, bool(moving_actor))
        speed = np.hypot(ego[:, 3], ego[:, 4])
        recorded = frames.tick_ok & (ticks > 0) & (frames.station == station) & np.all(frames.ego == ego, axis=1)
        for sid in np.unique(scenario_ids):
            group = np.flatnonzero(scenario_ids == sid)
            stops = self.bank.scenarios[sid].route_signals[:, 0]
            gap = stops + RED_PAST - (station[group, None] + self.halves[sid, 0])
            approach = (gap >= 0.) & (gap < RIGHT_ON_RED_STOP_WITHIN)
            slow = approach & (speed[group, None] < RIGHT_ON_RED_PACE)
            history = approach & (gap > 0.) & ~slow & recorded[group, None]
            for signal in np.flatnonzero(history.any(axis=0)):
                rows = np.flatnonzero(history[:, signal])
                slow[rows, signal] = self._recorded_slow(sid, signal, ticks[group[rows]])
            self.slow[slots[group], :len(stops)] = slow

    def _signals(self, rows, sid, prev_station, station, speed, frame, terms):
        signals = self.bank.scenarios[sid].route_signals
        if not len(signals):
            return
        line = signals[:, 0] + RED_PAST
        front = station[rows, None] + self.halves[sid, 0]
        before = prev_station[rows, None] + self.halves[sid, 0]
        gap = line - front
        slow = self.slow[rows, :len(line)]
        slow |= (gap >= 0) & (gap < RIGHT_ON_RED_STOP_WITHIN) & (speed[rows, None] < RIGHT_ON_RED_PACE)
        crosses = (before < line) & (gap <= 0) & (gap > -6.)
        for index, signal in zip(*np.nonzero(crosses)):
            row = rows[index]
            state = _red_state(signals[signal, 1:3], frame.lights[row], frame.light_state[row])
            if state == 1:
                legal = self.turns[sid][signal] > RIGHT_TURN_DEG and slow[index, signal]
                terms["right_on_red" if legal else "red_lights"][row] += 1
            elif state == 0:
                terms["unknown_light_crossings"][row] += 1
        slow[crosses] = False
        self.slow[rows, :len(line)] = slow

    def _overlaps(self, ids, ego, frame, allowed):
        # Circumscribed radii include offsets. Only nearby actors need SAT.
        a = frame.actors
        er = np.hypot(*self.offsets[ids].T) + np.hypot(*self.halves[ids].T)
        ar = np.hypot(a[..., 5] + self.margin, a[..., 6] + self.margin) + np.hypot(a[..., 7], a[..., 8])
        close = np.square(a[..., :2] - ego[:, None, :2]).sum(-1) <= np.square(er[:, None] + ar)
        rows, slots = np.nonzero((frame.actor_kind != 0) & allowed[:, None] & close)
        if not len(rows):
            return rows, slots, None, None
        actors = a[rows, slots]
        eb = _box(ego[rows], self.offsets[ids[rows]], self.halves[ids[rows]])
        ab = _box(actors, actors[:, 7:9], actors[:, 5:7] + self.margin)
        gaps, _ = _gaps(eb, ab)
        hit = np.max(gaps, axis=1) <= 1e-7
        return rows[hit], slots[hit], tuple(b[hit] for b in eb), tuple(b[hit] for b in ab)

    def _contact_key(self, row, sid, tick, frame_row, slot, frame, match):
        if slot in match:
            return match[slot]
        ident = int(frame.actor_id[frame_row, slot])
        if sid not in self.has_anonymous:
            scene = self.bank.scenarios[sid]
            self.has_anonymous[sid] = ident < 0 or bool(np.any((scene.actor_kind != 0) & (scene.actor_id < 0)))
        key = ident
        if key < 0:
            key = self.next_key
            self.next_key -= 1
        if self.has_anonymous[sid]:
            track = (tick, frame.actor_kind[frame_row, slot], ident, frame.actors[frame_row, slot].copy())
            self.tracks.setdefault(row, {})[key] = track
        return key

    def _follow_touched(self, ticks, frame, out):
        # Continue tracks through separation even when the actor moves out of
        # contact. Keep a numeric pose snapshot only for actors already touched.
        matched = {}
        for row, tracks in self.tracks.items():
            if out[row]:
                continue
            match, ambiguous = _match_tracks(tracks, ticks[row], frame.actors[row], frame.actor_kind[row], frame.actor_id[row])
            matched[row] = match, ambiguous
            for slot, key in match.items():
                ident = int(frame.actor_id[row, slot])
                if ident < 0:
                    ident = tracks[key][2]
                tracks[key] = (ticks[row], frame.actor_kind[row, slot], ident, frame.actors[row, slot].copy())
        return matched

    def _contacts(self, ids, ticks, prev_ego, ego, speed, prev_frame, frame, terms):
        a = frame.actors
        out = terms["out_of_recording"]
        rows, slots, eb, ab = self._overlaps(ids, ego, frame, ~out)
        matched = self._follow_touched(ticks, frame, out)
        previous_matches = {}
        for i, (row, slot) in enumerate(zip(rows, slots)):
            sid, tick = ids[row], int(ticks[row])
            ident = int(frame.actor_id[row, slot])
            match, ambiguous = matched.get(row, ({}, ()))
            key = self._contact_key(row, sid, tick, row, slot, frame, match)
            history = self.history[row]
            last, ignored = history.get(key, (-np.inf, False))
            history[key] = (tick, ignored)
            if ignored or tick - last <= 1:
                continue
            old_slots = np.flatnonzero((prev_frame.actor_kind[row] != 0) & (prev_frame.actor_id[row] == ident))
            uncertain = slot in ambiguous
            old_slot = None
            if ident >= 0 and len(old_slots) == 1:
                old_slot = old_slots[0]
            elif self.has_anonymous[sid]:
                if (sid, tick) not in previous_matches:
                    old_tracks = {j: (tick - 1, prev_frame.actor_kind[row, j], prev_frame.actor_id[row, j],
                                      prev_frame.actors[row, j]) for j in np.flatnonzero(prev_frame.actor_kind[row])}
                    previous_matches[sid, tick] = _match_tracks(old_tracks, tick, a[row], frame.actor_kind[row], frame.actor_id[row])
                prev_match, prev_ambiguous = previous_matches[sid, tick]
                old_slot = prev_match.get(slot)
                uncertain |= slot in prev_ambiguous
            if not uncertain and old_slot is not None:
                old = prev_frame.actors[row, old_slot]
            else:
                terms["ambiguous_contacts"][row] += 1
                history[key] = (tick, True)
                continue
            old_box = _box(old, old[7:9], old[5:7] + self.margin)
            old_ego = _box(prev_ego[row], self.offsets[sid], self.halves[sid])
            result = _impact(old_ego, tuple(b[i] for b in eb), old_box, tuple(b[i] for b in ab))
            if result == "ego":
                if speed[row] > 0.5 and (tick - last) * DT > PAIR_WINDOW_S:
                    terms["contacts"][row] += 1
                    terms[_BY_KIND[frame.actor_kind[row, slot] - 1]][row] += 1
            elif result in ("passive", "ambiguous"):
                history[key] = (tick, True)
                terms["ambiguous_contacts"][row] += int(result == "ambiguous")

    def step(self, scenario_ids, new_ticks, prev_ego, ego, prev_station, station, previous_frame, frame):
        ids = np.asarray(scenario_ids)
        ticks = np.asarray(new_ticks)
        size = len(ids)
        terms = {k: np.zeros(size, np.int32) for k in (*_SCORED, *_DIAGNOSTIC)}
        out = outside_recording(ego, frame.ego)
        terms["out_of_recording"] = out
        terms["progress_m"] = np.where(out, 0., station - prev_station)
        speed = np.hypot(ego[:, 3], ego[:, 4])
        xy = ego[:, :2]
        # Raster coordinates use CARLA vehicle origin; array indexed [y,x].
        ix, iy = np.floor((xy - self.map.origin) / self.map.cell).astype(np.int64).T
        h, w = self.map.lane_type.shape
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        lane = np.where(inside, self.map.lane_type[iy, ix], 0)
        error = np.abs((self.map.lane_yaw_deg[iy, ix] - ego[:, 2] + 180.) % 360. - 180.)
        terms["oncoming"][:] = ~out & (lane == 1) & ~self.map.junction[iy, ix] & (error > 120.)
        for sid in np.unique(ids):
            rows = np.flatnonzero((ids == sid) & ~out)
            if not len(rows):
                continue
            route_xy, _ = self.routes[sid].at(station[rows])
            astray = np.linalg.norm(xy[rows] - route_xy, axis=-1) > 2.5
            terms["offroad"][rows] = astray & np.isin(lane[rows], (0, 2))
            self._signals(rows, sid, prev_station, station, speed, frame, terms)
        self._contacts(ids, ticks, prev_ego, ego, speed, previous_frame, frame, terms)
        return terms

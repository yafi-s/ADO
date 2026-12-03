"""Per-transition replay scoring in CARLA world coordinates.

Contacts use the four separating axes of the physical boxes. At overlap onset
the previous separating axis identifies the impact face. Motion of each box's
support on that axis estimates which party closed the gap, including rotation.
A flank/rear impact dominated by the road user's motion stays suppressed for
the episode. Indistinguishable motion is reported separately. These estimates
describe sampled poses, not impulses or a continuous collision simulation.
"""

import numpy as np

from ..contacts import PAIR_WINDOW_S
from ..roam import RED_PAST, RIGHT_ON_RED_PACE, RIGHT_ON_RED_STOP_WITHIN, RIGHT_TURN_DEG
from .contact_geometry import box as _box, gaps as _gaps, impact, nearest_gap, overlap_side
from .contact_tracks import TouchedTracks, previous_slots
from .data import DT


_BY_KIND = ("vehicle_contacts", "pedestrian_contacts", "cyclist_contacts", "object_contacts")
_SCORED = ("progress_m", "contacts", *_BY_KIND, "red_lights", "offroad", "oncoming")
_DIAGNOSTIC = ("right_on_red", "unseen_red", "unknown_light_crossings", "ambiguous_contacts", "out_of_recording")
SEEN_LEAD_TICKS = 10
SEEN_WINDOW_TICKS = 60
SEEN_BRAKE_MPS2 = 4.0             # a warning counts only if the car could still stop at this braking ...
SEEN_MARGIN_M = 1.0               # ... with this much room to spare before the stop point
_TIMELY_WARNING = np.uint64((1 << (SEEN_WINDOW_TICKS + 1)) - (1 << SEEN_LEAD_TICKS))
_STOP_MATCH_M = .5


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


def _red_states(stops, points, states, present=None):
    """Read the nearest occupied stop within half a metre, rejecting conflicting ties."""
    if states.shape[1] == 0:
        return np.zeros(len(stops), np.int8)
    distance = np.square(points - stops[:, None]).sum(axis=-1)
    if present is None:
        present = states != 0
    distance = np.where(present, distance, np.inf)
    rows = np.arange(len(stops))
    nearest = distance.argmin(axis=1)
    best = distance[rows, nearest]
    chosen = states[rows, nearest]
    tied = distance <= best[:, None] + 1e-8
    consistent = np.all(~tied | (states == chosen[:, None]), axis=1)
    return np.where((best <= _STOP_MATCH_M ** 2) & consistent, chosen, 0)


# Integer columns keep per-episode state compact and maskable.
_REASONS = (None, "passive", "ambiguous", "cooldown", "starts_overlapped", "no_previous_observation", "low_ego_speed")
_PASSIVE, _AMBIGUOUS, _COOLDOWN, _START, _UNSEEN, _SLOW = range(1, 7)
_KINDS = ("vehicle", "pedestrian", "cyclist", "object")
_EMPTY = np.iinfo(np.int64).min


class _ContactHistory:
    """Grow columns only when an episode touches new identities."""

    def __init__(self, size):
        self.keys = np.full((size, 2), _EMPTY, np.int64)
        self.last = np.full((size, 2), -10**12, np.int64)
        self.ignore = np.zeros((size, 2), np.int8)
        self.count = np.zeros(size, np.intp)
        self.tracks = TouchedTracks(size, 2)

    def reset(self, rows):
        self.keys[rows] = _EMPTY
        self.count[rows] = 0
        self.tracks.reset(rows)

    def locate(self, rows, keys):
        matches = self.keys[rows] == keys[:, None]
        index = np.argmax(matches, axis=1)
        new = ~matches.any(axis=1)
        if new.any():
            new_rows = rows[new]
            order = np.argsort(new_rows, kind="stable")
            sorted_rows = new_rows[order]
            first = np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]
            positions = np.arange(len(order))
            rank = positions - np.maximum.accumulate(np.where(first, positions, 0))
            added = np.empty_like(rank)
            added[order] = self.count[sorted_rows] + rank
            index[new] = added
            np.add.at(self.count, new_rows, 1)
            width = int(added.max()) + 1
            if width > self.keys.shape[1]:
                width = max(width, 2 * self.keys.shape[1])
                extend = ((0, 0), (0, width - self.keys.shape[1]))
                self.tracks.grow(width)
                self.keys = np.pad(self.keys, extend, constant_values=_EMPTY)
                self.last = np.pad(self.last, extend)
                self.ignore = np.pad(self.ignore, extend)
            self.keys[new_rows, added] = keys[new]
            self.last[new_rows, added] = -10**12
            self.ignore[new_rows, added] = 0
        return index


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
        self.signal_order = [np.argsort(s.route_signals[:, 0], kind="stable") for s in scenarios]
        self.signal_lines = [s.route_signals[order, 0].astype(float) + RED_PAST
                             for s, order in zip(scenarios, self.signal_order)]
        self.recorded_approaches = {}
        self.turns = []
        self.previous_pass = []
        for route, scene, order in zip(routes, scenarios, self.signal_order):
            stops = scene.route_signals[:, 0]
            _, before = route.at(stops - 10.)
            _, after = route.at(stops + 30.)
            self.turns.append((after - before + 180.) % 360. - 180.)
            # The same physical stop may occur several times along a looping route.
            previous = np.empty(len(stops))
            last = {}
            for i in order:
                point = tuple(scene.route_signals[i, 1:])
                previous[i] = last.get(point, -np.inf)
                last[point] = float(stops[i]) + RED_PAST
            self.previous_pass.append(previous)
        self.slow_tick = np.full((size, max((len(t) for t in self.turns), default=0)), -2, np.int64)
        self.seen_history = np.zeros(self.slow_tick.shape, np.uint64)
        self.contacts = _ContactHistory(size)
        self.last_events = {}
        self.last_gap_m = None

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
        return (np.searchsorted(changes, ticks, side="right") % 2).astype(bool)

    def reset(self, slots, scenario_ids, ticks, ego, station, frames=None, *, details=False,
              recorded_history=True, seed=True, new_episode=True):
        """Clear selected slots and optionally seed their release poses.

        Warm-start callers set seed=False. Report gaps describe the supplied
        endpoints, even when entry history is empty pending policy release.
        """
        slots, ids, ticks = np.asarray(slots), np.asarray(scenario_ids), np.asarray(ticks)
        if new_episode:
            self.seen_history[slots] = 0
        self.slow_tick[slots] = -2
        self.contacts.reset(slots)
        if not seed and not details:
            return {}, None
        if frames is None:
            frames = self.bank.gather(ids, ticks)
        allowed = frames.tick_ok & ~outside_recording(ego, frames.ego)
        release_gap = nearest_gap(ids, ego, frames, allowed, self.offsets, self.halves) if details else None
        events = {}
        if not seed:
            return events, release_gap
        rows, actors, eb, ab = self._overlaps(ids, ego, frames, allowed)
        if len(rows):
            keys = self._new_keys(ticks, rows, actors, frames)
            entry = self.contacts.locate(slots[rows], keys)
            self.contacts.tracks.remember(slots[rows], entry, ticks[rows], frames, rows, actors)
            self.contacts.last[slots[rows], entry] = ticks[rows]
            moving = np.hypot(frames.actors[rows, actors, 3], frames.actors[rows, actors, 4]) > 1e-5
            self.contacts.ignore[slots[rows], entry] = np.where(moving, _START, 0)
            if details:
                sides = overlap_side(eb, ab)
                for i, (row, actor) in enumerate(zip(rows, actors)):
                    self._event(events, slots[row], ticks[row], frames, row, actor, keys[i], ego[row], sides[i],
                                _START, self.contacts.tracks.ident[slots[row], entry[i]])
        speed = np.hypot(ego[:, 3], ego[:, 4])
        recorded = recorded_history & frames.tick_ok & (ticks > 0) & (frames.station == station) & np.all(frames.ego == ego, axis=1)
        for sid in np.unique(ids[allowed]):
            group = np.flatnonzero((ids == sid) & allowed)
            rows, signals, gap = self._near_signals(sid, group, station, 0.)
            slow = speed[rows] < RIGHT_ON_RED_PACE
            lookup = (gap > 0.) & ~slow & recorded[rows]
            for signal in np.unique(signals[lookup]):
                take = lookup & (signals == signal)
                slow[take] = self._recorded_slow(sid, signal, ticks[rows[take]])
            self.slow_tick[slots[rows[slow]], signals[slow]] = ticks[rows[slow]]
        return events, release_gap

    def _near_signals(self, sid, rows, station, min_gap):
        """Only enumerate stop lines in each ego's local station interval."""
        lines = self.signal_lines[sid]
        nose = station[rows] + self.halves[sid, 0]
        lo = np.searchsorted(lines, nose + min_gap)
        hi = np.searchsorted(lines, nose + RIGHT_ON_RED_STOP_WITHIN)
        counts = hi - lo
        indices = np.repeat(np.arange(len(rows)), counts)
        starts = np.cumsum(counts) - counts
        positions = lo[indices] + np.arange(len(indices)) - starts[indices]
        return rows[indices], self.signal_order[sid][positions], lines[positions] - nose[indices]

    def _record_warnings(self, ids, station, speed, frame):
        """Bit n records a warning shown n ticks before the upcoming endpoint, while the car could still stop."""
        if not self.seen_history.size:
            return
        seen = getattr(frame, "light_seen", None)
        if seen is None:
            seen = frame.light_state
        cars, lights = np.nonzero(frame.tick_ok[:, None] & ((seen == 1) | (seen == 2)))
        for sid in np.unique(ids[cars]):
            stops = self.bank.scenarios[sid].route_signals
            take = ids[cars] == sid
            group = cars[take]
            xy = frame.lights[group, lights[take]]
            # Only a stop near a listed warning can match. Use the current visit
            # on a loop; an earlier sighting on a bend may be well outside the
            # last 15 route metres used for the right-turn slowdown.
            near = (np.abs(xy[:, None] - stops[:, 1:]) <= _STOP_MATCH_M).all(axis=2)
            nose = station[group, None] + self.halves[sid, 0]
            line = stops[:, 0].astype(float) + RED_PAST
            i, sig = np.nonzero(near & (nose >= self.previous_pass[sid]) & (nose < line))
            rows = group[i]
            if len(rows):
                present = (frame.light_state[rows] != 0) | (seen[rows] != 0)
                states = _red_states(stops[sig, 1:], frame.lights[rows], seen[rows], present)
                shown = (states == 1) | (states == 2)
                room = stops[sig, 0].astype(float) - nose[i, 0]
                shown &= room >= speed[rows] ** 2 / (2. * SEEN_BRAKE_MPS2) + SEEN_MARGIN_M
                self.seen_history[rows[shown], sig[shown]] |= np.uint64(1)
        # The action's input is now one tick old at the endpoint being scored.
        self.seen_history <<= 1

    def _signals(self, group, sid, ticks, prev_station, station, speed, frame, terms, events):
        rows, sig, gap = self._near_signals(sid, group, station, -6.)
        if not len(rows):
            return
        signals = self.bank.scenarios[sid].route_signals
        previous_slow = self.slow_tick[rows, sig] == ticks[rows] - 1
        slow = previous_slow | ((gap >= 0.) & (speed[rows] < RIGHT_ON_RED_PACE))
        remember = slow & (gap >= 0.)
        self.slow_tick[rows[remember], sig[remember]] = ticks[rows[remember]]
        previous_gap = signals[sig, 0].astype(float) + RED_PAST - (prev_station[rows] + self.halves[sid, 0])
        crossing = (previous_gap > 0.) & (gap <= 0.) & (gap > -6.)
        r, s = rows[crossing], sig[crossing]
        if not len(r):
            return
        states = _red_states(signals[s, 1:3], frame.lights[r], frame.light_state[r])
        red = states == 1
        legal = red & (self.turns[sid][s] > RIGHT_TURN_DEG) & slow[crossing]
        missing = states == 0
        timely = (self.seen_history[r, s] & _TIMELY_WARNING) != 0
        unseen = red & ~legal & ~timely
        np.add.at(terms["right_on_red"], r[legal], 1)
        np.add.at(terms["red_lights"], r[red & ~legal & timely], 1)
        np.add.at(terms["unseen_red"], r[unseen], 1)
        np.add.at(terms["unknown_light_crossings"], r[missing], 1)
        if events is not None:
            outcomes = np.select((missing, legal, unseen, red), ("missing", "allowed_right", "unseen_red", "red"),
                                 default="clear")
            for row, signal, state, outcome in zip(r, s, states, outcomes):
                events.setdefault(int(row), []).append(dict(type="signal", tick=int(ticks[row]),
                    stop_station_m=float(signals[signal, 0]), state=int(state), outcome=str(outcome)))
        self.slow_tick[r, s] = -2

    def _overlaps(self, ids, ego, frame, allowed):
        # Circumscribed radii include offsets. Only nearby actors need SAT.
        a = frame.actors
        er = np.hypot(*self.offsets[ids].T) + np.hypot(*self.halves[ids].T)
        ar = np.hypot(a[..., 5] + self.margin, a[..., 6] + self.margin) + np.hypot(a[..., 7], a[..., 8])
        close = np.square(a[..., :2] - ego[:, None, :2]).sum(-1) <= np.square(er[:, None] + ar + 1e-6)
        rows, slots = np.nonzero((frame.actor_kind != 0) & allowed[:, None] & close)
        if not len(rows):
            return rows, slots, None, None
        actors = a[rows, slots]
        eb = _box(ego[rows], self.offsets[ids[rows]], self.halves[ids[rows]])
        ab = _box(actors, actors[:, 7:9], actors[:, 5:7] + self.margin)
        gaps, _ = _gaps(eb, ab)
        hit = np.max(gaps, axis=1) <= 1e-7
        return rows[hit], slots[hit], tuple(b[hit] for b in eb), tuple(b[hit] for b in ab)

    @staticmethod
    def _new_keys(ticks, rows, slots, frame):
        # The first touched tick and source slot make an episode-local
        # anonymous key reproducible across batch order and partial resets.
        ident = frame.actor_id[rows, slots]
        return np.where(ident >= 0, ident, -2 - ticks[rows] * frame.actor_id.shape[1] - slots)

    @staticmethod
    def _event(events, dest, tick, frame, row, slot, key, ego, side, reason, known_id):
        ident = int(known_id)
        event = dict(type="contact", tick=int(tick), actor_id=ident if ident >= 0 else None,
                     anonymous_key=int(key) if ident < 0 else None, actor_kind=_KINDS[frame.actor_kind[row, slot] - 1],
                     ego_speed_mps=float(np.hypot(*ego[3:5])),
                     other_speed_mps=float(np.hypot(*frame.actors[row, slot, 3:5])),
                     ego_side=str(side), scored=not bool(reason), reason=_REASONS[reason])
        events.setdefault(int(dest), []).append(event)

    def _contacts(self, ids, ticks, prev_ego, ego, speed, prev_frame, frame, terms, allowed, events):
        rows, slots, eb, ab = self._overlaps(ids, ego, frame, allowed)
        matched, uncertain_slots = self.contacts.tracks.follow(allowed, ticks, frame, prev_frame)
        if not len(rows):
            return
        keys = self._new_keys(ticks, rows, slots, frame)
        uncertain = np.zeros(len(rows), bool)
        if matched is not None:
            found = matched[rows, slots] >= 0
            keys[found] = self.contacts.keys[rows[found], matched[rows[found], slots[found]]]
            uncertain = uncertain_slots[rows, slots]
        entry = self.contacts.locate(rows, keys)
        self.contacts.tracks.remember(rows, entry, ticks[rows], frame, rows, slots)
        elapsed = ticks[rows] - self.contacts.last[rows, entry]
        self.contacts.last[rows, entry] = ticks[rows]
        onset = elapsed > 1
        if not np.any(onset):
            return
        rows, slots, keys, entry, elapsed, uncertain = (
            v[onset] for v in (rows, slots, keys, entry, elapsed, uncertain))
        eb, ab = tuple(v[onset] for v in eb), tuple(v[onset] for v in ab)
        reason = self.contacts.ignore[rows, entry].copy()
        fresh = reason == 0
        previous = np.full(len(rows), -1, np.intp)
        inspect = np.ones(len(rows), bool) if events is not None else fresh
        if np.any(inspect):
            previous[inspect], questionable = previous_slots(rows[inspect], slots[inspect], frame, prev_frame)
            uncertain[inspect] |= questionable
        reason[fresh & (previous < 0)] = _UNSEEN
        reason[fresh & uncertain] = _AMBIGUOUS
        attributable = inspect & ~uncertain & (previous >= 0)
        side = overlap_side(eb, ab) if events is not None else None
        if np.any(attributable):
            r = rows[attributable]
            prior_slot = previous[attributable]
            old = prev_frame.actors[r, prior_slot]
            prior_actor = _box(old, old[:, 7:9], old[:, 5:7] + self.margin)
            prior_ego = _box(prev_ego[r], self.offsets[ids[r]], self.halves[ids[r]])
            result, impact_side = impact(prior_ego, tuple(v[attributable] for v in eb),
                                         prior_actor, tuple(v[attributable] for v in ab))
            outcome = np.select((result == "passive", result == "ambiguous", result == "starts_overlapped",
                                 speed[r] <= .5, elapsed[attributable] * DT <= PAIR_WINDOW_S),
                                (_PASSIVE, _AMBIGUOUS, _START, _SLOW, _COOLDOWN))
            reason[attributable] = np.where(fresh[attributable], outcome, reason[attributable])
            # A temporarily missing ID can still be known from the preceding
            # sample. Keep the observed ID with the episode-local track.
            column = entry[attributable]
            known = self.contacts.tracks.ident[r, column]
            self.contacts.tracks.ident[r, column] = np.where((known < 0) & fresh[attributable],
                                                          prev_frame.actor_id[r, prior_slot], known)
            if side is not None:
                side[attributable] = impact_side
        unclear = fresh & ((reason == _AMBIGUOUS) | (reason == _UNSEEN))
        np.add.at(terms["ambiguous_contacts"], rows[unclear], 1)
        ignore = unclear | (reason == _PASSIVE)
        self.contacts.ignore[rows[ignore], entry[ignore]] = reason[ignore]
        scored = reason == 0
        np.add.at(terms["contacts"], rows[scored], 1)
        for kind, name in enumerate(_BY_KIND, 1):
            np.add.at(terms[name], rows[scored & (frame.actor_kind[rows, slots] == kind)], 1)
        if events is not None:
            for i, (row, slot) in enumerate(zip(rows, slots)):
                self._event(events, row, ticks[row], frame, row, slot, keys[i], ego[row], side[i], reason[i],
                            self.contacts.tracks.ident[row, entry[i]])

    def step(self, scenario_ids, new_ticks, prev_ego, ego, prev_station, station, previous_frame, frame, *, active=None, details=False):
        """Score active transitions, optionally retaining sparse events and endpoint gaps.

        In detail mode, last_gap_m uses physical boxes at every covered endpoint.
        Empty or uncovered frames have an infinite gap. last_events holds the
        onsets and stop-line crossings of this transition, keyed by batch slot.
        """
        ids = np.asarray(scenario_ids)
        ticks = np.asarray(new_ticks)
        size = len(ids)
        terms = {k: np.zeros(size, np.int32) for k in (*_SCORED, *_DIAGNOSTIC)}
        active = np.ones(size, bool) if active is None else np.broadcast_to(np.asarray(active, bool), (size,))
        self._record_warnings(ids, prev_station, np.hypot(prev_ego[:, 3], prev_ego[:, 4]), previous_frame)
        self.last_events, self.last_gap_m = {}, None
        if not np.any(active) and not details:
            terms["out_of_recording"] = np.zeros(size, bool)
            terms["progress_m"] = np.zeros(size, np.float64)
            return terms
        outside = outside_recording(ego, frame.ego)
        out = active & outside
        allowed = active & ~out & previous_frame.tick_ok & frame.tick_ok
        events = self.last_events if details else None
        terms["out_of_recording"] = out
        terms["progress_m"] = np.where(allowed, station - prev_station, 0.)
        if details:
            self.last_gap_m = nearest_gap(ids, ego, frame, frame.tick_ok & ~outside, self.offsets, self.halves)
        if not np.any(allowed):
            return terms
        speed = np.hypot(ego[:, 3], ego[:, 4])
        xy = ego[:, :2]
        # Raster coordinates use CARLA vehicle origin; array indexed [y,x].
        ix, iy = np.floor((xy - self.map.origin) / self.map.cell).astype(np.int64).T
        h, w = self.map.lane_type.shape
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        lane = np.where(inside, self.map.lane_type[iy, ix], 0)
        error = np.abs((self.map.lane_yaw_deg[iy, ix] - ego[:, 2] + 180.) % 360. - 180.)
        terms["oncoming"][:] = allowed & (lane == 1) & ~self.map.junction[iy, ix] & (error > 120.)
        for sid in np.unique(ids):
            rows = np.flatnonzero((ids == sid) & allowed)
            if not len(rows):
                continue
            route_xy, _ = self.routes[sid].at(station[rows])
            astray = np.linalg.norm(xy[rows] - route_xy, axis=-1) > 2.5
            terms["offroad"][rows] = astray & np.isin(lane[rows], (0, 2))
            self._signals(rows, sid, ticks, prev_station, station, speed, frame, terms, events)
        self._contacts(ids, ticks, prev_ego, ego, speed, previous_frame, frame, terms, allowed, events)
        return terms

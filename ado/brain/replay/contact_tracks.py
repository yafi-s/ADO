"""Batched kinematic association of contacted road users across recorded frames."""

import numpy as np

from .data import DT


def _cost(old, new, elapsed):
    """Inputs broadcast over candidate pairs. Costs outside the physical gate are infinite."""
    dx = new[..., 0] - old[..., 0] - elapsed * old[..., 3]
    dy = new[..., 1] - old[..., 1] - elapsed * old[..., 4]
    error = np.hypot(dx, dy)
    gate = (error <= np.minimum(4., .65 + 2.5 * elapsed))
    gate &= np.max(np.abs(new[..., 5:9] - old[..., 5:9]), axis=-1) <= .25
    angle = np.abs((new[..., 2] - old[..., 2] + 180.) % 360. - 180.)
    velocity = np.hypot(new[..., 3] - old[..., 3], new[..., 4] - old[..., 4])
    return np.where(gate, error + .02 * angle + .1 * velocity + np.minimum(elapsed, 5.) * .05, np.inf)


def previous_slots(rows, slots, frame, prev):
    """Resolve impact predecessors using exactly two frames, even for late starts."""
    # A pile-up can produce many simultaneous onsets. Bound scratch space
    # without splitting ordinary batches or iterating individual environments.
    block = max(1, 65536 // max(1, frame.actor_id.shape[1]))
    if len(rows) > block:
        previous = np.empty(len(rows), np.intp)
        uncertain = np.empty(len(rows), bool)
        for start in range(0, len(rows), block):
            within = slice(start, start + block)
            previous[within], uncertain[within] = previous_slots(rows[within], slots[within], frame, prev)
        return previous, uncertain
    ids = frame.actor_id[rows, slots]
    occupied = prev.actor_kind[rows] != 0
    exact = occupied & (ids[:, None] >= 0) & (prev.actor_id[rows] == ids[:, None])
    counts = exact.sum(axis=1)
    previous = np.where(counts == 1, exact.argmax(axis=1), -1)
    uncertain = counts > 1
    fallback = (counts == 0) & ((ids < 0) | ((prev.actor_id[rows] < 0) & occupied).any(axis=1))
    if not fallback.any():
        return previous, uncertain
    r, s, ident = rows[fallback], slots[fallback], ids[fallback]
    kind = frame.actor_kind[r, s]
    old_id = prev.actor_id[r]
    compatible = (prev.actor_kind[r] == kind[:, None]) & ((ident[:, None] < 0) | (old_id < 0))
    new = frame.actors[r, s]
    cost = np.where(compatible, _cost(prev.actors[r], new[:, None], DT), np.inf)
    candidate = np.argmin(cost, axis=1)
    n = np.arange(len(r))
    best = cost[n, candidate]
    valid = np.isfinite(best)
    tied = (cost <= best[:, None] + .05).sum(axis=1) > 1
    # Check the proposed predecessor in the opposite direction too. An actor
    # elsewhere in the current frame may be its better (or exact-ID) match.
    old = prev.actors[r, candidate]
    old_ident = old_id[n, candidate]
    compatible = (frame.actor_kind[r] == kind[:, None]) & ((old_ident[:, None] < 0) | (frame.actor_id[r] < 0))
    reverse = np.where(compatible, _cost(old[:, None], frame.actors[r], DT), np.inf)
    reverse[n, s] = np.inf
    competitor = reverse.min(axis=1)
    claimed = ((old_ident[:, None] >= 0) & (frame.actor_id[r] == old_ident[:, None]) & (frame.actor_kind[r] != 0)).any(axis=1)
    previous[fallback] = np.where(valid & ~claimed, candidate, -1)
    uncertain[fallback] = valid & ~claimed & (tied | (competitor <= best + .05))
    return previous, uncertain


class TouchedTracks:
    """Maintain snapshots of touched actors only. Never walk a recording prefix."""

    def __init__(self, size, width):
        self.kind = np.zeros((size, width), np.int8)
        self.ident = np.full((size, width), -1, np.int32)
        self.tick = np.zeros((size, width), np.int64)
        self.pose = np.zeros((size, width, 9), np.float32)

    def grow(self, width):
        extra = width - self.kind.shape[1]
        pad = ((0, 0), (0, extra))
        self.kind = np.pad(self.kind, pad)
        self.ident = np.pad(self.ident, pad, constant_values=-1)
        self.tick = np.pad(self.tick, pad)
        self.pose = np.pad(self.pose, (*pad, (0, 0)))

    def reset(self, rows):
        self.kind[rows] = 0
        self.ident[rows] = -1

    def remember(self, dest, entry, tick, frame, row, slot):
        self.kind[dest, entry] = frame.actor_kind[row, slot]
        ids = frame.actor_id[row, slot]
        self.ident[dest, entry] = np.where(ids >= 0, ids, self.ident[dest, entry])
        self.tick[dest, entry] = tick
        self.pose[dest, entry] = frame.actors[row, slot]

    def follow(self, allowed, ticks, frame, previous_frame):
        """Associate touched snapshots to current slots with unique assignments."""
        rows, entries = np.nonzero((self.kind != 0) & allowed[:, None])
        if not len(rows) or not frame.actor_kind.shape[1]:
            return None, None
        assigned = np.full(frame.actor_kind.shape, -1, np.intp)
        uncertain = np.zeros(frame.actor_kind.shape, bool)
        ids = self.ident[rows, entries]
        kinds = self.kind[rows, entries]
        exact = (frame.actor_kind[rows] != 0) & (ids[:, None] >= 0) & (frame.actor_id[rows] == ids[:, None])
        counts = exact.sum(axis=1)
        hit = counts == 1
        if hit.any():
            slot = exact[hit].argmax(axis=1)
            r, e = rows[hit], entries[hit]
            assigned[r, slot] = e
            self.remember(r, e, ticks[r], frame, r, slot)
        pending = (counts == 0) & ((ids < 0) | ((frame.actor_id[rows] < 0) & (frame.actor_kind[rows] != 0)).any(axis=1))
        if not pending.any():
            return assigned, uncertain
        r, e = rows[pending], entries[pending]
        compatible = ((frame.actor_kind[r] == kinds[pending, None]) & (assigned[r] < 0)
                      & ((ids[pending, None] < 0) | (frame.actor_id[r] < 0)))
        a, s = np.nonzero(compatible)
        # A known actor observed under its own ID at both endpoints cannot
        # also be the anonymous track that just disappeared beside it.
        promotions = (ids[pending][a] < 0) & (frame.actor_id[r[a], s] >= 0)
        if promotions.any():
            width = frame.actor_id.shape[1]
            target, inverse = np.unique(r[a[promotions]] * width + s[promotions], return_inverse=True)
            target_rows, target_slots = np.divmod(target, width)
            current_ids = frame.actor_id[target_rows, target_slots]
            existing = ((previous_frame.actor_kind[target_rows] != 0)
                        & (previous_frame.actor_id[target_rows] == current_ids[:, None])).any(axis=1)
            keep = np.ones(len(a), bool)
            keep[promotions] = ~existing[inverse]
            a, s = a[keep], s[keep]
        costs = _cost(self.pose[r[a], e[a]], frame.actors[r[a], s], (ticks[r[a]] - self.tick[r[a], e[a]]) * DT)
        finite = np.isfinite(costs)
        a, s, costs = a[finite], s[finite], costs[finite]
        if not len(a):
            return assigned, uncertain
        # Resolve disconnected pairs simultaneously. Remaining iterations are
        # only for conflicts within a cluster of physically plausible matches.
        target = r[a] * assigned.shape[1] + s
        while len(a):
            own_min = np.full(len(r), np.inf)
            dst_min = np.full(assigned.size, np.inf)
            np.minimum.at(own_min, a, costs)
            np.minimum.at(dst_min, target, costs)
            own_near = costs <= own_min[a] + .05
            dst_near = costs <= dst_min[target] + .05
            own_tie = np.bincount(a[own_near], minlength=len(r)) > 1
            dst_tie = np.bincount(target[dst_near], minlength=assigned.size) > 1
            uncertain.flat[target[(own_near & own_tie[a]) | (dst_near & dst_tie[target])]] = True
            mutual = np.flatnonzero((costs == own_min[a]) & (costs == dst_min[target]))
            # Break exact ties by stable source/slot order, never assign twice.
            mutual = mutual[np.unique(a[mutual], return_index=True)[1]]
            mutual = mutual[np.unique(target[mutual], return_index=True)[1]]
            chosen = a[mutual]
            used_target = target[mutual]
            assigned.flat[used_target] = e[chosen]
            self.remember(r[chosen], e[chosen], ticks[r[chosen]], frame, r[chosen], s[mutual])
            keep = ~np.isin(a, chosen) & ~np.isin(target, used_target)
            a, s, target, costs = a[keep], s[keep], target[keep], costs[keep]
        return assigned, uncertain

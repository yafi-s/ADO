"""Planar rigid-box geometry in CARLA coordinates (positive local y is right)."""

import numpy as np


def box(pose, offsets, half):
    angle = np.deg2rad(pose[..., 2].astype(np.float64))
    cos, sin = np.cos(angle), np.sin(angle)
    basis = np.stack((cos, sin, -sin, cos), axis=-1).reshape((*cos.shape, 2, 2))
    centre = pose[..., :2] + (offsets[..., None] * basis).sum(axis=-2)
    return centre, basis, half


def radius(bounds, axes):
    projections = np.matmul(axes, bounds[1].swapaxes(-1, -2))
    return (np.abs(projections) * bounds[2][..., None, :]).sum(axis=-1)


def gaps(ego, actor):
    axes = np.concatenate((ego[1], actor[1]), axis=-2)
    delta = ((actor[0] - ego[0])[..., None, :] * axes).sum(axis=-1)
    return np.abs(delta) - radius(ego, axes) - radius(actor, axes), axes * np.where(delta < 0, -1, 1)[..., None]


def impact(old_ego, ego, old_actor, actor):
    """Infer onset face and closure contribution from two sampled poses."""
    prior, axes = gaps(old_ego, old_actor)
    ego_motion = (axes * (ego[0] - old_ego[0])[:, None]).sum(-1) + radius(ego, axes) - radius(old_ego, axes)
    other_motion = (axes * (old_actor[0] - actor[0])[:, None]).sum(-1) + radius(actor, axes) - radius(old_actor, axes)
    # For a corner entry, the last separating plane to close determines the
    # face. Using the largest initial gap can pick an already-cleared plane.
    closing = ego_motion + other_motion
    fraction = np.divide(prior, closing, out=np.full_like(prior, -np.inf),
                         where=(prior > 1e-7) & (closing > 0.))
    rows = np.arange(len(prior))
    k = np.argmax(fraction, axis=1)
    normal = axes[rows, k]
    side = face(normal, old_ego[1])
    # Motion of the ego into its front face is attributable. For flank/rear
    # contacts with both parties moving, compare their normal contributions.
    front = (axes * old_ego[1][:, :1]).sum(-1) > .8
    no_ego_motion = ego_motion <= 1e-5
    fault = np.select((no_ego_motion & (other_motion > 1e-5), no_ego_motion,
                       (other_motion <= 1e-5) | front, np.abs(ego_motion - other_motion) <= 1e-4,
                       ego_motion > other_motion),
                      ("passive", "ambiguous", "ego", "ambiguous", "ego"), default="passive")
    result = fault[rows, k]
    # Sampled corner entries can clear two planes at indistinguishable
    # times. Conflicting contributions cannot establish a responsible party.
    latest = fraction[rows, k]
    tied = np.isfinite(fraction) & (fraction >= latest[:, None] - 1e-5)
    result[(tied & (fault != result[:, None])).any(axis=1)] = "ambiguous"
    overlap = ~np.isfinite(latest)
    if np.any(overlap):
        side[overlap] = overlap_side(tuple(v[overlap] for v in ego), tuple(v[overlap] for v in actor))
    return np.where(overlap, "starts_overlapped", result), side


def face(normal, basis):
    longitudinal, lateral = (basis * normal[..., None, :]).sum(-1).T
    return np.where(np.abs(longitudinal) >= np.abs(lateral),
                    np.where(longitudinal >= 0., "front", "rear"), np.where(lateral >= 0., "right", "left"))


def overlap_side(ego, actor):
    separation, normals = gaps(ego, actor)
    return face(normals[np.arange(len(separation)), np.argmax(separation, axis=1)], ego[1])


_SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])


def _corner_distance(a, b):
    corners = (_SIGNS * a[2][:, None, :]) @ a[1] + (a[0] - b[0])[:, None, :]
    local = corners @ b[1].swapaxes(-1, -2)
    outside = np.maximum(np.abs(local) - b[2][:, None, :], 0.)
    return np.square(outside).sum(axis=-1).min(axis=-1)


def distance(a, b):
    """Exact Euclidean edge-to-edge distance for paired oriented rectangles."""
    separation, _ = gaps(a, b)
    separated = separation.max(axis=-1) > 0.
    result = np.zeros(len(separated))
    if np.any(separated):
        a = tuple(v[separated] for v in a)
        b = tuple(v[separated] for v in b)
        result[separated] = np.sqrt(np.minimum(_corner_distance(a, b), _corner_distance(b, a)))
    return result


def nearest_gap(ids, ego, frame, allowed, offsets, halves):
    """Find a physical-distance upper bound, then prune by circumscribed discs."""
    result = np.full(len(ids), np.inf)
    rows = np.flatnonzero(allowed & (frame.actor_kind != 0).any(axis=1))
    if not len(rows):
        return result
    actors = frame.actors[rows]
    centre, basis, half = box(ego[rows], offsets[ids[rows]], halves[ids[rows]])
    # Actor origin to farthest physical point bounds its whole box (including
    # local offset). Compute trig and exact physical geometry only for contenders.
    bounds = np.hypot(actors[..., 5].astype(float), actors[..., 6]) + np.hypot(actors[..., 7].astype(float), actors[..., 8])
    delta = actors[..., :2] - centre[:, None, :]
    lower = np.hypot(delta[..., 0], delta[..., 1]) - bounds - np.hypot(half[:, 0], half[:, 1])[:, None]
    lower[frame.actor_kind[rows] == 0] = np.inf

    def exact(row, slot):
        a = actors[row, slot]
        return distance((centre[row], basis[row], half[row]), box(a, a[:, 7:9], a[:, 5:7]))

    first = np.argmin(lower, axis=1)
    batch = np.arange(len(rows))
    best = exact(batch, first)
    lower[batch, first] = np.inf
    r, s = np.nonzero((best[:, None] > 0.) & (lower <= best[:, None] + 1e-8))
    if len(r):
        np.minimum.at(best, r, exact(r, s))
    result[rows] = best
    return result

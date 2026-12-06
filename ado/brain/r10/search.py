"""Deterministic decision-time kinematic expansion and in-car wrappers for R10-v2.

Three ONNX-exportable in-car modules sharing the exact 8-input / (paths(B,6,8,2), logits(B,6)) interface:
  InCarPrior   scene trunk + proposal decoder only (NO Judge call, zero leakage)
  InCarJudge   evaluates the 6 proposals with the World-Model Judge + composite_score
  InCarSearch  expands top-2 proposals to 27 candidates (or 12 compact), batch-judges all in one pass, returns top-6
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import DT, MODES, STEPS, ScoreWeights

COMPACT_VARIANTS = (
    (-2.0, 0.0),
    (0.0, -0.9),
    (0.0, 0.9),
)
FULL_VARIANTS = (
    (-2.0, 0.0),
    (-4.0, 0.0),
    (2.0, 0.0),
    (0.0, -0.9),
    (0.0, 0.9),
    (0.0, -1.7),
    (0.0, 1.7),
    (-2.0, -1.2),
    (-2.0, 1.2),
)
# R10-v3 purposeful maneuver variants: drop aimless intra-lane +-0.9 m wiggle; keep crisp defensive speed,
# deliberate curb/double-parked dodge (+-1.2 m), full lane-change pass (+-2.4 / +-3.4 m), and braking dodge.
V3_TOP0_VARIANTS = (
    (-2.0, 0.0),
    (-4.0, 0.0),
    (2.0, 0.0),
    (0.0, -1.2),
    (0.0, 1.2),
    (0.0, -2.5),
    (0.0, 2.5),
    (0.0, -3.4),
    (0.0, 3.4),
    (-2.0, -1.4),
    (-2.0, 1.4),
)
V3_TOP1_VARIANTS = (
    (-2.0, 0.0),
    (0.0, -2.5),
    (0.0, 2.5),
)
V3_LAUNCH_SHIFTS = (0.0, -1.8, 1.8, -3.3, 3.3)
BRAKE = 6.0
LAUNCH_ACCEL = 1.6
LAUNCH_CAP = 3.8
LAUNCH_DECEL = 2.0


def _resample_poly(line, want):
    """line (N, P, 2) polyline starting at origin; want (N, 8) arc lengths.
    Returns points (N, 8, 2) and unit tangents (N, 8, 2); extends straight past the end."""
    seg = line[:, 1:] - line[:, :-1]
    length = seg.norm(dim=-1)
    along = torch.cat([torch.zeros_like(length[:, :1]), length.cumsum(1)], 1)
    idx = (want[:, :, None] > along[:, None, 1:]).sum(-1).clamp(max=seg.shape[1] - 1)
    a = torch.gather(along, 1, idx)
    l = torch.gather(length, 1, idx).clamp_min(1e-3)
    p0 = torch.gather(line, 1, idx[..., None].expand(-1, -1, 2))
    d = torch.gather(seg, 1, idx[..., None].expand(-1, -1, 2)) / l[..., None]
    straight = torch.zeros_like(d)
    straight[..., 0] = 1.0
    d = torch.where((length.sum(1) < 1.0)[:, None, None], straight, d)
    return p0 + (want - a)[..., None] * d, d


def _resample(paths, want):
    """paths (N, 8, 2) from the origin; want (N, 8) arc lengths."""
    line = torch.cat([torch.zeros_like(paths[:, :1]), paths], 1)
    return _resample_poly(line, want)


def reshape(paths, push, shift, route=None):
    """Exact collector reshaping (cl11_side_explore.py) in ONNX-safe torch.
    paths (N, 8, 2); push (m/s along path), shift (m left); optional route (N, 20, 2) fallback when path < 1 m."""
    paths = paths.float()
    line_p = torch.cat([torch.zeros_like(paths[:, :1]), paths], 1)
    seg_p = (line_p[:, 1:] - line_p[:, :-1]).norm(dim=-1)
    t_steps = DT * torch.arange(1, STEPS + 1, device=paths.device, dtype=paths.dtype)[None]
    want_p = (seg_p.cumsum(1) + push * t_steps).clamp_min(0.0)
    short = seg_p.sum(1) < 1.0
    if route is not None:
        line_r = torch.cat([torch.zeros_like(route[:, :1], dtype=paths.dtype), route.to(paths.dtype)], 1)
        want_r = (push * t_steps).clamp_min(0.0)
        want = torch.where(short[:, None], want_r, want_p)
    else:
        want = want_p
    for k in range(1, STEPS):
        want = torch.cat([want[:, :k], torch.maximum(want[:, k:k + 1], want[:, k - 1:k]), want[:, k + 1:]], 1)
    pts_p, d_p = _resample_poly(line_p, want)
    if route is not None:
        pts_r, d_r = _resample_poly(line_r, want)
        pts = torch.where(short[:, None, None], pts_r, pts_p)
        d = torch.where(short[:, None, None], d_r, d_p)
    else:
        pts, d = pts_p, d_p
    ramp = ((want - 2.0) / 6.0).clamp(0.0, 1.0)[..., None]
    normal = torch.stack([-d[..., 1], d[..., 0]], -1)
    return pts + shift * ramp * normal


def hard_brake(paths, speed):
    """Along the given path, slowing at BRAKE (6.0 m/s2) from current speed to a stop."""
    paths = paths.float()
    t = DT * torch.arange(1, STEPS + 1, device=paths.device, dtype=torch.float32)[None]
    v = speed.float()[:, None].clamp_min(0.0)
    stop = v / BRAKE
    tt = torch.minimum(t, stop)
    want = v * tt - 0.5 * BRAKE * tt * tt
    return _resample(paths, want)[0]


def gentle_launch(route, speed, shift=0.0, *, cap=2.5, accel=1.2, ramp_start=0.5, ramp_len=5.0):
    """Smooth kinematic anchor along `route` (optionally shifted laterally to adjacent lane for passing from standstill)."""
    v0 = speed.float().clamp_min(0.0)
    t = DT * torch.arange(1, STEPS + 1, device=route.device, dtype=torch.float32)[None]
    t_up = (cap - v0)[:, None] / accel
    tt_up = torch.minimum(t, t_up)
    s_up = v0[:, None] * tt_up + 0.5 * accel * tt_up * tt_up + cap * (t - tt_up)
    t_dn = (v0 - cap)[:, None] / LAUNCH_DECEL
    tt_dn = torch.minimum(t, t_dn)
    s_dn = v0[:, None] * tt_dn - 0.5 * LAUNCH_DECEL * tt_dn * tt_dn + cap * (t - tt_dn)
    want = torch.where((v0 <= cap)[:, None], s_up, s_dn)
    line_r = torch.cat([torch.zeros_like(route[:, :1], dtype=torch.float32), route.float()], 1)
    pts, d = _resample_poly(line_r, want)
    if shift == 0.0:
        return pts
    ramp = ((want - ramp_start) / max(ramp_len, 1e-3)).clamp(0.0, 1.0)[..., None]
    normal = torch.stack([-d[..., 1], d[..., 0]], -1)
    return pts + float(shift) * ramp * normal


def expand_candidates(paths, mode_logits, speed, route=None, *, variants="full", parents=2, brake=True,
                      dec_def=None, dec_shift=None, dec_aggro=None, dec_launch=None):
    """Deterministically expand top-`parents` proposals without inspecting road users.
    Returns (cands (B, C, 8, 2), cand_logp (B, C)).
    With variants='full': 6 base + 2*9 reshaped + hold + gentle_launch (+ hard_brake) = 27 (26 without brake).
    With variants='compact': 6 base + 2*3 reshaped = 12 (13 with brake=True).
    With variants='v3': 6 base + 11 top0 + 3 top1 + hard_brake + hold + 5 straight/shifted launches = 27."""
    if variants not in ("full", "compact", "v3"):
        raise ValueError(f"variants must be 'full', 'compact', or 'v3', not {variants!r}")
    paths = paths.float()
    mode_logp = F.log_softmax(mode_logits.float(), dim=-1)
    top = mode_logp.topk(parents, dim=1).indices
    if variants == "v3":
        dec_def = 0.0 if dec_def is None else float(dec_def)
        dec_drift = 0.65
        dec_shift = 0.30 if dec_shift is None else float(dec_shift)
        dec_aggro = 0.55 if dec_aggro is None else float(dec_aggro)
        dec_brake_dodge = 0.15
        launch_rate = 0.40 if dec_launch is None else float(dec_launch)
        launch_shift_rate = 0.35 if dec_launch is None else float(dec_launch)
        parent_vars = (V3_TOP0_VARIANTS, V3_TOP1_VARIANTS)[:parents]
    else:
        dec_def = 0.0 if dec_def is None else float(dec_def)
        dec_drift = 0.40 if dec_shift is None else float(dec_shift)
        dec_shift = 0.40 if dec_shift is None else float(dec_shift)
        dec_aggro = 0.80 if dec_aggro is None else float(dec_aggro)
        dec_brake_dodge = dec_shift
        var_list = FULL_VARIANTS if variants == "full" else COMPACT_VARIANTS
        launch_rate = dec_aggro if dec_launch is None else float(dec_launch)
        launch_shift_rate = launch_rate
        parent_vars = (var_list,) * parents

    cands = [paths]
    logps = [mode_logp]

    def _prior_decay(cand, base, lp, rate):
        if rate == 0.0:
            return lp
        ade = ((cand - base) ** 2).sum(-1).add(1e-6).sqrt().mean(-1, keepdim=True)
        return lp - float(rate) * ade.clamp_max(10.0)

    for j, var_list in enumerate(parent_vars):
        base = torch.gather(paths, 1, top[:, j, None, None, None].expand(-1, 1, STEPS, 2))[:, 0]
        lp = torch.gather(mode_logp, 1, top[:, j:j + 1])
        moving = (base[:, -1] ** 2).sum(-1).add(1e-6).sqrt() > 2.0
        for push, shift in var_list:
            cand = reshape(base, push, shift, route=route)
            if push > 0.0:
                cand = torch.where(moving[:, None, None], cand, base)
            cands.append(cand[:, None])
            if push < 0.0 and shift == 0.0:
                rate = dec_def
            elif push < 0.0 and shift != 0.0:
                rate = dec_brake_dodge
            elif push > 0.0:
                rate = dec_aggro
            elif abs(shift) <= 1.5:
                rate = dec_drift
            else:
                rate = dec_shift
            logps.append(_prior_decay(cand, base, lp, rate))

    base0 = torch.gather(paths, 1, top[:, 0, None, None, None].expand(-1, 1, STEPS, 2))[:, 0]
    lp0 = torch.gather(mode_logp, 1, top[:, 0:1])
    if brake:
        brk = hard_brake(base0, speed)
        cands.append(brk[:, None])
        logps.append(_prior_decay(brk, base0, lp0, dec_def))
    if variants == "full":
        hold = torch.zeros_like(base0)
        cands.append(hold[:, None])
        logps.append(_prior_decay(hold, base0, lp0, dec_def))
        launch = gentle_launch(route, speed) if route is not None else torch.zeros_like(base0)
        cands.append(launch[:, None])
        logps.append(_prior_decay(launch, base0, lp0, launch_rate))
    elif variants == "v3":
        hold = torch.zeros_like(base0)
        cands.append(hold[:, None])
        logps.append(_prior_decay(hold, base0, lp0, dec_def))
        # Gate synthetic standstill launches purely by ego speed so they never fire while braking into a red light.
        move_pen = ((speed.float() - 0.4).clamp(0.0, 1.0) * 2.5)[:, None]
        for sh in V3_LAUNCH_SHIFTS:
            if route is not None:
                launch = gentle_launch(route, speed, shift=sh, cap=LAUNCH_CAP, accel=LAUNCH_ACCEL)
            else:
                launch = torch.zeros_like(base0)
            cands.append(launch[:, None])
            logps.append(_prior_decay(launch, base0, lp0, launch_rate if sh == 0.0 else launch_shift_rate) - move_pen)

    return torch.cat(cands, 1), torch.cat(logps, 1)


class InCarPrior(nn.Module):
    """In-car prior-only wrapper: returns (paths, mode_logits) WITHOUT calling the Judge."""

    def __init__(self, brain):
        super().__init__()
        self.brain = brain

    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        b = self.brain
        memory, pad, pose, kind = b.scene(ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route)
        paths, mode = b.propose_scored(memory, pad, ego[:, 0], pose, kind)
        return paths, mode


class InCarJudge(nn.Module):
    """In-car Judge wrapper: scores the 6 proposals with the World-Model Judge + composite_score."""

    def __init__(self, brain, weights: ScoreWeights | None = None):
        super().__init__()
        self.brain = brain
        self.weights = ScoreWeights() if weights is None else weights

    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        b = self.brain
        memory, pad, pose, kind = b.scene(ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route)
        paths, mode = b.propose_scored(memory, pad, ego[:, 0], pose, kind)
        af = b.agent_futures(memory, agents, agent_mask) if b.c.agent_future else None
        judged = b.judge_paths(memory, pad, pose, kind, paths, agent_future=af)
        return paths, b.composite_score(mode, judged, self.weights)


class InCarSearch(nn.Module):
    """In-car decision-time search: expands proposals, batch-judges all candidates once, returns top-6."""

    def __init__(self, brain, weights: ScoreWeights | None = None, variants="full", parents=2, brake=True,
                 dec_def=None, dec_shift=None, dec_aggro=None, dec_launch=None):
        super().__init__()
        self.brain = brain
        self.weights = ScoreWeights() if weights is None else weights
        self.variants = variants
        self.parents = int(parents)
        self.brake = bool(brake)
        self.dec_def = dec_def
        self.dec_shift = dec_shift
        self.dec_aggro = dec_aggro
        self.dec_launch = dec_launch

    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        b = self.brain
        memory, pad, pose, kind = b.scene(ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route)
        paths, mode = b.propose_scored(memory, pad, ego[:, 0], pose, kind)
        cands, cand_logp = expand_candidates(
            paths, mode, ego[:, 0], route, variants=self.variants, parents=self.parents, brake=self.brake,
            dec_def=self.dec_def, dec_shift=self.dec_shift, dec_aggro=self.dec_aggro, dec_launch=self.dec_launch,
        )
        af = b.agent_futures(memory, agents, agent_mask) if b.c.agent_future else None
        judged = b.judge_paths(memory, pad, pose, kind, cands, agent_future=af)
        score = b.composite_score(cand_logp, judged, self.weights, is_logp=True)
        best = score.topk(MODES, dim=1)
        out = torch.gather(cands, 1, best.indices[:, :, None, None].expand(-1, -1, STEPS, 2))
        return out, best.values

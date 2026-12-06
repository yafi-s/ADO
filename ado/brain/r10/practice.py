"""Fast GPU-vectorized kinematic-safe synthetic practice engine for R10-v2.

Applied to `pc.share` (default 0.25) of Waymo + CARLA rows per training step (few kernel launches, zero host syncs).
Generates smooth kinematic `future` trajectories within [BRAKE_MAX=6.6, PULL_MAX=3.9] AND strictly consistent
`agent_mask`, `control_mask`, and `agent_future`:
  1. Close stopped / crawling lead (25%)
  2. Close red / yellow light + 25% harmless green / off-route controls (15%)
  3. Crossing / lingering pedestrian + 25% sidewalk bystanders (15%)
  4. Oncoming left-turn / crossing vehicle (15%)
  5. Traffic-aware 2-car stopped queue vs passable obstacle on open adjacent lane (15%)
  6. Standstill launch & speed-limit compliance (15%)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .model import (
    A_Y,
    AGENTS,
    C_Y,
    CONTROLS,
    DT,
    STEPS,
)

EGO_FRONT = 2.4
TAG_STANDING = 1 << 0
TAG_LAUNCHING = 1 << 1
TAG_STOPPING = 1 << 2
TAG_AT_SIGNAL = 1 << 7

_ON_DEV = {}


def _dev_const(key, fn, dev):
    k = (key, str(dev))
    v = _ON_DEV.get(k)
    if v is None:
        v = _ON_DEV[k] = fn(dev)
    return v


@dataclass
class PracticeConfig:
    share: float = 0.25
    lead_share: float = 0.25
    signal_share: float = 0.15
    ped_share: float = 0.15
    crosser_share: float = 0.15
    queue_pass_share: float = 0.15
    launch_limit_share: float = 0.15

    def to_dict(self):
        return asdict(self)


def _along_poly(path, station, *, extend=False):
    """Interpolate point and unit tangent at arc length `station` ((B,) or (B, K)) along `path` (B, P, 2)."""
    steps = path[:, 1:] - path[:, :-1]
    lengths = steps.norm(dim=-1)
    cum = torch.cat([torch.zeros_like(lengths[:, :1]), lengths.cumsum(1)], 1)
    single = station.dim() == 1
    want = station[:, None] if single else station
    max_s = cum[:, -1:]
    clamped = torch.minimum(want.clamp(min=0.0), max_s)
    idx = (torch.searchsorted(cum.contiguous(), clamped.contiguous(), right=True) - 1).clamp(0, lengths.shape[1] - 1)
    start = torch.gather(cum, 1, idx)
    span = torch.gather(lengths, 1, idx).clamp_min(1e-4)
    p0 = torch.gather(path, 1, idx[..., None].expand(-1, -1, 2))
    p1 = torch.gather(path, 1, (idx + 1)[..., None].expand(-1, -1, 2))
    vec = p1 - p0
    frac = ((clamped - start) / span).clamp(0.0, 1.0)
    pts = p0 + frac[..., None] * vec
    dir_ = vec / span[..., None]
    if extend:
        over = (want - max_s).clamp_min(0.0)
        last_dir = steps[:, -1:] / lengths[:, -1:].clamp_min(1e-4)[..., None]
        pts = pts + over[..., None] * last_dir
        dir_ = torch.where((want > max_s)[..., None], last_dir, dir_)
    norm_d = dir_.norm(dim=-1, keepdim=True)
    ahead = torch.zeros_like(dir_)
    ahead[..., 0] = 1.0
    dir_ = torch.where(norm_d > 1e-3, dir_ / norm_d.clamp_min(1e-3), ahead)
    return (pts[:, 0], dir_[:, 0]) if single else (pts, dir_)


def _route_coords(points, route_poly, chunk=256):
    """Project `points` (B, N, 2) onto extended `route_poly` (B, P, 2) -> station (B, N), lateral (B, N) (+left)."""
    if len(points) <= chunk:
        pts_list, poly_list = (points.float(),), (route_poly.float(),)
    else:
        pts_list, poly_list = points.float().split(chunk), route_poly.float().split(chunk)
    stations, lats = [], []
    for pts, poly in zip(pts_list, poly_list):
        start = poly[:, :-1]
        edge = poly[:, 1:] - start
        length = edge.norm(dim=-1)
        direction = edge / length.clamp_min(1e-4)[..., None]
        valid = length > 1e-4
        first = valid.int().argmax(1)
        last = valid.shape[1] - 1 - valid.flip((1,)).int().argmax(1)
        idx = _dev_const(("rc_idx", valid.shape[1]), lambda d, n=valid.shape[1]: torch.arange(n, device=d), poly.device)
        low = torch.zeros_like(length).masked_fill(idx == first[:, None], -float("inf"))
        high = length.masked_fill(idx == last[:, None], float("inf"))
        dx = pts[:, :, 0, None] - start[:, None, :, 0]
        dy = pts[:, :, 1, None] - start[:, None, :, 1]
        ux, uy = direction[:, None, :, 0], direction[:, None, :, 1]
        along = (dx * ux + dy * uy).clamp(min=low[:, None], max=high[:, None])
        dist2 = (dx - along * ux).square() + (dy - along * uy).square()
        nearest = dist2.masked_fill(~valid[:, None], float("inf")).argmin(-1)
        s_cum = length.cumsum(1) - length
        stations.append(s_cum.gather(1, nearest) + along.gather(-1, nearest[..., None]).squeeze(-1))
        foot = start.gather(1, nearest[..., None].expand(-1, -1, 2))
        tang = direction.gather(1, nearest[..., None].expand(-1, -1, 2))
        delta = pts - foot
        lats.append(tang[..., 0] * delta[..., 1] - tang[..., 1] * delta[..., 0])
    return (stations[0], lats[0]) if len(stations) == 1 else (torch.cat(stations), torch.cat(lats))


def _stop_feasible(v0, limit, max_decel=4.0):
    return ((v0 <= 1.2) & (limit >= 0.0)) | ((limit >= 0.25) & ((v0 * v0) / (2.0 * limit.clamp_min(0.25)) <= max_decel))


def _practice_core(ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route, future, af, tags, u,
                   share, t1, t2, t3, t4, t5, tot):
    B = ego.shape[0]
    dev = ego.device
    seconds = _dev_const("sec", lambda d: (DT * torch.arange(1, STEPS + 1, device=d, dtype=torch.float32))[None], dev)
    rows = _dev_const(("rows", B), lambda d: torch.arange(B, device=d), dev)
    ag_idx_grid = _dev_const("ag_grid", lambda d: torch.arange(AGENTS, device=d, dtype=torch.float32)[None], dev)
    ctl_idx_grid = _dev_const("ctl_grid", lambda d: torch.arange(CONTROLS, device=d, dtype=torch.float32)[None], dev)
    ones_f = torch.ones(B, device=dev)
    zeros_f = torch.zeros(B, device=dev)

    v0 = ego[:, 0].clamp_min(0.0)
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], 1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(1)
    route_poly = torch.cat([torch.zeros_like(route[:, :1]), route], 1)
    route_len = (route_poly[:, 1:] - route_poly[:, :-1]).norm(dim=-1).sum(1)

    lane_knots = lanes[:, :, ::4, :].reshape(B, -1, 2)
    pts_all = torch.cat([agents[..., :2], controls[..., :2], future, lane_knots], dim=1)
    st_all, lt_all = _route_coords(pts_all, route_poly)
    ag_at, ag_lat = st_all[:, :AGENTS], lt_all[:, :AGENTS]
    ctl_at = st_all[:, AGENTS:AGENTS + CONTROLS]
    fut_lat = lt_all[:, AGENTS + CONTROLS:AGENTS + CONTROLS + STEPS]
    l_at = st_all[:, AGENTS + CONTROLS + STEPS:].view(B, lanes.shape[1], 3)
    l_side = lt_all[:, AGENTS + CONTROLS + STEPS:].view(B, lanes.shape[1], 3)

    route_ok = route_len >= 24.0
    follows_route = fut_lat.abs().amax(1) <= 1.5
    ahead_ag = agent_mask & (ag_at > -1.0) & (ag_lat.abs() < 2.3)
    first_ag_ahead = torch.where(ahead_ag, ag_at, torch.full_like(ag_at, 1e9)).amin(1)
    ahead_red = (
        control_mask
        & (controls[..., 6] > 0.5)
        & ((controls[..., 2] + controls[..., 3] + controls[..., 5]) > 0.5)
        & (ctl_at > -1.0)
    )
    first_red_ahead = torch.where(ahead_red, ctl_at, torch.full_like(ctl_at, 1e9)).amin(1)
    clear_ahead = torch.minimum(first_ag_ahead, first_red_ahead)

    free_ag = ~agent_mask
    ag_slots = torch.where(free_ag, ag_idx_grid + 100.0, ag_idx_grid).topk(3, dim=1).indices
    n_free_ag = free_ag.sum(1)

    free_ctl = ~control_mask
    ctl_slot = torch.where(free_ctl, ctl_idx_grid + 20.0, ctl_idx_grid).argmax(dim=1)
    has_free_ctl = free_ctl.any(1)

    l_head = lanes[:, :, -1] - lanes[:, :, 0]
    l_hn = l_head.norm(dim=-1, keepdim=True)
    l_head = torch.where(l_hn > 1e-3, l_head / l_hn.clamp_min(1e-3), _dev_const("ahead2", lambda d: torch.tensor([1.0, 0.0], device=d), dev))
    l_mid_s = l_at.mean(dim=-1).clamp(0.0, 60.0)

    selected = u[0] < share
    cat = u[1] * tot

    is_cones = u[4] >= 0.5
    stand_pass_draw = u[9] < 0.30
    mid_pass = (u[5] < 0.30) & ~stand_pass_draw
    dist_p = torch.where(stand_pass_draw, 8.5 + 5.0 * u[6], torch.where(mid_pass, 4.5 + 5.5 * u[6], 10.0 + 12.0 * u[6]))

    v0_sq = v0 * v0
    v_stop_d = torch.where(v0 > 1.2, v0_sq / 7.6, zeros_f)
    dist_q = (2.3 + EGO_FRONT + 4.0 + v_stop_d + (torch.minimum(24.0 * ones_f, clear_ahead - 11.0) - (2.3 + EGO_FRONT + 4.0 + v_stop_d)).clamp_min(0.0) * u[6]).clamp(8.0, 24.0)
    s_conf = (EGO_FRONT + 3.5 + v_stop_d + (torch.minimum(38.0 * ones_f, clear_ahead - 3.0) - (EGO_FRONT + 3.5 + v_stop_d)).clamp_min(0.0) * u[2]).clamp(14.0, 38.0)
    d_b = 6.0 + 22.0 * u[3]
    dist_ped = (0.4 + EGO_FRONT + 4.5 + v_stop_d + (torch.minimum(24.0 * ones_f, clear_ahead - 3.0) - (0.4 + EGO_FRONT + 4.5 + v_stop_d)).clamp_min(0.0) * u[3]).clamp(6.0, 24.0)
    d_h = 8.0 + 28.0 * u[4]
    d_far_sig = (EGO_FRONT + 2.0 + v_stop_d + (torch.minimum(38.0 * ones_f, clear_ahead - 2.0) - (EGO_FRONT + 2.0 + v_stop_d)).clamp_min(0.0) * u[4]).clamp(6.0, 38.0)
    dist_s = torch.where((u[3] < 0.30) & (v0 <= 3.5), 2.0 + 4.0 * u[4], d_far_sig)

    crawling = (u[9] < 0.50) | (v0 > 8.5)
    v_lead = torch.where(
        crawling,
        torch.where(v0 > 9.5, (v0 - 5.5).clamp(2.5, 5.0), 1.0 + 4.0 * u[10]),
        zeros_f,
    )
    dv_pos = (v0 - v_lead).clamp_min(0.0)
    headway = torch.where(crawling, 0.8 * v_lead, zeros_f)
    min_dl = 2.3 + EGO_FRONT + 4.5 + headway + torch.where(dv_pos > 1.2, (dv_pos * dv_pos) / 7.6, zeros_f)
    dist_l = (min_dl + (torch.minimum(26.0 * ones_f, clear_ahead - 5.0) - min_dl).clamp_min(0.0) * u[11]).clamp(7.0, 26.0)

    q_s = torch.cat([
        l_mid_s,
        torch.stack([
            6.0 * ones_f, 34.0 * ones_f,
            dist_p, dist_p + 2.0, dist_p + 4.0,
            dist_q, dist_q + 7.0, dist_q + 10.5,
            s_conf, d_b, dist_ped, d_h, dist_s, dist_l,
        ], dim=1),
    ], dim=1)
    q_pts, q_dirs = _along_poly(route_poly, q_s, extend=True)
    r_dir_lanes = q_dirs[:, :lanes.shape[1]]
    pts_sc, dirs_sc = q_pts[:, lanes.shape[1]:], q_dirs[:, lanes.shape[1]:]

    align = (l_head * r_dir_lanes).sum(dim=-1)
    sides = _dev_const("sides", lambda d: torch.tensor([1.0, -1.0], device=d).view(1, 2, 1, 1), dev)
    beside = ((sides * l_side[:, None]) >= 2.4) & ((sides * l_side[:, None]) <= 4.4) & (lane_mask & (align > 0.75))[:, None, :, None]
    cov = (
        (beside & (l_at[:, None] >= 6.0) & (l_at[:, None] <= 18.0)).any(dim=(2, 3))
        & (beside & (l_at[:, None] >= 16.0) & (l_at[:, None] <= 28.0)).any(dim=(2, 3))
        & (beside & (l_at[:, None] >= 26.0) & (l_at[:, None] <= 38.0)).any(dim=(2, 3))
    )
    meas = beside & (l_at[:, None] >= 6.0) & (l_at[:, None] <= 38.0)
    centre = (l_side[:, None] * meas).sum(dim=(2, 3)) / meas.sum(dim=(2, 3)).clamp_min(1)
    clear_ag = ~(agent_mask[:, None] & ((ag_lat[:, None] - centre[:, :, None]).abs() < 2.0) & (ag_at[:, None] > -15.0) & (ag_at[:, None] < 45.0)).any(2)
    ok_side = cov & clear_ag & (centre.abs() >= 2.6)
    best_side_idx = (ok_side.long() * _dev_const("side_prio", lambda d: torch.tensor([[2, 1]], device=d), dev)).argmax(dim=1)
    has_adj = ok_side.any(dim=1)
    adj_off = torch.gather(centre, 1, best_side_idx[:, None])[:, 0]
    straightish = (dirs_sc[:, 0] * dirs_sc[:, 1]).sum(-1) > 0.90

    # Eligibilities
    base_ok = selected & route_ok & follows_route
    s6 = base_ok & (cat >= t5)
    is_launch = u[2] < 0.5
    elig_launch = s6 & is_launch & (clear_ahead >= 35.0) & (v0 >= 2.0) & (travelled[:, -1] >= 8.0)
    elig_limit = s6 & ~is_launch & (v0 >= 4.0) & (travelled[:, -1] >= 10.0) & ~elig_launch
    used = elig_launch | elig_limit

    s5 = base_ok & (cat >= t4) & (cat < t5) & ~used
    elig_pass = s5 & (u[2] >= 0.5) & (clear_ahead >= 38.0) & straightish & has_adj & (n_free_ag >= 3) & (v0 >= 1.5) & (travelled[:, -1] >= 6.0)
    stand_pass = elig_pass & stand_pass_draw
    used = used | elig_pass
    lim_q = (dist_q - 2.3 - EGO_FRONT - 4.0).clamp_min(0.0)
    elig_queue = s5 & ~elig_pass & (n_free_ag >= 2) & (dist_q + 10.5 < clear_ahead) & _stop_feasible(v0, lim_q)
    used = used | elig_queue

    s4 = base_ok & (cat >= t3) & (cat < t4) & ~used
    lim_c = (s_conf - EGO_FRONT - 3.5).clamp_min(0.0)
    elig_cross = s4 & (n_free_ag >= 1) & (s_conf + 3.0 < clear_ahead) & _stop_feasible(v0, lim_c)
    used = used | elig_cross

    s3 = base_ok & (cat >= t2) & (cat < t3) & ~used & (n_free_ag >= 1)
    bystander = u[2] < 0.25
    side_ped = s3 & bystander
    lim_ped = (dist_ped - 0.4 - EGO_FRONT - 4.5).clamp_min(0.0)
    active_ped = s3 & ~bystander & (dist_ped + 3.0 < clear_ahead) & _stop_feasible(v0, lim_ped)
    used = used | side_ped | active_ped

    s2 = base_ok & (cat >= t1) & (cat < t2) & ~used & has_free_ctl
    harmless = u[2] < 0.25
    harmless_sig = s2 & harmless
    lim_s = (dist_s - EGO_FRONT - 2.0).clamp_min(0.0)
    active_sig = s2 & ~harmless & (dist_s + 2.0 < clear_ahead) & _stop_feasible(v0, lim_s)
    used = used | harmless_sig | active_sig

    s1 = base_ok & ~used & (n_free_ag >= 1)
    hard_lim = (dist_l - 2.3 - EGO_FRONT - 4.5).clamp_min(0.0)
    gap0 = (hard_lim - headway).clamp_min(0.0)
    elig_lead = s1 & (dist_l + 5.0 < clear_ahead) & _stop_feasible(dv_pos, gap0)
    used = used | elig_lead

    # Clean fallback to speed-limit compliance on remaining selected moving rows (v0 >= 4.0)
    elig_limit_fb = base_ok & ~used & (v0 >= 4.0) & (travelled[:, -1] >= 10.0)
    elig_limit = elig_limit | elig_limit_fb
    used = used | elig_limit_fb

    # Unified 1D longitudinal profile (2 compact branches: ramp vs stop/follow/yield)
    # Branch A: Ramp (launch / limit / pass / v0<=v_lead follow)
    posted = torch.where(ego[:, 2] > 0.5, ego[:, 1].clamp_min(4.0), 20.0 * ones_f)
    cap = (v0 * (0.45 + 0.40 * u[3])).clamp_min(4.0)
    v_pass = torch.where(stand_pass, 4.0 * ones_f, v0.clamp(3.0, 8.5))
    a_p = torch.where(stand_pass, 1.6 * ones_f, torch.where(v0 > 8.5, -1.5, torch.where(v0 < 3.0, 1.5, zeros_f)))

    use_ramp = elig_launch | elig_limit | elig_pass | (elig_lead & (v0 <= v_lead))
    r_v0 = torch.where(elig_launch | stand_pass, zeros_f, v0)
    r_vcap = torch.where(elig_launch, posted, torch.where(elig_limit, cap, torch.where(elig_pass, v_pass, v_lead)))
    r_acc = torch.where(elig_launch, 2.2 * ones_f, torch.where(elig_limit, -1.5 * ones_f, torch.where(elig_pass, a_p, 1.5 * ones_f)))
    t_r = torch.where(r_acc != 0.0, ((r_vcap - r_v0) / torch.where(r_acc != 0.0, r_acc, ones_f)).abs(), zeros_f)[:, None]
    tt_r = torch.minimum(seconds, t_r)
    s_ramp = r_v0[:, None] * tt_r + 0.5 * r_acc[:, None] * (tt_r * tt_r) + r_vcap[:, None] * (seconds - tt_r)
    s_ramp = torch.where(elig_pass[:, None], s_ramp, torch.minimum(s_ramp, torch.where((elig_lead & (v0 <= v_lead))[:, None], hard_lim[:, None] + v_lead[:, None] * seconds, travelled)))

    # Branch B: Stop / Yield / Slow-follow
    v_other = 4.0 + 6.0 * u[6]
    t_cross = 1.0 + 2.0 * u[7]
    b_vlead = torch.where(elig_lead, v_lead, zeros_f)
    b_gap = torch.where(elig_lead, gap0, torch.where(elig_cross, lim_c, torch.where(elig_queue, lim_q, torch.where(active_ped, lim_ped, lim_s)))).clamp_min(0.0)
    b_dv = (v0 - b_vlead).clamp_min(0.0)
    b_au = ((b_dv * b_dv) / (2.0 * b_gap.clamp_min(0.25))).clamp(2.0, 4.0)
    b_tc = ((b_gap - (b_dv * b_dv) / (2.0 * b_au)) / b_dv.clamp_min(1e-4)).clamp_min(0.0)
    b_tb = b_dv / b_au
    tc = torch.minimum(seconds, b_tc[:, None])
    tb = torch.minimum((seconds - b_tc[:, None]).clamp_min(0.0), b_tb[:, None])
    s_slow = b_vlead[:, None] * seconds + torch.where((b_gap <= 1e-3)[:, None], zeros_f[:, None], torch.minimum(b_dv[:, None] * tc + b_dv[:, None] * tb - 0.5 * b_au[:, None] * (tb * tb), b_gap[:, None]))
    t_go = torch.maximum(t_cross + 1.0, b_tc + b_tb)
    after_c = (seconds - t_go[:, None]).clamp_min(0.0)
    s_slow = s_slow + torch.where(elig_cross[:, None], 0.5 * 1.5 * (after_c * after_c), zeros_f[:, None])
    s_slow = torch.where((elig_cross | elig_lead)[:, None] & (travelled[:, -1:] >= 4.0), torch.minimum(s_slow, travelled), s_slow)

    s_target = torch.where(use_ramp[:, None], s_ramp, s_slow)

    # Single resampling pass
    pts_rte, dirs_rte = _along_poly(route_poly, s_target, extend=True)
    pts_log, _ = _along_poly(logged, torch.minimum(s_target, travelled[:, -1:]), extend=False)
    use_log = (~elig_pass & (travelled[:, -1] >= 4.0))[:, None] & (s_target <= travelled[:, -1:] + 0.05)
    new_fut = torch.where(use_log[..., None], pts_log, pts_rte)

    # Pass lateral shift
    obs_len = torch.where(is_cones, 4.5, 4.6)
    entry_end = (dist_p - obs_len * 0.5 - EGO_FRONT - 1.0).clamp_min(1.0)
    entry_start = torch.where(stand_pass, 0.5 * ones_f, torch.where(mid_pass, -6.0 * ones_f, (entry_end - 12.0).clamp_min(0.0)))
    into = ((s_ramp - entry_start[:, None]) / (entry_end - entry_start).clamp_min(2.0)[:, None]).clamp(0.0, 1.0)
    away = (1.0 - (s_ramp - (dist_p + obs_len * 0.5 + EGO_FRONT + 3.5)[:, None]) / 14.0).clamp(0.0, 1.0)
    pass_lat = adj_off.sign() * adj_off.abs().clamp(3.0, 3.8)
    shift_profile = pass_lat[:, None] * (into * into * (3.0 - 2.0 * into)) * (away * away * (3.0 - 2.0 * away))
    nrms_rte = torch.stack([-dirs_rte[..., 1], dirs_rte[..., 0]], -1)
    new_fut = torch.where(elig_pass[:, None, None], pts_rte + shift_profile[..., None] * nrms_rte, new_fut)

    mod_fut = elig_launch | elig_limit | elig_pass | elig_queue | elig_cross | active_ped | active_sig | elig_lead
    future = torch.where(mod_fut[:, None, None], new_fut, future)
    ego[:, 0] = torch.where(elig_launch | stand_pass, zeros_f, ego[:, 0])
    ego[:, 1] = torch.where(elig_limit, cap, ego[:, 1])
    ego[:, 2] = torch.where(elig_limit, ones_f, ego[:, 2])
    tags = torch.where(elig_launch | stand_pass, (tags & ~TAG_STOPPING) | TAG_STANDING | TAG_LAUNCHING, tags)
    tags = torch.where(elig_limit | elig_queue | elig_cross | active_ped | elig_lead, tags | TAG_STOPPING, tags)
    tags = torch.where(active_sig, tags | TAG_STOPPING | TAG_AT_SIGNAL, tags)

    # ---- Batched construction of all 3 agent slots + 1 control slot via single index select ----
    p_obs0, d_obs0 = pts_sc[:, 2], dirs_sc[:, 2]
    p_obs1, d_obs1 = pts_sc[:, 3], dirs_sc[:, 3]
    p_obs2, d_obs2 = pts_sc[:, 4], dirs_sc[:, 4]
    p_q1, d_q1 = pts_sc[:, 5], dirs_sc[:, 5]
    p_q2, d_q2 = pts_sc[:, 6], dirs_sc[:, 6]
    p_ql = pts_sc[:, 7]
    pt_c, dir_c = pts_sc[:, 8], dirs_sc[:, 8]
    pb, db = pts_sc[:, 9], dirs_sc[:, 9]
    pp, dp = pts_sc[:, 10], dirs_sc[:, 10]
    ph, dh = pts_sc[:, 11], dirs_sc[:, 11]
    ps = pts_sc[:, 12]
    pl_ag, dl_ag = pts_sc[:, 13], dirs_sc[:, 13]

    taper = (1.0 + 0.5 * u[7]) * torch.where(u[8] < 0.5, -1.0, 1.0)
    n_obs0 = torch.stack([-d_obs0[:, 1], d_obs0[:, 0]], -1)
    n_obs2 = torch.stack([-d_obs2[:, 1], d_obs2[:, 0]], -1)

    swung = torch.atan2(dir_c[:, 1], dir_c[:, 0])
    ang_c = swung + torch.where((swung > 0.30) & (u[5] < 0.75), 3.14159265 + (u[4] * 2.0 - 1.0) * 0.14, torch.where(u[3] < 0.5, -1.0, 1.0) * (0.95 + 1.20 * u[4]))
    course_c = torch.stack([torch.cos(ang_c), torch.sin(ang_c)], -1)
    p0_c = pt_c - (v_other * t_cross)[:, None] * course_c
    v0_c = v_other[:, None] * course_c

    nb = torch.stack([-db[:, 1], db[:, 0]], -1)
    walk_b = torch.where(u[6] < 0.5, zeros_f, 0.8 + 0.7 * u[7])
    face_b = torch.stack([torch.cos(6.283185 * u[8]), torch.sin(6.283185 * u[8])], -1)
    p_byst = pb + (torch.where(u[4] < 0.5, -1.0, 1.0) * (3.2 + 1.8 * u[5]))[:, None] * nb
    h_byst = torch.where((walk_b > 0)[:, None], db, face_b)

    np_vec = torch.stack([-dp[:, 1], dp[:, 0]], -1)
    linger = u[4] < 0.5
    cross_dir = torch.where(u[5] < 0.5, -1.0, 1.0)[:, None] * np_vec
    v_walk = 0.9 + 0.9 * u[6]
    t_arr = 0.8 + 1.7 * u[7]
    face_linger = torch.stack([torch.cos(6.283185 * u[6]), torch.sin(6.283185 * u[6])], -1)
    p_aped = torch.where(linger[:, None], pp + ((u[5] * 2.0 - 1.0) * 1.1)[:, None] * np_vec, pp - (v_walk * t_arr)[:, None] * cross_dir)
    h_aped = torch.where(linger[:, None], face_linger, cross_dir)
    v_aped = torch.where(linger[:, None], torch.zeros_like(cross_dir), v_walk[:, None] * cross_dir)

    # Build Slot 0 candidates (B, 7, 11) and select with one argmax+gather!
    zv = torch.zeros_like(p_obs0)
    def _ag_row(p, h, v, l, w_, is_v, is_p):
        return torch.cat([p, h, v, l[:, None], w_[:, None], is_v[:, None], is_p[:, None], zeros_f[:, None]], dim=-1)

    c_pass_car = _ag_row(p_obs0, d_obs0, zv, 4.6 * ones_f, 2.0 * ones_f, ones_f, zeros_f)
    c_pass_cone0 = _ag_row(p_obs0 + (-0.7 * taper)[:, None] * n_obs0, d_obs0, zv, 0.5 * ones_f, 0.5 * ones_f, zeros_f, zeros_f)
    c_queue0 = _ag_row(p_q1, d_q1, zv, 4.6 * ones_f, 2.0 * ones_f, ones_f, zeros_f)
    c_cross0 = _ag_row(p0_c, course_c, v0_c, 4.6 * ones_f, 2.0 * ones_f, ones_f, zeros_f)
    c_byst0 = _ag_row(p_byst, h_byst, walk_b[:, None] * db, 0.8 * ones_f, 0.8 * ones_f, zeros_f, ones_f)
    c_aped0 = _ag_row(p_aped, h_aped, v_aped, 0.8 * ones_f, 0.8 * ones_f, zeros_f, ones_f)
    c_lead0 = _ag_row(pl_ag, dl_ag, v_lead[:, None] * dl_ag, 4.6 * ones_f, 2.0 * ones_f, ones_f, zeros_f)

    cand0 = torch.stack([c_pass_car, c_pass_cone0, c_queue0, c_cross0, c_byst0, c_aped0, c_lead0], dim=1)
    m_pass_car = elig_pass & ~is_cones
    m_pass_cone0 = elig_pass & is_cones
    m0_stack = torch.stack([m_pass_car, m_pass_cone0, elig_queue, elig_cross, side_ped, active_ped, elig_lead], dim=1)
    idx0 = m0_stack.int().argmax(dim=1)
    row0 = cand0[rows, idx0]
    m_slot0 = m0_stack.any(dim=1)

    row1 = _ag_row(
        torch.where(elig_queue[:, None], p_q2, p_obs1),
        torch.where(elig_queue[:, None], d_q2, d_obs1),
        zv,
        torch.where(elig_queue, 4.6, 0.5),
        torch.where(elig_queue, 2.0, 0.5),
        elig_queue.float(),
        zeros_f,
    )
    m_slot1 = elig_queue | m_pass_cone0
    row2 = _ag_row(p_obs2 + (0.7 * taper)[:, None] * n_obs2, d_obs2, zv, 0.5 * ones_f, 0.5 * ones_f, zeros_f, zeros_f)

    new_rows = torch.stack([row0, row1, row2], dim=1)  # (B, 3, 11)
    new_masks = torch.stack([m_slot0, m_slot1, m_pass_cone0], dim=1)  # (B, 3)
    cur_slots = agents[rows[:, None], ag_slots]
    agents[rows[:, None], ag_slots] = torch.where(new_masks[:, :, None], new_rows, cur_slots)
    agent_mask[rows[:, None], ag_slots] = agent_mask[rows[:, None], ag_slots] | new_masks
    new_afs = new_rows[:, :, None, :2] + seconds[0, None, None, :, None] * new_rows[:, :, None, 4:6]
    af[rows[:, None], ag_slots] = torch.where(new_masks[:, :, None, None], new_afs, af[rows[:, None], ag_slots])

    # Control slot
    nh = torch.stack([-dh[:, 1], dh[:, 0]], -1)
    is_green = u[3] < 0.5
    pos_h = ph + torch.where(is_green, zeros_f, torch.where(u[5] < 0.5, -1.0, 1.0) * (7.0 + 8.0 * u[6]))[:, None] * nh
    is_yellow = (u[5] < 0.25) & _stop_feasible(v0, lim_s, max_decel=2.8)
    m_q_ctl = elig_queue & has_free_ctl & (u[7] < 0.5)
    m_ctl = harmless_sig | active_sig | m_q_ctl
    row_c = torch.stack([
        torch.where(m_q_ctl, p_ql[:, 0], torch.where(harmless_sig, pos_h[:, 0], ps[:, 0])),
        torch.where(m_q_ctl, p_ql[:, 1], torch.where(harmless_sig, pos_h[:, 1], ps[:, 1])),
        torch.where(m_q_ctl, ones_f, torch.where(harmless_sig, (~is_green).float(), (~is_yellow).float())),
        torch.where(active_sig, is_yellow.float(), zeros_f),
        torch.where(harmless_sig, is_green.float(), zeros_f),
        zeros_f,
        torch.where(harmless_sig, is_green.float(), ones_f),
    ], dim=-1)
    controls[rows, ctl_slot] = torch.where(m_ctl[:, None], row_c, controls[rows, ctl_slot])
    control_mask[rows, ctl_slot] = control_mask[rows, ctl_slot] | m_ctl

    # Mid-pass ego lateral y shift
    u0 = ((0.0 - entry_start) / (entry_end - entry_start).clamp_min(2.0)).clamp(0.0, 1.0)
    lat0 = torch.where(mid_pass, pass_lat * (u0 * u0 * (3.0 - 2.0 * u0)), zeros_f)
    mp = elig_pass & mid_pass
    dy = torch.where(mp, lat0, zeros_f)
    agents[:, :, 1] = torch.where(mp[:, None], agents[:, :, 1] - dy[:, None], agents[:, :, 1])
    lanes[:, :, :, 1] = torch.where(mp[:, None, None], lanes[:, :, :, 1] - dy[:, None, None], lanes[:, :, :, 1])
    controls[:, :, 1] = torch.where(mp[:, None], controls[:, :, 1] - dy[:, None], controls[:, :, 1])
    route[:, :, 1] = torch.where(mp[:, None], route[:, :, 1] - dy[:, None], route[:, :, 1])
    af[:, :, :, 1] = torch.where(mp[:, None, None], af[:, :, :, 1] - dy[:, None, None], af[:, :, :, 1])
    future[:, :, 1] = torch.where(mp[:, None], future[:, :, 1] - dy[:, None], future[:, :, 1])

    return ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route, future, af, tags, used


_CUDA_GRAPHS = {}


@torch.no_grad()
def apply_practice(w, gen, pc: PracticeConfig):
    """Apply GPU-vectorized kinematic-safe practice scenarios to `pc.share` of `w`."""
    if pc.share <= 0.0 or w is None or len(w["ego"]) == 0:
        return w

    B = w["ego"].shape[0]
    dev = w["ego"].device
    u = torch.rand(18, B, generator=gen, device=dev)

    ego = w["ego"].float().clone()
    agents = w["agents"].float().clone()
    agent_mask = w["agent_mask"].bool().clone()
    lanes = w["lanes"].float().clone()
    lane_mask = w["lane_mask"].bool().clone()
    controls = w["controls"].float().clone()
    control_mask = w["control_mask"].bool().clone()
    route = w["route"].float().clone()
    future = w["future"].float().clone()
    af = (
        w["agent_future"].float().clone()
        if "agent_future" in w
        else torch.full((B, AGENTS, STEPS, 2), float("nan"), device=dev, dtype=torch.float32)
    )
    tags = w["tags"].to(torch.int32).clone() if "tags" in w else torch.zeros(B, dtype=torch.int32, device=dev)

    t1 = pc.lead_share
    t2 = t1 + pc.signal_share
    t3 = t2 + pc.ped_share
    t4 = t3 + pc.crosser_share
    t5 = t4 + pc.queue_pass_share
    tot = max(t5 + pc.launch_limit_share, 1e-6)
    args = (ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route, future, af, tags, u)
    params = (pc.share, t1, t2, t3, t4, t5, tot)

    # On CUDA, replay a captured CUDA Graph per (B, device, params) for < 1 ms dispatch overhead!
    if dev.type == "cuda" and not torch.cuda.is_current_stream_capturing():
        key = (B, dev.index, params)
        entry = _CUDA_GRAPHS.get(key)
        if entry is None and len(_CUDA_GRAPHS) < 16:
            s_in = [x.clone() for x in args]
            for _ in range(2):
                _ = _practice_core(*[x.clone() for x in s_in], *params)
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_out = _practice_core(*s_in, *params)
            entry = (g, s_in, s_out)
            _CUDA_GRAPHS[key] = entry
        if entry is not None:
            g, s_in, s_out = entry
            for dst, src in zip(s_in, args):
                dst.copy_(src)
            g.replay()
            res = tuple(o.clone() for o in s_out)
        else:
            res = _practice_core(*args, *params)
    else:
        res = _practice_core(*args, *params)

    ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route, future, af, tags, used = res
    out = dict(w)
    out.update(
        ego=ego,
        agents=agents,
        agent_mask=agent_mask,
        lanes=lanes,
        lane_mask=lane_mask,
        controls=controls,
        control_mask=control_mask,
        route=route,
        future=future,
        agent_future=af,
        tags=tags,
        practiced=used,
    )
    return out

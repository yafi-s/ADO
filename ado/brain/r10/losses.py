"""R10-v2 losses: Safe-Aware WTA, Mode Diversity, Footprint Penalties, Agent-Future, and Calibrated Multi-Head Judge.

Every row contributes only the losses its source supports:
  Waymo & CARLA rows: (a) along/across imitation + Safe-Aware WTA prior CE + deep supervision + mode diversity,
                      (b) full footprint penalties (collision, offroad, stillness via ado.brain.losses),
                      (c) agent_future Smooth-L1 (masked over finite targets & agent_mask).
  Simulator groups:   (d) Symlog HL-Gauss CE for value20 & value40,
                      (e) calibrated plain BCE over 8 EVENTS,
                      (f) Smooth-L1 over 5 CONT heads,
                      (g) MultiPV ranking KL using composite_score(None, judged, weights),
                      (h) better-path pull ONLY on valid search variants (1 <= variant <= 12), NEVER variant >= 20.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .model import MODES, R10v2Config, ScoreWeights, composite_score, symlog

FAST_LOSS = dict(
    ds_batched=True,
    sim_nosync=True,
)


@dataclass
class LossConfig:
    imitation: float = 1.0
    sideways: float = 2.0
    prior_ce: float = 1.5
    deep_supervision: float = 0.5
    safe_wta: bool = True
    safe_wta_bad_intrusion: float = 0.15
    safe_wta_good_intrusion: float = 0.05
    safe_wta_max_ade: float = 3.5
    diversity: float = 0.05
    diversity_margin: float = 0.35
    collision: float = 4.0
    offroad: float = 5.0
    stillness: float = 1.0
    aux_all_modes: float = 0.25
    agent_future: float = 0.5

    judge_value20: float = 1.0
    judge_value40: float = 0.3
    value_sigma: float = 0.75
    judge_events: float = 1.5
    judge_cont: float = 0.5
    rank_kl: float = 1.0
    rank_temp: float = 0.25
    better_path: float = 0.5
    better_margin: float = 0.1

    def to_dict(self):
        return asdict(self)


def hl_gauss(target_h, cfg: R10v2Config, sigma_bins=0.75):
    """HL-Gauss target distribution over value bins in bounded Symlog space. (N,) -> (N, bins)."""
    t = target_h.float().clamp(cfg.value_lo, cfg.value_hi).unsqueeze(-1)
    edges = torch.linspace(cfg.value_lo, cfg.value_hi, cfg.value_bins + 1, device=t.device, dtype=torch.float32)
    sigma = sigma_bins * (cfg.value_hi - cfg.value_lo) / cfg.value_bins
    cdf = 0.5 * (1.0 + torch.erf((edges[None] - t) / (sigma * math.sqrt(2.0))))
    p = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-12)
    return p / p.sum(-1, keepdim=True)


def along_across(paths, target, sideways):
    """Smooth-L1 split along and across target path. paths, target (N, 8, 2) -> (N,)."""
    step = target - torch.cat([torch.zeros_like(target[:, :1]), target[:, :-1]], dim=1)
    ahead = torch.zeros_like(step)
    ahead[..., 0] = 1.0
    along = torch.where(step.norm(dim=-1, keepdim=True) > 0.2, F.normalize(step, dim=-1), ahead)
    across = torch.stack([-along[..., 1], along[..., 0]], dim=-1)
    miss = paths - target
    zero = torch.zeros_like(miss[..., 0])
    a = F.smooth_l1_loss((miss * along).sum(-1), zero, beta=0.5, reduction="none").mean(-1)
    c = F.smooth_l1_loss((miss * across).sum(-1), zero, beta=0.1, reduction="none").mean(-1)
    return 0.5 * (a + sideways * c)


def along_across_layers(paths, target, sideways):
    """along_across for L decoder layers at once: paths (L, N, 8, 2), target (N, 8, 2) -> (L, N)."""
    step = target - torch.cat([torch.zeros_like(target[:, :1]), target[:, :-1]], dim=1)
    ahead = torch.zeros_like(step)
    ahead[..., 0] = 1.0
    along = torch.where(step.norm(dim=-1, keepdim=True) > 0.2, F.normalize(step, dim=-1), ahead)
    across = torch.stack([-along[..., 1], along[..., 0]], dim=-1)
    miss = paths - target
    zero = torch.zeros_like(miss[..., 0])
    a = F.smooth_l1_loss((miss * along).sum(-1), zero, beta=0.5, reduction="none").mean(-1)
    c = F.smooth_l1_loss((miss * across).sum(-1), zero, beta=0.1, reduction="none").mean(-1)
    return 0.5 * (a + sideways * c)


def nearest(paths, target):
    """Index of proposal nearest target by mean waypoint distance. paths (N, M, 8, 2), target (N, 8, 2)."""
    err = ((paths - target[:, None]) ** 2).sum(-1).add(1e-6).sqrt().mean(-1)
    return err.argmin(1), err


def _mean(x, mask):
    m = mask.float()
    return (x * m).sum() / m.sum().clamp_min(1.0)


def imitation_losses(out, batch, lc: LossConfig):
    """Imitation + Safe-Aware WTA + diversity + footprint penalties + agent_future loss (Waymo & CARLA rows)."""
    future = batch["future"].float()
    layers = out["layers"]
    paths = layers[-1]
    rows = torch.arange(len(paths), device=paths.device)

    if FAST_LOSS["ds_batched"] and lc.deep_supervision and len(layers) > 1:
        L, N = len(layers), len(paths)
        P = torch.stack(layers, 0)
        b_all, e_all = nearest(P.flatten(0, 1), future.repeat(L, 1, 1))
        b_all = b_all.view(L, N)
        sel = P[torch.arange(L, device=P.device)[:, None], rows[None, :], b_all]
        per = along_across_layers(sel, future, lc.sideways).mean(-1)
        best, err = b_all[-1], e_all.view(L, N, -1)[-1]
        reg = per[-1]
        ds = per[:-1].mean()
        total = lc.imitation * (reg + lc.deep_supervision * ds)
        m = {
            "imitation": reg.detach(),
            "minade": err.min(1).values.mean().detach(),
            "deep_supervision": ds.detach(),
        }
    else:
        best, err = nearest(paths, future)
        reg = along_across(paths[rows, best], future, lc.sideways).mean()
        total = lc.imitation * reg
        m = {"imitation": reg.detach(), "minade": err.min(1).values.mean().detach()}
        if lc.deep_supervision and len(layers) > 1:
            ds_list = []
            for p in layers[:-1]:
                b, _ = nearest(p, future)
                ds_list.append(along_across(p[rows, b], future, lc.sideways).mean())
            ds = torch.stack(ds_list).mean()
            total = total + lc.imitation * lc.deep_supervision * ds
            m["deep_supervision"] = ds.detach()

    # Compute footprint depths once when needed by safe_wta or footprint penalties
    has_scene = "agents" in batch and "lanes" in batch
    col_depth = off_depth = None
    if has_scene and (lc.safe_wta or lc.collision or lc.offroad or lc.stillness):
        from ado.brain import losses as R
        from ado.brain.model import LOGGED_TOLERANCE

        with torch.autocast(device_type=paths.device.type, enabled=False):
            p32 = paths.float()
            both = torch.cat((future[:, None], p32), 1)
            if lc.stillness:
                v_still = R.stillness_penalty(p32[rows, best], future)
                total = total + lc.stillness * v_still
                m["stillness"] = v_still.detach()
            if lc.collision or lc.safe_wta:
                c_col = R.ego_circle_centres(both, stable_heading=False)
                col_depth = R.collision_penalty(
                    c_col, batch["agents"].float(), batch["agent_mask"].bool(), pass_v2=True
                )
            if lc.offroad or lc.safe_wta:
                c_off = R.ego_circle_centres(both, stable_heading=True)
                off_depth, _ = R.offroad_penalty(
                    c_off, batch["lanes"].float(), batch["lane_mask"].bool(), skip_full=True, return_coverage=True
                )

            def reduce(depth):
                masked = depth[:, 0].detach().amax(dim=-1) > LOGGED_TOLERANCE
                per_mode = depth[:, 1:].mean(dim=-1)
                per_row = per_mode[rows, best] + lc.aux_all_modes * per_mode.mean(dim=1)
                return per_row.masked_fill(masked, 0.0).mean()

            if lc.collision and col_depth is not None:
                vc = reduce(col_depth)
                total = total + lc.collision * vc
                m["collision"] = vc.detach()
            if lc.offroad and off_depth is not None:
                vo = reduce(off_depth)
                total = total + lc.offroad * vo
                m["offroad"] = vo.detach()

            # Safe-Aware WTA target selection for prior_ce
            ce_target = best
            if lc.safe_wta and col_depth is not None and off_depth is not None:
                target_clean = (
                    (col_depth[:, 0].detach().amax(dim=-1) <= LOGGED_TOLERANCE)
                    & (off_depth[:, 0].detach().amax(dim=-1) <= LOGGED_TOLERANCE)
                )
                mode_intr = (col_depth[:, 1:].detach() + off_depth[:, 1:].detach()).amax(dim=-1)
                best_intr = mode_intr[rows, best]
                bad_best = target_clean & (best_intr > lc.safe_wta_bad_intrusion)
                safe_cand = (mode_intr <= lc.safe_wta_good_intrusion) & (err.detach() <= lc.safe_wta_max_ade)
                has_safe = safe_cand.any(dim=1)
                safe_mode = err.detach().masked_fill(~safe_cand, float("inf")).argmin(dim=1)
                switched = bad_best & has_safe
                ce_target = torch.where(switched, safe_mode, best)
                m["safe_wta_switched"] = switched.float().mean().detach()
    else:
        ce_target = best

    ce = F.cross_entropy(out["prior"].float(), ce_target)
    total = total + lc.prior_ce * ce
    m["prior_ce"] = ce.detach()

    # Mode diversity regularizer: repel mode pairs collapsing within diversity_margin across all 8 waypoints
    if lc.diversity:
        diff = paths[:, :, None] - paths[:, None, :]
        dist = torch.sqrt((diff ** 2).sum(-1) + 1e-6).mean(-1)
        tri = torch.triu(torch.ones(MODES, MODES, device=paths.device, dtype=torch.bool), diagonal=1)
        repel = (lc.diversity_margin - dist).relu()[:, tri]
        ego_spd = batch["ego"][:, 0].float() if "ego" in batch else torch.ones(len(paths), device=paths.device)
        active_div = (ego_spd > 0.5) | (future.norm(dim=-1).amax(-1) > 0.5)
        div = (repel.mean(-1) * active_div.float()).mean()
        total = total + lc.diversity * div
        m["diversity"] = div.detach()

    # Agent-future Smooth-L1 loss (masked over finite targets & agent_mask)
    if out.get("agent_future") is not None and lc.agent_future and "agent_future" in batch:
        tgt = batch["agent_future"].float()
        ok = torch.isfinite(tgt).all(-1) & batch["agent_mask"].bool()[..., None]
        diff_af = torch.where(ok[..., None], out["agent_future"].float() - torch.nan_to_num(tgt), torch.zeros_like(tgt))
        per_af = F.smooth_l1_loss(diff_af, torch.zeros_like(diff_af), beta=1.0, reduction="none").sum(-1)
        af = (per_af * ok).sum() / ok.sum().clamp_min(1)
        total = total + lc.agent_future * af
        m["agent_future"] = af.detach()
        m["agent_future_targets"] = ok.sum().detach().float()

    return total, m


def sim_losses(out, batch, lc: LossConfig, cfg: R10v2Config, weights: ScoreWeights | None = None):
    """Calibrated Multi-Head Judge losses + MultiPV composite ranking + better-path pull."""
    mask20 = batch["path_mask"].bool() & batch["valid20"].bool()
    valid40 = batch["valid40"].bool() if "valid40" in batch else batch["valid20"].bool()
    mask40 = batch["path_mask"].bool() & valid40
    ret20 = batch["ret20"].float()
    ret40 = batch["ret40"].float() if "ret40" in batch else ret20
    judged = out["judged"]
    total = ret20.new_zeros(())
    m = {}

    # 1) Value20 & Value40: Symlog HL-Gauss CE
    v20_log = judged["value20"].float()
    v40_log = judged["value40"].float()
    n20 = mask20.sum().clamp_min(1)
    n40 = mask40.sum().clamp_min(1)

    safe_r20 = torch.where(mask20, ret20, torch.zeros_like(ret20))
    tgt20 = hl_gauss(symlog(safe_r20.reshape(-1)), cfg, lc.value_sigma)
    per_v20 = -(tgt20 * F.log_softmax(v20_log.reshape(-1, cfg.value_bins), -1)).sum(-1)
    vce20 = torch.where(mask20.reshape(-1), per_v20, torch.zeros_like(per_v20)).sum() / n20

    safe_r40 = torch.where(mask40, ret40, torch.zeros_like(ret40))
    tgt40 = hl_gauss(symlog(safe_r40.reshape(-1)), cfg, lc.value_sigma)
    per_v40 = -(tgt40 * F.log_softmax(v40_log.reshape(-1, cfg.value_bins), -1)).sum(-1)
    vce40 = torch.where(mask40.reshape(-1), per_v40, torch.zeros_like(per_v40)).sum() / n40

    total = total + lc.judge_value20 * vce20 + lc.judge_value40 * vce40
    m["judge_value20"] = vce20.detach()
    m["judge_value40"] = vce40.detach()

    # 2) Calibrated BCE over all 8 EVENTS (4-second union for fatal hazards + offroad so launch-into-red/car lights up!)
    kind20 = batch["kind20"].long()
    kind40 = batch["kind40"].long() if "kind40" in batch else kind20
    red40 = batch["red40"].bool() if "red40" in batch else batch["red20"].bool()
    off40 = (batch["offroad40"].float() > 0) if "offroad40" in batch else (batch["offroad20"].float() > 0)
    use40 = valid40
    z = torch.zeros_like(ret20)
    q_ticks20 = batch["q_ticks20"].float() if "q_ticks20" in batch else z
    rear_end20 = batch["rear_end20"].float() if "rear_end20" in batch else z
    events_tgt = torch.stack([
        (kind20 == 1) | (use40 & (kind40 == 1)),
        (kind20 == 2) | (use40 & (kind40 == 2)),
        (kind20 == 3) | (use40 & (kind40 == 3)),
        batch["red20"].bool() | (use40 & red40),
        (batch["offroad20"].float() > 0) | (use40 & off40),
        batch["side20"].float() > 0,
        q_ticks20 > 0,
        rear_end20 > 0,
    ], dim=-1).float()
    per_ev = F.binary_cross_entropy_with_logits(judged["events"].float(), events_tgt, reduction="none").mean(-1)
    bce = torch.where(mask20, per_ev, torch.zeros_like(per_ev)).sum() / n20
    total = total + lc.judge_events * bce
    m["judge_events"] = bce.detach()

    # 3) Continuous heads: softplus(p20, p40, over_limit), raw min_clear_log, BCE-logits free_stand in [0, 1]
    prog40 = batch["progress40"].float() if "progress40" in batch else batch["progress20"].float()
    min_clear20 = batch["min_clear20"].float() if "min_clear20" in batch else torch.full_like(ret20, 10.0)
    over_mps20 = batch["over_mps20"].float() if "over_mps20" in batch else z
    free_stand20 = batch["free_stand20"].float() if "free_stand20" in batch else z
    cont_raw = judged["cont"].float()
    cont_pred4 = torch.stack([
        F.softplus(cont_raw[..., 0]),
        F.softplus(cont_raw[..., 1]),
        cont_raw[..., 2],
        F.softplus(cont_raw[..., 3]),
    ], dim=-1)
    cont_tgt4 = torch.stack([
        torch.where(mask20, batch["progress20"].float(), z).clamp_min(0.0) / 10.0,
        torch.where(mask40, prog40, z).clamp_min(0.0) / 20.0,
        torch.log1p(torch.where(mask20, min_clear20, z).clamp(0.0, 20.0)),
        (torch.where(mask20, over_mps20, z) / 20.0).clamp(0.0, 5.0),
    ], dim=-1)
    cont_mask4 = torch.stack([mask20, mask40, mask20, mask20], dim=-1)
    per_cont4 = F.smooth_l1_loss(cont_pred4, cont_tgt4, beta=1.0, reduction="none")
    fs_tgt = (torch.where(mask20, free_stand20, z) / 20.0).clamp(0.0, 1.0)
    per_fs = F.binary_cross_entropy_with_logits(cont_raw[..., 4], fs_tgt, reduction="none")
    cont_loss = (
        torch.where(cont_mask4, per_cont4, torch.zeros_like(per_cont4)).sum() / cont_mask4.sum().clamp_min(1)
        + 0.25 * torch.where(mask20, per_fs, torch.zeros_like(per_fs)).sum() / n20
    )
    total = total + lc.judge_cont * cont_loss
    m["judge_cont"] = cont_loss.detach()

    # 4) MultiPV ranking KL in aligned Symlog space (consistent with hl_gauss calibration!)
    if lc.rank_kl:
        from .model import expected_symlog
        neg = torch.finfo(torch.float32).min / 4
        temp = max(float(lc.rank_temp), 0.05)
        v20_s = expected_symlog(judged["value20"], cfg.value_lo, cfg.value_hi) / temp
        logp20 = F.log_softmax(v20_s.masked_fill(~mask20, neg), -1)
        p20 = F.softmax((symlog(ret20) / temp).masked_fill(~mask20, neg), -1)
        kl20 = _mean((p20 * (p20.clamp_min(1e-12).log() - logp20)).masked_fill(~mask20, 0.0).sum(-1), mask20.sum(-1) >= 2)

        v40_s = expected_symlog(judged["value40"], cfg.value_lo, cfg.value_hi) / temp
        logp40 = F.log_softmax(v40_s.masked_fill(~mask40, neg), -1)
        p40 = F.softmax((symlog(ret40) / temp).masked_fill(~mask40, neg), -1)
        kl40 = _mean((p40 * (p40.clamp_min(1e-12).log() - logp40)).masked_fill(~mask40, 0.0).sum(-1), mask40.sum(-1) >= 2)

        kl = kl20 + 0.3 * kl40
        total = total + lc.rank_kl * kl
        m["rank_kl"] = kl.detach()

    # 5) Better-path pull: ONLY on safe valid search variants (1 <= variant <= 19), NEVER crashes/reds in [0,4]s or variant >= 20
    if lc.better_path:
        var = batch["variant"].long()
        safe40 = mask40 & (kind20 == 0) & (kind40 == 0) & (~batch["red20"].bool()) & (~red40) & (batch["offroad20"].float() == 0) & (~off40)
        cand = (var == 0) & mask20
        shaped = (var >= 1) & (var <= 19) & safe40
        # Combine 2s + 4s return so standstill lane-change passes (which develop gain over 2-4 s) trigger cleanly!
        ret_comb = 0.5 * ret20 + 0.5 * torch.where(mask40, ret40, ret20)
        neg = torch.full_like(ret_comb, -1e9)
        best_cand = torch.where(cand, ret_comb, neg).max(-1).values
        r_shaped = torch.where(shaped, ret_comb, neg)
        best_shaped, which = r_shaped.max(-1)
        active = cand.any(-1) & shaped.any(-1) & (best_shaped > best_cand + lc.better_margin)
        rows = torch.arange(len(ret20), device=ret20.device)
        target = batch["paths"].float()[rows, which]
        props = out["proposals"]
        idx, _ = nearest(props, target)
        per_bp = along_across(props[rows, idx], target, lc.sideways)
        bp = (per_bp * active.float()).sum() / max(1, len(ret20))
        # Also softly train prior logits to rank the winning safe pass higher
        if out.get("prior") is not None:
            prior_bp = F.cross_entropy(out["prior"].float(), idx, reduction="none")
            bp_prior = (prior_bp * active.float()).sum() / max(1, len(ret20))
            total = total + lc.better_path * (bp + 0.3 * bp_prior)
            m["better_path_prior"] = bp_prior.detach()
        else:
            total = total + lc.better_path * bp
        m["better_path"] = bp.detach()
        m["better_path_active"] = active.float().mean().detach()

    # 6) Agent-future supervision on sim moments (100% of sim rows carry extracted Town10 agent_future; zero host sync)
    if out.get("agent_future") is not None and lc.agent_future and "agent_future" in batch:
        tgt = batch["agent_future"].float()
        ok = torch.isfinite(tgt).all(-1) & batch["agent_mask"].bool()[..., None]
        diff_af = torch.where(ok[..., None], out["agent_future"].float() - torch.nan_to_num(tgt), torch.zeros_like(tgt))
        per_af = F.smooth_l1_loss(diff_af, torch.zeros_like(diff_af), beta=1.0, reduction="none").sum(-1)
        af = (per_af * ok).sum() / ok.sum().clamp_min(1)
        total = total + lc.agent_future * af
        m["agent_future"] = af.detach()
        m["agent_future_targets"] = ok.sum().detach().float()

    return total, m

"""Train R10-v2 with MuonAdamW, 3-source Loader (waymo + carla + sim), GPU-vectorized practice engine,
per-block compile, rich held-out evaluation, and bit-exact atomic checkpointing/resume.

  python train.py --preset control --packed DIR --out RUN --steps 2000 [--batch 256] [--device cuda]
  python train.py --resume RUN/ckpt.pt [--device cuda]
  python train.py groups --preset S
  python train.py eval --ckpt RUN/final.pt --packed DIR
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "3")

import sys as _sys

if "--deterministic" in _sys.argv:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import io
import json
import math
import signal
import sys
import time
from pathlib import Path

import torch

from . import losses as losses_module
from . import model as model_module
from . import muon as muon_module
from .data import (
    AugmentConfig,
    Loader,
    Prefetch,
    augment,
    decode_sim,
    decode_waymo,
    eval_rows,
)
from .fast_muon import FastMuonAdamW
from .losses import LossConfig, imitation_losses, sim_losses
from .model import (
    AGENTS,
    EVENTS,
    HIST,
    INPUTS,
    PRESETS,
    R10v2Brain,
    R10v2Config,
    ScoreWeights,
    count,
    preset,
    symlog,
    symexp,
)
from .muon import MuonAdamW
from .practice import PracticeConfig, apply_practice

FAST_TRAIN = dict(
    skip_waymo_judge=True,
    fast_opt=True,
    foreach_ema=True,
    one_sync=True,
)

CKPT_FORMAT = "r10v2-train-ckpt-v1"
WEIGHTS_FORMAT = "r10v2-weights-v1"


def set_all_fast(on=True):
    model_module.set_fast(on)
    for k in losses_module.FAST_LOSS:
        losses_module.FAST_LOSS[k] = on
    for k in FAST_TRAIN:
        FAST_TRAIN[k] = on


# ---- optimiser grouping -----------------------------------------------------------------------------------------------
EMBED = (
    "ego.", "route.", "agent.", "control.", "lane_point.", "lane.", "kind", "in_norm",
    "pair_in.", "wm_pair.", "point.", "step_id",
    "ego_hist_enc.", "ego_hist_scale", "agent_hist_enc.", "agent_hist_scale",
)
HEADS = ("steps.", "mode_score.", "value20.", "value40.", "events.", "cont.", "agent_future.")


class SalmonNames:
    def __init__(self, model):
        self.model = model

    def named_parameters(self):
        for n, p in self.model.named_parameters():
            if n.startswith(EMBED):
                yield "embedding." + n, p
            elif n.startswith(HEADS):
                yield "policy_head." + n, p
            else:
                yield n, p


def make_optimizer(model, lr_muon=0.015, lr_adam=1.5e-3):
    cls = FastMuonAdamW if FAST_TRAIN["fast_opt"] else MuonAdamW
    return cls(
        SalmonNames(model),
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        adam_betas=(0.9, 0.96),
        weight_decay_muon=0.01,
        weight_decay_adam=0.02,
    )


def group_table(model, opt):
    where = {}
    for g in opt.param_groups:
        label = "muon" if g["kind"] == "muon" else ("adamw+decay" if g["weight_decay"] else "adamw")
        for p in g["params"]:
            where[id(p)] = label
    table = {}
    for n, p in model.named_parameters():
        top = n.split(".")[0]
        key = (top, where[id(p)])
        table[key] = table.get(key, 0) + p.numel()
    return table


def print_groups(model, opt):
    table = group_table(model, opt)
    print(f"{'module':16s} {'muon':>12s} {'adamw+decay':>12s} {'adamw':>12s}")
    for top in dict.fromkeys(k[0] for k in table):
        print(f"{top:16s} " + " ".join(f"{table.get((top, g), 0):>12,d}" for g in ("muon", "adamw+decay", "adamw")))
    print(
        f"{'total':16s} "
        + " ".join(f"{sum(v for k, v in table.items() if k[1] == g):>12,d}" for g in ("muon", "adamw+decay", "adamw"))
    )


def patch_muon_compile(device):
    if device.type != "cuda":
        return "eager (CPU)"
    try:
        import triton  # noqa: F401
        return "compiled (triton present)"
    except ImportError:
        muon_module._compiled_ns5 = muon_module._zeropower_ns5_impl
        return "eager (no triton: muon._compiled_ns5 pre-set to eager)"


def compile_blocks(model):
    """Per-block torch.compile(..., dynamic=False) for trunk, decoder, prop_refine, and judge."""
    for blk in model.trunk:
        blk.compile(dynamic=False)
    for blk in model.decoder:
        blk.compile(dynamic=False)
    if model.prop_refine is not None:
        for blk in model.prop_refine:
            blk.compile(dynamic=False)
    for blk in model.judge:
        blk.compile(dynamic=False)


# ---- step -------------------------------------------------------------------------------------------------------------
IM_CAT_KEYS = (*INPUTS, "future", "agent_future", "ego_hist", "agent_hist", "tags", "is_sdc", "is_oracle")


def _concat_imitation(parts):
    if len(parts) == 1:
        return parts[0]
    out = {}
    for k in IM_CAT_KEYS:
        if all(k in p for p in parts):
            out[k] = torch.cat([p[k] for p in parts], dim=0)
    return out


def forward_losses(model, batch, lc: LossConfig, ac: AugmentConfig, gen, *,
                   pc: PracticeConfig | None = None, sw: ScoreWeights | None = None,
                   train=True, augment_on=True):
    w, c, s = batch.get("waymo"), batch.get("carla"), batch.get("sim")
    im_parts = []
    for src in (w, c):
        if src is None:
            continue
        cur = src
        if train:
            if pc is not None and pc.share > 0.0:
                cur = apply_practice(cur, gen, pc)
            if augment_on:
                cur = augment(cur, gen, ac)
        im_parts.append(cur)

    im = _concat_imitation(im_parts) if im_parts else None
    all_parts = [x for x in (im, s) if x is not None]
    inputs = {k: torch.cat([p[k] for p in all_parts], dim=0) for k in INPUTS}

    ego_hist = agent_hist = None
    if model.c.use_history:
        dev = inputs["ego"].device
        eh_list, ah_list = [], []
        for p in all_parts:
            b_n = len(p["ego"])
            eh_list.append(p["ego_hist"] if "ego_hist" in p else torch.full((b_n, HIST, 2), float("nan"), device=dev))
            ah_list.append(p["agent_hist"] if "agent_hist" in p else torch.full((b_n, AGENTS, HIST, 2), float("nan"), device=dev))
        ego_hist = torch.cat(eh_list, dim=0)
        agent_hist = torch.cat(ah_list, dim=0)

    nim = 0 if im is None else len(im["ego"])
    memory, pad, pose, kind = model.scene(
        *(inputs[k] for k in INPUTS), ego_hist=ego_hist, agent_hist=agent_hist
    )
    layers, mode = model.propose_scored(
        memory, pad, inputs["ego"][:, 0], pose, kind, all_layers=lc.deep_supervision > 0
    )
    if not isinstance(layers, list):
        layers = [layers]

    total = torch.zeros((), device=memory.device)
    m = {}
    if im is not None:
        sl = slice(0, nim)
        if not FAST_TRAIN["skip_waymo_judge"]:
            af_im = model.agent_futures(memory[sl], inputs["agents"][sl], inputs["agent_mask"][sl]) if model.c.agent_future else None
            _ = model.judge_paths(memory[sl], pad[sl], tuple(p[sl] for p in pose), kind, layers[-1][sl].detach(), agent_future=af_im)
        af = (
            model.agent_futures(memory[sl], inputs["agents"][sl], inputs["agent_mask"][sl])
            if model.agent_future is not None and lc.agent_future
            else None
        )
        lw, mw = imitation_losses(dict(layers=[l[sl] for l in layers], prior=mode[sl], agent_future=af), im, lc)
        total = total + lw
        m.update({"im_" + k: v for k, v in mw.items()})

    if s is not None:
        sl = slice(nim, None)
        af_s = (
            model.agent_futures(memory[sl], inputs["agents"][sl], inputs["agent_mask"][sl])
            if model.agent_future is not None and model.c.world_model_judge
            else None
        )
        judged = model.judge_paths(memory[sl], pad[sl], tuple(p[sl] for p in pose), kind, s["paths"], agent_future=af_s)
        ls, ms = sim_losses(
            dict(judged=judged, proposals=layers[-1][sl], prior=mode[sl], agent_future=af_s),
            s, lc, model.c, weights=sw,
        )
        total = total + ls
        m.update({"s_" + k: v for k, v in ms.items()})

    return total, m


def lr_scale(step, total, warmup, min_frac):
    if step <= warmup:
        return step / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def update_ema(ema, model, decay):
    if FAST_TRAIN["foreach_ema"]:
        torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1.0 - decay)
        return
    for pe, pl in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pl.detach(), 1.0 - decay)


def train_step(model, ema, opt, batch, lc, ac, gen, *, pc=None, sw=None, amp, clip, ema_on, ema_decay,
               augment_on, ema_load=False, fwd=None):
    dev = next(model.parameters()).device
    opt.zero_grad(set_to_none=True)
    model.train()
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        loss, m = (fwd or forward_losses)(
            model, batch, lc, ac, gen, pc=pc, sw=sw, train=True, augment_on=augment_on
        )
    if FAST_TRAIN["one_sync"]:
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        names = list(m)
        vals = torch.stack([loss.detach().float(), gn.float()] + [m[k].float() for k in names]).tolist()
        lv, gnorm = vals[0], vals[1]
        mets = dict(zip(names, vals[2:]))
        ok = math.isfinite(lv) and math.isfinite(gnorm)
        if not math.isfinite(lv):
            gnorm = float("nan")
    else:
        ok = bool(torch.isfinite(loss))
        gnorm = float("nan")
        if ok:
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            ok = math.isfinite(gnorm)
        lv = float(loss.detach())
        mets = {k: float(v) for k, v in m.items()}
    if ok:
        opt.step()
        if ema_load:
            ema.load_state_dict(model.state_dict())
        elif ema_on:
            update_ema(ema, model, ema_decay)
    else:
        opt.zero_grad(set_to_none=True)
    return lv, mets, gnorm, ok


# ---- held-out evaluation ----------------------------------------------------------------------------------------------
@torch.no_grad()
def _eval_imitation_split(model, packed, kind, n_rows, device, weights, ctx, chunk):
    raw = eval_rows(packed, kind, n_rows, device)
    if not len(raw):
        return None
    acc = dict(
        top_ade=0.0, min_ade=0.0, top_fde=0.0, min_fde=0.0, top_is_best=0.0,
        prior_top_ade=0.0, value_top_ade=0.0, prior_top_is_best=0.0,
    )
    af_sum = 0.0
    af_cnt = 0.0
    for a in range(0, len(raw), chunk):
        b = decode_waymo(torch.from_numpy(raw[a:a + chunk]).to(device))
        with ctx:
            eh = b.get("ego_hist") if model.c.use_history else None
            ah = b.get("agent_hist") if model.c.use_history else None
            memory, pad, pose, tk = model.scene(*(b[k] for k in INPUTS), ego_hist=eh, agent_hist=ah)
            paths, mode = model.propose_scored(memory, pad, b["ego"][:, 0], pose, tk)
            af = model.agent_futures(memory, b["agents"], b["agent_mask"]) if model.c.agent_future else None
            judged = model.judge_paths(memory, pad, pose, tk, paths, agent_future=af)
        score = model.composite_score(mode, judged, weights)
        err = (paths.float() - b["future"][:, None]).norm(dim=-1)
        ade, fde = err.mean(-1), err[..., -1]
        top = score.argmax(1)
        r = torch.arange(len(top), device=device)
        acc["top_ade"] += ade[r, top].sum().item()
        acc["min_ade"] += ade.min(1).values.sum().item()
        acc["top_fde"] += fde[r, top].sum().item()
        acc["min_fde"] += fde.min(1).values.sum().item()
        acc["top_is_best"] += (top == ade.argmin(1)).float().sum().item()
        by_prior = mode.argmax(1)
        by_value = model.expected_symlog(judged["value20"]).argmax(1)
        acc["prior_top_ade"] += ade[r, by_prior].sum().item()
        acc["value_top_ade"] += ade[r, by_value].sum().item()
        acc["prior_top_is_best"] += (by_prior == ade.argmin(1)).float().sum().item()
        if af is not None and "agent_future" in b:
            tgt = b["agent_future"].float()
            ok = torch.isfinite(tgt).all(-1) & b["agent_mask"].bool()[..., None]
            if ok.any():
                d_af = (af.float() - torch.nan_to_num(tgt)).norm(dim=-1)
                af_sum += d_af[ok].sum().item()
                af_cnt += ok.sum().item()
    out = {k: round(v / len(raw), 4) for k, v in acc.items()}
    out["agent_future_ade"] = round(af_sum / af_cnt, 4) if af_cnt > 0 else None
    out["rows"] = len(raw)
    return out


@torch.no_grad()
def evaluate(model, packed, device, n_waymo, n_carla, n_sim, weights: ScoreWeights | None, amp, chunk=128):
    was = model.training
    model.eval()
    res = {}
    ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp)

    w_res = _eval_imitation_split(model, packed, "waymo", n_waymo, device, weights, ctx, chunk)
    if w_res is not None:
        res["waymo"] = w_res
    c_res = _eval_imitation_split(model, packed, "carla", n_carla, device, weights, ctx, chunk)
    if c_res is not None:
        res["carla"] = c_res

    raw = eval_rows(packed, "sim", n_sim, device)
    if len(raw):
        acc = dict(rank_acc=0.0, rank_acc_six=0.0, regret=0.0)
        brier_sum = torch.zeros(len(EVENTS), dtype=torch.float64)
        hits_sum = torch.zeros(len(EVENTS), dtype=torch.float64)
        mae20 = sym_mae20 = mae40 = sym_mae40 = 0.0
        n_paths20 = n_paths40 = groups = 0
        for a in range(0, len(raw), max(1, chunk // 2)):
            b = decode_sim(torch.from_numpy(raw[a:a + max(1, chunk // 2)]).to(device))
            with ctx:
                memory, pad, pose, tk = model.scene(*(b[k] for k in INPUTS))
                af = model.agent_futures(memory, b["agents"], b["agent_mask"]) if model.c.agent_future else None
                judged = model.judge_paths(memory, pad, pose, tk, b["paths"], agent_future=af)
            mask20 = b["path_mask"].bool() & b["valid20"].bool()
            mask40 = b["path_mask"].bool() & b["valid40"].bool()
            ret20 = b["ret20"].float()
            ret40 = b["ret40"].float()
            neg = torch.full_like(ret20, -1e9)
            score = model.composite_score(None, judged, weights).masked_fill(~mask20, -1e9)
            best = torch.where(mask20, ret20, neg).max(1).values
            r = torch.arange(len(ret20), device=device)
            top = score.argmax(1)
            cand = mask20 & (b["variant"] == 0)
            best6 = torch.where(cand, ret20, neg).max(1).values
            top6 = score.masked_fill(~cand, -1e9).argmax(1)
            tol = 1e-6
            acc["rank_acc"] += (ret20[r, top] >= best - tol).float().sum().item()
            acc["rank_acc_six"] += (ret20[r, top6] >= best6 - tol).float().sum().item()
            acc["regret"] += (best - ret20[r, top]).sum().item()

            kind20 = b["kind20"].long()
            kind40 = b["kind40"].long() if "kind40" in b else kind20
            red40 = b["red40"].bool() if "red40" in b else b["red20"].bool()
            off40 = (b["offroad40"].float() > 0) if "offroad40" in b else (b["offroad20"].float() > 0)
            use40 = b["valid40"].bool()
            ev_tgt = torch.stack([
                (kind20 == 1) | (use40 & (kind40 == 1)),
                (kind20 == 2) | (use40 & (kind40 == 2)),
                (kind20 == 3) | (use40 & (kind40 == 3)),
                b["red20"].bool() | (use40 & red40),
                (b["offroad20"].float() > 0) | (use40 & off40),
                b["side20"].float() > 0,
                b["q_ticks20"].float() > 0,
                b["rear_end20"].float() > 0,
            ], dim=-1).float()
            p_ev = torch.sigmoid(judged["events"].float())
            brier_sum += ((p_ev - ev_tgt) ** 2)[mask20].sum(0).cpu().double()
            hits_sum += ev_tgt[mask20].sum(0).cpu().double()

            es20 = model.expected_symlog(judged["value20"])
            ev20 = symexp(es20)
            mae20 += (ev20 - ret20).abs()[mask20].sum().item()
            sym_mae20 += (es20 - symlog(ret20)).abs()[mask20].sum().item()
            n_paths20 += int(mask20.sum().item())

            if mask40.any():
                es40 = model.expected_symlog(judged["value40"])
                ev40 = symexp(es40)
                mae40 += (ev40 - ret40).abs()[mask40].sum().item()
                sym_mae40 += (es40 - symlog(ret40)).abs()[mask40].sum().item()
                n_paths40 += int(mask40.sum().item())

            groups += len(ret20)

        sim_out = {k: round(v / max(1, groups), 4) for k, v in acc.items()}
        sim_out.update(
            value20_mae=round(mae20 / max(1, n_paths20), 4),
            value20_symlog_mae=round(sym_mae20 / max(1, n_paths20), 4),
            value40_mae=round(mae40 / max(1, n_paths40), 4) if n_paths40 else None,
            value40_symlog_mae=round(sym_mae40 / max(1, n_paths40), 4) if n_paths40 else None,
            groups=groups,
            paths=n_paths20,
        )
        ev_dict = {}
        for idx, name in enumerate(EVENTS):
            rate = float(hits_sum[idx] / max(1, n_paths20))
            brier = float(brier_sum[idx] / max(1, n_paths20))
            ev_dict[name] = dict(
                brier=round(brier, 5),
                rate=round(rate, 5),
                const_brier=round(rate * (1.0 - rate), 5),
            )
        sim_out["events"] = ev_dict
        res["sim"] = sim_out

    model.train(was)
    return res


# ---- checkpoints ------------------------------------------------------------------------------------------------------
def config_mismatch(saved, cfg: R10v2Config):
    if saved == cfg.to_dict():
        return None
    diff = {k: (saved.get(k), v) for k, v in cfg.to_dict().items() if saved.get(k) != v}
    return (
        f"checkpoint was trained as preset {saved.get('preset')!r} (dim {saved.get('dim')}, layers "
        f"{saved.get('layers')}+{saved.get('decoder_layers')}+{saved.get('judge_layers')}) and cannot load into "
        f"preset {cfg.preset!r} (dim {cfg.dim}, layers {cfg.layers}+{cfg.decoder_layers}+{cfg.judge_layers}); "
        f"differences (saved, asked): {diff}"
    )


def load_weights(model, state, cfg_saved):
    msg = config_mismatch(cfg_saved, model.c)
    if msg:
        raise ValueError(msg)
    model.load_state_dict(state, strict=True)


def save_atomic(state, path, test_exit_half=False):
    buf = io.BytesIO()
    torch.save(state, buf)
    data = buf.getvalue()
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        if test_exit_half:
            f.write(data[:len(data) // 2])
            f.flush()
            os.fsync(f.fileno())
            print(f"TEST: exiting half way through writing {tmp.name}", flush=True)
            os._exit(3)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return len(data)
        except PermissionError:
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError(f"could not replace {path}")


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


# ---- main -------------------------------------------------------------------------------------------------------------
RUN_KEYS = (
    "preset", "packed", "steps", "batch", "waymo_share", "carla_share", "sim_share", "practice_share",
    "eyes_noise_share", "seed", "lr_muon", "lr_adam", "init_lr_scale", "warmup", "min_lr_frac",
    "clip", "ema_decay", "ema_start", "others_weight", "deep_supervision", "path_head", "scene_bias_rank",
    "loss", "weights", "tag_weights", "subset", "augment", "pair_dim",
    "anchor_init", "decoder_biased", "world_model_judge", "use_history",
)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=list(PRESETS))
    p.add_argument("--packed")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--waymo-share", type=float)
    p.add_argument("--carla-share", type=float)
    p.add_argument("--sim-share", type=float)
    p.add_argument("--practice-share", type=float)
    p.add_argument("--eyes-noise-share", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--lr-muon", type=float)
    p.add_argument("--lr-adam", type=float)
    p.add_argument("--init-lr-scale", type=float)
    p.add_argument("--warmup", type=int)
    p.add_argument("--min-lr-frac", type=float)
    p.add_argument("--clip", type=float)
    p.add_argument("--ema-decay", type=float)
    p.add_argument("--ema-start", type=int)
    p.add_argument("--others-weight", type=float)
    p.add_argument("--deep-supervision", type=float)
    p.add_argument("--path-head", choices=["kinematic", "steps"])
    p.add_argument("--scene-bias-rank", type=int)
    p.add_argument("--loss", help="JSON of LossConfig overrides")
    p.add_argument("--weights", help="JSON of ScoreWeights overrides")
    p.add_argument("--tag-weights", help="JSON of tag -> sampling weight")
    p.add_argument("--subset", type=int)
    p.add_argument("--augment", choices=["on", "off"])
    p.add_argument("--pair-dim", type=int)
    p.add_argument("--anchor-init", choices=["on", "off"])
    p.add_argument("--decoder-biased", choices=["on", "off"])
    p.add_argument("--world-model-judge", choices=["on", "off"])
    p.add_argument("--use-history", choices=["on", "off"])

    p.add_argument("--out")
    p.add_argument("--resume")
    p.add_argument("--init", help="start a NEW run from these weights (final.pt or ckpt.pt)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--bf16", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--slow", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--max-vram-gb", type=float, default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-waymo", type=int, default=2000)
    p.add_argument("--eval-carla", type=int, default=2000)
    p.add_argument("--eval-sim", type=int, default=500)
    p.add_argument("--save-weights-at-eval", action="store_true")
    p.add_argument("--stop-at", type=int)
    p.add_argument("--nonfinite-stop", type=int, default=5)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--test-exit-in-save-at", type=int, help=argparse.SUPPRESS)
    p.add_argument("--test-pause-at-step", type=int, help=argparse.SUPPRESS)
    return p.parse_args(argv)


DEFAULTS = dict(
    preset="control", steps=2000, batch=256, waymo_share=0.40, carla_share=0.40, sim_share=0.20,
    practice_share=0.25, eyes_noise_share=0.0, seed=0, lr_muon=0.015, lr_adam=1.5e-3, init_lr_scale=1.0,
    warmup=200, min_lr_frac=0.05, clip=2.0, ema_decay=0.999, ema_start=500, others_weight=1.0,
    deep_supervision=None, path_head="kinematic", scene_bias_rank=0, loss="{}", weights="{}", tag_weights=None,
    subset=None, augment="on", pair_dim=None, anchor_init="on", decoder_biased="on",
    world_model_judge="on", use_history="off",
)


def main(argv=None):
    a = parse(argv)
    ckpt = None
    if a.resume:
        ckpt = load_checkpoint(a.resume)
        if ckpt.get("format") != CKPT_FORMAT:
            raise SystemExit(f"{a.resume}: not a {CKPT_FORMAT} checkpoint")
        saved = dict(DEFAULTS, **ckpt["config"]["run"])
        for k in RUN_KEYS:
            given = getattr(a, k)
            if given is not None and given != saved[k]:
                if k == "preset":
                    raise SystemExit(
                        f"refusing to resume: checkpoint {a.resume} is preset {saved[k]!r}, you asked for "
                        f"{given!r}. A checkpoint loads only into the preset it was trained as."
                    )
                raise SystemExit(
                    f"refusing to resume: --{k.replace('_', '-')} {given!r} differs from the checkpoint's {saved[k]!r}"
                )
        run = dict(saved)
        a.out = a.out or str(Path(a.resume).parent)
    else:
        run = {k: (getattr(a, k) if getattr(a, k) is not None else DEFAULTS[k]) for k in RUN_KEYS}
        if a.init and a.init_lr_scale is None:
            run["init_lr_scale"] = 0.15
        if not run["packed"] or not a.out:
            raise SystemExit("--packed and --out are needed for a new run")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(a.threads)

    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if a.max_vram_gb:
            total = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb / total), device)

    amp = device.type == "cuda" and a.bf16 != "off" or a.bf16 == "on"
    set_all_fast(not a.slow)
    muon_mode = patch_muon_compile(device)
    if FAST_TRAIN["fast_opt"]:
        muon_mode = "FastMuonAdamW: batched eager Newton-Schulz (" + muon_mode + ")"

    lc = LossConfig(**json.loads(run["loss"]))
    if run["deep_supervision"] is not None:
        lc.deep_supervision = run["deep_supervision"]
    sw = ScoreWeights.from_dict(json.loads(run["weights"])) if run.get("weights") else ScoreWeights()
    pc = PracticeConfig(share=run["practice_share"])
    over = {} if run.get("pair_dim") is None else dict(pair_dim=run["pair_dim"])
    cfg = preset(
        run["preset"],
        path_head=run["path_head"],
        scene_bias_rank=run["scene_bias_rank"],
        anchor_init=(run["anchor_init"] == "on"),
        decoder_biased=(run["decoder_biased"] == "on"),
        world_model_judge=(run["world_model_judge"] == "on"),
        use_history=(run["use_history"] == "on"),
        **over,
    )
    ac = AugmentConfig(shift_blend=(cfg.path_head == "kinematic"), eyes_noise_share=run["eyes_noise_share"])
    tag_weights = json.loads(run["tag_weights"]) if run["tag_weights"] else None

    torch.manual_seed(run["seed"])
    model = R10v2Brain(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = make_optimizer(model, lr_muon=run["lr_muon"], lr_adam=run["lr_adam"])
    step, ema_started, nonfinite, skipped, scenes = 0, False, 0, 0, 0
    loader = Loader(
        run["packed"],
        run["batch"],
        waymo_share=run["waymo_share"],
        carla_share=run["carla_share"],
        sim_share=run["sim_share"],
        seed=run["seed"],
        tag_weights=tag_weights,
        others_weight=run["others_weight"],
        subset=run["subset"],
    )

    if ckpt is None and a.init:
        w = torch.load(a.init, map_location="cpu", weights_only=True)
        fmt = w.get("format")
        if fmt == WEIGHTS_FORMAT:
            init_state = w["model"]
        elif fmt == CKPT_FORMAT:
            init_state = w["ema"] if w.get("ema_started") else w["model"]
        else:
            raise SystemExit(f"{a.init}: not an r10v2 weights or checkpoint file (format={fmt!r})")
        got = model.load_state_dict(init_state, strict=False)
        if got.unexpected_keys or got.missing_keys:
            print(
                f"WARNING: --init loaded with missing={got.missing_keys[:6]}, unexpected={got.unexpected_keys[:6]}",
                flush=True,
            )
        ema.load_state_dict(model.state_dict())
        print(f"initialised from {a.init} (init_lr_scale={run['init_lr_scale']})", flush=True)

    if ckpt is not None:
        was = ckpt["config"].get("deterministic", False)
        if was != a.deterministic:
            print(
                f"WARNING: checkpoint trained with deterministic={was}, current deterministic={a.deterministic}",
                flush=True,
            )
        load_weights(model, ckpt["model"], ckpt["config"]["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["optimizer"])
        loader.load(ckpt["loader"])
        step, ema_started = ckpt["step"], ckpt["ema_started"]
        nonfinite, skipped, scenes = ckpt["nonfinite"], ckpt["skipped"], ckpt["scenes"]
        torch.set_rng_state(ckpt["rng"]["torch"])
        if device.type == "cuda" and ckpt["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng"]["cuda"], device)
        print(f"resumed {a.resume} at step {step} (loader {ckpt['loader']})", flush=True)

    config = dict(
        model=cfg.to_dict(), loss=lc.to_dict(), weights=sw.to_dict(), practice=pc.to_dict(),
        augment=ac.to_dict(), run=run, muon=muon_mode, tag_weights=tag_weights, deterministic=a.deterministic,
    )
    if not a.quiet or ckpt is None:
        print(
            json.dumps(
                dict(
                    device=str(device), amp=amp, threads=a.threads, muon=muon_mode,
                    muon_params=opt.muon_param_count, adam_params=opt.adam_param_count,
                    loader=dict(waymo=loader.n_waymo, carla=loader.n_carla, sim=loader.n_sim),
                )
            ),
            flush=True,
        )
        if not a.quiet:
            count(cfg)
            print_groups(model, opt)
    (out / "config.json").write_text(json.dumps(config, indent=1))

    if a.compile:
        try:
            import triton  # noqa: F401
        except ImportError:
            if device.type == "cuda":
                raise SystemExit("--compile needs triton on CUDA (not installed here); run without it")
        compile_blocks(model)

    stop = {"flag": False}

    def on_signal(signum, _frame):
        if stop["flag"]:
            os._exit(130)
        stop["flag"] = True
        print(f"signal {signum}: stopping after this step and saving", flush=True)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)

    def checkpoint(loader_state, final=False):
        state = dict(
            format=CKPT_FORMAT,
            step=step,
            config=config,
            model=model.state_dict(),
            ema=ema.state_dict(),
            ema_started=ema_started,
            optimizer=opt.state_dict(),
            loader=loader_state,
            lr_scale=run["init_lr_scale"] * lr_scale(step, run["steps"], run["warmup"], run["min_lr_frac"]),
            nonfinite=nonfinite,
            skipped=skipped,
            scenes=scenes,
            rng=dict(
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            ),
        )
        n = save_atomic(state, out / "ckpt.pt", test_exit_half=(a.test_exit_in_save_at == step))
        if final:
            torch.save(
                dict(
                    format=WEIGHTS_FORMAT,
                    config=cfg.to_dict(),
                    step=step,
                    used_ema=ema_started,
                    model=(ema if ema_started else model).state_dict(),
                ),
                out / "final.pt",
            )
        return n

    def run_eval():
        use = ema if ema_started else model
        t0 = time.time()
        res = evaluate(use, run["packed"], device, a.eval_waymo, a.eval_carla, a.eval_sim, sw, amp)
        res = dict(step=step, used_ema=ema_started, seconds=round(time.time() - t0, 1), **res)
        (out / "evals").mkdir(exist_ok=True)
        (out / "evals" / f"step-{step:07d}.json").write_text(json.dumps(res, indent=1))
        with open(out / "evals.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print("EVAL " + json.dumps(res), flush=True)
        if a.save_weights_at_eval:
            wdir = out / "weights"
            wdir.mkdir(exist_ok=True)
            save_atomic(
                dict(
                    format=WEIGHTS_FORMAT,
                    config=cfg.to_dict(),
                    step=step,
                    used_ema=ema_started,
                    model=use.state_dict(),
                ),
                wdir / f"step-{step:07d}.pt",
            )

    last_state = loader.state()
    pf = Prefetch(loader, device)
    gen = torch.Generator(device=device)
    log = open(out / "steps.jsonl", "a")
    t_win, s_win = time.time(), 0
    stopped_by = "done"
    try:
        while step < run["steps"]:
            batch, state_after = pf.next()
            step += 1
            gen.manual_seed(run["seed"] * 1_000_003 + step)
            scale = run["init_lr_scale"] * lr_scale(step, run["steps"], run["warmup"], run["min_lr_frac"])
            opt.set_lr_scale(scale)
            n_scenes = sum(len(v["ego"]) for v in batch.values() if v is not None)
            if a.test_pause_at_step == step:
                opt.zero_grad(set_to_none=True)
                model.train()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss_, _ = forward_losses(
                        model, batch, lc, ac, gen, pc=pc, sw=sw, train=True, augment_on=(run["augment"] == "on")
                    )
                loss_.backward()
                del loss_
                (out / "paused.marker").write_text(str(step))
                print(f"TEST: paused in step {step}", flush=True)
                time.sleep(3600)

            lv, m, gnorm, ok = train_step(
                model, ema, opt, batch, lc, ac, gen, pc=pc, sw=sw,
                amp=amp, clip=run["clip"], ema_on=ema_started, ema_decay=run["ema_decay"],
                augment_on=(run["augment"] == "on"), ema_load=(step == run["ema_start"]),
            )
            if ok:
                nonfinite = 0
                if step == run["ema_start"]:
                    ema_started = True
            else:
                nonfinite += 1
                skipped += 1
                print(f"step {step}: non-finite loss or gradient, skipped ({nonfinite} in a row)", flush=True)
            scenes += n_scenes
            s_win += n_scenes
            last_state = state_after
            row = dict(
                step=step, loss=lv, loss_hex=lv.hex(), lr_scale=scale, grad_norm=gnorm, ok=ok,
                **{k: round(float(v), 6) for k, v in m.items()},
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % a.log_every == 0 or step == 1:
                dt = time.time() - t_win
                extra = ""
                if device.type == "cuda":
                    extra = f" vram {torch.cuda.max_memory_allocated(device) / 2 ** 30:.2f} GB"
                print(
                    f"step {step} loss {lv:.4f} "
                    + " ".join(f"{k} {float(v):.4f}" for k, v in m.items())
                    + f" gnorm {gnorm:.3f} lr {scale:.3f} {s_win / max(dt, 1e-9):.0f} scenes/s{extra}",
                    flush=True,
                )
                t_win, s_win = time.time(), 0
            if nonfinite >= a.nonfinite_stop:
                stopped_by = "nonfinite"
                break
            if step % a.save_every == 0:
                checkpoint(last_state)
            if step % a.eval_every == 0 or step == run["steps"]:
                run_eval()
            if stop["flag"]:
                stopped_by = "signal"
                break
            if a.stop_at is not None and step >= a.stop_at:
                stopped_by = "stop_at"
                break
    finally:
        pf.close()
        loader.close()
        log.close()

    checkpoint(last_state, final=(step >= run["steps"]))
    print(f"FINISHED step {step} ({stopped_by}); checkpoint {out / 'ckpt.pt'}", flush=True)
    return 0


def cmd_groups(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="S")
    a = p.parse_args(argv)
    with torch.device("meta"):
        model = R10v2Brain(preset(a.preset))
    opt = MuonAdamW(SalmonNames(model))
    print(f"preset {a.preset}: Muon {opt.muon_param_count:,}, AdamW {opt.adam_param_count:,}")
    print_groups(model, opt)


def cmd_eval(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--packed", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default=None)
    p.add_argument("--waymo", type=int, default=2000)
    p.add_argument("--carla", type=int, default=2000)
    p.add_argument("--sim", type=int, default=500)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    ck = load_checkpoint(a.ckpt)
    if ck.get("format") == WEIGHTS_FORMAT:
        cfg, state = ck["config"], ck["model"]
    else:
        cfg, state = ck["config"]["model"], (ck["ema"] if ck["ema_started"] else ck["model"])
    model = R10v2Brain(R10v2Config.from_dict(cfg))
    model.load_state_dict(state)
    device = torch.device(a.device)
    model.to(device)
    sw = ScoreWeights.from_dict(json.loads(a.weights)) if a.weights else ScoreWeights()
    res = evaluate(model, a.packed, device, a.waymo, a.carla, a.sim, sw, device.type == "cuda")
    print(json.dumps(dict(ckpt=a.ckpt, step=ck.get("step"), **res), indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "groups":
        cmd_groups(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "eval":
        cmd_eval(sys.argv[2:])
    else:
        sys.exit(main())

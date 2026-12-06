"""R10-v2 brain architecture: Salmon-style geometric scene transformer with kinematic anchors,
geometry-aware proposal refinement, world-model time-aligned judge, and decoupled calibrated heads.

Exact 8-input contract (driver's frame: +x ahead, +y LEFT, metres, m/s, ado-brain-scene-v2):
  ego (3)            speed, posted limit, limit known flag
  agents (32, 11)    x y cos sin vx vy length width vehicle pedestrian cyclist  (+ agent_mask)
  lanes (48, 10, 2)  ten centreline points per piece, 2 m apart              (+ lane_mask)
  controls (8, 7)    x y red yellow green stop_sign on_route                  (+ control_mask)
  route (20, 2)      stations 3 ... 60 m along the route
Outputs:
  paths (B, 6, 8, 2), logits (B, 6)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ---- speed switches (all True = the fast arrangement; all False = plain reference computation) -----------------------
FAST = dict(
    rmsnorm_fn=True,
    rmsnorm_lean=True,
    silu_mul_fn=True,
    cast_once=True,
    fused_qkv=False,
    addcmul=False,
    pair_fold=True,
    pair_ckpt=False,
    key_pad=True,
    rollout_vec=True,
    rollout_stack=True,
    waypoint_vec=True,
    judge_groups=True,
)
FAST_DEFAULTS = dict(FAST)


def set_fast(on=True, **kw):
    """Switch all fast paths on (default) or off, then apply individual overrides."""
    for k in FAST:
        FAST[k] = FAST_DEFAULTS[k] if on else False
    for k, v in kw.items():
        if k not in FAST:
            raise KeyError(k)
        FAST[k] = v


def _plain():
    """True when tracing / scripting / exporting to ONNX: avoid custom autograd Functions, cummin, cummax, checkpoint."""
    return torch.jit.is_tracing() or torch.jit.is_scripting() or torch.onnx.is_in_onnx_export()


# ---- scene format (matches ado/brain/scene.py and ado/brain/sim.py) ---------------------------------------------------
SCENE_VERSION = "ado-brain-scene-v2"
AGENTS, AGENT_FEATURES = 32, 11
LANES, LANE_POINTS = 48, 10
CONTROLS, CONTROL_FEATURES = 8, 7
ROUTE_POINTS = 20
STEPS, DT = 8, 0.5
MODES = 6
HIST = 5
INPUTS = ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")
A_X, A_Y, A_COS, A_SIN, A_VX, A_VY, A_LEN, A_WID, A_VEH, A_PED, A_CYC = range(11)
C_X, C_Y, C_RED, C_YELLOW, C_GREEN, C_STOP, C_ON_ROUTE = range(7)

# ---- input scales & kinematic limits ----------------------------------------------------------------------------------
POSITION, SPEED, SIZE, LIMIT = 50.0, 15.0, 5.0, 30.0
EGO_SCALE = (SPEED, LIMIT, 1.0)
AGENT_SCALE = (POSITION, POSITION, 1, 1, SPEED, SPEED, SIZE, SIZE, 1, 1, 1)
CONTROL_SCALE = (POSITION, POSITION, 1, 1, 1, 1, 1)
LANE_STEP = 2.0

BRAKE_MAX = 6.6
PULL_MAX = 3.9
CURV_MAX = 0.35
SUBSTEPS = 5

TOKENS = 1 + 1 + AGENTS + LANES + CONTROLS          # 90
TYPES = 6                                            # ego, route, agent, lane, control, path waypoint
GEO = 7                                              # geometric pair features (before the two one-hot kinds)
PAIR = GEO + 2 * TYPES                               # 19
KEY_ALIGN = 16

EVENTS = (
    "vehicle_contact",
    "pedestrian_contact",
    "object_contact",
    "red_light",
    "off_road",
    "closing_sideways",
    "queue_jump",
    "rear_end_risk",
)
CONT = ("progress20", "progress40", "min_clear_log", "over_limit", "free_stand")


@dataclass
class R10v2Config:
    dim: int = 384
    heads: int = 12
    layers: int = 12
    decoder_layers: int = 4
    judge_layers: int = 2
    ff_ratio: int = 3
    pair_dim: int = 64
    scene_bias_rank: int = 0
    value_bins: int = 64
    value_lo: float = -4.2
    value_hi: float = 1.6
    events: int = 8
    cont: int = 5
    agent_future: bool = True
    anchor_init: bool = True
    decoder_biased: bool = True
    world_model_judge: bool = True
    detach_af_in_judge: bool = True
    use_history: bool = False
    hist_steps: int = 5
    hist_dropout: float = 0.3
    path_head: str = "kinematic"
    preset: str = "custom"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        return cls(**d)


PRESETS = {
    "control": R10v2Config(dim=128, heads=4, layers=4, decoder_layers=2, judge_layers=1, pair_dim=32, preset="control"),
    "S": R10v2Config(dim=384, heads=12, layers=12, decoder_layers=4, judge_layers=2, pair_dim=64, preset="S"),
    "M": R10v2Config(dim=640, heads=16, layers=12, decoder_layers=4, judge_layers=2, pair_dim=64, preset="M"),
}


def preset(name, **overrides):
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {list(PRESETS)}")
    d = PRESETS[name].to_dict()
    d.update(overrides)
    return R10v2Config.from_dict(d)


@dataclass
class ScoreWeights:
    """Linear combination weights for composite_score(mode_logits, judged, weights)."""
    imitation: float = 1.0
    value20: float = 2.2
    value40: float = 0.9
    vehicle_contact: float = 40.0
    pedestrian_contact: float = 120.0
    object_contact: float = 25.0
    red_light: float = 80.0
    off_road: float = 12.0
    closing_sideways: float = 4.5
    queue_jump: float = 4.0
    rear_end_risk: float = 6.0
    progress20: float = 0.05
    progress40: float = 0.0
    min_clear: float = 0.15
    over_limit: float = 0.4
    free_stand: float = 0.55
    event_temp: float = 1.0

    @property
    def event_weights(self):
        return (
            self.vehicle_contact,
            self.pedestrian_contact,
            self.object_contact,
            self.red_light,
            self.off_road,
            self.closing_sideways,
            self.queue_jump,
            self.rear_end_risk,
        )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown ScoreWeights keys {sorted(unknown)}")
        return cls(**d)


# ---- bounded Symlog helpers -------------------------------------------------------------------------------------------

def symlog(x):
    """Symmetric logarithm: sign(x) * log1p(|x|)."""
    x = x.float()
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(y):
    """Inverse of symlog: sign(y) * expm1(|y|)."""
    y = y.float()
    return torch.sign(y) * torch.expm1(y.abs())


def symlog_centres(lo=-4.2, hi=1.6, bins=64, device=None):
    """Bin centres directly in bounded Symlog space [lo, hi]."""
    step = (hi - lo) / bins
    return lo + (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) * step


def expected_symlog(logits, lo=-4.2, hi=1.6):
    """Expected value directly in bounded Symlog space [lo, hi] (no exponential blowup)."""
    logits = logits.float()
    centres = symlog_centres(lo, hi, logits.shape[-1], device=logits.device)
    return (logits.softmax(-1) * centres).sum(-1)


def composite_score(mode_logits, judged, weights: ScoreWeights | None = None, *, is_logp=False, lo=-4.2, hi=1.6, centres=None):
    """Unified train/inference score from proposal prior log-prob + World-Model Judge heads (CUDA-graph & ONNX safe)."""
    w = ScoreWeights() if weights is None else weights
    if centres is not None:
        v20 = (judged["value20"].float().softmax(-1) * centres).sum(-1)
        v40 = (judged["value40"].float().softmax(-1) * centres).sum(-1)
    else:
        v20 = expected_symlog(judged["value20"], lo, hi)
        v40 = expected_symlog(judged["value40"], lo, hi)
    ev_logits = judged["events"].float()
    if w.event_temp != 1.0:
        ev_logits = ev_logits / float(w.event_temp)
    ev = torch.sigmoid(ev_logits)
    ev_pen = (
        w.vehicle_contact * ev[..., 0]
        + w.pedestrian_contact * ev[..., 1]
        + w.object_contact * ev[..., 2]
        + w.red_light * ev[..., 3]
        + w.off_road * ev[..., 4]
        + w.closing_sideways * ev[..., 5]
        + w.queue_jump * ev[..., 6]
        + w.rear_end_risk * ev[..., 7]
    )
    cont = judged["cont"].float()
    p20 = F.softplus(cont[..., 0]).clamp_max(4.0)
    p40 = F.softplus(cont[..., 1]).clamp_max(4.0)
    min_cl = cont[..., 2].clamp(0.0, 3.1)
    over_l = F.softplus(cont[..., 3]).clamp_max(5.0)
    free_st = torch.sigmoid(cont[..., 4])
    score = (
        w.value20 * v20
        + w.value40 * v40
        - ev_pen
        + w.progress20 * p20
        + w.progress40 * p40
        + w.min_clear * min_cl
        - w.over_limit * over_l
        - w.free_stand * free_st
    )
    if mode_logits is not None and w.imitation != 0.0:
        mode_logp = mode_logits.float() if is_logp else F.log_softmax(mode_logits.float(), dim=-1)
        score = score + w.imitation * mode_logp
    return score


# ---- autocast helpers -------------------------------------------------------------------------------------------------

def _ac_dtype(t):
    dev = t.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else None


def _cast(t):
    """The cast autocast applies to a float32 activation entering a matmul, done once."""
    dt = _ac_dtype(t)
    return t.to(dt) if dt is not None and t.dtype == torch.float32 else t


# ---- building blocks --------------------------------------------------------------------------------------------------

class _RMSNormFn(torch.autograd.Function):
    """RMSNorm saving only (x, weight, rsqrt) for backward."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        y = x.float()
        r = torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        out = (y * r).to(x.dtype) * weight.to(x.dtype)
        ctx.save_for_backward(x, weight, r)
        return out

    @staticmethod
    def backward(ctx, g):
        x, weight, r = ctx.saved_tensors
        dt = x.dtype
        y = x.float()
        nd = (y * r).to(dt)
        wd = weight.to(dt)
        gx = gw = None
        if ctx.needs_input_grad[1]:
            gw = (g * nd).sum_to_size(weight.shape).to(weight.dtype)
        if ctx.needs_input_grad[0] and FAST["rmsnorm_lean"]:
            gn = (g * wd).float()
            coef = (gn * y).sum(-1, keepdim=True) * (r.pow(3) * (-1.0 / y.shape[-1]))
            gx = torch.addcmul(gn * r, y, coef).to(dt)
        elif ctx.needs_input_grad[0]:
            gn = (g * wd).float()
            gy1 = gn * r
            gr = (gn * y).sum(-1, keepdim=True)
            ga = -0.5 * gr * r.pow(3)
            gp = ga.expand_as(y) / y.shape[-1]
            gy2 = gp * (2 * y)
            gx = (gy1 + gy2).to(dt)
        return gx, gw, None


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        if FAST["rmsnorm_fn"] and torch.is_grad_enabled() and not _plain() and (x.requires_grad or self.weight.requires_grad):
            return _RMSNormFn.apply(x, self.weight, self.eps)
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class _SiluMulFn(torch.autograd.Function):
    """silu(g) * u saving (g, u) only."""

    @staticmethod
    def forward(ctx, g, u):
        ctx.save_for_backward(g, u)
        return F.silu(g) * u

    @staticmethod
    def backward(ctx, grad):
        g, u = ctx.saved_tensors
        gg = gu = None
        if ctx.needs_input_grad[0]:
            gg = torch.ops.aten.silu_backward(grad * u, g)
        if ctx.needs_input_grad[1]:
            gu = grad * F.silu(g)
        return gg, gu


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        if FAST["cast_once"]:
            x = _cast(x)
        if FAST["fused_qkv"] and not _plain():
            g, u = F.linear(x, torch.cat([self.gate.weight, self.up.weight])).chunk(2, dim=-1)
        else:
            g, u = self.gate(x), self.up(x)
        if FAST["silu_mul_fn"] and torch.is_grad_enabled() and not _plain():
            return self.down(_SiluMulFn.apply(g, u))
        return self.down(F.silu(g) * u)


class Attention(nn.Module):
    """Bias-free QKV, QK-RMSNorm per head, optional additive attention bias."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.qn = RMSNorm(dim // heads)
        self.kn = RMSNorm(dim // heads)

    def forward(self, x, memory, bias=None):
        B, N, D = x.shape
        M = memory.shape[1]
        h = self.heads
        same = memory is x
        if FAST["cast_once"]:
            x = _cast(x)
            memory = x if same else _cast(memory)
        if FAST["fused_qkv"] and not _plain():
            if same:
                q, k, v = F.linear(x, torch.cat([self.q.weight, self.k.weight, self.v.weight])).chunk(3, dim=-1)
            else:
                q = self.q(x)
                k, v = F.linear(memory, torch.cat([self.k.weight, self.v.weight])).chunk(2, dim=-1)
        else:
            q, k, v = self.q(x), self.k(memory), self.v(memory)
        q = self.qn(q.reshape(B, N, h, D // h)).transpose(1, 2)
        k = self.kn(k.reshape(B, M, h, D // h)).transpose(1, 2)
        v = v.reshape(B, M, h, D // h).transpose(1, 2)
        if bias is not None:
            bias = bias.to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).reshape(B, N, D))


def _residual(x, s, y):
    if FAST["addcmul"] and not _plain():
        return torch.addcmul(x, s, y)
    return x + s * y


def mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, out))


def _unit(v, eps=1e-3):
    """Normalise 2D vectors; vectors shorter than eps become (1, 0)."""
    n = v.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(v)
    fallback[..., 0] = 1.0
    return torch.where(n > eps, v / n.clamp_min(eps), fallback)


def pair_geometry(a, b):
    """Seven geometric pair features (float32), (B, n, m, 7): b as seen from a."""
    ax, ay, ac, as_ = (t.float()[:, :, None] for t in a)
    bx, by, bc, bs = (t.float()[:, None, :] for t in b)
    dx, dy = bx - ax, by - ay
    fx = (dx * ac + dy * as_) / POSITION
    fy = (-dx * as_ + dy * ac) / POSITION
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    cr = bc * ac + bs * as_
    sr = bs * ac - bc * as_
    return torch.stack([fx, fy, dist / POSITION, torch.log1p(dist) / 4.0, cr, sr, (dist < 15.0).float()], -1)


def pair_features(a, b, kind_a, kind_b):
    """pair_geometry + one-hot token types, float32, (B, n, m, PAIR)."""
    geo = pair_geometry(a, b)
    B, n, m = geo.shape[:3]
    if isinstance(kind_a, int):
        ka = F.one_hot(torch.full((n,), kind_a, dtype=torch.long, device=geo.device), TYPES).float()
    else:
        ka = F.one_hot(kind_a, TYPES).float()
    ka = ka[None, :, None, :].expand(B, n, m, TYPES)
    kb = F.one_hot(kind_b, TYPES).float()[None, None, :, :].expand(B, n, m, TYPES)
    return torch.cat([geo, ka, kb], -1)


def fp32(fn, *args):
    """Run fn with autocast off and float32 inputs."""
    dev = next((a.device.type for a in args if torch.is_tensor(a)), "cpu")
    with torch.autocast(device_type=dev, enabled=False):
        return fn(*(a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args))


def _pad_keys(pose, kind, mask_add):
    """Pad key axis to a multiple of KEY_ALIGN with dummy tokens."""
    m = pose[0].shape[1]
    extra = -m % KEY_ALIGN
    if not extra:
        return pose, kind, mask_add, m
    B = pose[0].shape[0]
    dev = pose[0].device
    z = torch.zeros(B, extra, device=dev, dtype=pose[0].dtype)
    o = torch.ones_like(z)
    pose = tuple(torch.cat([p.float(), f], 1) for p, f in zip(pose, (z, z, o, z)))
    kind = torch.cat([kind, torch.zeros(extra, dtype=kind.dtype, device=dev)])
    mask_add = torch.cat([mask_add, torch.zeros(B, extra, dtype=mask_add.dtype, device=dev)], 1)
    return pose, kind, mask_add, m


def _pair_hidden_proj(ax, ay, ac, as_, bx, by, bc, bs, w1g, table, wc, out_dtype):
    """Geometry -> pair hidden (+ kind table) -> SiLU -> stacked head projections."""
    with torch.autocast(device_type=ax.device.type, enabled=False):
        geo = pair_geometry((ax, ay, ac, as_), (bx, by, bc, bs))
        h = torch.matmul(geo, w1g.t()) + table
        s = F.silu(h).reshape(-1, h.shape[-1])
        return torch.mm(wc.to(out_dtype), s.t().to(out_dtype))


# ---- kinematic anchors & unicycle rollout -----------------------------------------------------------------------------

def make_anchor_bias():
    """Fixed physical (accel_raw, curv_raw) offsets for the 6 modes."""
    b = torch.zeros(MODES, STEPS, 2, dtype=torch.float32)
    b[0, :, 0] = -1.2                            # mode 0: brake/hold
    b[1, :, 0] = -0.45                           # mode 1: ease
    b[2, :, 0] = 0.0                             # mode 2: cruise
    b[3, :, 0] = 0.45                            # mode 3: pull/launch
    b[4, :, 0] = -0.1                            # mode 4: shift-left, returning parallel
    b[4, 0:3, 1] = 0.22
    b[4, 3:6, 1] = -0.22
    b[5, :, 0] = -0.1                            # mode 5: shift-right, returning parallel
    b[5, 0:3, 1] = -0.22
    b[5, 3:6, 1] = 0.22
    return b


def bound_controls(raw):
    """raw (..., 8, 2) -> acceleration (m/s2) in [-BRAKE_MAX, PULL_MAX], curvature (1/m) in [-CURV_MAX, CURV_MAX]."""
    u_a, u_k = raw[..., 0], raw[..., 1]
    t = torch.tanh(u_a)
    accel = torch.where(u_a >= 0, PULL_MAX * t, BRAKE_MAX * t)
    return accel, CURV_MAX * torch.tanh(u_k)


def rollout_loop(accel, curv, speed, substeps=SUBSTEPS):
    """Reference/ONNX-safe kinematic rollout (Python loops)."""
    dt = DT / substeps
    v = speed.float()[:, None].expand_as(accel[..., 0]).clone()
    x = torch.zeros_like(v)
    y = torch.zeros_like(v)
    th = torch.zeros_like(v)
    out = []
    for k in range(accel.shape[-1]):
        a, kap = accel[..., k], curv[..., k]
        for _ in range(substeps):
            raw = v + a * dt
            nv = raw + (raw.clamp_min(0.0) - raw).detach()
            ds = 0.5 * (v + nv) * dt
            mid = th + 0.5 * kap * ds
            x = x + ds * torch.cos(mid)
            y = y + ds * torch.sin(mid)
            th = th + kap * ds
            v = nv
        out.append(torch.stack([x, y], -1))
    return torch.stack(out, dim=-2)


def rollout(accel, curv, speed, substeps=SUBSTEPS):
    """Unicycle rollout from (0, 0), heading 0 at current speed, float32. Exact 0.0 at standstill."""
    if not FAST["rollout_vec"] or _plain():
        return rollout_loop(accel, curv, speed, substeps)
    dt = DT / substeps
    a = accel.repeat_interleave(substeps, dim=-1)
    kap = curv.repeat_interleave(substeps, dim=-1)
    v0 = speed.float()[:, None, None].expand(*a.shape[:-1], 1)
    S = torch.cumsum(torch.cat([v0, a * dt], -1), -1)
    Sd = S.detach()
    low = torch.cummin(Sd[..., 1:], -1).values.clamp_max(0.0)
    clamped = torch.cat([Sd[..., :1], Sd[..., 1:] - low], -1)
    v = S + (clamped - Sd)
    ds = 0.5 * (v[..., :-1] + v[..., 1:]) * dt
    th = torch.cumsum(kap * ds, -1)
    th_prev = F.pad(th[..., :-1], (1, 0))
    mid = th_prev + 0.5 * kap * ds
    px = torch.cumsum(ds * torch.cos(mid), -1)
    py = torch.cumsum(ds * torch.sin(mid), -1)
    idx = slice(substeps - 1, None, substeps)
    return torch.stack([px[..., idx], py[..., idx]], -1)


# ---- transformer blocks -----------------------------------------------------------------------------------------------

class SceneBlock(nn.Module):
    def __init__(self, c: R10v2Config, total: int):
        super().__init__()
        self.n1 = RMSNorm(c.dim)
        self.attn = Attention(c.dim, c.heads)
        self.n2 = RMSNorm(c.dim)
        self.ff = SwiGLU(c.dim, c.ff_ratio * c.dim)
        scale = 1.0 / math.sqrt(2 * total)
        self.s1 = nn.Parameter(torch.full((c.dim,), scale))
        self.s2 = nn.Parameter(torch.full((c.dim,), scale))
        self.pair = nn.Linear(c.pair_dim, c.heads, bias=False)
        self.rank = c.scene_bias_rank
        if self.rank:
            self.code = nn.Linear(c.dim, c.heads * self.rank)
            self.left = nn.Linear(c.dim, self.rank, bias=False)
            self.right = nn.Linear(c.dim, self.rank, bias=False)

    def forward(self, x, pair, pad, bias=None):
        y = self.n1(x)
        if bias is None:
            bias = self.pair(pair).permute(0, 3, 1, 2)
            masked = False
        else:
            masked = True
        if self.rank:
            keep = (~pad)[..., None].to(y.dtype)
            mean = (y * keep).sum(1) / keep.sum(1).clamp_min(1)
            u = self.code(mean).view(x.shape[0], -1, self.rank)
            bias = bias + torch.einsum("bhr,bir,bjr->bhij", u, self.left(y), self.right(y))
        if not masked:
            bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
        x = _residual(x, self.s1, self.attn(y, y, bias))
        return _residual(x, self.s2, self.ff(self.n2(x)))


class CrossBlock(nn.Module):
    def __init__(self, c: R10v2Config, total: int, biased: bool, world_model: bool = False):
        super().__init__()
        self.n1 = RMSNorm(c.dim)
        self.own = Attention(c.dim, c.heads)
        self.n2 = RMSNorm(c.dim)
        self.scene = Attention(c.dim, c.heads)
        self.n3 = RMSNorm(c.dim)
        self.ff = SwiGLU(c.dim, c.ff_ratio * c.dim)
        scale = 1.0 / math.sqrt(3 * total)
        self.s_own = nn.Parameter(torch.full((c.dim,), scale))
        self.s_scene = nn.Parameter(torch.full((c.dim,), scale))
        self.s_ff = nn.Parameter(torch.full((c.dim,), scale))
        self.pair = nn.Linear(c.pair_dim, c.heads, bias=False) if biased else None
        self.wm_pair = nn.Linear(c.pair_dim, c.heads, bias=False) if (biased and world_model) else None

    def forward(self, q, memory, pad, own_mask=None, pair=None, groups=None, scene_bias=None, extra_bias=None):
        y = self.n1(q)
        if groups is not None:
            B, T, D = y.shape
            yg = y.reshape(B * groups, T // groups, D)
            q = _residual(q, self.s_own, self.own(yg, yg).reshape(B, T, D))
        else:
            q = _residual(q, self.s_own, self.own(y, y, own_mask))
        if scene_bias is None:
            bias = torch.zeros(pad.shape, dtype=q.dtype, device=q.device).masked_fill(pad, float("-inf"))[:, None, None, :]
            if pair is not None:
                bias = bias + self.pair(pair).permute(0, 3, 1, 2)
        else:
            bias = scene_bias
        if extra_bias is not None:
            bias = (bias + extra_bias.to(bias.dtype)).masked_fill(pad[:, None, None, :], float("-inf"))
        q = _residual(q, self.s_scene, self.scene(self.n2(q), memory, bias))
        return _residual(q, self.s_ff, self.ff(self.n3(q)))


class WaypointCross(nn.Module):
    """Single geometry-biased Waypoints -> Scene cross-attention block for proposal refinement."""

    def __init__(self, c: R10v2Config, total: int):
        super().__init__()
        self.n1 = RMSNorm(c.dim)
        self.attn = Attention(c.dim, c.heads)
        self.pair = nn.Linear(c.pair_dim, c.heads, bias=False)
        self.scale = nn.Parameter(torch.full((c.dim,), 1.0 / math.sqrt(3 * total)))

    def forward(self, w, memory, bias):
        return self.attn(self.n1(w), memory, bias)


# ---- R10v2Brain -------------------------------------------------------------------------------------------------------

class R10v2Brain(nn.Module):
    def __init__(self, c: R10v2Config):
        super().__init__()
        if c.path_head not in ("kinematic", "steps"):
            raise ValueError(f"path_head must be 'kinematic' or 'steps', not {c.path_head!r}")
        self.c = c
        d = c.dim

        # Token & geometry encoders
        self.ego = mlp(3, d, d)
        self.route = mlp(2 * ROUTE_POINTS, d, d)
        self.agent = mlp(AGENT_FEATURES, d, d)
        self.control = mlp(CONTROL_FEATURES, d, d)
        self.lane_point = mlp(4, d // 2, d // 2)
        self.lane = mlp(d // 2, d, d)
        self.kind = nn.Parameter(torch.zeros(5, d))
        self.in_norm = RMSNorm(d)
        self.pair_in = mlp(PAIR, 2 * c.pair_dim, c.pair_dim)

        if c.use_history:
            self.ego_hist_enc = mlp(3 * c.hist_steps, d // 2, d)
            self.ego_hist_scale = nn.Parameter(torch.full((d,), 0.1))
            self.agent_hist_enc = mlp(3 * c.hist_steps, d // 2, d)
            self.agent_hist_scale = nn.Parameter(torch.full((d,), 0.1))
        else:
            self.ego_hist_enc = None
            self.agent_hist_enc = None

        # Scene trunk
        total = c.layers + c.decoder_layers
        self.trunk = nn.ModuleList(SceneBlock(c, total) for _ in range(c.layers))
        self.norm = RMSNorm(d)

        # Proposal decoder + kinematic head
        self.queries = nn.Parameter(torch.zeros(MODES, d))
        self.decoder = nn.ModuleList(CrossBlock(c, total, biased=False) for _ in range(c.decoder_layers))
        if c.decoder_biased and c.decoder_layers > 1:
            self.prop_refine = nn.ModuleList(WaypointCross(c, total) for _ in range(c.decoder_layers - 1))
        else:
            self.prop_refine = None
        self.q_norm = RMSNorm(d)
        self.steps = mlp(d, d, 2 * STEPS)
        self.mode_score = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1, bias=False))

        # Waypoint encoder + World-Model Judge (NO prior head on Judge!)
        self.point = mlp(6, d, d)
        self.step_id = nn.Parameter(torch.zeros(STEPS, d))
        self.wm_pair = mlp(GEO, 2 * c.pair_dim, c.pair_dim) if c.world_model_judge else None
        self.judge = nn.ModuleList(
            CrossBlock(c, c.judge_layers, biased=True, world_model=c.world_model_judge)
            for _ in range(c.judge_layers)
        )
        self.j_norm = RMSNorm(d)
        self.value20 = mlp(d, d, c.value_bins)
        self.value40 = mlp(d, d, c.value_bins)
        self.events = mlp(d, d, c.events)
        self.cont = mlp(d, d, c.cont)

        # Mandatory agent future head
        self.agent_future = mlp(d, d, 2 * STEPS) if c.agent_future else None

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.kind, std=0.02)
        nn.init.normal_(self.step_id, std=0.02)

        self.register_buffer("ego_scale", torch.tensor(EGO_SCALE, dtype=torch.float32), persistent=False)
        self.register_buffer("agent_scale", torch.tensor(AGENT_SCALE, dtype=torch.float32), persistent=False)
        self.register_buffer("control_scale", torch.tensor(CONTROL_SCALE, dtype=torch.float32), persistent=False)
        self.register_buffer("anchor_bias", make_anchor_bias(), persistent=False)
        self.register_buffer("centres_symlog", symlog_centres(c.value_lo, c.value_hi, c.value_bins), persistent=False)
        kind = torch.cat([
            torch.zeros(1),
            torch.ones(1),
            torch.full((AGENTS,), 2.0),
            torch.full((LANES,), 3.0),
            torch.full((CONTROLS,), 4.0),
        ]).long()
        self.register_buffer("token_kind", kind, persistent=False)

    # -- pair code (folded) ---------------------------------------------------------------------------------------------
    def pair_bias(self, a, b, kind_a, kind_b, key_mask_add, projections):
        """Folded attention biases across multiple layers in one batched matmul."""
        W1, b1 = self.pair_in[0].weight, self.pair_in[0].bias
        W2, b2 = self.pair_in[2].weight, self.pair_in[2].bias
        dev = a[0].device
        B, n = a[0].shape
        if FAST["key_pad"] and not _plain():
            b, kind_b, key_mask_add, m_real = _pad_keys(b, kind_b, key_mask_add)
        else:
            m_real = b[0].shape[1]
        m = b[0].shape[1]
        L = len(projections)
        heads = projections[0].weight.shape[0]
        out_dtype = _ac_dtype(a[0]) or torch.float32
        with torch.autocast(device_type=dev.type, enabled=False):
            Wl = torch.cat([p.weight for p in projections], 0).float()
            wc = Wl @ W2.float()
            bc = Wl @ b2.float()
            W1f = W1.float()
            ta = W1f[:, GEO:GEO + TYPES].t()
            tb = W1f[:, GEO + TYPES:].t()
            if isinstance(kind_a, int):
                table = (ta[kind_a][None, None, :] + tb[kind_b][None, :, :]) + b1.float()
            else:
                table = (ta[kind_a][:, None, :] + tb[kind_b][None, :, :]) + b1.float()
            w1g = W1f[:, :GEO]
            args = tuple(t.float() for t in a) + tuple(t.float() for t in b) + (w1g, table, wc)
            if FAST["pair_ckpt"] and torch.is_grad_enabled() and not _plain():
                out = checkpoint(_pair_hidden_proj, *args, out_dtype, use_reentrant=False)
            else:
                out = _pair_hidden_proj(*args, out_dtype)
            out = out.view(L * heads, B, n, m)
            add = bc[:, None, None, None] + key_mask_add.float()[None, :, None, :]
            if _plain():
                out = out + add.to(out.dtype)
            else:
                out.add_(add)
        out = out.view(L, heads, B, n, m)[..., :m_real]
        return [t.permute(1, 0, 2, 3) for t in out.unbind(0)]

    # -- scene ----------------------------------------------------------------------------------------------------------
    def poses(self, agents, lanes, controls, route):
        """(x, y, cos, sin) per token, float32, metres."""
        B = agents.shape[0]
        dev = agents.device
        agents, lanes, controls, route = agents.float(), lanes.float(), controls.float(), route.float()
        zero = torch.zeros(B, 1, device=dev)
        one = torch.ones(B, 1, device=dev)
        rdir = _unit(route[:, 1] - route[:, 0])
        lc = lanes.mean(dim=2)
        ldir = _unit(lanes[:, :, -1] - lanes[:, :, 0])
        x = torch.cat([zero, route[:, :1, 0], agents[..., A_X], lc[..., 0], controls[..., C_X]], 1)
        y = torch.cat([zero, route[:, :1, 1], agents[..., A_Y], lc[..., 1], controls[..., C_Y]], 1)
        c = torch.cat([one, rdir[:, None, 0], agents[..., A_COS], ldir[..., 0], torch.ones_like(controls[..., 0])], 1)
        s = torch.cat([zero, rdir[:, None, 1], agents[..., A_SIN], ldir[..., 1], torch.zeros_like(controls[..., 0])], 1)
        return x, y, c, s

    def scene(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route,
              ego_hist=None, agent_hist=None):
        """Returns memory (B, 90, d), pad (B, 90), pose tuple, token kinds."""
        B = ego.shape[0]
        dev = ego.device
        ego, agents, lanes, controls, route = (
            ego.float(), agents.float(), lanes.float(), controls.float(), route.float()
        )
        step = lanes - torch.cat([lanes[:, :, :1], lanes[:, :, :-1]], dim=2)
        lane = self.lane(self.lane_point(torch.cat([lanes / POSITION, step / LANE_STEP], -1)).amax(dim=2))

        ego_tok = self.ego(ego / self.ego_scale) + self.kind[0]
        agent_tok = self.agent(agents / self.agent_scale) + self.kind[2]

        if self.c.use_history and self.ego_hist_enc is not None:
            H = self.c.hist_steps
            if ego_hist is not None:
                eh = ego_hist.float()
                ev = torch.isfinite(eh).all(-1, keepdim=True)
                exy = torch.where(ev, torch.nan_to_num(eh) / POSITION, torch.zeros_like(eh))
            else:
                ev = torch.zeros(B, H, 1, dtype=torch.bool, device=dev)
                exy = torch.zeros(B, H, 2, dtype=torch.float32, device=dev)
            if agent_hist is not None:
                ah = agent_hist.float()
                av = torch.isfinite(ah).all(-1, keepdim=True) & agent_mask.bool()[:, :, None, None]
                axy = torch.where(av, torch.nan_to_num(ah) / POSITION, torch.zeros_like(ah))
            else:
                av = torch.zeros(B, AGENTS, H, 1, dtype=torch.bool, device=dev)
                axy = torch.zeros(B, AGENTS, H, 2, dtype=torch.float32, device=dev)
            if self.training and self.c.hist_dropout > 0.0:
                keep_h = torch.rand(B, 1, 1, device=dev) >= self.c.hist_dropout
                ev = ev & keep_h
                exy = exy * keep_h
                av = av & keep_h[:, None]
                axy = axy * keep_h[:, None]
            e_feat = torch.cat([exy, ev.float()], -1).reshape(B, 3 * H)
            a_feat = torch.cat([axy, av.float()], -1).reshape(B, AGENTS, 3 * H)
            ego_tok = ego_tok + self.ego_hist_scale * self.ego_hist_enc(e_feat)
            agent_tok = agent_tok + self.agent_hist_scale * self.agent_hist_enc(a_feat)

        x = torch.cat([
            ego_tok[:, None],
            (self.route(route.reshape(B, -1) / POSITION) + self.kind[1])[:, None],
            agent_tok,
            lane + self.kind[3],
            self.control(controls / self.control_scale) + self.kind[4],
        ], dim=1)
        pad = torch.cat([
            torch.zeros(B, 2, dtype=torch.bool, device=dev),
            ~agent_mask.bool(),
            ~lane_mask.bool(),
            ~control_mask.bool(),
        ], dim=1)
        pose = self.poses(agents, lanes, controls, route)
        kind = self.token_kind
        x = self.in_norm(x)
        if FAST["pair_fold"]:
            mask_add = torch.zeros(pad.shape, device=dev).masked_fill(pad, float("-inf"))
            biases = self.pair_bias(pose, pose, kind, kind, mask_add, [blk.pair for blk in self.trunk])
            for block, bias in zip(self.trunk, biases):
                x = block(x, None, pad, bias=bias)
        else:
            pair = fp32(lambda *p: self.pair_in(pair_features(p, p, kind, kind)), *pose)
            pair = pair.to(x.dtype) if not torch.is_autocast_enabled() else pair
            for block in self.trunk:
                x = block(x, pair, pad)
        return self.norm(x), pad, pose, kind

    # -- proposals ------------------------------------------------------------------------------------------------------
    def _paths(self, nq, speed):
        raw = self.steps(nq).view(nq.shape[0], MODES, STEPS, 2)
        if self.c.path_head == "steps":
            return fp32(lambda r: (r * 5.0).cumsum(dim=2), raw)
        if self.c.anchor_init:
            raw = raw.float() + self.anchor_bias[None]
        return fp32(lambda r, v: rollout(*bound_controls(r), v), raw, speed)

    def path_from_query(self, q, speed):
        return self._paths(self.q_norm(q), speed)

    @staticmethod
    def waypoint_poses(paths):
        """Step vectors (B, C, 8, 2) and unit waypoint headings (B, C, 8, 2) carrying forward across < 5 cm steps."""
        prev = torch.cat([torch.zeros_like(paths[:, :, :1]), paths[:, :, :-1]], 2)
        vec = paths - prev
        if FAST["waypoint_vec"] and not _plain():
            n = vec.norm(dim=-1, keepdim=True)
            unit = vec / n.clamp_min(0.05)
            ok = (n > 0.05)[..., 0]
            k = torch.arange(paths.shape[2], device=paths.device)
            last = torch.where(ok, k, -1).cummax(dim=-1).values
            got = torch.gather(unit, 2, last.clamp_min(0)[..., None].expand(*last.shape, 2))
            ahead = torch.zeros_like(got)
            ahead[..., 0] = 1.0
            return vec, torch.where((last >= 0)[..., None], got, ahead)
        head = torch.zeros_like(paths[:, :, 0])
        head[..., 0] = 1.0
        out = []
        for k in range(STEPS):
            v = vec[:, :, k]
            n = v.norm(dim=-1, keepdim=True)
            head = torch.where(n > 0.05, v / n.clamp_min(0.05), head)
            out.append(head)
        return vec, torch.stack(out, 2)

    def _waypoint_inputs(self, p):
        p = p.float()
        B, C = p.shape[:2]
        vec, head = self.waypoint_poses(p)
        speed = torch.sqrt((vec * vec).sum(-1, keepdim=True) + 1e-8) / DT
        t = (
            torch.arange(1, STEPS + 1, device=p.device, dtype=torch.float32)
            .view(1, 1, STEPS, 1)
            .expand(B, C, STEPS, 1)
            / STEPS
        )
        feat = torch.cat([p / POSITION, vec / 5.0, speed / SPEED, t], -1)
        way = (
            p[..., 0].reshape(B, C * STEPS),
            p[..., 1].reshape(B, C * STEPS),
            head[..., 0].reshape(B, C * STEPS),
            head[..., 1].reshape(B, C * STEPS),
        )
        return feat, way, head

    def propose(self, memory, pad, speed, pose=None, kind=None, all_layers=False):
        """paths (B, 6, 8, 2) float32; with all_layers, list of paths after each decoder layer."""
        B = memory.shape[0]
        dev = memory.device
        q = self.queries[None].expand(B, -1, -1).to(memory.dtype)
        use_biased = self.c.decoder_biased and self.prop_refine is not None

        if not use_biased:
            if not FAST["rollout_stack"] or _plain():
                out = []
                for i, block in enumerate(self.decoder):
                    q = block(q, memory, pad)
                    if all_layers or i == len(self.decoder) - 1:
                        out.append(self.path_from_query(q, speed))
                self._mode = self.mode_score(self.q_norm(q)).squeeze(-1).float()
                return out if all_layers else out[-1]
            sb = torch.zeros(pad.shape, dtype=q.dtype, device=dev).masked_fill(pad, float("-inf"))[:, None, None, :]
            qs = []
            for i, block in enumerate(self.decoder):
                q = block(q, memory, pad, scene_bias=sb)
                if all_layers or i == len(self.decoder) - 1:
                    qs.append(q)
            nq = self.q_norm(torch.cat(qs, 0) if len(qs) > 1 else qs[0])
            paths = self._paths(nq, speed.repeat(len(qs)) if len(qs) > 1 else speed)
            self._mode = self.mode_score(nq[-B:]).squeeze(-1).float()
            out = list(paths.split(B, 0))
            return out if all_layers else out[-1]

        if pose is None or kind is None:
            raise ValueError("decoder_biased=True requires pose and kind from scene()")
        pose_f = tuple(t.float() for t in pose)
        mask_add = torch.zeros(pad.shape, device=dev).masked_fill(pad, float("-inf"))
        sb = None if _plain() else mask_add.to(q.dtype)[:, None, None, :]
        kind_w = None if FAST["pair_fold"] else torch.full((MODES * STEPS,), 5, device=dev, dtype=torch.long)

        out = []
        q = self.decoder[0](q, memory, pad, scene_bias=sb)
        p = self._paths(self.q_norm(q), speed)
        out.append(p)

        for i in range(1, len(self.decoder)):
            ref = self.prop_refine[i - 1]
            feat, way, _ = fp32(self._waypoint_inputs, p.detach())
            w = (fp32(self.point, feat) + self.step_id.float()).reshape(B, MODES * STEPS, -1).to(memory.dtype)
            if FAST["pair_fold"]:
                bias_w = self.pair_bias(way, pose_f, 5, kind, mask_add, [ref.pair])[0]
            else:
                pair_w = fp32(lambda *args: self.pair_in(pair_features(args[:4], args[4:], kind_w, kind)), *way, *pose_f)
                pair_w = pair_w.to(memory.dtype) if not torch.is_autocast_enabled() else pair_w
                bias_w = mask_add.to(w.dtype)[:, None, None, :] + ref.pair(pair_w).permute(0, 3, 1, 2).to(w.dtype)
            w_out = ref(w, memory, bias_w)
            pooled = w_out.view(B, MODES, STEPS, -1).mean(dim=2)
            q = _residual(q, ref.scale, pooled)
            q = self.decoder[i](q, memory, pad, scene_bias=sb)
            p = self._paths(self.q_norm(q), speed)
            out.append(p)

        self._mode = self.mode_score(self.q_norm(q)).squeeze(-1).float()
        return out if all_layers else out[-1]

    def propose_scored(self, memory, pad, speed, pose=None, kind=None, all_layers=False):
        out = self.propose(memory, pad, speed, pose=pose, kind=kind, all_layers=all_layers)
        return out, self._mode

    # -- world-model judge ----------------------------------------------------------------------------------------------
    def _world_model_biases(self, paths, head, pose_f, agent_future, out_dtype):
        """Time-aligned waypoint-to-predicted-agent geometry biases for each judge layer:
        returns (L_j, B, heads, C * STEPS, TOKENS) padded with 0 outside [2 : 2 + AGENTS]."""
        B, C = paths.shape[:2]
        dev = paths.device
        af = agent_future.detach().float() if self.c.detach_af_in_judge else agent_future.float()

        with torch.autocast(device_type=dev.type, enabled=False):
            pos0 = torch.stack([pose_f[0][:, 2:2 + AGENTS], pose_f[1][:, 2:2 + AGENTS]], -1)[:, :, None, :]
            h0 = _unit(torch.stack([pose_f[2][:, 2:2 + AGENTS], pose_f[3][:, 2:2 + AGENTS]], -1), eps=1e-3)
            af_prev = torch.cat([pos0, af[:, :, :-1]], dim=2)
            d_af = af - af_prev
            d_norm = d_af.norm(dim=-1, keepdim=True)
            af_head = torch.where(d_norm >= 0.1, d_af / d_norm.clamp_min(0.1), h0[:, :, None, :])

            wp = paths.permute(0, 2, 1, 3).reshape(B * STEPS, C, 2)
            wh = head.permute(0, 2, 1, 3).reshape(B * STEPS, C, 2)
            ap = af.permute(0, 2, 1, 3).reshape(B * STEPS, AGENTS, 2)
            ah = af_head.permute(0, 2, 1, 3).reshape(B * STEPS, AGENTS, 2)

            geo_t = pair_geometry(
                (wp[..., 0], wp[..., 1], wh[..., 0], wh[..., 1]),
                (ap[..., 0], ap[..., 1], ah[..., 0], ah[..., 1]),
            )

            W1, b1 = self.wm_pair[0].weight.float(), self.wm_pair[0].bias.float()
            W2, b2 = self.wm_pair[2].weight.float(), self.wm_pair[2].bias.float()
            L_j = len(self.judge)
            heads = self.judge[0].wm_pair.weight.shape[0]
            Wl = torch.cat([blk.wm_pair.weight for blk in self.judge], 0).float()
            wc = Wl @ W2
            bc = Wl @ b2

            h = F.silu(F.linear(geo_t, W1, b1)).reshape(-1, W1.shape[0])
            proj = torch.mm(wc.to(out_dtype), h.t().to(out_dtype))
            proj = (
                proj.view(L_j, heads, B, STEPS, C, AGENTS)
                .permute(0, 2, 1, 4, 3, 5)
                .reshape(L_j, B, heads, C * STEPS, AGENTS)
            )
            proj = proj.float() + bc.view(L_j, 1, heads, 1, 1)
            proj = proj.to(out_dtype)
            return F.pad(proj, (2, TOKENS - 2 - AGENTS))

    def judge_paths(self, memory, pad, pose, kind, paths, agent_future=None):
        """paths (B, C, 8, 2). Each path judged strictly alone.
        Returns dict: value20 (B, C, 64), value40 (B, C, 64), events (B, C, 8), cont (B, C, 5)."""
        B, C = paths.shape[:2]
        dev = paths.device
        paths = paths.float()
        pose_f = tuple(x.float() for x in pose)
        out_dtype = _ac_dtype(memory) or memory.dtype

        feat, way, head = fp32(self._waypoint_inputs, paths)
        w = (fp32(self.point, feat) + self.step_id.float()).reshape(B, C * STEPS, -1).to(memory.dtype)

        if FAST["pair_fold"]:
            mask_add = torch.zeros(pad.shape, device=dev).masked_fill(pad, float("-inf"))
            biases = self.pair_bias(way, pose_f, 5, kind, mask_add, [b.pair for b in self.judge])
            pair = None
        else:
            kind_w = torch.full((C * STEPS,), 5, device=dev, dtype=torch.long)
            pair = fp32(lambda *args: self.pair_in(pair_features(args[:4], args[4:], kind_w, kind)), *way, *pose_f)
            if not torch.is_autocast_enabled():
                pair = pair.to(memory.dtype)
            biases = None

        wm_biases = None
        if self.c.world_model_judge and self.wm_pair is not None and agent_future is not None:
            wm_biases = self._world_model_biases(paths, head, pose_f, agent_future, out_dtype)

        if FAST["judge_groups"] and not _plain():
            for i, block in enumerate(self.judge):
                eb = None if wm_biases is None else wm_biases[i]
                if biases is not None:
                    w = block(w, memory, pad, groups=C, scene_bias=biases[i], extra_bias=eb)
                else:
                    w = block(w, memory, pad, groups=C, pair=pair, extra_bias=eb)
        else:
            owner = torch.arange(C, device=dev).repeat_interleave(STEPS)
            own = torch.zeros(C * STEPS, C * STEPS, device=dev, dtype=w.dtype).masked_fill(
                owner[:, None] != owner[None, :], float("-inf")
            )[None, None]
            for i, block in enumerate(self.judge):
                eb = None if wm_biases is None else wm_biases[i]
                if biases is not None:
                    w = block(w, memory, pad, own_mask=own, scene_bias=biases[i], extra_bias=eb)
                else:
                    w = block(w, memory, pad, own_mask=own, pair=pair, extra_bias=eb)

        j = self.j_norm(w).view(B, C, STEPS, -1).mean(dim=2)
        return dict(
            value20=self.value20(j).float(),
            value40=self.value40(j).float(),
            events=self.events(j).float(),
            cont=self.cont(j).float(),
        )

    def expected_symlog(self, value_logits):
        """Expected value directly in bounded Symlog space."""
        return (value_logits.float().softmax(-1) * self.centres_symlog).sum(-1)

    def composite_score(self, mode_logits, judged, weights: ScoreWeights | None = None, *, is_logp=False):
        return composite_score(
            mode_logits, judged, weights, is_logp=is_logp, lo=self.c.value_lo, hi=self.c.value_hi,
            centres=self.centres_symlog,
        )

    # -- agent future head (always active by default) -------------------------------------------------------------------
    def agent_futures(self, memory, agents, agent_mask=None):
        """Predict each listed road user's ego-frame (x, y) at 0.5 ... 4.0 s: (B, 32, 8, 2)."""
        tok = memory[:, 2:2 + AGENTS]
        steps = self.agent_future(tok).float().view(tok.shape[0], AGENTS, STEPS, 2) * 5.0
        if agent_mask is not None:
            steps = steps * agent_mask.bool()[:, :, None, None].float()
        return agents[..., None, A_X:A_Y + 1].float() + steps.cumsum(dim=2)

    # -- full pass ------------------------------------------------------------------------------------------------------
    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route,
                weights: ScoreWeights | None = None, ego_hist=None, agent_hist=None):
        memory, pad, pose, kind = self.scene(
            ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route,
            ego_hist=ego_hist, agent_hist=agent_hist,
        )
        paths, mode = self.propose_scored(memory, pad, ego[:, 0], pose, kind)
        af = self.agent_futures(memory, agents, agent_mask) if self.c.agent_future else None
        judged = self.judge_paths(memory, pad, pose, kind, paths.detach(), agent_future=af)
        return paths, self.composite_score(mode, judged, weights)


# ---- parameter counting -----------------------------------------------------------------------------------------------

PARTS = {
    "token and geometry inputs": (
        "ego.", "route.", "agent.", "control.", "lane_point.", "lane.", "kind", "in_norm",
        "pair_in.", "wm_pair.", "ego_hist_enc.", "ego_hist_scale", "agent_hist_enc.", "agent_hist_scale",
    ),
    "scene trunk": ("trunk.", "norm."),
    "proposal decoder and path head": ("queries", "decoder.", "prop_refine.", "q_norm", "steps.", "mode_score."),
    "judge (value20, value40, events, cont)": (
        "point.", "step_id", "judge.", "j_norm", "value20.", "value40.", "events.", "cont.",
    ),
    "agent-future head": ("agent_future.",),
}


def parts(model):
    out = {k: 0 for k in PARTS}
    for name, p in model.named_parameters():
        key = next((k for k, pre in PARTS.items() if any(name.startswith(x) for x in pre)), None)
        assert key is not None, f"uncategorized parameter: {name}"
        out[key] += p.numel()
    return out


def count(cfg_or_name, show=True):
    cfg = preset(cfg_or_name) if isinstance(cfg_or_name, str) else cfg_or_name
    with torch.device("meta"):
        model = R10v2Brain(cfg)
    p = parts(model)
    total = sum(p.values())
    prior_only = p["token and geometry inputs"] + p["scene trunk"] + p["proposal decoder and path head"]
    in_car = total if cfg.world_model_judge else total - p["agent-future head"]
    row = dict(
        preset=cfg.preset,
        dim=cfg.dim,
        layers=cfg.layers,
        decoder_layers=cfg.decoder_layers,
        judge_layers=cfg.judge_layers,
        total=total,
        in_car=in_car,
        in_car_prior=prior_only,
        parts=p,
    )
    if show:
        print(
            f"preset {cfg.preset}: dim {cfg.dim}, trunk {cfg.layers} + decoder {cfg.decoder_layers} + judge "
            f"{cfg.judge_layers} layers, anchor={cfg.anchor_init} dec_biased={cfg.decoder_biased} "
            f"wm_judge={cfg.world_model_judge} hist={cfg.use_history}"
        )
        for k, v in p.items():
            print(f"    {k:44s} {v:>13,d}")
        print(f"    {'total':44s} {total:>13,d}")
        print(f"    {'in_car (judge/search)':44s} {in_car:>13,d}")
        print(f"    {'in_car (prior-only)':44s} {prior_only:>13,d}")
    return row


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "count":
        rows = [count(n) for n in PRESETS]
        print(json.dumps(rows))
    else:
        print("usage: python model.py count")

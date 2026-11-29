"""The planner network: scene tokens in, several candidate paths with confidences out.

PyTorch. Trained in Colab; exported to ONNX for the simulator, which runs it
with onnxruntime and never imports this file. Attention is written out by hand
so the export contains only plain matrix operations.
"""
import math

import torch
from torch import nn

from . import scene

MODES = 6
POSITION, SPEED, SIZE = 50.0, 15.0, 5.0     # input scales: metres, m/s, metres
STEP_SCALE = 5.0                             # network units -> metres moved per 0.5 s step
INPUTS = ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, memory, mask=None):
        batch, count, dim = x.shape
        size = dim // self.heads

        def split(t):
            return t.reshape(batch, -1, self.heads, size).transpose(1, 2)
        # Scores are formed in full precision. In half precision they overflowed once the weights grew,
        # and a long run at a high learning rate turned to NaN.
        scores = split(self.query(x)).float() @ split(self.key(memory)).float().transpose(-1, -2) / math.sqrt(size)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], -1e4)
        values = split(self.value(memory))
        mixed = scores.softmax(dim=-1).to(values.dtype) @ values
        return self.out(mixed.transpose(1, 2).reshape(batch, count, dim))


class Block(nn.Module):
    def __init__(self, dim, heads, cross=False, dropout=0.0):
        super().__init__()
        self.norm1, self.attend = nn.LayerNorm(dim), Attention(dim, heads)
        self.cross = cross
        if cross:
            self.norm2, self.look = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None, memory=None, memory_mask=None):
        y = self.norm1(x)
        x = x + self.drop(self.attend(y, y, mask))
        if self.cross:
            x = x + self.drop(self.look(self.norm2(x), memory, memory_mask))
        return x + self.drop(self.mlp(self.norm3(x)))


class _EgoInput(nn.Linear):
    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "weight"
        weight = state_dict.get(key)
        if weight is not None and weight.shape == (self.out_features, 1):
            wide = weight.new_zeros(self.weight.shape)
            wide[:, :1] = weight
            state_dict[key] = wide
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, ego):
        # Preserve the v1 speed calculation, including its floating-point rounding.
        speed = nn.functional.linear(ego[:, :1].contiguous() / SPEED, self.weight[:, :1].contiguous(), self.bias)
        limit = torch.cat([ego[:, 1:2] / 30.0, ego[:, 2:3]], dim=1)
        return speed + nn.functional.linear(limit, self.weight[:, 1:].contiguous())


def _encoder(inputs, dim, first=nn.Linear):
    return nn.Sequential(first(inputs, dim), nn.GELU(), nn.Linear(dim, dim))


class Brain(nn.Module):
    def __init__(self, dim=128, heads=4, layers=4, decoder_layers=2, modes=MODES, dropout=0.05):
        super().__init__()
        self.config = dict(dim=dim, heads=heads, layers=layers, decoder_layers=decoder_layers, modes=modes,
                           dropout=dropout, scene=scene.VERSION)
        self.ego = _encoder(scene.ARRAYS["ego"][0][0], dim, first=_EgoInput)
        self.route = _encoder(2 * scene.ROUTE_POINTS, dim)
        self.agents = _encoder(scene.AGENT_FEATURES, dim)
        self.lanes = _encoder(2 * scene.LANE_POINTS, dim)
        self.controls = _encoder(scene.CONTROL_FEATURES, dim)
        self.kind = nn.Parameter(torch.zeros(5, dim))
        self.encoder = nn.ModuleList(Block(dim, heads, dropout=dropout) for _ in range(layers))
        self.queries = nn.Parameter(torch.randn(modes, dim) * 0.02)
        self.decoder = nn.ModuleList(Block(dim, heads, cross=True, dropout=dropout) for _ in range(decoder_layers))
        self.norm = nn.LayerNorm(dim)
        self.steps = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * scene.FUTURE_STEPS))
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.normal_(self.kind, std=0.02)
        agent_scale = [POSITION, POSITION, 1, 1, SPEED, SPEED, SIZE, SIZE, 1, 1, 1]
        control_scale = [POSITION, POSITION, 1, 1, 1, 1, 1]
        self.register_buffer("agent_scale", torch.tensor(agent_scale, dtype=torch.float32), persistent=False)
        self.register_buffer("control_scale", torch.tensor(control_scale, dtype=torch.float32), persistent=False)

    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        """Returns paths (B, modes, FUTURE_STEPS, 2) in metres in the ego frame, and logits (B, modes)."""
        batch = ego.shape[0]
        tokens = torch.cat([
            (self.ego(ego) + self.kind[0])[:, None],
            (self.route(route.reshape(batch, -1) / POSITION) + self.kind[1])[:, None],
            self.agents(agents / self.agent_scale) + self.kind[2],
            self.lanes(lanes.reshape(batch, scene.LANES, -1) / POSITION) + self.kind[3],
            self.controls(controls / self.control_scale) + self.kind[4],
        ], dim=1)
        always = torch.ones_like(agent_mask[:, :2])
        mask = torch.cat([always, agent_mask, lane_mask, control_mask], dim=1)
        for block in self.encoder:
            tokens = block(tokens, mask)
        queries = self.queries[None].expand(batch, -1, -1)
        for block in self.decoder:
            queries = block(queries, None, tokens, mask)
        queries = self.norm(queries)
        steps = self.steps(queries).reshape(batch, -1, scene.FUTURE_STEPS, 2) * STEP_SCALE
        return steps.cumsum(dim=2), self.score(queries).squeeze(-1)


def planning_loss(paths, logits, future, sideways=1.0):
    """Train the closest candidate towards the logged path, and the scores to pick that candidate.

    sideways: weight on the part of the error that lies across the logged path. Errors along the road (pace) are
    metres and errors across it are decimetres, yet a decimetre across is what puts a car on a lane line. Above 1
    the two parts are scored apart, the sideways part more heavily and without easing off below half a metre.
    """
    error = ((paths - future[:, None]) ** 2).sum(dim=-1).add(1e-6).sqrt().mean(dim=-1)      # (B, modes)
    best = error.argmin(dim=1)
    chosen = paths[torch.arange(len(paths), device=paths.device), best]
    if sideways == 1.0:
        regression = nn.functional.smooth_l1_loss(chosen, future, beta=0.5)
    else:
        step = future - torch.cat([torch.zeros_like(future[:, :1]), future[:, :-1]], dim=1)
        ahead = torch.zeros_like(step)
        ahead[..., 0] = 1.0                                             # a car that barely moves faces forward
        along = torch.where(step.norm(dim=-1, keepdim=True) > 0.2, nn.functional.normalize(step, dim=-1), ahead)
        across = torch.stack([-along[..., 1], along[..., 0]], dim=-1)
        miss = chosen - future
        zero = torch.zeros_like(miss[..., 0])
        regression = 0.5 * (nn.functional.smooth_l1_loss((miss * along).sum(dim=-1), zero, beta=0.5)
                            + sideways * nn.functional.smooth_l1_loss((miss * across).sum(dim=-1), zero, beta=0.1))
    classification = nn.functional.cross_entropy(logits, best)
    return regression + 0.5 * classification, regression.detach(), classification.detach()

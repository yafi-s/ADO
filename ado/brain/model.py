"""The planner network: scene tokens in, several candidate paths with confidences out.

PyTorch. Trained in Colab; exported to ONNX for the simulator, which runs it
with onnxruntime and never imports this file. Attention is written out by hand
so the export contains only plain matrix operations.
"""
import math

import torch
from torch import nn

from . import losses, scene

MODES = 6
POSITION, SPEED, SIZE = 50.0, 15.0, 5.0     # input scales: metres, m/s, metres
STEP_SCALE = 5.0                             # network units -> metres moved per 0.5 s step
LOGGED_TOLERANCE = 0.5                       # metres of proxy violation tolerated on the training target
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
    def __init__(self, inputs, dim, speed_dropout=0.0):
        super().__init__(inputs, dim)
        if not 0 <= speed_dropout <= 1:
            raise ValueError("speed_dropout must be between 0 and 1")
        self.speed_dropout = speed_dropout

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
        measured = ego[:, :1].contiguous() / SPEED
        if self.training and self.speed_dropout > 0:
            # Speed is a magnitude. A negative value lets the encoder distinguish missing speed from a stop.
            missing = torch.rand(measured.shape, device=measured.device) < self.speed_dropout
            measured = measured.masked_fill(missing, -1.0)
        speed = nn.functional.linear(measured, self.weight[:, :1].contiguous(), self.bias)
        limit = torch.cat([ego[:, 1:2] / 30.0, ego[:, 2:3]], dim=1)
        return speed + nn.functional.linear(limit, self.weight[:, 1:].contiguous())


def _encoder(inputs, dim, first=nn.Linear, **options):
    return nn.Sequential(first(inputs, dim, **options), nn.GELU(), nn.Linear(dim, dim))


class CandidateCritic(nn.Module):
    """Predict kept-path return, contact logit and progress in tens of metres per candidate."""

    def __init__(self, dim, heads, layers):
        super().__init__()
        self.path = _encoder(2 * scene.FUTURE_STEPS, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, cross=True) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))
        # Preserve the planner's choices at attachment while letting this projection learn immediately.
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, tokens, mask, queries, paths):
        x = queries + self.path(paths.flatten(2) / POSITION)
        for block in self.blocks:
            x = block(x, None, tokens, mask)
        return self.out(self.norm(x))


def _critic_tau(tau):
    tau = float(tau)
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("critic tau must be finite and positive")
    return tau


def add_critic(brain, *, layers=2, tau=1.0):
    """Attach a zero-output critic to a planner, preserving existing planner weights."""
    if brain.critic is not None:
        raise ValueError("planner already has a candidate critic")
    if type(layers) is not int or layers < 0:
        raise ValueError("critic layers must be a nonnegative integer")
    tau = _critic_tau(tau)
    critic = CandidateCritic(brain.config["dim"], brain.config["heads"], layers)
    brain.critic = critic.to(brain.queries).train(brain.training)
    brain.config["critic"] = dict(layers=layers, tau=tau)
    return brain


class Brain(nn.Module):
    def __init__(self, dim=128, heads=4, layers=4, decoder_layers=2, modes=MODES, dropout=0.05, speed_dropout=0.0,
                 critic=None):
        super().__init__()
        self.config = dict(dim=dim, heads=heads, layers=layers, decoder_layers=decoder_layers, modes=modes,
                           dropout=dropout, scene=scene.VERSION)
        if speed_dropout:
            self.config["speed_dropout"] = speed_dropout
        self.ego = _encoder(scene.ARRAYS["ego"][0][0], dim, first=_EgoInput, speed_dropout=speed_dropout)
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
        self.critic = None
        if critic is not None:
            add_critic(self, **critic)

    def set_critic_tau(self, tau):
        if self.critic is None:
            raise ValueError("changing critic tau requires an attached critic")
        self.config["critic"]["tau"] = _critic_tau(tau)

    def forward(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        """Returns paths (B, modes, FUTURE_STEPS, 2) in metres in the ego frame, and logits (B, modes)."""
        paths, logits, _ = self.forward_with_features(ego, agents, agent_mask, lanes, lane_mask,
                                                      controls, control_mask, route)
        return paths, logits

    def forward_with_features(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        """Also return the normalized decoder queries for a separate training-time value head."""
        paths, logits, queries, predictions = self._candidate_outputs(ego, agents, agent_mask, lanes, lane_mask,
                                                                       controls, control_mask, route)
        if predictions is not None:
            logits = logits + predictions[..., 0] / self.config["critic"]["tau"]
        return paths, logits, queries

    def forward_with_critic(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        """Return paths, unadjusted planner scores and the three predictions for each mode."""
        paths, logits, _, predictions = self._candidate_outputs(ego, agents, agent_mask, lanes, lane_mask,
                                                                controls, control_mask, route)
        if predictions is None:
            predictions = logits.new_zeros((*logits.shape, 3))
        return paths, logits, predictions

    def _candidate_outputs(self, *inputs):
        if self.critic is None:
            queries = self.normalized_queries(*inputs)
            return self.candidate_paths(queries), self.score(queries).squeeze(-1), queries, None
        tokens, mask, queries = self.scene_features(*inputs)
        paths = self.candidate_paths(queries)
        logits = self.score(queries).squeeze(-1)
        return paths, logits, queries, self.critic(tokens, mask, queries, paths)

    def normalized_queries(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        return self.scene_features(ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route)[2]

    def scene_features(self, ego, agents, agent_mask, lanes, lane_mask, controls, control_mask, route):
        """Encode the scene and decode the normalized mode queries in one pass."""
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
        return tokens, mask, self.norm(queries)

    def candidate_paths(self, queries):
        steps = self.steps(queries).reshape(queries.shape[0], -1, scene.FUTURE_STEPS, 2) * STEP_SCALE
        return steps.cumsum(dim=2)


def planning_loss(paths, logits, future, sideways=1.0, *, inputs=None, collision_weight=0.0,
                  offroad_weight=0.0, aux_all_modes=0.1, metrics=None, pass_v2=False, perturbed=None,
                  perturb_pose=None, stillness_weight=0.0, stable_offroad_heading=False):
    """Train the closest candidate towards the logged path, and the scores to pick that candidate.

    sideways: weight on the part of the error that lies across the logged path. Errors along the road (pace) are
    metres and errors across it are decimetres, yet a decimetre across is what puts a car on a lane line. Above 1
    the two parts are scored apart, the sideways part more heavily and without easing off below half a metre.

    Optional footprint penalties use the same augmented scene and target as imitation. Each applies to
    the winner plus aux_all_modes times the mean over all modes. Metrics hold the unweighted penalties
    and the number of training targets masked separately for each term. In pass v2,
    perturbed marks translated target rows. perturb_pose records the applied
    lateral offset and turn from train.perturb. Predictions start at the ego origin.
    The optional stillness penalty trains the winner's displacements on hold targets.
    Stable offroad heading stops gradients through reused bearings at short steps.
    """
    error = ((paths - future[:, None]) ** 2).sum(dim=-1).add(1e-6).sqrt().mean(dim=-1)      # (B, modes)
    best = error.argmin(dim=1)
    rows = torch.arange(len(paths), device=paths.device)
    chosen = paths[rows, best]
    if sideways == 1.0:
        regression = nn.functional.smooth_l1_loss(chosen, future, beta=0.5)
    else:
        if pass_v2 and perturbed is not None:
            step = losses.waypoint_steps(future[:, None], perturbed=perturbed)[:, 0]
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
    loss = regression + 0.5 * classification
    if metrics is not None:
        zero = loss.detach().new_zeros(())
        metrics.update(imitation_loss=loss.detach(), collision_loss=zero, offroad_loss=zero,
                       collision_masked=zero, offroad_masked=zero)
        if pass_v2:
            metrics.update(collision_follower_rows=zero, offroad_coverage_masked=zero,
                           offroad_coverage_full_rows=zero, offroad_coverage_partial_rows=zero,
                           offroad_coverage_waypoints=zero, offroad_total_waypoints=zero,
                           offroad_supervised_rows=zero, offroad_supervised_waypoints=zero)
    if stillness_weight:
        value = losses.stillness_penalty(chosen, future)
        loss = loss + stillness_weight * value
        if metrics is not None:
            metrics["stillness_loss"] = value.detach()
    if collision_weight or offroad_weight:
        if inputs is None:
            raise ValueError("auxiliary losses require the scene inputs used for this prediction")
        candidates = paths if aux_all_modes else chosen[:, None]
        target = future.detach()[:, None]

        def footprint_centres(stable_heading):
            if pass_v2 and (perturbed is not None or perturb_pose is not None):
                return torch.cat((losses.ego_circle_centres(target, perturbed=perturbed, perturb_pose=perturb_pose,
                                                           stable_heading=stable_heading),
                                  losses.ego_circle_centres(candidates, stable_heading=stable_heading)), dim=1)
            return losses.ego_circle_centres(torch.cat((target, candidates), dim=1), stable_heading=stable_heading)

        centres = footprint_centres(False) if collision_weight or not stable_offroad_heading else None
        for name, weight, penalty, geometry, mask in (
            ("collision", collision_weight, losses.collision_penalty, "agents", "agent_mask"),
            ("offroad", offroad_weight, losses.offroad_penalty, "lanes", "lane_mask"),
        ):
            if not weight:
                continue
            footprint = footprint_centres(True) if name == "offroad" and stable_offroad_heading else centres
            active = inputs[mask]
            if pass_v2 and name == "collision" and metrics is not None:
                followers = losses.following_agent_mask(inputs[geometry], active, perturb_pose=perturb_pose)
                metrics["collision_follower_rows"] = followers.any(dim=1).sum()
            if pass_v2 and name == "collision":
                depth = penalty(footprint, inputs[geometry], active, pass_v2=True, perturb_pose=perturb_pose)
            elif pass_v2 and name == "offroad":
                depth, coverage = penalty(footprint, inputs[geometry], active, skip_full=True,
                                          perturb_pose=perturb_pose, return_coverage=True)
            else:
                depth = penalty(footprint, inputs[geometry], active)
            masked = depth[:, 0].detach().amax(dim=-1) > LOGGED_TOLERANCE
            if pass_v2 and name == "offroad" and metrics is not None:
                # Count the evaluated predictions before and after the unsafe-target veto.
                candidates_covered = coverage[:, 1:].flatten(1)
                all_covered, any_covered = candidates_covered.all(1), candidates_covered.any(1)
                metrics.update(offroad_coverage_full_rows=all_covered.sum(),
                               offroad_coverage_partial_rows=(any_covered & ~all_covered).sum(),
                               offroad_coverage_masked=(~any_covered).sum(),
                               offroad_coverage_waypoints=candidates_covered.sum(),
                               offroad_total_waypoints=all_covered.new_tensor(candidates_covered.numel(),
                                                                            dtype=torch.long),
                               offroad_supervised_rows=(any_covered & ~masked).sum(),
                               offroad_supervised_waypoints=(candidates_covered & ~masked[:, None]).sum())
            per_mode = depth[:, 1:].mean(dim=-1)
            if aux_all_modes:
                per_row = per_mode[rows, best] + aux_all_modes * per_mode.mean(dim=1)
            else:
                per_row = per_mode[:, 0]
            value = per_row.masked_fill(masked, 0).mean()
            loss = loss + weight * value
            if metrics is not None:
                metrics[name + "_loss"] = value.detach()
                metrics[name + "_masked"] = masked.sum()
    return loss, regression.detach(), classification.detach()

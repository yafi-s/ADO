"""Categorical PPO over the planner's candidate paths on replay observations."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model import INPUTS, planning_loss


@dataclass
class PPOConfig:
    scope: str = "decoder"
    temperature: float = 1.0
    lr: float = 1e-4
    encoder_lr: float = 1e-5
    epochs: int = 3
    minibatch: int = 64
    clip: float = 0.2
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    path_coef: float = 0.1
    kl_coef: float = 0.1
    supervised_coef: float = 0.0

    def __post_init__(self):
        if self.scope not in ("score", "decoder", "all"):
            raise ValueError("scope must be score, decoder or all")
        if self.epochs < 1 or self.minibatch < 1:
            raise ValueError("epochs and minibatch must be positive")
        for name in ("temperature", "lr", "encoder_lr", "max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.scope == "all" and self.encoder_lr >= self.lr:
            raise ValueError("encoder_lr must be lower than lr when tuning the encoder")
        if not 0 < self.clip < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("clip must be in (0, 1) and gae_lambda in [0, 1]")
        for name in ("value_coef", "entropy_coef", "path_coef", "kl_coef", "supervised_coef"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@torch.no_grad()
def advantages(rewards, values, next_values, boundaries, valid, gamma, gae_lambda, durations=None):
    """GAE on consecutive decisions per slot. Gamma is per tick and lambda is per decision."""
    if rewards.ndim != 2 or any(x.shape != rewards.shape for x in (values, next_values, boundaries, valid)):
        raise ValueError("GAE inputs must share [time, slot] dimensions")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    if durations is not None and (durations.shape != rewards.shape or (durations[valid] < 1).any()):
        raise ValueError("each valid decision must have a positive tick duration")
    discount = gamma if durations is None else gamma ** durations.to(rewards.dtype)
    delta = rewards + discount * next_values - values
    adv = torch.zeros_like(delta)
    carry = delta.new_zeros(delta.shape[1])
    for t in reversed(range(len(delta))):
        factor = discount if durations is None else discount[t]
        carry = delta[t] + factor * gae_lambda * carry.masked_fill(boundaries[t], 0)
        carry = carry.masked_fill(~valid[t], 0)
        adv[t] = carry
    return adv, (values + adv).masked_fill(~valid, 0)


def _inputs(obs, device, index=slice(None)):
    return tuple(torch.as_tensor(obs[name][index], device=device,
                                 dtype=torch.bool if name.endswith("_mask") else torch.float32)
                 for name in INPUTS)


def _kl(reference_logp, current_logp):
    # Full categorical KL(reference || current), averaging over states.
    return (reference_logp.exp() * (reference_logp - current_logp)).sum(dim=-1).mean().clamp_min(0)


class Learner:
    def __init__(self, brain, config, device="cpu", *, score_cache=True, amp=False):
        self.config = config
        self.device = torch.device(device)
        if amp and self.device.type != "cuda":
            raise ValueError("AMP requires a CUDA device")
        self.amp = amp
        self.score_cache = score_cache and config.scope == "score"
        # Keep dropout (including speed dropout) disabled during collection and optimization.
        self.brain = brain.to(self.device).eval()
        self.anchor = deepcopy(self.brain).requires_grad_(False).eval()
        dim = brain.config["dim"]
        self.value = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1)).to(self.device)
        decoder, encoder = [], []
        for name, parameter in brain.named_parameters():
            part = name.split(".", 1)[0]
            is_decoder = part in ("queries", "decoder", "norm", "score", "steps")
            active = config.scope == "all" or (config.scope == "decoder" and is_decoder) or part == "score"
            parameter.requires_grad_(active)
            if active:
                (decoder if is_decoder else encoder).append(parameter)
        groups = [dict(params=[*decoder, *self.value.parameters()], lr=config.lr)]
        if encoder:
            groups.append(dict(params=encoder, lr=config.encoder_lr))
        self.optimizer = torch.optim.Adam(groups)
        self._trainable = [p for group in groups for p in group["params"]]

    @torch.no_grad()
    def validate_score_cache(self):
        """After loading a checkpoint, verify the shared features and fixed paths against the anchor."""
        if self.score_cache:
            if self.brain.config.get("critic") != self.anchor.config.get("critic"):
                raise ValueError("score cache requires identical candidate critic settings")
            initial = dict((*self.anchor.named_parameters(), *self.anchor.named_buffers()))
            for name, tensor in (*self.brain.named_parameters(), *self.brain.named_buffers()):
                if not name.startswith("score.") and not torch.equal(tensor, initial[name]):
                    raise ValueError(f"score cache requires identical frozen planner weights: {name}")

    def _inference_queries(self, inputs):
        # Only the planner feature extractor runs under AMP. Scores, paths, critic and PPO use FP32.
        if self.amp:
            with torch.autocast("cuda", dtype=torch.float16):
                return self.brain.normalized_queries(*inputs).float()
        return self.brain.normalized_queries(*inputs)

    def _inference_policy(self, inputs):
        """Keep planner heads and the per-mode score correction in full precision."""
        if self.brain.critic is None:
            queries = self._inference_queries(inputs)
            paths = self.brain.candidate_paths(queries)
            return paths, self.brain.score(queries).squeeze(-1), {"queries": queries}
        if self.amp:
            with torch.autocast("cuda", dtype=torch.float16):
                tokens, mask, queries = self.brain.scene_features(*inputs)
            tokens, queries = tokens.float(), queries.float()
        else:
            tokens, mask, queries = self.brain.scene_features(*inputs)
        paths = self.brain.candidate_paths(queries)
        predictions = self.brain.critic(tokens, mask, queries, paths)
        bias = predictions[..., 0] / self.brain.config["critic"]["tau"]
        logits = self.brain.score(queries).squeeze(-1) + bias
        return paths, logits, {"queries": queries, "critic_bias": bias}

    def _logp(self, logits):
        return F.log_softmax(logits / self.config.temperature, dim=-1)

    def _value(self, queries):
        return self.value(queries.mean(dim=1)).squeeze(-1)

    def _evaluate(self, inputs):
        paths, logits, queries = self.brain.forward_with_features(*inputs)
        return paths, self._logp(logits), self._value(queries)

    @torch.no_grad()
    def act(self, observation, *, held_actions=None, return_queries=False, return_cache=False):
        """Read today's paths for every slot. Negative held indices request a new draw."""
        inputs = _inputs(observation, self.device)
        if return_queries or return_cache or self.amp:
            paths, logits, cache = self._inference_policy(inputs)
            logp = self._logp(logits)
            values = self._value(cache["queries"])
        else:
            paths, logp, values = self._evaluate(inputs)
        if held_actions is None:
            actions = torch.multinomial(logp.exp(), 1)
        else:
            # Identify new draws on the host to avoid synchronizing accelerator outputs.
            new = torch.as_tensor(held_actions, device="cpu") < 0
            actions = torch.as_tensor(held_actions, dtype=torch.long, device=self.device).clone()[:, None]
            if new.any():
                indices = new.nonzero().flatten().to(self.device)
                actions[indices] = torch.multinomial(logp[indices].exp(), 1)
        rows = torch.arange(len(paths), device=self.device)
        chosen = paths[rows, actions[:, 0]]
        result = chosen.cpu().numpy(), actions[:, 0].cpu(), logp.gather(1, actions)[:, 0].cpu(), values.cpu()
        if return_cache:
            return (*result, cache)
        return (*result, cache["queries"]) if return_queries else result

    @torch.no_grad()
    def greedy(self, observation, *, return_modes=False):
        inputs = _inputs(observation, self.device)
        if self.amp:
            paths, logits, _ = self._inference_policy(inputs)
        else:
            paths, logits = self.brain(*inputs)
        rows = torch.arange(len(paths), device=self.device)
        modes = logits.argmax(dim=1)
        chosen = paths[rows, modes].cpu().numpy()
        if return_modes:
            modes = torch.where(torch.isfinite(logits).all(dim=1), modes, -1)
            return chosen, modes.cpu().numpy()
        return chosen

    @torch.no_grad()
    def values(self, observation):
        return self._value(self._inference_queries(_inputs(observation, self.device))).cpu()

    @torch.no_grad()
    def pending_cache(self, observation, slots):
        """Convert decision starts saved by an older observation-based score checkpoint."""
        parts = {}
        for start in range(0, len(slots), self.config.minibatch):
            batch = slots[start:start + self.config.minibatch]
            inputs = _inputs(observation, self.device, batch)
            if self.brain.critic is None:
                cache = {"queries": self._inference_queries(inputs)}
            else:
                _, _, cache = self._inference_policy(inputs)
            for key, tensor in cache.items():
                parts.setdefault(key, []).append(tensor.cpu())
        return {key: torch.cat(tensors).numpy() for key, tensors in parts.items()}

    def validate_cached_rows(self, data):
        bias = data.get("critic_bias")
        if (bias is None) != (self.brain.critic is None):
            raise ValueError("cached critic bias must match the planner's candidate critic")
        if bias is not None and bias.shape != data["queries"].shape[:2]:
            raise ValueError("cached critic bias requires one value per row and mode")

    def _cached_logp(self, model, queries, samples, index):
        logits = model.score(queries).squeeze(-1)
        if model.critic is not None:
            logits = logits + samples["critic_bias"][index].to(self.device)
        return self._logp(logits)

    @torch.no_grad()
    def _anchor_targets(self, samples, count):
        """Cache once per visited state on the host. Bound accelerator use by the minibatch size."""
        paths, logp = [], []
        for start in range(0, count, self.config.minibatch):
            index = slice(start, start + self.config.minibatch)
            if "queries" in samples:
                queries = samples["queries"][index].to(self.device)
                target = self._cached_logp(self.anchor, queries, samples, index)
            else:
                reference, logits = self.anchor(*_inputs(samples["obs"], self.device, index))
                paths.append(reference.cpu())
                target = self._logp(logits)
            logp.append(target.cpu())
        return torch.cat(paths) if paths else None, torch.cat(logp)

    def _evaluate_rows(self, samples, index):
        if "queries" in samples:
            queries = samples["queries"][index].to(self.device)
            return None, self._cached_logp(self.brain, queries, samples, index), self._value(queries)
        return self._evaluate(_inputs(samples["obs"], self.device, index))

    def _supervised_loss(self, batch):
        # The imitation batch builder returns (inputs, future, pass_rows, outcomes).
        obs, future = (batch, batch["future"]) if isinstance(batch, Mapping) else batch[:2]
        paths, logits = self.brain(*_inputs(obs, self.device))
        target = torch.as_tensor(future, dtype=torch.float32, device=self.device)
        return planning_loss(paths, logits, target)[0]

    def update(self, samples, supervised=None):
        """Optimize valid, flattened rollout rows. supervised optionally yields imitation batches."""
        cfg, device = self.config, self.device
        actions = samples["actions"]
        if "queries" in samples:
            if not self.score_cache:
                raise ValueError("cached queries require score scope with score caching enabled")
            self.validate_cached_rows(samples)
        count = len(actions)
        if not count:
            raise ValueError("PPO update requires valid rollout rows")
        if cfg.supervised_coef and supervised is None:
            raise ValueError("positive supervised_coef requires a supervised batch iterator")
        reference_paths, reference_logp = self._anchor_targets(samples, count)
        adv = samples["advantages"]
        norm_adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
        totals = torch.zeros(4, device=device)
        for _ in range(cfg.epochs):
            for index in torch.randperm(count).split(cfg.minibatch):
                paths, logp, values = self._evaluate_rows(samples, index)
                action = actions[index].to(device)
                old_logp = samples["logp"][index].to(device)
                ratio = (logp.gather(1, action[:, None])[:, 0] - old_logp).exp()
                advantage = norm_adv[index].to(device)
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                value_loss = F.mse_loss(values, samples["returns"][index].to(device))
                entropy = -(logp.exp() * logp).sum(-1).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                if reference_paths is not None:
                    loss = loss + cfg.path_coef * F.smooth_l1_loss(paths, reference_paths[index].to(device))
                loss = loss + cfg.kl_coef * _kl(reference_logp[index].to(device), logp)
                imitation = self._supervised_loss(next(supervised)) if cfg.supervised_coef else loss.new_zeros(())
                loss = loss + cfg.supervised_coef * imitation
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._trainable, cfg.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
                    totals += len(index) * torch.stack((policy_loss, value_loss, imitation, clip_fraction))
        totals /= count * cfg.epochs
        stats = dict(zip(("policy_loss", "value_loss", "supervised_loss", "clip_fraction"), totals.tolist()))
        stats.update(self._diagnostics(samples, reference_paths, reference_logp))
        return stats

    @torch.no_grad()
    def _diagnostics(self, samples, reference_paths, reference_logp):
        """Measure the final policy on the same visited states and frozen mode identities."""
        count = len(reference_logp)
        predicted = []
        totals = torch.zeros(4, device=self.device)
        for start in range(0, count, self.config.minibatch):
            index = slice(start, start + self.config.minibatch)
            paths, logp, values = self._evaluate_rows(samples, index)
            target = reference_logp[index].to(self.device)
            # In score scope the frozen path head sees exactly the same fixed queries.
            distance = (logp.new_zeros(()) if reference_paths is None else
                        (paths - reference_paths[index].to(self.device)).norm(dim=-1).mean())
            entropy = -(logp.exp() * logp).sum(-1).mean()
            # Compare the action actually taken on replay to the frozen planner's greedy mode.
            disagreement = (samples["actions"][index].to(self.device) != target.argmax(-1)).float().mean()
            totals += len(values) * torch.stack((distance, _kl(target, logp), entropy, disagreement))
            predicted.append(values.cpu())
        stats = dict(zip(("path_distance_m", "anchor_kl", "choice_entropy", "choice_disagreement"),
                         (totals / count).tolist()))
        returns = samples["returns"]
        variance = returns.var(unbiased=False).item()
        residual = (returns - torch.cat(predicted)).var(unbiased=False).item()
        stats["explained_variance"] = 1 - residual / variance if variance > 0 else None
        return stats

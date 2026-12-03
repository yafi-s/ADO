"""Vectorized closed-loop rollouts and paired greedy evaluation on replay."""
from numbers import Integral
from time import perf_counter

import numpy as np
import torch

from ..replay.data import DT
from .learner import advantages
from .reward import CONTACT_KINDS


_EVENTS = ("contacts", *(f"{kind}_contacts" for kind in CONTACT_KINDS), "red_lights")
_STANDING_MPS = 0.2  # Same as the driving scorecard.


class TrackReturns:
    """Carry unfinished per-slot episode returns across collection windows."""

    def __init__(self, batch_size):
        self.totals = np.zeros(batch_size, dtype=np.float64)
        self.ticks = np.zeros(batch_size, dtype=np.int64)

    def state_dict(self):
        return {"totals": self.totals.tolist(), "ticks": self.ticks.tolist()}

    def load_state_dict(self, state):
        totals = np.asarray(state["totals"], dtype=np.float64)
        ticks = np.asarray(state["ticks"])
        if (totals.shape != self.totals.shape or ticks.shape != self.ticks.shape
                or ticks.dtype.kind not in "iu" or np.any(ticks < 0) or not np.all(np.isfinite(totals))):
            raise ValueError("invalid per-slot episode return state")
        self.totals[:], self.ticks[:] = totals, ticks

    def update(self, rewards, valid, boundary):
        self.totals += np.where(valid, rewards, 0.)
        self.ticks += valid
        finished = boundary & (self.ticks > 0)
        count = int(finished.sum())
        total = float(self.totals[finished].sum())
        self.totals[boundary] = 0.
        self.ticks[boundary] = 0
        return count, total


class _Metrics:
    def __init__(self, tracker):
        self.tracker = tracker
        self.events = dict.fromkeys(_EVENTS, 0)
        self.reward_parts = {}
        self.valid_ticks = self.standing = self.offroad = self.oncoming = 0
        self.episodes = 0
        self.progress = self.summed_returns = 0.

    def record(self, result, reward, active):
        terms = result.terms
        speed = np.hypot(result.ego[:, 3], result.ego[:, 4])
        warmup = getattr(result, "warmup", None)
        valid = active
        if warmup is not None:
            warmup = np.asarray(warmup)
            if warmup.shape != active.shape or warmup.dtype != np.bool_:
                raise ValueError("warmup must be a boolean array with one entry per slot")
            valid = active & ~warmup
        scored = valid & ~terms["out_of_recording"].astype(bool)
        fatal = scored & ((terms["contacts"] > 0) | (terms["red_lights"] > 0))
        boundary = (active & result.done) | fatal
        parts = reward.parts(result, speed)
        for key, value in parts.items():
            contribution = float(np.sum(value, where=valid, dtype=np.float64))
            self.reward_parts[key] = self.reward_parts.get(key, 0.) + contribution
        rewards = np.where(valid, sum(parts.values()), 0.)
        episodes, summed_returns = self.tracker.update(rewards, valid, boundary)
        self.episodes += episodes
        self.summed_returns += summed_returns
        self.valid_ticks += int(valid.sum())
        self.standing += int(np.count_nonzero(valid & (speed < _STANDING_MPS)))
        self.offroad += int(np.sum(terms["offroad"], where=scored))
        self.oncoming += int(np.sum(terms["oncoming"], where=scored))
        self.progress += float(np.sum(terms["progress_m"], where=scored, dtype=np.float64))
        for key in self.events:
            self.events[key] += int(np.sum(terms[key], where=scored))
        return rewards, valid, fatal, boundary

    def summary(self):
        hours = self.valid_ticks * DT / 3600.
        totals = {**self.events, "progress_m": self.progress, "offroad_seconds": self.offroad * DT,
                  "oncoming_seconds": self.oncoming * DT}
        rates = {f"{key}_per_hour": value / hours if hours else None for key, value in totals.items()}
        reward_sum = sum(self.reward_parts.values())
        return dict(valid_ticks=self.valid_ticks, driving_hours=hours, episodes=self.episodes,
                    mean_episode_return=self.summed_returns / self.episodes if self.episodes else None,
                    reward_parts=self.reward_parts, reward_sum=reward_sum,
                    reward_mean_per_tick=reward_sum / self.valid_ticks if self.valid_ticks else None,
                    standing_share=self.standing / self.valid_ticks if self.valid_ticks else None,
                    standing_below_mps=_STANDING_MPS, **totals, **rates)


def _sync(learner):
    device = torch.device(getattr(learner, "device", "cpu"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _EndpointValues:
    """Batch sparse pre-reset observations across ticks for value-only inference."""

    def __init__(self, width, next_values, learner, timings):
        self.width = width
        self.dest = next_values.view(-1)
        self.learner = learner
        self.timings = timings
        self.parts = []
        self.size = 0

    def add(self, obs, rows, addresses):
        self.parts.append(({name: array[rows] for name, array in obs.items()}, addresses))
        self.size += len(addresses)
        if self.size >= self.width:
            self.flush()

    def flush(self):
        if not self.size:
            return
        obs = {name: np.concatenate([part[name] for part, _ in self.parts]) for name in self.parts[0][0]}
        addresses = np.concatenate([index for _, index in self.parts])
        start = perf_counter()
        for offset in range(0, self.size, self.width):
            batch = slice(offset, offset + self.width)
            values = self.learner.values({name: array[batch] for name, array in obs.items()})
            self.dest[addresses[batch]] = values.detach().cpu()
        _sync(self.learner)
        self.timings["model_seconds"] += perf_counter() - start
        self.parts.clear()
        self.size = 0


@torch.no_grad()
def collect(env, learner, horizon, reward, *, tracker=None):
    """Collect horizon vector steps. Pass one tracker per continuing environment."""
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    width = env.batch_size
    if tracker is not None and len(tracker.ticks) != width:
        raise ValueError("return tracker must match environment width")
    metrics = _Metrics(tracker if tracker is not None else TrackReturns(width))
    timings = dict(observe_seconds=0., model_seconds=0., step_seconds=0.)
    obs_buffer = {}
    shape = (horizon, width)
    actions = torch.empty(shape, dtype=torch.long)
    logp, values, rewards = (torch.empty(shape) for _ in range(3))
    next_values = torch.zeros(shape)
    valid, boundaries = (torch.empty(shape, dtype=torch.bool) for _ in range(2))
    endpoints = _EndpointValues(width, next_values, learner, timings)
    active = np.ones(width, dtype=bool)
    count = 0
    _sync(learner)
    for t in range(horizon):
        start = perf_counter()
        obs = env.observe()
        observed = perf_counter()
        paths, actions[t], logp[t], values[t] = learner.act(obs)
        _sync(learner)
        modeled = perf_counter()
        result = env.step(paths)
        timings["step_seconds"] += perf_counter() - modeled
        timings["observe_seconds"] += observed - start
        timings["model_seconds"] += modeled - observed
        scored, keep, fatal, end = metrics.record(result, reward, active)
        valid[t] = torch.from_numpy(keep)
        boundaries[t] = torch.from_numpy(end)
        rewards[t] = torch.as_tensor(scored)

        # Compact the large observation fields in chronological order while collecting.
        # Only the small scalar buffers need a mask after the backward GAE pass.
        kept = int(keep.sum())
        stop = count + kept
        for name, array in obs.items():
            if t == 0:
                obs_buffer[name] = np.empty((horizon * width, *array.shape[1:]), dtype=array.dtype)
            obs_buffer[name][count:stop] = array if kept == width else array[keep]
        count = stop
        if t:
            continuing = valid[t - 1] & ~boundaries[t - 1]
            next_values[t - 1, continuing] = values[t, continuing]

        truncated = keep & result.done & ~fatal
        if truncated.any():
            start = perf_counter()
            endpoint = env.terminal_observation(result)
            timings["observe_seconds"] += perf_counter() - start
            endpoints.add(endpoint, truncated[result.done], t * width + np.flatnonzero(truncated))
        reset = np.flatnonzero(fatal & ~result.done)
        if len(reset):
            start = perf_counter()
            env.reset(slots=reset)
            timings["step_seconds"] += perf_counter() - start

    continuing = np.flatnonzero(keep & ~end)
    if len(continuing):
        start = perf_counter()
        final = env.observe()
        timings["observe_seconds"] += perf_counter() - start
        endpoints.add(final, continuing, (horizon - 1) * width + continuing)
    endpoints.flush()
    adv, returns = advantages(rewards, values, next_values, boundaries, valid,
                              reward.discount, learner.config.gae_lambda)
    samples = dict(obs={name: torch.from_numpy(array[:count]) for name, array in obs_buffer.items()},
                   actions=actions[valid], logp=logp[valid], values=values[valid],
                   advantages=adv[valid], returns=returns[valid])
    return samples, dict(**metrics.summary(), vector_steps=int(horizon), **timings)


@torch.no_grad()
def evaluate(env, learner, starts, reward):
    """Drive each fixed start once, omitting padded and completed slots from all metrics."""
    starts = np.asarray(starts)
    if starts.ndim != 2 or starts.shape[1] != 2 or not len(starts) or starts.dtype.kind not in "iu":
        raise ValueError("evaluation requires a nonempty array of integer (scenario, tick) pairs")
    width = env.batch_size
    metrics = _Metrics(TrackReturns(width))
    steps = 0
    for offset in range(0, len(starts), width):
        pairs = starts[offset:offset + width]
        active = np.arange(width) < len(pairs)
        if len(pairs) < width:
            pairs = np.concatenate((pairs, np.repeat(pairs[-1:], width - len(pairs), axis=0)))
        # Every measured slot closed its tracker entry at the previous batch's boundary.
        obs = env.reset(pairs)
        while active.any():
            result = env.step(learner.greedy(obs))
            _, _, fatal, end = metrics.record(result, reward, active)
            reset = np.flatnonzero(fatal & ~result.done)
            if len(reset):
                env.reset(slots=reset)
            active &= ~end
            steps += 1
            if active.any():
                obs = env.observe()
    return dict(**metrics.summary(), vector_steps=steps, fixed_start_count=len(starts))

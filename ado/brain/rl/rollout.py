"""Vectorized closed-loop rollouts and paired greedy evaluation on replay."""
from numbers import Integral
from time import perf_counter

import numpy as np
import torch

from ..replay.data import DT
from .learner import advantages
from .obstacles import ObstacleBatch, obstacle_starts, obstacle_summary
from .reward import CONTACT_KINDS, fatal_events


_EVENTS = ("contacts", *(f"{kind}_contacts" for kind in CONTACT_KINDS), "red_lights", "unseen_red")
_STANDING_MPS = 0.2  # Same as the driving scorecard.


class TrackReturns:
    """Carry unfinished episode returns and sampled choices across collection windows."""

    def __init__(self, batch_size):
        self.totals = np.zeros(batch_size, dtype=np.float64)
        self.ticks = np.zeros(batch_size, dtype=np.int64)
        self.pending = None

    def state_dict(self):
        state = {"totals": self.totals.tolist(), "ticks": self.ticks.tolist()}
        if self.pending is not None and self.pending.durations.any():
            state["pending"] = self.pending.state_dict()
        return state

    def load_state_dict(self, state):
        totals = np.asarray(state["totals"], dtype=np.float64)
        ticks = np.asarray(state["ticks"])
        if (totals.shape != self.totals.shape or ticks.shape != self.ticks.shape
                or ticks.dtype.kind not in "iu" or np.any(ticks < 0) or not np.all(np.isfinite(totals))):
            raise ValueError("invalid per-slot episode return state")
        pending = _HeldChoices.restore(len(ticks), state["pending"]) if "pending" in state else None
        self.totals[:], self.ticks[:], self.pending = totals, ticks, pending

    def update(self, rewards, valid, boundary):
        self.totals += np.where(valid, rewards, 0.)
        self.ticks += valid
        finished = boundary & (self.ticks > 0)
        count = int(finished.sum())
        total = float(self.totals[finished].sum())
        self.totals[boundary] = 0.
        self.ticks[boundary] = 0
        return count, total


class _HeldChoices:
    """Decision-start data and discounted rewards for each currently held candidate."""

    def __init__(self, width, hold_ticks):
        self.hold_ticks = hold_ticks
        self.data = {}  # Scene observations or frozen score inputs at decision starts.
        self.actions = np.zeros(width, np.int64)
        self.logp = np.zeros(width, np.float32)
        self.values = np.zeros(width, np.float32)
        self.rewards = np.zeros(width, np.float64)
        self.durations = np.zeros(width, np.int64)

    def begin(self, data, actions, logp, values, slots):
        if not len(slots):
            return
        new = slice(None) if len(slots) == len(self.durations) else slots
        for key, array in data.items():
            if self.hold_ticks == 1 and isinstance(array, np.ndarray):
                self.data[key] = array
                continue
            # Copy accelerator features to the host only for actual decision starts.
            subset = array[new]
            if isinstance(subset, torch.Tensor):
                subset = subset.cpu().numpy()
            if self.hold_ticks == 1 and len(slots) == len(self.durations):
                self.data[key] = subset
            else:
                if key not in self.data:
                    self.data[key] = np.empty(array.shape, dtype=subset.dtype)
                self.data[key][new] = subset
        for dest, source in ((self.actions, actions), (self.logp, logp), (self.values, values)):
            dest[slots] = np.asarray(source)[slots]
        self.rewards[slots] = 0.

    def state_dict(self):
        slots = np.flatnonzero(self.durations)
        fields = ("actions", "logp", "values", "rewards", "durations")
        saved = {k: torch.from_numpy(a[slots]) for k, a in self.data.items()}
        return dict(hold_ticks=int(self.hold_ticks), slots=torch.from_numpy(slots),
                    **(saved if "queries" in saved else {"obs": saved}),
                    **{k: torch.from_numpy(getattr(self, k)[slots]) for k in fields})

    @classmethod
    def restore(cls, width, state):
        slots = np.asarray(state["slots"])
        hold = state["hold_ticks"]
        if (not isinstance(hold, Integral) or hold <= 1 or slots.ndim != 1 or slots.dtype.kind not in "iu"
                or np.any(slots < 0) or np.any(slots >= width) or len(np.unique(slots)) != len(slots)):
            raise ValueError("invalid pending choice slots or hold interval")
        held = cls(width, hold)
        for key in ("actions", "logp", "values", "rewards", "durations"):
            a = np.asarray(state[key])
            if a.shape != slots.shape or a.dtype != getattr(held, key).dtype or not np.isfinite(a).all():
                raise ValueError(f"invalid pending choice {key}")
            getattr(held, key)[slots] = a
        if np.any(held.durations[slots] < 1) or np.any(held.durations[slots] >= hold) or np.any(held.actions < 0):
            raise ValueError("invalid pending choice action or duration")
        data = ({key: state[key] for key in ("queries", "critic_bias") if key in state}
                if "queries" in state else state["obs"])
        for key, field in data.items():
            a = np.asarray(field)
            if a.ndim < 1 or len(a) != len(slots):
                raise ValueError("invalid pending choice observations")
            held.data[key] = np.empty((width, *a.shape[1:]), dtype=a.dtype)
            held.data[key][slots] = a
        return held


class _Metrics:
    def __init__(self, tracker):
        self.tracker = tracker
        self.events = dict.fromkeys(_EVENTS, 0)
        self.reward_parts = {}
        self.physical_ticks = self.valid_ticks = self.standing = self.offroad = self.oncoming = 0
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
        fatal = valid & fatal_events(terms)
        boundary = (active & result.done) | fatal
        parts = reward.parts(result, speed)
        for key, value in parts.items():
            contribution = float(np.sum(value, where=valid, dtype=np.float64))
            self.reward_parts[key] = self.reward_parts.get(key, 0.) + contribution
        rewards = np.where(valid, sum(parts.values()), 0.)
        episodes, summed_returns = self.tracker.update(rewards, valid, boundary)
        self.episodes += episodes
        self.summed_returns += summed_returns
        self.physical_ticks += int(active.sum())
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
        return dict(valid_ticks=self.valid_ticks, physical_ticks=self.physical_ticks,
                    warmup_ticks=self.physical_ticks - self.valid_ticks, driving_hours=hours, episodes=self.episodes,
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
def collect(env, learner, horizon, reward, *, tracker=None, hold_ticks=1):
    """Collect physical vector steps and emit one PPO row per completed live choice.

    Pass one tracker per continuing environment to retain partially completed choices.
    Standalone calls return only decisions which finish inside their physical window.
    """
    for name, size in (("horizon", horizon), ("hold_ticks", hold_ticks)):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError(f"{name} must be a positive integer")
    width = env.batch_size
    if tracker is None:
        tracker = TrackReturns(width)
    if len(tracker.ticks) != width:
        raise ValueError("return tracker must match environment width")
    held = tracker.pending
    if held is None:
        held = _HeldChoices(width, hold_ticks)
    elif held.hold_ticks != hold_ticks:
        raise ValueError("hold_ticks changed during an unfinished choice")
    cache = getattr(learner, "score_cache", False)
    if cache and held.data and "queries" not in held.data:
        slots = np.flatnonzero(held.durations)
        converted = learner.pending_cache(held.data, slots)
        held.data = {key: np.empty((width, *a.shape[1:]), dtype=a.dtype) for key, a in converted.items()}
        for key, array in converted.items():
            held.data[key][slots] = array
    elif cache and held.data:
        learner.validate_cached_rows(held.data)
    elif not cache and "queries" in held.data:
        raise ValueError("pending cached queries require score caching to remain enabled")
    metrics = _Metrics(tracker)
    timings = dict(observe_seconds=0., model_seconds=0., step_seconds=0.,
                   warmup_observe_seconds=0., warmup_model_seconds=0., warmup_step_seconds=0.)
    # Scalars are indexed by consecutive decisions per slot, so GAE can traverse
    # asynchronous completions without crossing resets or introducing extra lambdas.
    shape = (horizon, width)
    actions = np.zeros(shape, np.int64)
    durations = np.zeros(shape, np.int64)
    rewards, logp, values = (np.zeros(shape, np.float32) for _ in range(3))
    boundaries = np.zeros(shape, bool)
    next_values = torch.zeros(shape)
    endpoints = _EndpointValues(width, next_values, learner, timings)
    cursor = np.zeros(width, np.int64)
    bootstrap = np.empty(0, np.int64)
    order = np.empty(horizon * width, np.int64)
    count = 0
    decision_buffer = {}
    capacity = ((horizon + hold_ticks - 1) // hold_ticks) * width
    active = np.ones(width, dtype=bool)
    worker_step = getattr(env, "step_collection", None)
    step = env.step if worker_step is None else worker_step
    _sync(learner)
    for _ in range(horizon):
        start = perf_counter()
        obs = env.observe()
        observed = perf_counter()
        holding = held.durations > 0
        options = {"held_actions": np.where(holding, held.actions, -1)} if holding.any() else {}
        if cache:
            paths, action, likelihood, prediction, decision_data = learner.act(obs, return_cache=True, **options)
        else:
            paths, action, likelihood, prediction = learner.act(obs, **options)
            decision_data = obs
        _sync(learner)
        modeled = perf_counter()
        result = step(paths)
        stepped = perf_counter()
        tick_reward, keep, fatal, end = metrics.record(result, reward, active)
        warm_fraction = 1. - int(keep.sum()) / width
        for key, elapsed in (("observe_seconds", observed - start), ("model_seconds", modeled - observed),
                             ("step_seconds", stepped - modeled)):
            timings[key] += elapsed
            timings["warmup_" + key] += warm_fraction * elapsed

        # A completed nonterminal choice bootstraps at its next decision's input.
        if len(bootstrap):
            prior = cursor[bootstrap] - 1
            next_values[prior, bootstrap] = prediction[bootstrap]
            boundaries[prior, bootstrap] |= ~keep[bootstrap]

        held.begin(decision_data, action, likelihood, prediction, np.flatnonzero(keep & ~holding))
        live = np.flatnonzero(keep)
        held.rewards[live] += reward.discount ** held.durations[live] * tick_reward[live]
        held.durations[live] += 1
        # Warmup normally follows an explicit reset. A warm transition interrupting
        # a live choice also cuts its trace, valuing the last live endpoint.
        interrupted = holding & ~keep
        finished = (keep & (end | (held.durations == hold_ticks))) | interrupted
        slots = np.flatnonzero(finished)
        row = cursor[slots]
        stop = count + len(slots)
        if len(slots):
            if not decision_buffer:
                decision_buffer = {k: np.empty((capacity, *a.shape[1:]), a.dtype) for k, a in held.data.items()}
            if stop > capacity:
                capacity = min(horizon * width, max(stop, 2 * capacity))
                for a in decision_buffer.values():
                    a.resize((capacity, *a.shape[1:]), refcheck=False)
            for k, a in held.data.items():
                decision_buffer[k][count:stop] = a if len(slots) == width else a[slots]
            for dest, source in ((actions, held.actions), (logp, held.logp), (values, held.values),
                                 (rewards, held.rewards), (durations, held.durations)):
                dest[row, slots] = source[slots]
            boundaries[row, slots] = (end | interrupted)[slots]
            order[count:stop] = row * width + slots
            count = stop

        truncated = keep & result.done & ~fatal
        if truncated.any():
            start = perf_counter()
            endpoint = env.terminal_observation(result)
            timings["observe_seconds"] += perf_counter() - start
            cut = np.flatnonzero(truncated)
            endpoints.add(endpoint, truncated[result.done], cursor[cut] * width + cut)
        if interrupted.any():
            cut = np.flatnonzero(interrupted)
            next_values[cursor[cut], cut] = prediction[cut]
        reset = np.flatnonzero(fatal & ~result.done) if worker_step is None else ()
        if len(reset):
            start = perf_counter()
            env.reset(slots=reset)
            timings["step_seconds"] += perf_counter() - start
        bootstrap = np.flatnonzero(finished & keep & ~end)
        cursor[slots] += 1
        held.durations[slots] = 0

    if len(bootstrap):
        start = perf_counter()
        final = env.observe()
        timings["observe_seconds"] += perf_counter() - start
        endpoints.add(final, bootstrap, (cursor[bootstrap] - 1) * width + bootstrap)
    endpoints.flush()
    tracker.pending = held if held.durations.any() else None
    rows = slice(0, int(cursor.max()))
    length = torch.from_numpy(durations[rows])
    adv, returns = advantages(torch.from_numpy(rewards[rows]), torch.from_numpy(values[rows]), next_values[rows],
                              torch.from_numpy(boundaries[rows]), length > 0, reward.discount,
                              learner.config.gae_lambda, durations=length if hold_ticks > 1 else None)
    index = order[:count]
    if not decision_buffer:
        decision_buffer = {k: np.empty((0, *a.shape[1:]), np.float32 if cache else a.dtype)
                           for k, a in decision_data.items()}
    stored = {k: torch.from_numpy(a[:count]) for k, a in decision_buffer.items()}
    samples = dict(**(stored if cache else {"obs": stored}),
                   actions=torch.from_numpy(actions.ravel()[index]), logp=torch.from_numpy(logp.ravel()[index]),
                   rewards=torch.from_numpy(rewards.ravel()[index]), done=torch.from_numpy(boundaries.ravel()[index]),
                   values=torch.from_numpy(values.ravel()[index]), durations=length.flatten()[index],
                   advantages=adv.flatten()[index], returns=returns.flatten()[index])
    return samples, dict(**metrics.summary(), vector_steps=int(horizon), decision_count=count, **timings)


@torch.no_grad()
def evaluate(env, learner, starts, reward, *, compact=False):
    """Drive each fixed start once, optionally packing and predicting only active slots."""
    starts = np.asarray(starts)
    if starts.ndim != 2 or starts.shape[1] != 2 or not len(starts) or starts.dtype.kind not in "iu":
        raise ValueError("evaluation requires a nonempty array of integer (scenario, tick) pairs")
    width = env.batch_size
    metrics = _Metrics(TrackReturns(width))
    obstacle_rows = []
    hazards_listed = False
    steps = 0
    for offset in range(0, len(starts), width):
        pairs = starts[offset:offset + width]
        active = np.arange(width) < len(pairs)
        if len(pairs) < width:
            pairs = np.concatenate((pairs, np.repeat(pairs[-1:], width - len(pairs), axis=0)))
        # Every measured slot closed its tracker entry at the previous batch's boundary.
        slots = np.flatnonzero(active) if compact and not active.all() else None
        obs = env.reset(pairs) if slots is None else env.reset(pairs, observe=False)
        requested = starts[offset:offset + width]  # Exclude repeated padding from the obstacle cohort.
        if hasattr(env, "obstacle_starts"):
            rows = env.obstacle_starts(requested)
        elif hasattr(env, "bank"):
            rows = obstacle_starts(env.bank, requested, env.episode_ticks)
        else:
            rows = None
        hazards_listed |= rows is not None
        for slot, row in (rows or {}).items():
            row["start_index"] = offset + slot
            obstacle_rows.append(row)
        obstacles = ObstacleBatch(rows, width) if rows else None
        if slots is not None:
            obs = env.observe(slots=slots)
        while active.any():
            paths = learner.greedy(obs)
            if slots is not None:
                # The replay step still advances every slot. Use a finite stopping path
                # for ended slots so only requested rows need to run the planner.
                batch = np.zeros((width, *paths.shape[1:]), dtype=paths.dtype)
                batch[slots] = paths
                paths = batch
            result = env.step(paths)
            _, valid, _, end = metrics.record(result, reward, active)
            if obstacles is not None:
                obstacles.record(result, valid, end)
            active &= ~end
            steps += 1
            if active.any():
                slots = np.flatnonzero(active) if compact and not active.all() else None
                obs = env.observe() if slots is None else env.observe(slots=slots)
    report = dict(**metrics.summary(), vector_steps=steps, executed_slot_ticks=steps * width,
                  fixed_start_count=len(starts))
    if hazards_listed:
        report["obstacles"] = obstacle_summary(obstacle_rows)
    return report

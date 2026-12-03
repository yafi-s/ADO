"""Synchronous 10 Hz replay with independent live cars and recorded traffic."""
from copy import copy
from dataclasses import dataclass, fields
from numbers import Integral
from time import perf_counter

import numpy as np

from . import snapshot as replay_snapshot
from .data import DT
from .dynamics import BatchedFollower, load_response
from .observation import ObservationBuilder
from .routes import RouteGeometry
from .scoring import ReplayScorer, outside_recording


def _size(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class StartPool:
    """Legal starts in one frozen split, also available to the caller's sampler."""

    def __init__(self, bank, split, episode_ticks, warmup_ticks=20):
        self.bank, self.split, self.episode_ticks = bank, split, episode_ticks
        if isinstance(warmup_ticks, (bool, np.bool_)) or not isinstance(warmup_ticks, Integral) or warmup_ticks < 0:
            raise ValueError("warmup_ticks must be a nonnegative integer")
        self.warmup_ticks = int(warmup_ticks)
        self.starts = {int(i): bank.scenarios[i].valid_starts(episode_ticks, self.warmup_ticks)
                       for i in bank.indices_for_split(split)}
        self.scenario_ids = np.array([i for i, starts in self.starts.items() if len(starts)], dtype=np.intp)
        self._ends = np.cumsum([len(self.starts[i]) for i in self.scenario_ids], dtype=np.intp)
        if not len(self._ends):
            raise ValueError(f"no legal {episode_ticks}-tick episodes in the {split!r} split")

    def sample(self, count, rng):
        """Uniform over legal (scenario, tick) pairs, with replacement."""
        picks = rng.integers(self._ends[-1], size=count)
        groups = self._ends.searchsorted(picks, side="right")
        ids = self.scenario_ids[groups]
        local = picks - np.where(groups == 0, 0, self._ends[groups - 1])
        ticks = np.empty_like(picks)
        for sid in np.unique(ids):
            rows = ids == sid
            ticks[rows] = self.starts[sid][local[rows]]
        return np.column_stack((ids, ticks))

    def validate(self, pairs, count):
        values = np.asarray(pairs)
        if count == 1 and values.shape == (2,):
            values = values[None]
        if values.shape != (count, 2) or values.dtype.kind not in "iu":
            raise ValueError(f"expected {count} integer (scenario index, start tick) pairs")
        for sid in np.unique(values[:, 0]):
            if sid not in self.starts:
                raise ValueError(f"scenario {sid} is outside this bank's {self.split!r} split")
            legal = self.starts[sid]
            ticks = values[values[:, 0] == sid, 1]
            offsets = legal.searchsorted(ticks)
            if np.any(offsets == len(legal)) or not np.array_equal(legal[offsets], ticks):
                raise ValueError(f"invalid start for {self.episode_ticks} transitions in scenario {sid}")
        return values.astype(np.intp, copy=False)


@dataclass(frozen=True)
class StepResult:
    """One transition per slot. These fields describe the episode before autoreset."""

    terms: dict
    done: np.ndarray
    reason: np.ndarray
    scenario_ids: np.ndarray
    ticks: np.ndarray
    ego: np.ndarray
    station: np.ndarray
    controls: np.ndarray
    warmup: np.ndarray
    events: dict
    nearest_gap_m: np.ndarray | None


class ReplayEnv:
    """Drive one live ego per slot on 0.1 s ticks; other actors follow their recording.

    episode_ticks counts scored transitions. A start tick k is the first live
    decision. Reset exposes frame k - warmup_ticks, then each warmup action
    advances the control memories with the ego clamped to the next recording.
    A sampler receives (StartPool, count, numpy_generator) and returns integer
    (scenario index, release tick) pairs. Choose sampler="uniform" for the
    reference uniform draw. Without a sampler, explicitly reset to start pairs;
    those pairs repeat at episode boundaries until the next explicit reset.

    After step(), observe() sees the reset state for finished slots. Use
    terminal_observation(result) for their pre-reset endpoint observations.
    """

    def __init__(self, bank, map_pack, batch_size, *, episode_ticks, seed=0, split="train",
                 warmup_ticks=20, pass_v2=False, response=None, margin=0., sampler=None, profile=False,
                 details=False):
        self.bank = bank
        self.batch_size = _size(batch_size, "batch_size")
        self.episode_ticks = _size(episode_ticks, "episode_ticks")
        self.starts = StartPool(bank, split, self.episode_ticks, warmup_ticks)
        self.warmup_ticks = self.starts.warmup_ticks
        self.details = bool(details)
        if len({bank.scenarios[i].meta["map"] for i in self.starts.scenario_ids}) != 1:
            raise ValueError("a replay environment needs a single town and its matching map pack")
        self.split, self.sampler = split, sampler
        self.rng = np.random.default_rng(seed)
        self.pass_v2 = bool(pass_v2)
        self.routes = [RouteGeometry(s.route_xy) for s in bank.scenarios]
        self.builder = ObservationBuilder(bank, map_pack, pass_v2=self.pass_v2, routes=self.routes)
        self.scorer = ReplayScorer(bank, map_pack, self.routes, self.batch_size, margin)
        self.follower = BatchedFollower(self.batch_size, DT)
        self.response = load_response(response)
        self.profile = profile
        self.timings = dict(observation=0., world=0., scoring=0.)
        self._slots = np.arange(self.batch_size)
        self.scenario_ids = np.full(self.batch_size, -1, np.intp)
        self.ticks = self.scenario_ids.copy()
        self.start_ticks = self.scenario_ids.copy()
        self.elapsed_ticks = np.zeros_like(self.scenario_ids)
        self.warmup_remaining = np.zeros_like(self.scenario_ids)
        self.nearest_gap_m = np.full(self.batch_size, np.inf)
        self.release_events = {}
        self.ego = np.zeros((self.batch_size, 5), np.float64)
        self.station = np.zeros(self.batch_size, np.float64)
        self.response_state = None
        self._frame = None
        self._snapshot_inputs = None
        if sampler is not None:
            self._install(self._slots, self._initial(self._slots))

    def snapshot(self):
        """Copy live replay state into a versioned tree of arrays and built-in values.

        The recording bank and map are identified by content and omitted from
        the snapshot. Plain sampler functions must be pure, draw randomness
        only from the supplied RNG, and use immutable configuration. Custom
        response or sampler objects identify their configuration with a
        JSON-compatible snapshot_key(). Stateful samplers additionally supply
        snapshot()/restore(state). Response memory belongs in response_state.
        """
        return replay_snapshot.capture(self)

    def restore(self, state):
        """Resume a snapshot on matching inputs and settings, including mixed warmup/scored slots."""
        replay_snapshot.restore(self, state)

    def _initial_response(self, count):
        state = np.asarray(self.response.initial_state(count))
        if state.ndim < 1 or len(state) != count or not np.isfinite(state).all():
            raise ValueError("response.initial_state must return finite state with one row per slot")
        return state

    def _seed_steering(self, state, rows, steer):
        seed = getattr(self.response, "seed_steer", None)
        if seed is None or not len(rows):
            return state
        # Some old captures lack the previous command. Keep the controller's
        # evolved memory on just those rows. All measured commands are used.
        known = np.isfinite(steer)
        rows = rows[known]
        if not len(rows):
            return state
        seeded = np.asarray(seed(state[rows], steer[known]))
        if seeded.shape != state[rows].shape or not np.isfinite(seeded).all():
            raise ValueError("response.seed_steer returned invalid state")
        result = state.copy()
        result[rows] = seeded
        return result

    def _initial(self, slots, indices=None, sampler=None):
        count = len(slots)
        sampler = self.sampler if sampler is None else sampler
        if indices is not None:
            pairs = self.starts.validate(indices, count)
        elif sampler is None:
            if np.any(self.scenario_ids[slots] < 0):
                raise ValueError("supply start pairs or an episode sampler")
            pairs = np.column_stack((self.scenario_ids[slots], self.start_ticks[slots]))
        elif isinstance(sampler, str) and sampler == "uniform":
            pairs = self.starts.sample(count, self.rng)
        elif callable(sampler):
            pairs = self.starts.validate(sampler(self.starts, count, self.rng), count)
        else:
            raise ValueError('sampler must be a callable or "uniform"')
        ids, release = pairs.T
        ticks = release - self.warmup_ticks
        state = self._initial_response(count)
        if self.response_state is not None and state.shape[1:] != self.response_state.shape[1:]:
            raise ValueError("response state shape changed during reset")
        if self.warmup_ticks == 0 and hasattr(self.response, "seed_steer"):
            steer = np.full(count, np.nan)
            for sid in np.unique(ids[release > 0]):
                take = (ids == sid) & (release > 0)
                steer[take] = self.bank.scenarios[sid].controls[release[take]-1, 0]
            state = self._seed_steering(state, np.arange(count), steer)
        return ids, ticks, self.bank.gather(ids, ticks), state

    def _install(self, slots, initial, details=None):
        ids, ticks, frame, state = initial
        details = self.details if details is None else details
        if self.response_state is None:
            self.response_state = np.zeros((self.batch_size, *state.shape[1:]), state.dtype)
        self.response_state[slots] = state
        self.scenario_ids[slots], self.ticks[slots] = ids, ticks
        self.start_ticks[slots] = ticks + self.warmup_ticks
        self.warmup_remaining[slots] = self.warmup_ticks
        self.elapsed_ticks[slots] = 0
        self.ego[slots], self.station[slots] = frame.ego, frame.station
        self.follower.reset(slots)
        events, gaps = self.scorer.reset(slots, ids, ticks, self.ego[slots], self.station[slots], frame,
                                         details=details, seed=self.warmup_ticks == 0,
                                         recorded_history=self.warmup_ticks == 0)
        if self.warmup_ticks == 0:
            self.release_events.update(events)
        self.nearest_gap_m[slots] = gaps if details else np.inf
        if len(slots) == self.batch_size and np.array_equal(slots, self._slots):
            self._frame = frame
        else:
            if self._frame is None:
                values = {}
                for field in fields(frame):
                    part = getattr(frame, field.name)
                    values[field.name] = np.empty((self.batch_size, *part.shape[1:]), dtype=part.dtype)
                self._frame = type(frame)(**values)
            for field in fields(frame):
                getattr(self._frame, field.name)[slots] = getattr(frame, field.name)

    def _slot_rows(self, slots):
        rows = np.atleast_1d(slots)
        if rows.dtype == bool and rows.shape == self._slots.shape:
            rows = np.flatnonzero(rows)
        if not rows.size:
            rows = rows.astype(np.intp)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows >= self.batch_size)
                or np.any(rows < 0) or len(np.unique(rows)) != len(rows)):
            raise ValueError("slots must contain distinct, in-range integer slot indices")
        return rows

    def reset(self, indices=None, *, slots=None, sampler=None, observe=True):
        """Reset selected slots (all by default), optionally packing their observations.

        An explicit sampler supplied here is also used on subsequent autoresets.
        Fixed pairs repeat when no sampler is configured, or select just this
        episode when a sampler is already configured.
        """
        if callable(indices) or isinstance(indices, str):
            if sampler is not None:
                raise ValueError("supply one sampler")
            sampler, indices = indices, None
        if indices is not None and sampler is not None:
            raise ValueError("choose explicit start indices or a sampler")
        rows = self._slots if slots is None else self._slot_rows(slots)
        if len(rows):
            initial = self._initial(rows, indices, sampler)
            self.release_events = {}
            self._install(rows, initial)
            if sampler is not None:
                self.sampler = sampler
        elif indices is not None and np.size(indices):
            raise ValueError("a reset with no selected slots must have no start pairs")
        if observe:
            if slots is None:
                return self.observe()
            return self._observe(rows)

    def observe(self, *, slots=None):
        """Pack the eight planner inputs for all or selected slots, in caller order."""
        return self._observe(slice(None) if slots is None else self._slot_rows(slots))

    def _observe(self, rows):
        ids = self.scenario_ids[rows]
        if np.any(ids < 0):
            missing = "all slots" if isinstance(rows, slice) else "selected slots"
            raise RuntimeError(f"reset {missing} before observing the batch")
        if self.profile:
            start = perf_counter()
        frame = self._frame
        if frame is not None and not isinstance(rows, slice):
            frame = type(frame)(**{field.name: getattr(frame, field.name)[rows] for field in fields(frame)})
        result = self.builder.pack(ids, self.ticks[rows], self.ego[rows], self.station[rows], frame)
        if self.profile:
            self.timings["observation"] += perf_counter() - start
        return result

    def step(self, paths, *, details=None):
        """Apply a real policy action in every slot. warmup marks the action just taken."""
        if np.any(self.scenario_ids < 0):
            raise RuntimeError("reset all slots before stepping the batch")
        details = self.details if details is None else bool(details)
        if self.profile:
            start = perf_counter()
        ids = self.scenario_ids.copy()
        ticks = self.ticks + 1
        warm = self.warmup_remaining > 0
        live = ~warm
        releasing = np.flatnonzero(self.warmup_remaining == 1)
        # Stage the action so an invalid response or reset proposal can be retried at t.
        follower = copy(self.follower)
        follower.carry, follower.steer = self.follower.carry.copy(), self.follower.steer.copy()
        speed = np.hypot(self.ego[:, 3], self.ego[:, 4]).astype(np.float32)
        controls = follower.control(paths, speed)
        if not np.isfinite(controls).all():
            raise ValueError("path gives an undefined follower control")
        ego, state = self.response.step(self.ego.copy(), controls, self.response_state.copy(), dt=DT)
        ego, state = np.asarray(ego, np.float64), np.asarray(state)
        if (ego.shape != self.ego.shape or state.shape != self.response_state.shape
                or not np.isfinite(ego).all() or not np.isfinite(state).all()):
            raise ValueError("response returned invalid car pose or actuator state")
        if len(releasing):
            # The last policy action has warmed the follower and both pedals.
            # Only the response's previous steering command comes from the recording.
            state = self._seed_steering(state, releasing, self._frame.controls[releasing, 0])
        station = np.empty_like(self.station)
        for sid in np.unique(ids[live]):
            rows = np.flatnonzero(live & (ids == sid))
            station[rows] = self.routes[sid].advance_station(self.ego[rows], ego[rows], self.station[rows], DT)
        if self.profile:
            scored_at = perf_counter()
            self.timings["world"] += scored_at - start
        frame = self.bank.gather(ids, ticks)
        if np.any(warm):
            ego = np.where(warm[:, None], frame.ego, ego)
            station[warm] = frame.station[warm]
        outside = live & outside_recording(ego, frame.ego)
        elapsed = self.elapsed_ticks + live
        done = live & (outside | (elapsed >= self.episode_ticks))
        rows = np.flatnonzero(done)
        reason = np.where(outside, "out_of_recording", np.where(done, "horizon", ""))
        if self.profile:
            prepared_at = perf_counter()
        initial = self._initial(rows) if len(rows) else None
        if self.profile:
            score_start = perf_counter()
        terms = self.scorer.step(ids, ticks, self.ego, ego, self.station, station, self._frame, frame,
                                 active=live, details=details)
        events = self.scorer.last_events
        gaps = self.scorer.last_gap_m
        self.release_events = {}
        if len(releasing):
            release_frame = type(frame)(**{f.name: getattr(frame, f.name)[releasing] for f in fields(frame)})
            self.release_events, _ = self.scorer.reset(
                releasing, ids[releasing], ticks[releasing], ego[releasing], station[releasing], release_frame,
                details=details, recorded_history=True, new_episode=False)
            if self.release_events:
                events.update(self.release_events)
        if self.profile:
            self.timings["scoring"] += (prepared_at - scored_at) + (perf_counter() - score_start)
        result = StepResult(terms, done, reason, ids, ticks.copy(), ego.copy(), station.copy(), controls,
                            warm, events, gaps)
        self.ego, self.station, self.response_state = ego, station, state
        self.follower.carry, self.follower.steer = follower.carry, follower.steer
        self.ticks, self.elapsed_ticks, self._frame = ticks, elapsed, frame
        self.warmup_remaining -= warm
        if gaps is not None:
            self.nearest_gap_m[:] = gaps
        else:
            self.nearest_gap_m.fill(np.inf)
        if len(rows):
            self._install(rows, initial, details)
        return result

    def terminal_observation(self, result):
        """Pack the finished slots of a StepResult before their automatic resets."""
        rows = np.flatnonzero(result.done)
        return self.builder.pack(result.scenario_ids[rows], result.ticks[rows], result.ego[rows], result.station[rows])

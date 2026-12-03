"""Sharded NumPy replay. Only commands and occasional checkpoints travel over pipes."""
import os
import pickle
import subprocess
import sys
import traceback
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

from .. import scene
from ..replay import MapPack, ReplayEnv, Scenario, ScenarioBank, StepResult
from ..replay.env import _size
from ..replay.scoring import _DIAGNOSTIC, _SCORED
from . import reward
from .obstacles import obstacle_starts


_OBS = {k: (np.bool_ if dt == np.bool_ else np.float32, shape)
        for k, (shape, dt) in scene.ARRAYS.items()}
_TERMS = {k: (np.int32, ()) for k in (*_SCORED, *_DIAGNOSTIC)}
_TERMS.update(progress_m=(np.float64, ()), out_of_recording=(bool, ()))
_RESULT = dict(done=(bool, ()), reason=("U16", ()), scenario_ids=(np.intp, ()), ticks=(np.intp, ()),
               ego=(np.float64, (5,)), station=(np.float64, ()), controls=(np.float64, (3,)),
               warmup=(bool, ()))
_LAYOUT = {"paths": (np.float64, (scene.FUTURE_STEPS, 2)), "selected": (np.intp, ()),
           "pairs": (np.intp, (2,)), "scenario_ids": (np.intp, ()), "warmup_remaining": (np.intp, ()),
           "focus_starts": (np.int64, ()), "gap": (np.float64, ())}
for _prefix, _fields in (("obs", _OBS), ("terminal", _OBS), ("result", _RESULT), ("term", _TERMS)):
    _LAYOUT.update({f"{_prefix}/{k}": v for k, v in _fields.items()})


class _Arena:
    """One shared allocation per environment, field-major so full-batch inputs are contiguous."""

    def __init__(self, size, *, name=None, rows=slice(None)):
        offsets = {}
        end = 0
        for key, (dt, shape) in _LAYOUT.items():
            offset = (end + 63) & ~63
            offsets[key] = offset
            end = offset + size * np.dtype(dt).itemsize * int(np.prod(shape))
        self.owner = name is None
        if self.owner:
            self.memory = SharedMemory(create=True, size=end)
        elif os.name != "nt" and sys.version_info >= (3, 13):
            self.memory = SharedMemory(name, track=False)
        else:
            self.memory = SharedMemory(name)
            if os.name != "nt":
                # Independently spawned interpreters have separate resource trackers.
                # Before Python 3.13, opt out explicitly so only the owner unlinks.
                from multiprocessing import resource_tracker
                resource_tracker.unregister(self.memory._name, "shared_memory")
        self.arrays = {
            key: np.ndarray((size, *shape), dt, buffer=self.memory.buf, offset=offsets[key])[rows]
            for key, (dt, shape) in _LAYOUT.items()
        }

    def close(self):
        self.arrays.clear()
        self.memory.close()
        if self.owner:
            self.memory.unlink()


def _send(stream, value):
    pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


class _Shard:
    def __init__(self, name, size, first, stop, paths, map_path, seed, eager, options, maps):
        bank = ScenarioBank(Scenario.load(path) for path in paths)
        if map_path not in maps:
            maps[map_path] = MapPack.load(map_path)
        self.env = ReplayEnv(bank, maps[map_path], stop - first, seed=seed, **options)
        self.arena = _Arena(size, name=name, rows=slice(first, stop))
        self.a = self.arena.arrays
        self.eager = eager
        self.publish_state()
        if eager and self.env.sampler is not None:
            self.write_obs(self.env.observe())

    def publish_state(self):
        env = self.env
        self.a["scenario_ids"][:] = env.scenario_ids
        self.a["warmup_remaining"][:] = env.warmup_remaining
        self.a["focus_starts"][0] = getattr(env.sampler, "focus_starts", 0)

    def write_obs(self, obs, rows=slice(None), prefix="obs"):
        for key, array in obs.items():
            self.a[f"{prefix}/{key}"][rows] = array

    def handle(self, op, arg):
        a, env = self.a, self.env
        if op in ("step", "step_collection"):
            result = env.step(a["paths"], details=arg)
            for key in _RESULT:
                a["result/" + key][:] = getattr(result, key)
            for key, array in result.terms.items():
                a["term/" + key][:] = array
            if result.nearest_gap_m is not None:
                a["gap"][:] = result.nearest_gap_m
            if op == "step_collection":
                # Replay already sampled horizon/coverage autoresets inside step.
                # Sample the remaining PPO boundaries in the same per-shard order.
                reset = np.flatnonzero(reward.fatal_events(result.terms) & ~result.warmup & ~result.done)
                if len(reset):
                    env.reset(slots=reset, observe=False)
            self.publish_state()
            if self.eager:
                self.write_obs(env.observe())
            return result.events or None
        if op == "terminal":
            rows = np.flatnonzero(a["result/done"])
            obs = env.builder.pack(*(a["result/" + k][rows] for k in ("scenario_ids", "ticks", "ego", "station")))
            self.write_obs(obs, rows, "terminal")
        elif op == "observe":
            rows = None if arg < 0 else a["selected"][:arg]
            self.write_obs(env.observe() if rows is None else env.observe(slots=rows),
                           slice(None) if rows is None else rows)
        elif op == "reset":
            count, pairs, sampler, observe = arg
            rows = None if count < 0 else a["selected"][:count]
            if count != 0:
                indices = a["pairs"][:env.batch_size if rows is None else count] if pairs else None
                obs = env.reset(indices, slots=rows, sampler=sampler, observe=observe)
                if observe:
                    self.write_obs(obs, slice(None) if rows is None else rows)
            elif sampler is not None:
                # A sampler replacement applies to all subsequent autoresets.
                env.sampler = sampler
            self.publish_state()
        elif op == "snapshot":
            return env.snapshot()
        elif op == "obstacle_starts":
            return obstacle_starts(env.bank, arg, env.episode_ticks)
        elif op == "restore":
            env.restore(arg)
            self.publish_state()
        else:
            raise ValueError(f"unknown replay worker command {op!r}")


def _worker():
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # Keep the binary control channel separate from ordinary prints.
    views, maps = {}, {}
    try:
        while True:
            try:
                index, op, arg = pickle.load(incoming)
            except EOFError:
                break
            if op == "create":
                views[index] = _Shard(*arg, maps)
                reply = None
            elif op == "drop":
                views.pop(index).arena.close()
                reply = None
            else:
                reply = views[index].handle(op, arg)
            _send(outgoing, (True, reply))
    except BaseException as exc:
        try:
            _send(outgoing, (False, (type(exc).__name__, str(exc), traceback.format_exc())))
        except (BrokenPipeError, OSError):
            pass
    finally:
        for view in views.values():
            view.arena.close()


class _Group:
    def __init__(self, workers):
        self.processes, self.views = [], {}
        self.next_id = 0
        self.closed = False
        child_env = os.environ.copy()
        executable = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # A Windows venv python.exe is a launcher. Own the actual interpreter
            # handle so kill()/wait() also contain a failed or interrupted worker.
            child_env["__PYVENV_LAUNCHER__"] = executable
            executable = sys._base_executable
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            child_env[name] = "1"
        try:
            for _ in range(workers):
                proc = subprocess.Popen([executable, "-m", "ado.brain.rl.workers"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, env=child_env,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise

    def request(self, index, op, requests):
        if self.closed:
            raise RuntimeError("replay worker group is closed")
        try:
            for worker, arg in requests.items():
                _send(self.processes[worker].stdin, (index, op, arg))
            replies = {}
            for worker in requests:
                ok, reply = pickle.load(self.processes[worker].stdout)
                if not ok:
                    kind, message, trace = reply
                    error = ValueError if kind == "ValueError" else RuntimeError
                    raise error(f"replay worker {worker} {op}: {kind}: {message}\n{trace}")
                replies[worker] = reply
            return replies
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.close()
            raise RuntimeError(f"replay worker disconnected during {op}") from exc
        except BaseException:
            # A sibling may already have applied the command. Stop the entire group.
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for proc in self.processes:
                for stream in (proc.stdin, proc.stdout):
                    try:
                        stream.close()
                    except OSError:
                        pass
            for proc in self.processes:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            for view in self.views.values():
                view._arena.close()
            self.views.clear()


class WorkerReplayEnv:
    """One synchronous ReplayEnv interface over contiguous, independently seeded shards.

    Step pre-packs the next observations in each worker by default. Public observation
    and transition arrays are detached from the transport, including terminal endpoints.
    An additional view runs on the same children and keeps its own bank and live state.
    """

    def __init__(self, scenario_paths, map_path, batch_size, *, workers, seed=0, sampler=None,
                 eager_observe=True, **env_options):
        size, workers = _size(batch_size, "batch_size"), _size(workers, "workers")
        if workers > size:
            raise ValueError("workers cannot exceed batch_size")
        self._group = _Group(workers)
        self._owner = True
        try:
            self._init_view(scenario_paths, map_path, size, workers, seed, sampler, eager_observe, env_options)
        except BaseException:
            self._group.close()
            raise

    def _init_view(self, paths, map_path, size, workers, seed, sampler, eager, options):
        self.batch_size = size
        self.workers = workers
        self._eager = bool(eager)
        self.details = bool(options.get("details", False))
        self._slots = np.arange(size)
        self._ready = np.full(size, self._eager and sampler is not None)
        parts = np.array_split(self._slots, workers)
        self._cuts = [(int(p[0]), int(p[-1]) + 1) for p in parts]
        self._index = self._group.next_id
        self._group.next_id += 1
        paths = tuple(str(Path(p).resolve()) for p in paths)
        map_path = str(Path(map_path).resolve())
        seeds = np.random.SeedSequence(seed).spawn(workers)
        self._arena = _Arena(size)
        self._group.views[self._index] = self
        self._a = self._arena.arrays
        self._request("create", {i: (self._arena.memory.name, size, first, stop, paths, map_path,
                                     seeds[i], self._eager, dict(options, sampler=sampler))
                                 for i, (first, stop) in enumerate(self._cuts)})

    def add_env(self, scenario_paths, map_path, batch_size, *, seed=0, sampler=None,
                eager_observe=True, **env_options):
        """Create an independent view sharing these workers and their loaded map."""
        self._check_open()
        size = _size(batch_size, "batch_size")
        view = object.__new__(type(self))
        view._group, view._owner = self._group, False
        view._init_view(scenario_paths, map_path, size, min(size, len(self._group.processes)),
                        seed, sampler, eager_observe, env_options)
        return view

    def _check_open(self):
        if self._index not in self._group.views:
            raise RuntimeError("replay worker environment is closed")

    def _request(self, op, requests):
        self._check_open()
        return self._group.request(self._index, op, requests)

    def _all(self, op, arg=None):
        return self._request(op, dict.fromkeys(range(self.workers), arg))

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._owner:
            self._group.close()
        elif self._index in self._group.views:
            self._all("drop")
            self._group.views.pop(self._index)
            self._arena.close()

    @property
    def scenario_ids(self):
        self._check_open()
        return self._a["scenario_ids"].copy()

    @property
    def warmup_remaining(self):
        self._check_open()
        return self._a["warmup_remaining"].copy()

    @property
    def focus_starts(self):
        self._check_open()
        return sum(int(self._a["focus_starts"][first]) for first, _ in self._cuts)

    def _rows(self, slots):
        if slots is None:
            return self._slots
        rows = np.atleast_1d(slots)
        if rows.dtype == bool and rows.shape == self._slots.shape:
            return np.flatnonzero(rows)
        if not rows.size and rows.ndim == 1:
            return rows.astype(np.intp)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows >= self.batch_size)
                or np.any(rows < 0) or len(np.unique(rows)) != len(rows)):
            raise ValueError("slots must contain distinct, in-range integer slot indices")
        return rows.astype(np.intp, copy=False)

    def _select(self, rows, pairs=None):
        """Write row selections and reset pairs into each shard; -1 denotes its whole slice."""
        counts = {}
        full = rows is self._slots
        for i, (first, stop) in enumerate(self._cuts):
            if full:
                counts[i] = -1
                if pairs is not None:
                    self._a["pairs"][first:stop] = pairs[first:stop]
                continue
            positions = np.flatnonzero((rows >= first) & (rows < stop))
            if len(positions):
                target = slice(first, first + len(positions))
                self._a["selected"][target] = rows[positions] - first
                if pairs is not None:
                    self._a["pairs"][target] = pairs[positions]
                counts[i] = len(positions)
        return counts

    def _read_obs(self, rows, prefix="obs"):
        if rows is self._slots:
            return {k: self._a[f"{prefix}/{k}"].copy() for k in _OBS}
        return {k: self._a[f"{prefix}/{k}"][rows] for k in _OBS}

    def observe(self, *, slots=None):
        self._check_open()
        rows = self._rows(slots)
        if np.any(self._a["scenario_ids"][rows] < 0):
            raise RuntimeError("reset selected slots before observing")
        ready = self._ready[rows]
        if not ready.all():
            needed = rows if not ready.any() else rows[~ready]
            self._request("observe", self._select(needed))
            self._ready[needed] = True
        return self._read_obs(rows)

    def reset(self, indices=None, *, slots=None, sampler=None, observe=True):
        self._check_open()
        if isinstance(indices, str) or callable(indices):
            if sampler is not None:
                raise ValueError("supply one sampler")
            sampler, indices = indices, None
        if indices is not None and sampler is not None:
            raise ValueError("choose explicit start indices or a sampler")
        rows = self._rows(slots)
        pairs = None if indices is None else np.asarray(indices)
        if len(rows) == 0:
            if pairs is not None and pairs.size:
                raise ValueError("empty slots require empty start pairs")
            return self._read_obs(rows) if observe else None
        if pairs is not None:
            if len(rows) == 1 and pairs.shape == (2,):
                pairs = pairs[None]
            if pairs.shape != (len(rows), 2) or pairs.dtype.kind not in "iu":
                raise ValueError(f"expected {len(rows)} integer (scenario index, start tick) pairs")
        counts = self._select(rows, pairs)
        targets = range(self.workers) if sampler is not None else counts
        self._request("reset", {i: (counts.get(i, 0), pairs is not None, sampler, observe) for i in targets})
        self._ready[rows] = observe
        return self._read_obs(rows) if observe else None

    def step(self, paths, *, details=None):
        return self._step(paths, details, "step")

    def step_collection(self, paths):
        """Return pre-reset endpoints and install the trainer's fatal episode resets."""
        return self._step(paths, self.details, "step_collection")

    def _step(self, paths, details, command):
        self._check_open()
        target = self._a["paths"]
        paths = np.asarray(paths)
        if paths.shape != target.shape:
            raise ValueError(f"expected paths of shape {target.shape}")
        if np.any(self._a["scenario_ids"] < 0):
            raise RuntimeError("reset all slots before stepping the batch")
        target[:] = paths
        detailed = self.details if details is None else bool(details)
        replies = self._all(command, detailed)
        self._ready.fill(self._eager)
        events = {self._cuts[i][0] + row: events for i, reply in replies.items() if reply
                  for row, events in reply.items()}
        return StepResult(terms={k: self._a["term/" + k].copy() for k in _TERMS},
                          **{k: self._a["result/" + k].copy() for k in _RESULT}, events=events,
                          nearest_gap_m=self._a["gap"].copy() if detailed else None)

    def terminal_observation(self, result):
        self._check_open()
        rows = np.flatnonzero(result.done)
        if len(rows):
            for key in ("done", "scenario_ids", "ticks", "ego", "station"):
                self._a["result/" + key][:] = getattr(result, key)
            self._request("terminal", {i: None for i, (first, stop) in enumerate(self._cuts)
                                       if result.done[first:stop].any()})
        return self._read_obs(rows, "terminal")

    def snapshot(self):
        states = self._all("snapshot")
        return dict(version="worker-replay-1", batch_size=self.batch_size, workers=self.workers,
                    shards=[states[i] for i in range(self.workers)])

    def obstacle_starts(self, pairs):
        # Each shard has the same bank. Read metadata once for the requested releases.
        return self._request("obstacle_starts", {0: pairs})[0]

    def restore(self, state):
        if (not isinstance(state, dict) or state.get("version") != "worker-replay-1"
                or state.get("batch_size") != self.batch_size or state.get("workers") != self.workers
                or not isinstance(state.get("shards"), list) or len(state["shards"]) != self.workers):
            raise ValueError("worker replay snapshot layout differs from this environment")
        self._request("restore", dict(enumerate(state["shards"])))
        self._ready.fill(False)


if __name__ == "__main__":
    _worker()

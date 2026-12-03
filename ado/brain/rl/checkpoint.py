"""Bounded checkpoint rotation and restart state for synchronous replay."""

import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch


def _pack(value):
    """Convert NumPy state (including nested dictionary keys) to weights-only data."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("object arrays cannot be checkpointed")
        return {"array_bytes": value.tobytes(), "dtype": value.dtype.str, "shape": value.shape}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {_pack(k): _pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_pack(v) for v in value)
    return value


def _unpack(value):
    if isinstance(value, dict):
        if value.keys() == {"array_bytes", "dtype", "shape"}:
            return np.frombuffer(value["array_bytes"], dtype=value["dtype"]).reshape(value["shape"]).copy()
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_unpack(v) for v in value)
    return value


_SCORER_FIELDS = ("slow", "history", "tracks", "next_key", "has_anonymous", "recorded_approaches")


def _setup(env):
    return (env.batch_size, env.episode_ticks, env.split, env.pass_v2)


def replay_state(env):
    """Snapshot mutable state. Recorded frames and spatial indexes come from the reopened bank."""
    arrays = {k: v for k, v in vars(env).items() if isinstance(v, np.ndarray) and k != "_slots"}
    arrays["response_state"] = env.response_state
    return _pack(dict(setup=_setup(env), arrays=arrays, timings=env.timings,
                      follower={k: v for k, v in vars(env.follower).items() if isinstance(v, np.ndarray)},
                      scorer={k: getattr(env.scorer, k) for k in _SCORER_FIELDS},
                      rng=env.rng.bit_generator.state))


def restore_replay(env, state):
    """Restore onto an environment constructed with the same bank, response and sampler."""
    state = _unpack(state)
    if state["setup"] != _setup(env):
        raise ValueError("checkpoint replay batch, horizon, split or lane mode differs")
    ids, ticks = state["arrays"]["scenario_ids"], state["arrays"]["ticks"]
    live = ids >= 0
    # Uninitialized slots cannot be observed or stepped until explicitly reset.
    frame = env.bank.gather(np.where(live, ids, 0), np.where(live, ticks, 0)) if live.any() else None
    for name, value in state["arrays"].items():
        current = getattr(env, name, None)
        if current is not None and not isinstance(current, np.ndarray):
            raise ValueError(f"checkpoint replay field {name!r} is not a live array")
        if value is not None and (not isinstance(value, np.ndarray) or len(value) != env.batch_size):
            raise ValueError(f"checkpoint replay field {name!r} must have one row per slot")
        setattr(env, name, value)
    for name, value in state["follower"].items():
        setattr(env.follower, name, value)
    for name in _SCORER_FIELDS:
        setattr(env.scorer, name, state["scorer"][name])
    env.timings = state["timings"]
    env.rng.bit_generator.state = state["rng"]
    env._frame = frame


def capture_rng(device):
    device = torch.device(device)
    return {"python": random.getstate(), "numpy": _pack(np.random.get_state()), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    device = torch.device(device)
    if (device.type == "cuda") != (state["cuda"] is not None):
        raise ValueError("checkpoint random generator device type differs")
    random.setstate(state["python"])
    np.random.set_state(_unpack(state["numpy"]))
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def _stage(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / ".checkpoint.tmp"
    # A crashed best promotion can leave a hard link here. Never open it for truncation.
    path.unlink(missing_ok=True)
    return path


def _write(path, payload):
    stage = _stage(path.parent)
    try:
        with stage.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)
    return path


def save_start(out, payload):
    path = Path(out) / "start.pt"
    if path.exists():
        raise FileExistsError(path)
    return _write(path, payload)


def save_last(out, payload):
    """Retain three generations. During rotation the newest committed body is always discoverable."""
    out = Path(out)
    last, older, oldest = (out / name for name in ("last.pt", "last-1.pt", "last-2.pt"))
    if last.exists():
        if older.exists():
            os.replace(older, oldest)
        os.replace(last, older)
    # If the last rotation stopped after moving last to older, both backups are already in place.
    return _write(last, payload)


def update_best(out, source_path):
    """Publish an existing retained checkpoint. The committed source permits interrupted copies to retry."""
    out, source = Path(out), Path(source_path)
    best = out / "best.pt"
    if best.exists() and best.samefile(source):
        return best
    stage = _stage(out)
    try:
        try:
            os.link(source, stage)
        except OSError:
            # The source is already committed. Free the superseded best before copying to stay within five bodies.
            with source.open("rb") as origin:
                best.unlink(missing_ok=True)
                with stage.open("xb") as dest:
                    shutil.copyfileobj(origin, dest, length=1024 * 1024)
                    dest.flush()
                    os.fsync(dest.fileno())
        os.replace(stage, best)
    finally:
        stage.unlink(missing_ok=True)
    return best


def latest(out):
    for name in ("last.pt", "last-1.pt", "last-2.pt", "start.pt"):
        path = Path(out) / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"no committed replay checkpoint in {out}")

"""Bounded checkpoint rotation and restart state for synchronous replay."""

import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch


# Protocol 2 encodes b"" through GLOBAL bytes, which weights-only loading rejects.
_EMPTY_BYTES = "__ado_checkpoint_empty_bytes_v1__"


def _escaped_tuple(value):
    return bool(value) and isinstance(value[0], str) and value[0] == _EMPTY_BYTES


def _pack(value):
    """Convert NumPy state (including nested dictionary keys) to weights-only data."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("object arrays cannot be checkpointed")
        return {"array_bytes": value.tobytes() or None, "dtype": value.dtype.str, "shape": value.shape}
    if isinstance(value, np.generic):
        return _pack(value.item())
    if isinstance(value, bytes) and not value:
        return (_EMPTY_BYTES,)
    if isinstance(value, dict):
        return {_pack(k): _pack(v) for k, v in value.items()}
    if isinstance(value, tuple):
        items = tuple(_pack(v) for v in value)
        return (_EMPTY_BYTES, items) if _escaped_tuple(items) else items
    if isinstance(value, list):
        return [_pack(v) for v in value]
    return value


def _unpack(value):
    if isinstance(value, dict):
        if value.keys() == {"array_bytes", "dtype", "shape"}:
            return np.frombuffer(value["array_bytes"] or b"", dtype=value["dtype"]).reshape(value["shape"]).copy()
        return {_unpack(k): _unpack(v) for k, v in value.items()}
    if isinstance(value, tuple) and _escaped_tuple(value):
        if len(value) == 1:
            return b""
        if len(value) == 2 and isinstance(value[1], tuple):
            return tuple(_unpack(v) for v in value[1])
    if isinstance(value, (tuple, list)):
        return type(value)(_unpack(v) for v in value)
    return value


def replay_state(env):
    """Encode the public replay snapshot for a weights-only trainer checkpoint."""
    return _pack(env.snapshot())


def restore_replay(env, state):
    """Restore the public replay snapshot from a weights-only trainer checkpoint."""
    env.restore(_unpack(state))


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

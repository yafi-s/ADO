"""Resolve fixed evaluation starts and sampling pools inside the replay training split."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from ..replay import Scenario, ScenarioBank
from ..replay.data import seed_split
from ..train import inputs_at, load


def seed_range(value):
    """Inclusive N or FIRST:LAST, with an optional upper bound."""
    first, sep, last = value.partition(":")
    lo = int(first)
    hi = int(last) if last else (None if sep else lo)
    if seed_split(lo) != "train" or (hi is not None and hi < lo):
        raise ValueError("seed range must be inside the replay training split (13 and above)")
    return lo, hi


def _within(seed, bounds):
    return bounds is None or (bounds[0] <= seed and (bounds[1] is None or seed <= bounds[1]))


def archive_id(path):
    """Fingerprint the NPZ member directory without reading the large arrays again."""
    with ZipFile(path) as archive:
        entries = sorted((entry.filename, entry.file_size, entry.CRC) for entry in archive.infolist())
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Pools:
    training: ScenarioBank
    evaluation: ScenarioBank
    pairs: np.ndarray
    manifest: dict


def load_pools(folder, map_path, starts_path, train_seeds=None, eval_seeds=None):
    folder, map_path = Path(folder), Path(map_path).resolve()
    paths = sorted((p for p in folder.rglob("*.npz") if p.resolve() != map_path),
                   key=lambda p: p.relative_to(folder).as_posix())
    if not paths:
        raise ValueError(f"no scenario archives in {folder}")
    names = [p.relative_to(folder).as_posix() for p in paths]
    indices = {name: i for i, name in enumerate(names)}
    seeds = []
    for path in paths:
        # Read only the small metadata entry before deciding which archives to unpack.
        with np.load(path, allow_pickle=False) as archive:
            if "meta" not in archive:
                raise ValueError(f"{path} has no scenario metadata")
            seed = json.loads(archive["meta"].item())["seed"]
            seed_split(seed)
            seeds.append(seed)
    fixed = json.loads(Path(starts_path).read_text(encoding="utf-8-sig"))
    if not isinstance(fixed, list) or not fixed:
        raise ValueError("eval-starts must be a nonempty JSON list")
    pairs = []
    for entry in fixed:
        if not isinstance(entry, dict) or not {"scenario", "tick"} <= entry.keys():
            raise ValueError("each eval start needs scenario and tick")
        sid, tick = entry["scenario"], entry["tick"]
        if isinstance(sid, str):
            sid = indices.get(sid.replace("\\", "/"))
        if type(sid) is not int or not 0 <= sid < len(paths) or type(tick) is not int or tick < 0:
            raise ValueError(f"unknown scenario or invalid tick in eval start {entry!r}")
        if seed_split(seeds[sid]) != "train" or not _within(seeds[sid], eval_seeds):
            raise ValueError(f"eval start {entry!r} is outside the selected training-split seeds")
        pairs.append((sid, tick))

    eval_ids = sorted({sid for sid, _ in pairs})
    held_seeds = {seeds[i] for i in eval_ids}
    if eval_seeds is not None:
        held_seeds.update(s for s in seeds if _within(s, eval_seeds))
    train_ids = [i for i, seed in enumerate(seeds) if seed_split(seed) == "train"
                 and _within(seed, train_seeds) and seed not in held_seeds]
    if not train_ids:
        raise ValueError("no training scenarios remain after selecting evaluation seeds")
    selected = sorted(set(train_ids) | set(eval_ids))
    loaded = {i: Scenario.load(paths[i]) for i in selected}
    if len({s.meta["map"] for s in loaded.values()}) != 1:
        raise ValueError("training and fixed evaluation starts must use the same town")
    eval_index = {sid: i for i, sid in enumerate(eval_ids)}
    manifest = dict(files={names[i]: archive_id(paths[i]) for i in selected},
                    training=[names[i] for i in train_ids], fixed=[[names[i], tick] for i, tick in pairs],
                    training_seeds=sorted({seeds[i] for i in train_ids}),
                    evaluation_seeds=sorted({seeds[i] for i in eval_ids}))
    return Pools(ScenarioBank(loaded[i] for i in train_ids), ScenarioBank(loaded[i] for i in eval_ids),
                 np.array([(eval_index[i], tick) for i, tick in pairs], dtype=np.intp), manifest)


class SupervisedBatches:
    """Uniform logged rows with replacement, using the checkpointed CPU generator."""

    def __init__(self, folder, batch_size):
        arrays = load(folder, "train")
        self.data = {key: torch.from_numpy(array) for key, array in arrays.items()}
        self.size = len(self.data["future"])
        if not self.size or any(len(value) != self.size for value in self.data.values()):
            raise ValueError("supervised arrays must have equal, nonzero row counts")
        self.batch_size = batch_size

    def __iter__(self):
        return self

    def __next__(self):
        rows = torch.randint(self.size, (self.batch_size,))
        return inputs_at(self.data, rows), self.data["future"][rows]

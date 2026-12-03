"""Resolve scenario selections and start lists inside the replay training split."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..replay import Scenario, ScenarioBank
from ..replay.data import seed_split
from .focus import FocusedStartSampler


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


@dataclass
class PoolSelection:
    """Archive paths and bank-local starts, without resident scenario arrays."""

    training_paths: tuple[Path, ...]
    evaluation_paths: tuple[Path, ...]
    pairs: np.ndarray
    manifest: dict
    _names: tuple[str, ...]
    _seeds: tuple[int, ...]
    _held_seeds: frozenset[int]
    _train_ids: tuple[int, ...]

    def load_training(self):
        return ScenarioBank(Scenario.load(path) for path in self.training_paths)

    def load_evaluation(self):
        return ScenarioBank(Scenario.load(path) for path in self.evaluation_paths)

    def load_focus(self, path, probability, *, episode_ticks, warmup_ticks, training=None):
        """Validate all requested occurrences before constructing the replay environment.

        Supply an already loaded training bank from this selection to reuse its
        arrays. Streaming validation otherwise retains only one capture at a time.
        """
        raw, requested = _read_starts(path, self._names, "focus-starts")
        train_index = {sid: index for index, sid in enumerate(self._train_ids)}
        ticks_by_sid = {}
        for sid, tick in requested:
            name, seed = self._names[sid], self._seeds[sid]
            if seed in self._held_seeds:
                raise ValueError(f"focus-starts {path}: {name} at tick {tick} uses withheld evaluation seed {seed}")
            if sid not in train_index:
                raise ValueError(f"focus-starts {path}: {name} at tick {tick} is outside the selected training pool")
            ticks_by_sid.setdefault(sid, []).append(tick)

        sampler = FocusedStartSampler([(train_index[sid], tick) for sid, tick in requested], probability,
                                      content_sha256=hashlib.sha256(raw).hexdigest())
        for sid, ticks in ticks_by_sid.items():
            index = train_index[sid]
            try:
                scenario = Scenario.load(self.training_paths[index]) if training is None else training.scenarios[index]
                legal = scenario.valid_starts(episode_ticks, warmup_ticks)
            except (OSError, ValueError) as error:
                raise ValueError(f"focus-starts {path}: {self._names[sid]} at tick {ticks[0]}: {error}") from error
            del scenario  # Release the streamed capture before opening the next one.
            for tick in ticks:
                offset = legal.searchsorted(tick)
                if offset == len(legal) or legal[offset] != tick:
                    raise ValueError(f"focus-starts {path}: {self._names[sid]} at tick {tick} is not a legal start "
                                     f"for {warmup_ticks} warm-up ticks and {episode_ticks} episode ticks")
        return sampler


def _read_starts(path, names, label):
    try:
        raw = Path(path).read_bytes()
        entries = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{label} {path}: {error}") from error
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label} {path} must be a nonempty JSON list")
    indices = {name: i for i, name in enumerate(names)}
    pairs = []
    for entry in entries:
        if not isinstance(entry, dict) or not {"scenario", "tick"} <= entry.keys():
            raise ValueError(f"{label} {path}: each start needs scenario and tick, got {entry!r}")
        sid, tick = entry["scenario"], entry["tick"]
        if isinstance(sid, str):
            sid = indices.get(sid.replace("\\", "/"))
        if type(sid) is not int or not 0 <= sid < len(names):
            raise ValueError(f"{label} {path}: unknown scenario {entry['scenario']!r} at tick {tick!r}")
        if type(tick) is not int or not 0 <= tick <= np.iinfo(np.intp).max:
            raise ValueError(f"{label} {path}: invalid tick {tick!r} for {names[sid]}")
        pairs.append((sid, tick))
    return raw, pairs


def scenario_paths(folder, map_path):
    """Index archive paths by sorted bank-relative name, excluding the map."""
    folder, map_path = Path(folder), Path(map_path).resolve()
    return tuple(sorted((p for p in folder.rglob("*.npz") if p.resolve() != map_path),
                        key=lambda p: p.relative_to(folder).as_posix()))


def fixed_evaluation_files(folder, map_path, starts_path):
    """Resolve fixed starts against the whole bank, returning only the needed archives."""
    folder = Path(folder)
    paths = scenario_paths(folder, map_path)
    names = tuple(p.relative_to(folder).as_posix() for p in paths)
    _, pairs = _read_starts(starts_path, names, "eval-starts")
    used = sorted({sid for sid, _ in pairs})
    local = {sid: index for index, sid in enumerate(used)}
    return (tuple(paths[sid] for sid in used), tuple(names[sid] for sid in used),
            np.array([(local[sid], tick) for sid, tick in pairs], dtype=np.intp))


def load_selection(folder, map_path, starts_path=None, train_seeds=None, eval_seeds=None):
    folder = Path(folder)
    paths = scenario_paths(folder, map_path)
    if not paths:
        raise ValueError(f"no scenario archives in {folder}")
    names = tuple(p.relative_to(folder).as_posix() for p in paths)
    seeds, towns = [], []
    for path in paths:
        # Read only the small metadata entry before deciding which archives to unpack.
        with np.load(path, allow_pickle=False) as archive:
            if "meta" not in archive:
                raise ValueError(f"{path} has no scenario metadata")
            meta = json.loads(archive["meta"].item())
            seed = meta["seed"]
            seed_split(seed)
            seeds.append(seed)
            towns.append(meta.get("map"))
    pairs = [] if starts_path is None else _read_starts(starts_path, names, "eval-starts")[1]
    for sid, tick in pairs:
        if seed_split(seeds[sid]) != "train" or not _within(seeds[sid], eval_seeds):
            raise ValueError(f"eval start {names[sid]} at tick {tick} is outside the selected training-split seeds")

    eval_ids = sorted({sid for sid, _ in pairs})
    held_seeds = {seeds[i] for i in eval_ids}
    if eval_seeds is not None:
        held_seeds.update(s for s in seeds if _within(s, eval_seeds))
    train_ids = tuple(i for i, seed in enumerate(seeds) if seed_split(seed) == "train"
                      and _within(seed, train_seeds) and seed not in held_seeds)
    if not train_ids:
        raise ValueError("no training scenarios remain after selecting evaluation seeds")
    selected = sorted(set(train_ids) | set(eval_ids))
    for i in selected:
        if not isinstance(towns[i], str) or not towns[i]:
            raise ValueError(f"{paths[i]}: meta.map must be a nonempty string")
    if len({towns[i] for i in selected}) != 1:
        raise ValueError("training and fixed evaluation starts must use the same town")
    eval_index = {sid: i for i, sid in enumerate(eval_ids)}
    manifest = dict(files={names[i]: archive_id(paths[i]) for i in selected},
                    training=[names[i] for i in train_ids], fixed=[[names[i], tick] for i, tick in pairs],
                    training_seeds=sorted({seeds[i] for i in train_ids}),
                    evaluation_seeds=sorted({seeds[i] for i in eval_ids}))
    return PoolSelection(tuple(paths[i] for i in train_ids), tuple(paths[i] for i in eval_ids),
                         np.array([(eval_index[i], tick) for i, tick in pairs], dtype=np.intp).reshape(-1, 2), manifest,
                         names, tuple(seeds), frozenset(held_seeds), train_ids)


def load_pools(folder, map_path, starts_path, train_seeds=None, eval_seeds=None):
    selection = load_selection(folder, map_path, starts_path, train_seeds, eval_seeds)
    return Pools(selection.load_training(), selection.load_evaluation(), selection.pairs, selection.manifest)


class SupervisedBatches:
    """Uniform logged rows with replacement, using the checkpointed CPU generator."""

    def __init__(self, folder, batch_size):
        import torch

        from ..train import load

        arrays = load(folder, "train")
        self.data = {key: torch.from_numpy(array) for key, array in arrays.items()}
        self.size = len(self.data["future"])
        if not self.size or any(len(value) != self.size for value in self.data.values()):
            raise ValueError("supervised arrays must have equal, nonzero row counts")
        self.batch_size = batch_size

    def __iter__(self):
        return self

    def __next__(self):
        import torch

        from ..train import inputs_at

        rows = torch.randint(self.size, (self.batch_size,))
        return inputs_at(self.data, rows), self.data["future"][rows]

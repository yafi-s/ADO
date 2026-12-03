"""Start a share of replay episodes from a prevalidated list of releases."""
import hashlib
import json

import numpy as np


class FocusedStartSampler:
    """Mix uniform legal starts with draws from an ordered, duplicate-aware list."""

    def __init__(self, pairs, probability, *, content_sha256):
        self._pairs = np.array(pairs, dtype=np.intp)
        if self._pairs.ndim != 2 or self._pairs.shape[1] != 2 or not len(self._pairs):
            raise ValueError("focus starts must contain at least one scenario and tick pair")
        self._pairs.setflags(write=False)
        self.probability = float(probability)
        if not 0. <= self.probability <= 1.:
            raise ValueError("focus probability must be between 0 and 1")
        self.entry_count = len(self._pairs)
        self.content_sha256 = content_sha256
        self._pairs_sha256 = hashlib.sha256(json.dumps(self._pairs.tolist()).encode()).hexdigest()
        self.focus_starts = 0

    def __call__(self, pool, count, rng):
        if self.probability == 0.:
            return pool.sample(count, rng)
        if self.probability == 1.:
            pairs = self._pairs[rng.integers(self.entry_count, size=count)]
            self.focus_starts += count
            return pairs

        focused = rng.random(count) < self.probability
        focused_count = int(focused.sum())
        pairs = np.empty((count, 2), dtype=np.intp)
        pairs[focused] = self._pairs[rng.integers(self.entry_count, size=focused_count)]
        pairs[~focused] = pool.sample(count - focused_count, rng)
        self.focus_starts += focused_count
        return pairs

    def snapshot_key(self):
        return dict(content_sha256=self.content_sha256, pairs_sha256=self._pairs_sha256,
                    probability=self.probability)

    def snapshot(self):
        return dict(config=self.snapshot_key(), focus_starts=self.focus_starts)

    def restore(self, state):
        if not isinstance(state, dict) or state.get("config") != self.snapshot_key():
            raise ValueError("focus sampler snapshot configuration differs")
        count = state.get("focus_starts")
        if type(count) is not int or count < 0:
            raise ValueError("focus sampler snapshot has an invalid count")
        self.focus_starts = count

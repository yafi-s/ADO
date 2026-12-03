"""Bounded CPU replay of labelled observations visited by the planner."""
from collections import Counter
from fractions import Fraction
from operator import index
from typing import NamedTuple

import numpy as np
import torch

from . import scene

DEFAULT_CAPACITY = 4096
_FIELDS = {
    **{name: (shape, np.bool_ if dtype == np.bool_ else np.float32)
       for name, (shape, dtype) in scene.ARRAYS.items()},
    "future": scene.FUTURE,
}


class _Label(NamedTuple):
    kind: str
    source: str
    cohort: str | None
    pre_contact: bool


def _label_counts(labels):
    pre_contact = sum(label.pre_contact for label in labels)
    return dict(
        pre_contact=pre_contact,
        ordinary_replay=len(labels) - pre_contact,
        by_kind=dict(Counter(label.kind for label in labels)),
        by_source=dict(Counter(label.source for label in labels)),
        by_cohort=dict(Counter(label.cohort for label in labels if label.cohort is not None)),
    )


class RolloutReplayBuffer:
    """Keep the newest labelled rows and draw uniformly from the resident rows.

    Float32 preserves the geometry used to certify close passes and stops.
    Boolean masks and contiguous arrays keep the payload under 23 MiB at the
    default capacity. Sampling uses a private RNG and runs in the trainer.
    """

    def __init__(self, capacity=DEFAULT_CAPACITY, *, seed=0):
        self.capacity = index(capacity)
        if self.capacity < 1:
            raise ValueError("rollout replay capacity must be positive")
        self._storage = {name: np.empty((self.capacity, *shape), dtype=dtype)
                         for name, (shape, dtype) in _FIELDS.items()}
        self._labels = []
        self._added = 0
        self._rng = np.random.default_rng(index(seed) % (2 ** 64))
        self._carry = Fraction(0)

    def __len__(self):
        return len(self._labels)

    def add(self, obs, future, *, kind, source, cohort=None, pre_contact=False):
        """Copy one observation and its target in the same ego frame."""
        label = _Label(kind, source, cohort, bool(pre_contact))
        values = {**obs, "future": future}
        row = {}
        for name, (shape, dtype) in _FIELDS.items():
            value = values[name]
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            if value.shape != shape:
                raise ValueError(f"rollout replay {name} must have shape {shape}, got {value.shape}")
            if dtype == np.bool_ and value.dtype != np.bool_:
                raise ValueError(f"rollout replay {name} must be boolean")
            value = value.astype(dtype, copy=False)
            if not np.isfinite(value).all():
                raise ValueError(f"rollout replay {name} must be finite")
            row[name] = value

        slot = self._added % self.capacity
        for name, value in row.items():
            self._storage[name][slot] = value
        if slot == len(self):
            self._labels.append(label)
        else:
            self._labels[slot] = label
        self._added += 1

    def summary(self):
        """Describe the resident rows and how many rows have entered replay."""
        return dict(size=len(self), capacity=self.capacity, added=self._added,
                    storage_bytes=sum(value.nbytes for value in self._storage.values()),
                    **_label_counts(self._labels))

    def mix(self, batch, share):
        """Replace uniformly chosen slots in a prepared batch, preserving the source batch.

        Carry fractional slot quotas across batches. An empty buffer leaves
        the ordinary rows in place and does not accumulate a replacement debt.
        Draw without replacement while there are enough resident rows, and
        with replacement when the requested quota exceeds the buffer size.
        """
        if not 0 <= share <= 1:
            raise ValueError("rollout replay share must be between 0 and 1")
        inputs, future, pass_rows, outcomes = batch
        rows = len(future)
        requested = 0
        if share:
            requested, self._carry = divmod(self._carry + rows * Fraction(str(share)), 1)
        replaced = requested if len(self) else 0
        labels = []

        if replaced:
            donors = self._rng.choice(len(self), replaced, replace=replaced > len(self))
            slots = torch.as_tensor(self._rng.choice(rows, replaced, replace=False),
                                    device=future.device, dtype=torch.long)
            labels = [self._labels[i] for i in donors]

            def copy_rows(name, target):
                values = torch.from_numpy(self._storage[name][donors]).to(
                    device=target.device, dtype=target.dtype, non_blocking=True)
                return target.clone().index_copy_(0, slots, values)

            inputs = {name: copy_rows(name, target) for name, target in inputs.items()}
            future = copy_rows("future", future)
            pass_rows = pass_rows.clone().index_fill_(0, slots, False)

        if share and outcomes is not None:
            rollout_replay = torch.zeros_like(pass_rows)
            rollout_pre_contact = torch.zeros_like(pass_rows)
            outcomes = dict(outcomes)
            if replaced:
                rollout_replay[slots] = True
                rollout_pre_contact[slots] = rollout_pre_contact.new_tensor([label.pre_contact for label in labels])
                for key, value in outcomes.items():
                    if torch.is_tensor(value) and value.ndim and len(value) == rows:
                        outcomes[key] = value.clone().index_fill_(0, slots, -1 if key == "stop_slot" else 0)
                counts = outcomes.get("recovery_counts")
                if counts and counts["selected"]:
                    # Requested, checked and eligible describe the recipe's candidate search.
                    outcomes["recovery_counts"] = dict(counts, selected=int(outcomes["recovery"].sum()))
            outcomes.update(rollout_replay=rollout_replay, rollout_pre_contact=rollout_pre_contact)

        return (inputs, future, pass_rows, outcomes), dict(
            batch_rows=rows, requested=requested, replaced=replaced, **_label_counts(labels))

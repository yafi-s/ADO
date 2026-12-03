"""Undiscounted per-tick driving reward at the replay endpoint."""
from dataclasses import dataclass, fields
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np


CONTACT_KINDS = ("vehicle", "cyclist", "pedestrian", "object")


def fatal_events(terms):
    """A covered contact or red crossing terminates an RL episode on this tick."""
    return ((terms["contacts"] > 0) | (terms["red_lights"] > 0)) & ~terms["out_of_recording"].astype(bool)


@dataclass(frozen=True)
class RewardConfig:
    discount: float
    episode_ticks: int
    progress_min_m: float
    progress_max_m: float
    progress_weight: float
    offroad: float
    oncoming: float
    vehicle_contact: float
    vehicle_contact_per_mps: float
    cyclist_contact: float
    cyclist_contact_per_mps: float
    pedestrian_contact: float
    pedestrian_contact_per_mps: float
    object_contact: float
    object_contact_per_mps: float
    red_light: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if not isinstance(self.episode_ticks, Integral) or self.episode_ticks < 1:
            raise ValueError("episode_ticks must be a positive integer")
        if not 0 <= self.discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        if self.progress_max_m < self.progress_min_m:
            raise ValueError("progress_max_m must be at least progress_min_m")

    @classmethod
    def load(cls, path=None):
        """Load the packaged defaults, optionally overriding fields from JSON."""
        config = json.loads(Path(__file__).with_name("reward.json").read_text(encoding="utf-8"))
        if path is not None:
            overrides = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(overrides, dict) or overrides.keys() - config.keys():
                raise ValueError("reward overrides must be an object containing known reward fields")
            config.update(overrides)
        return cls(**config)

    def parts(self, result, speed):
        """One signed reward contribution per slot and term, in reward units."""
        terms = result.terms
        progress = np.clip(terms["progress_m"], self.progress_min_m, self.progress_max_m)
        parts = dict(progress=self.progress_weight * progress, offroad=self.offroad * terms["offroad"],
                     oncoming=self.oncoming * terms["oncoming"], red_lights=self.red_light * terms["red_lights"])
        for kind in CONTACT_KINDS:
            base = getattr(self, f"{kind}_contact")
            slope = getattr(self, f"{kind}_contact_per_mps")
            key = f"{kind}_contacts"
            parts[key] = (base + slope * speed) * terms[key]
        return {key: np.where(terms["out_of_recording"], 0., value) for key, value in parts.items()}

    def score(self, result, speed):
        return sum(self.parts(result, speed).values())

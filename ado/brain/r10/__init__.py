"""R10-v2 geometric world-model planner and decision-time search (S-v2, 42M parameters).

Modules:
  model      R10v2Brain (scene transformer, kinematic anchor decoder, World-Model Judge, ScoreWeights)
  search     Deterministic 27-candidate Defensive Split-Decay Search and ONNX in-car wrappers
  losses     Safe-Aware WTA, footprint penalties, agent-future supervision, calibrated Judge & MultiPV losses
  practice   GPU-vectorized kinematic-safe synthetic practice engine
  data       Three-source (Waymo + CARLA + simulator rollout) packed dataset loader and augmentation
  muon       Muon + AdamW hybrid optimizer (5-step Newton-Schulz orthogonalization on 2D hidden matrices)
  fast_muon  Batched multi-tensor Muon optimizer variant
  train      Multi-source trainer with EMA, held-out evaluation, and atomic checkpoint/resume
  export     ONNX opset-17 exporter with parity verification (prior, judge, and search modes)
"""
from .model import PRESETS, R10v2Brain, R10v2Config, ScoreWeights, composite_score, preset
from .search import InCarJudge, InCarPrior, InCarSearch, expand_candidates

__all__ = [
    "InCarJudge",
    "InCarPrior",
    "InCarSearch",
    "PRESETS",
    "R10v2Brain",
    "R10v2Config",
    "ScoreWeights",
    "composite_score",
    "expand_candidates",
    "preset",
]

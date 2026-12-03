"""Main-process collection and accounting for on-policy training batches."""
from collections import Counter

import torch

from .planner_probes import torch_predictor
from .rollout_buffer import RolloutReplayBuffer
from .rollout_collection import RolloutCollector


class RolloutTraining:
    def __init__(self, args):
        self.share = args.rollout_rows
        self.period = args.rollout_every
        seed = args.seed % (2 ** 64)
        self.collector = RolloutCollector(seed, scenes=args.rollout_scenes, legacy_dynamics=args.legacy_rollout)
        self.buffer = RolloutReplayBuffer(args.rollout_buffer, seed=seed ^ 0xB00F)
        self.optimizer_steps = 0
        self.last_collection = None

    def begin_epoch(self):
        self.collections = []
        self.draw_counts = Counter()
        self.draw_groups = {key: Counter() for key in ("by_kind", "by_source", "by_cohort")}

    def prepare(self, batch, indices, model, average):
        # The ordinary sampler is the only source of recorded rows. Capture its
        # certified placements before replacing any of its slots with replay.
        self.collector.observe_training(batch[0], batch[3], row_ids=indices, future=batch[1])
        if self.optimizer_steps % self.period == 0 and self.last_collection != self.optimizer_steps:
            evaluated = model if average is None else average
            was_training = evaluated.training
            try:
                evaluated.eval()
                with torch.no_grad():
                    event = self.collector.collect(torch_predictor(evaluated), self.buffer)
            finally:
                evaluated.train(was_training)
            event.update(optimizer_step=self.optimizer_steps, weights="raw" if average is None else "ema")
            self.collections.append(event)
            self.last_collection = self.optimizer_steps
        return self.buffer.mix(batch, self.share)

    def record_update(self, draw):
        self.optimizer_steps += 1
        for key, count in draw.items():
            if key in self.draw_groups:
                self.draw_groups[key].update(count)
            else:
                self.draw_counts[key] += count

    def epoch_report(self):
        mix = dict(self.draw_counts, **{k: dict(v) for k, v in self.draw_groups.items()})
        return dict(collections=self.collections, buffer=self.buffer.summary(), mix=mix)

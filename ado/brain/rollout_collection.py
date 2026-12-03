"""Collect reached-state supervision using the current planner and the probe's follower."""
from collections import Counter, deque
from dataclasses import dataclass
import heapq
import math

import numpy as np
import torch

from . import pass_lanes, rollout_probe as probe, scene


@dataclass
class _Start:
    case: probe.Case
    identifier: str


def _training_case(sample, targets, row, stop):
    actors = sample["agents"]
    seen = sample["agent_mask"]
    if (not sample["lane_mask"].any() or not targets or not seen[list(targets)].all()
            or not all(np.isfinite(x).all() for x in sample.values())
            or sample["ego"][0] < 0 or (actors[seen, 6:8] <= 0).any()):
        return None
    facing = actors[seen, 2:4].astype(float)
    norm = np.linalg.norm(facing, axis=1, keepdims=True)
    if (norm < .8).any() or probe._axes_hit(actors[seen, :2], actors[seen, :2],
                                           np.array([1., 0.]), facing / norm, actors[seen, 6:8] / 2).any():
        return None
    try:
        road = probe.Road(np.vstack(([0., 0.], sample["route"])))
    except ValueError:
        return None
    boxes = actors[list(targets)]
    stationary_ego = sample["ego"][0] < .5
    if (boxes[:, 9] > .5).any():
        cohort = "walker"
    elif (boxes[:, 8:] == 0).all():
        if stationary_ego:
            cohort = "taper_from_rest"
        else:
            tangent = road.at(np.arange(3., 41.))[1]
            headings = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
            cohort = "cone_bend" if np.ptp(headings) > math.radians(15.) else "cone_straight"
    elif stop:
        cohort = "stopped_queue"
    elif stationary_ego:
        cohort = "stalled_from_rest"
    else:
        offset = road.project(boxes[:, :2])[1]
        cohort = "double_parked_van" if ((abs(offset) >= .8) & (boxes[:, 6] >= 5.)).any() else "stalled_moving"
    return probe.Case(cohort, sample, road, targets, source="train_augmented", row=row, sides=())


def _returned_home(ep):
    if not ep.clear or ep.case.cohort not in probe.PASSING:
        return False
    station, offset = ep.case.road.project(ep.position)
    tangent = ep.case.road.at(station)[1]
    heading = scene.wrap(ep.yaw - math.atan2(tangent[1], tangent[0]))
    return abs(offset) <= .35 and abs(heading) <= math.radians(8.)


def _certify_sides(passing, passes, paths):
    """Recheck map geometry and retain a proven opposing-lane pass when present."""
    if not passing:
        return
    packed = probe._batch_input([case.sample for _, case in passing])
    lanes = pass_lanes.find_lanes(packed, packed["route"][:, :scene.FUTURE_STEPS], fallback=True)
    for (i, case), usable, same in zip(passing, lanes.usable.numpy(), lanes.same_way.numpy(), strict=True):
        sides = {sign for sign, ok in zip((1, -1), usable & same) if ok}
        if passes[i] and paths is not None:
            offsets = case.road.project(paths[i])[1]
            excursion = offsets[np.argmax(abs(offsets))]
            side = 1 if excursion > 0. else -1
            if not np.isfinite(excursion) or abs(excursion) < .64 or not usable[0 if side == 1 else 1]:
                sides.clear()
            else:
                sides.add(side)
        elif passes[i] and (usable & ~same).any():
            # Without the certified trajectory the original designer may have
            # chosen an opposing side. A nearby same-way lane is insufficient.
            sides.clear()
        case.sides = tuple(sorted(sides, reverse=True))


class RolloutCollector:
    """A bounded reservoir of certified training placements, plus independently drawn roads.

    Only feed observe_training the final augmented *ordinary training batch*, before
    replay mixing. Identifiers refer to this stream's sampled placements. Source row
    numbers may repeat when the same underlying training row is augmented again.
    """
    def __init__(self, seed, *, scenes=16, steps=16, pool_capacity=64, legacy_dynamics=False):
        if min(scenes, steps, pool_capacity) < 1:
            raise ValueError("collection scene count, steps and pool capacity must be positive")
        self.scenes, self.steps, self.pool_capacity = scenes, steps, pool_capacity
        self.legacy_dynamics = legacy_dynamics
        pool_seed, scene_seed, select_seed = np.random.SeedSequence(seed % (2**64)).spawn(3)
        self.pool_rng = np.random.default_rng(pool_seed)
        self.select_rng = np.random.default_rng(select_seed)
        self.rng = np.random.default_rng(scene_seed)
        self.pool = []
        self.training_seen = self.random_seen = self.collections = 0
        self.cohorts = deque()
        self.admissions = Counter()

    @torch.no_grad()
    def observe_training(self, inputs, outcomes, *, row_ids=None, future=None):
        """Retain only successful designs with their actual actor slots, copying selected rows."""
        n = len(inputs["ego"])
        stream_offset = self.training_seen
        self.training_seen += n
        if not outcomes:
            return
        seen = inputs["agent_mask"]
        empty = torch.zeros_like(seen[:, 0])
        committed = (outcomes.get("pass", empty) | outcomes.get("wait", empty) |
                     outcomes.get("stop_short", empty) | outcomes.get("stop", empty))
        targets = outcomes.get("rollout_targets", torch.zeros_like(seen))
        # Mid-pass augmentation already shifted the route frame. Begin with a
        # fresh approach and let the model generate its own mid-pass states.
        mid = outcomes.get("mid_pass", empty)
        visible = targets.any(1) & ~(targets & ~seen).any(1)
        eligible, mid_rows, missing = torch.stack((committed & visible & ~mid, committed & mid,
                                                   committed & ~visible & ~mid)).cpu().numpy()
        indices = np.flatnonzero(eligible)
        self.admissions.update(eligible=len(indices), excluded_mid_pass=int(mid_rows.sum()),
                               missing_blockers=int(missing.sum()))
        if not len(indices):
            return
        # Independent uniform priorities give a fixed-size reservoir across all
        # ordinary batches. Transfer packed maps only for contenders.
        priorities = self.pool_rng.random(len(indices))
        order = priorities.argsort()[::-1]
        if len(self.pool) == self.pool_capacity:
            order = order[priorities[order] > self.pool[0][0]]
        for chunk in range(0, len(order), self.pool_capacity):
            choices = order[chunk:chunk+self.pool_capacity]
            if len(self.pool) == self.pool_capacity and priorities[choices[0]] <= self.pool[0][0]:
                break
            rows = indices[choices]
            index = torch.as_tensor(rows, device=seen.device)
            samples = {key: inputs[key].index_select(0, index).detach().cpu().numpy().astype(
                bool if key.endswith("mask") else np.float32, copy=False) for key in scene.ARRAYS}
            masks = targets[index].cpu().numpy()
            stops = outcomes.get("stop", empty)[index].cpu().numpy()
            passes = outcomes.get("pass", empty)[index].cpu().numpy()
            paths = None if future is None else future[index].detach().float().cpu().numpy()
            if row_ids is None:
                ids = stream_offset + rows
            elif torch.is_tensor(row_ids):
                ids = row_ids.index_select(0, index.to(row_ids.device)).cpu().numpy()
            else:
                ids = np.asarray(row_ids)[rows]
            candidates = []
            for i, choice in enumerate(choices):
                rank = priorities[choice]
                if len(self.pool) == self.pool_capacity and rank <= self.pool[0][0]:
                    break
                sample = {k: v[i].copy() for k, v in samples.items()}
                row, draw = int(ids[i]), stream_offset + int(rows[i])
                case = _training_case(sample, tuple(np.flatnonzero(masks[i]).tolist()), row, stops[i])
                if case is None:
                    self.admissions["invalid_sampled_geometry"] += 1
                    continue
                start = _Start(case, f"train:{row}:draw:{draw}")
                candidates.append((i, (rank, draw, start)))
            passing = [(i, entry[2].case) for i, entry in candidates if entry[2].case.cohort in probe.PASSING]
            _certify_sides(passing, passes, paths)
            for i, entry in candidates:
                if passes[i] and not entry[2].case.sides:
                    self.admissions["uncertified_pass_side"] += 1
                    continue
                if len(self.pool) < self.pool_capacity:
                    heapq.heappush(self.pool, entry)
                elif entry[0] > self.pool[0][0]:
                    heapq.heapreplace(self.pool, entry)

    def _random_start(self):
        if not self.cohorts:
            self.cohorts.extend(self.rng.permutation(probe.COHORTS).tolist())
        name = self.cohorts.popleft()
        rng = self.rng
        moving = name in ("cone_straight", "cone_bend", "stalled_moving", "double_parked_van")
        speed = rng.uniform(3., 8.5) if moving else 0.
        if name == "stopped_queue" and rng.integers(2):
            speed = rng.uniform(.3, 4.)
        bend = 0.
        if name == "cone_bend":
            bend = rng.choice([-1, 1]) * rng.uniform(16., 42.)
        elif name not in ("cone_straight", "red_line", "walker") and rng.integers(2):
            bend = rng.uniform(-30., 30.)
        approach = rng.uniform(8., 16.)
        if moving:
            approach = rng.uniform(5.5, 12.) if rng.random() < .35 else rng.uniform(13., 25.)
        case = probe._fixture(name, 0, side=int(rng.choice([-1, 1])), width=rng.uniform(3.35, 4.15),
                              approach=approach,
                              speed=speed, bend_degrees=bend,
                              walker_gap=rng.uniform(.2, 3.), red_gap=rng.uniform(.08, .85),
                              cone_spacing=rng.uniform(2., 3.1), cone_lean=rng.choice([-1, 1]) * rng.uniform(.28, .52),
                              van_offset=rng.uniform(.85, 1.6), stalled_offset=rng.uniform(-.45, .45),
                              queue_spacing=rng.uniform(5.8, 9.))
        self.random_seen += 1
        case.source = "train_random"
        return _Start(case, f"random:{self.random_seen}")

    def _starts(self):
        # Alternate the one-scene case to preserve both sources over time.
        wanted = self.scenes // 2 if self.scenes > 1 else self.collections % 2
        count = min(len(self.pool), wanted)
        starts = [self.pool[i][2] for i in self.select_rng.choice(len(self.pool), size=count, replace=False)]
        starts.extend(self._random_start() for _ in range(self.scenes - count))
        return starts

    @torch.no_grad()
    def collect(self, predictor, buffer):
        """Predict from each reached observation. The teacher never supplies the executed path."""
        from .rollout_teacher import RolloutTeacher
        starts = self._starts()
        self.collections += 1
        episodes = [probe.Episode(start.case, legacy_dynamics=self.legacy_dynamics) for start in starts]
        teacher = RolloutTeacher()
        pending = [deque() for _ in episodes]
        last_kind = [None] * len(episodes)
        visited, retained, skipped, priority, contacts, exits, transitions = (Counter() for _ in range(7))
        active = list(range(len(episodes)))
        for tick in range(self.steps):
            if not active:
                break
            nxt = []
            for begin in range(0, len(active), 32):
                indices = active[begin:begin+32]
                batch = [episodes[i] for i in indices]
                observations = [ep.observe() for ep in batch]
                paths, scores = predictor(probe._batch_input(observations))
                paths, scores = (torch.as_tensor(x).detach() for x in (paths, scores))
                if (scores.ndim != 2 or scores.shape[0] != len(batch) or scores.shape[1] == 0 or
                        paths.shape != (*scores.shape, scene.FUTURE_STEPS, 2)):
                    raise ValueError("rollout predictor returned invalid path or score dimensions")
                if not (torch.isfinite(paths).all() & torch.isfinite(scores).all()).item():
                    from .planner_probes import NonfinitePrediction
                    raise NonfinitePrediction("Rollout planner returned nonfinite paths or scores")
                top = paths[torch.arange(len(batch), device=paths.device), scores.argmax(1)].float().cpu().numpy()
                labels = teacher.label_batch(batch, observations)
                for i, ep, obs, path, label in zip(indices, batch, observations, top, labels, strict=True):
                    cohort = ep.case.cohort
                    now = ep.time
                    visited[cohort] += 1
                    if label is None:
                        skipped[cohort] += 1
                    else:
                        pending[i].append((now, obs, label))
                    kind = label.kind if label is not None else "skip"
                    if last_kind[i] is not None:
                        transitions[f"{last_kind[i]}->{kind}"] += 1
                    last_kind[i] = kind
                    # Preserve one label at the safely rejoined pose. Actors,
                    # controls and the lane footprint remained clear up to it.
                    returned = _returned_home(ep)
                    if not returned:
                        ep.advance(path)
                    contact = ep.first_contact_time
                    if contact is not None:
                        contacts[cohort] += 1
                        reason = "contact"
                    elif ep.left:
                        reason = "lane_exit"
                    elif ep.crossed:
                        reason = "crossed_control"
                    elif ep.bad_side:
                        reason = "uncertified_side"
                    elif returned:
                        reason = "rear_clear_and_home"
                    elif (ep.case.source == "train_augmented" and ep.speed > 0. and
                          ep.case.road.project(ep.position)[0] + probe.L >= ep.case.road.stations[-1]):
                        reason = "end_of_recorded_route"
                    elif tick + 1 == self.steps:
                        reason = "horizon"
                    else:
                        reason = None
                    if reason:
                        exits[reason] += 1
                    else:
                        nxt.append(i)
                    # Keep only the last second pending. The first contact has a
                    # sub-step timestamp, so even the boundary tick is classified exactly.
                    while pending[i] and (reason or pending[i][0][0] < ep.time - 1.):
                        t, frame, target = pending[i].popleft()
                        if contact is not None and t >= contact:
                            skipped[cohort] += 1
                            continue
                        urgent = contact is not None and contact - t <= 1. + 1.e-8
                        buffer.add(frame, target.path, kind=target.kind, source=ep.case.source,
                                   cohort=cohort, pre_contact=urgent)
                        retained[target.kind] += 1
                        if urgent:
                            priority[cohort] += 1
            active = nxt
        return dict(scenes=len(starts), by_source=dict(Counter(s.case.source for s in starts)),
                    start_ids=[s.identifier for s in starts], train_row_ids=[s.case.row for s in starts
                    if s.case.source == "train_augmented"], pool_size=len(self.pool),
                    pool_admissions=dict(self.admissions),
                    cohorts=dict(Counter(s.case.cohort for s in starts)), visited=sum(visited.values()),
                    visited_by_cohort=dict(visited), labelled=sum(retained.values()), labelled_by_kind=dict(retained),
                    skipped=sum(skipped.values()), skipped_by_cohort=dict(skipped),
                    pre_contact=sum(priority.values()), pre_contact_by_cohort=dict(priority),
                    first_contacts_by_cohort=dict(contacts), exits=dict(exits), transitions=dict(transitions))

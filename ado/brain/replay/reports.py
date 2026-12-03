"""Ordered reports for a finite schedule of replay releases."""

from collections import defaultdict
from numbers import Integral

import numpy as np


def resolve_starts(env, starts):
    """Resolve exact archive filenames and validate the entire schedule before reset."""
    if not isinstance(starts, list) or not starts:
        raise ValueError("starts must be a nonempty JSON list")
    indices = {}
    for index, scenario in enumerate(env.bank.scenarios):
        name = scenario.path.name
        if name in indices:
            raise ValueError(f"ambiguous scenario filename {name!r}")
        indices[name] = index

    pairs = []
    for i, entry in enumerate(starts):
        if not isinstance(entry, dict) or set(entry) != {"scenario", "tick"}:
            raise ValueError(f"start {i} must contain scenario and tick")
        name, tick = entry["scenario"], entry["tick"]
        if not isinstance(name, str) or name not in indices:
            raise ValueError(f"unknown scenario filename at start {i}: {name!r}")
        if (isinstance(tick, (bool, np.bool_)) or not isinstance(tick, Integral)
                or not 0 <= tick < len(env.bank.scenarios[indices[name]])):
            raise ValueError(f"invalid release tick at start {i}: {tick!r}")
        pairs.append((indices[name], tick))
    return env.starts.validate(pairs, len(pairs))


class _Schedule:
    """Assign request indices once, in order, at initial reset and subsequent autoresets."""

    def __init__(self, pairs):
        self.pairs = pairs
        self.next_index = 0

    def __call__(self, pool, count, rng):
        end = min(self.next_index + count, len(self.pairs))
        assigned = end - self.next_index
        self.indices = np.full(count, -1, dtype=np.intp)
        self.indices[:assigned] = np.arange(self.next_index, end)
        self.next_index = end
        # The vector environment resets all finished lanes. Idle lanes receive a
        # valid placeholder and can no longer contribute a result to the report.
        return self.pairs[np.maximum(self.indices, 0)]


def _metres(value):
    return float(value) if np.isfinite(value) else None


def _pose(state):
    return dict(x_m=float(state[0]), y_m=float(state[1]), yaw_deg=float(state[2]),
                speed_mps=float(np.hypot(state[3], state[4])))


def _scatter_ticks(records, field, chunks):
    """Expand sparse tick columns into JSON arrays once, after the driving loop."""
    if not chunks:
        return
    ids, ticks = np.concatenate(chunks, axis=1)
    order = np.argsort(ids, kind="stable")
    by_request = ids[order]
    cuts = np.flatnonzero(np.diff(by_request)) + 1
    for group in np.split(order, cuts):
        records[ids[group[0]]][field] = ticks[group].tolist()


def run_starts(env, policy, starts, *, trace_index=None):
    """Drive each requested occurrence, returning (ordered episode records, trace rows).

    A start tick k is the release pose. Each score refers to the end of an
    action k -> k+1 or later. A trace covers all warmup and scored actions
    for one zero-based request index.
    """
    pairs = resolve_starts(env, starts)
    if trace_index is not None:
        if (isinstance(trace_index, (bool, np.bool_)) or not isinstance(trace_index, Integral)
                or not 0 <= trace_index < len(pairs)):
            raise ValueError("trace index must identify one requested episode")
        if not callable(getattr(policy, "select", None)):
            raise ValueError("a trace requires a policy that returns chosen indices from select()")
    if getattr(policy, "pass_v2", None) not in (None, env.pass_v2):
        raise ValueError("policy and environment lane metadata disagree")

    schedule = _Schedule(pairs)
    original_sampler = env.sampler
    original_details = env.details
    try:
        env.details = True
        observation = env.reset(sampler=schedule)
        return _drive_schedule(env, policy, pairs, schedule, trace_index, observation)
    finally:
        env.sampler = original_sampler
        env.details = original_details


def _drive_schedule(env, policy, pairs, schedule, trace_index, observation):
    active = schedule.indices.copy()
    records = [None] * len(pairs)
    scored = np.zeros(len(active), dtype=np.intp)
    minimum = np.full(len(active), np.inf)
    trace = []
    totals = {}
    events = defaultdict(list)
    tick_columns = {key: [] for key in ("red_crossing_ticks", "offroad_ticks", "oncoming_ticks")}

    def release_at_reset(slots):
        if env.warmup_ticks == 0 and len(slots):
            minimum[slots] = env.nearest_gap_m[slots]
            for slot, rows in env.release_events.items():
                if active[slot] >= 0:
                    events[active[slot]].extend(rows)

    release_at_reset(np.flatnonzero(active >= 0))
    finished = 0
    while finished < len(pairs):
        trace_slots = np.flatnonzero(active == trace_index) if trace_index is not None else ()
        if len(trace_slots):
            slot = trace_slots[0]
            paths, modes = policy.select(observation)
            start_pose = _pose(env.ego[slot])
            start_gap = _metres(env.nearest_gap_m[slot])
            action_tick = int(env.ticks[slot])
            chosen = int(modes[slot])
        else:
            paths = policy.act(observation)
        result = env.step(paths, details=True)
        assigned = active >= 0
        scoring = assigned & ~result.warmup
        scored += scoring
        release = assigned & (result.ticks == pairs[np.maximum(active, 0), 1])
        observed = scoring | release
        np.minimum(minimum, result.nearest_gap_m, out=minimum, where=observed)
        for name, values in result.terms.items():
            if name not in totals:
                totals[name] = np.zeros(len(active), np.float64 if values.dtype.kind == "f" else np.int64)
            np.add(totals[name], values, out=totals[name], where=scoring)
        for slot, rows in result.events.items():
            if observed[slot]:
                events[active[slot]].extend(rows)

        for term, field in (("red_lights", "red_crossing_ticks"), ("offroad", "offroad_ticks"),
                            ("oncoming", "oncoming_ticks")):
            slots = np.flatnonzero(scoring & (result.terms[term] > 0))
            if len(slots):
                if term == "red_lights":
                    slots = np.repeat(slots, result.terms[term][slots])
                tick_columns[field].append(np.stack((active[slots], result.ticks[slots])))

        if len(trace_slots):
            slot = trace_slots[0]
            steer, throttle, brake = map(float, result.controls[slot])
            trace.append(dict(request_index=int(trace_index), scenario=env.bank.scenarios[pairs[trace_index, 0]].path.name,
                              release_tick=int(pairs[trace_index, 1]), action_tick=action_tick,
                              endpoint_tick=int(result.ticks[slot]), warmup=bool(result.warmup[slot]),
                              action_pose=start_pose, action_nearest_gap_m=start_gap,
                              endpoint_pose=_pose(result.ego[slot]), chosen_index=chosen,
                              controls=dict(steer=steer, throttle=throttle, brake=brake),
                              endpoint_nearest_gap_m=_metres(result.nearest_gap_m[slot])))

        for slot in np.flatnonzero(assigned & result.done):
            index = int(active[slot])
            sid, release_tick = map(int, pairs[index])
            scenario = env.bank.scenarios[sid]
            terms = {name: values[slot].item() for name, values in totals.items()}
            records[index] = dict(request_index=index, scenario=scenario.path.name, scenario_id=sid,
                                  start_tick=release_tick, warmup_start_tick=release_tick - env.warmup_ticks,
                                  warmup_ticks=env.warmup_ticks, end_tick=int(result.ticks[slot]),
                                  ticks=int(scored[slot]), reason=str(result.reason[slot]),
                                  progress_m=terms["progress_m"], terms=terms, events=events.pop(index, []),
                                  minimum_gap_m=_metres(minimum[slot]), red_crossing_ticks=[],
                                  offroad_ticks=[], oncoming_ticks=[])
            finished += 1
        if np.any(result.done):
            active[result.done] = schedule.indices
            scored[result.done] = 0
            minimum[result.done] = np.inf
            for values in totals.values():
                values[result.done] = 0
            release_at_reset(np.flatnonzero(result.done & (active >= 0)))
        if finished < len(pairs):
            observation = env.observe()

    for field, chunks in tick_columns.items():
        _scatter_ticks(records, field, chunks)
    return records, trace

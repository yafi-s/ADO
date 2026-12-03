"""Replan a synthetic teacher on the physical starts of the taper sweep and blocker probes."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import pass_lanes, pass_targets, rollout_probe as probe, scene, train


# Round-six input SHA256 and measured admission for each approach (5..16 m)
# at each speed (5..8 m/s). P=pass, S=stop, I=home-lane stop hit, R=rejected.
# Keep these fixed: changing a teacher must never remove a required starting pose.
SWEEP = {
    'straight': (0., 'b7bed1d5ccc514536dee39bab5aa85685d2f3df595e2b39055ff67c5306a21c3',
                 ('PPPSPPPPPPPP', 'RPPSSSPPPPPP', 'RRPPSSSSPPPP', 'IRRRSSSSSSSP')),
    'left_bend_radius_98_m': (1/98., '9807c70a78f32c2084a7713b6c7ae1b4a50c43f59d4f951c820dd5c425ca5bdd',
                              ('PPPSSPPPPPPP', 'RSSSSSPPPPPP', 'RRRPSSSSSPPP', 'IRRRSSSSSSSS')),
    'right_bend_radius_96_m': (-1/96., '9c15fc1b4d9d9a8836d48a4b47678681dfa9fdbcba05214204f138420a61264d',
                               ('PPPSSPPPPPPP', 'RPPSSSSPPPPP', 'RRPPSSSSSPPP', 'IRRRSSSSSSSS')),
}
SEED = 917
PROBE_STARTS = 16
STEPS = 20
HOLD_TICKS = 4
OLD_CLASS = dict(P='pass', S='stop_short', I='home_lane_stop_hit', R='other_rejection')


@dataclass
class Start:
    key: str
    group: str
    case: probe.Case
    prior: str
    required: bool


def _xy(station, lateral, curvature):
    station, lateral = np.broadcast_arrays(station, lateral)
    if curvature == 0.:
        return np.stack((station, lateral), axis=-1)
    angle = station * curvature
    return np.stack((np.sin(angle) * (1 / curvature - lateral),
                     (1 - np.cos(angle)) / curvature + lateral * np.cos(angle)), axis=-1)


def _sweep_inputs(group):
    curvature, expected_digest, _ = SWEEP[group]
    grid = list(itertools.product(range(5, 9), range(5, 17)))
    lane_stations = np.arange(scene.LANE_POINTS) * scene.LANE_SPACING
    pieces = np.stack([_xy(start + lane_stations, offset, curvature) for offset in (0., 3.5)
                       for start in np.arange(-18., 74., 18.)])
    points = _xy(scene.ROUTE_SPACING * np.arange(1, scene.ROUTE_POINTS + 1), 0., curvature)
    samples = [scene.make_sample(speed, scene.Frame(0, 0, 0), [], pieces, [], points, 13.9) for speed, _ in grid]
    times = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
    futures = [_xy(times * speed, 0., curvature) for speed, _ in grid]
    data = {k: torch.from_numpy(v) for k, v in scene.stack(samples, futures).items()}
    inputs, future = train.inputs_at(data, slice(None)), data['future']
    distances = torch.tensor([d for _, d in grid], dtype=torch.float32)
    digest = hashlib.sha256()
    for v in (*inputs.values(), future, distances):
        arr = v.contiguous().numpy()
        digest.update(str(arr.dtype).encode())
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    if digest.hexdigest() != expected_digest:
        raise ValueError(f'Historical input fingerprint mismatch on {group}: {digest.hexdigest()}')
    return grid, inputs, future, distances


def _sweep_starts(group):
    curvature, _, prior = SWEEP[group]
    grid, inputs, future, distances = _sweep_inputs(group)

    # Use the original measured neighbour width and smoothed local tangents for
    # every cone, including starts that the designer refused to materialize.
    route = torch.cat((torch.zeros_like(inputs['route'][:, :1]), inputs['route']), dim=1)
    lanes = pass_lanes.find_lanes(inputs, future)
    half_taper = .45 * lanes.offsets[:, 0, 0].abs()
    slots = tuple(range(scene.AGENTS - 1, scene.AGENTS - 4, -1))
    for j, slot in enumerate(slots):
        centre, tangent = pass_targets._curve(route, (distances + j*2.5)[:, None])
        direction = tangent[:, 0]
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
        box = inputs['agents'][:, slot]
        box[:, :2] = centre[:, 0] + ((j-1)*half_taper)[:, None] * normal
        box[:, 2:4] = direction
        box[:, 6:8] = .95
        inputs['agent_mask'][:, slot] = True

    # Retain the original 60 m local route and finite map.
    road = probe.Road(route[0].numpy())
    cohort = 'cone_bend' if curvature else 'cone_straight'
    for i, (speed, distance) in enumerate(grid):
        sample = {name: value[i].numpy().copy() for name, value in inputs.items()}
        code = prior[speed-5][distance-5]
        case = probe.Case(cohort, sample, road, slots, sides=(1,))
        yield Start(f'{group}/{speed}mps/{distance}m', group, case, OLD_CLASS[code], code in 'PS')


def starts():
    for group in SWEEP:
        yield from _sweep_starts(group)
    for cohort in probe.PASSING:
        for i in range(PROBE_STARTS):
            yield Start(f'{cohort}/{i}', cohort, probe._fixture(cohort, i), 'probe', True)


def _box_clearance(ep):
    """Minimum separating-axis gap to any actor at the current physical pose."""
    forward = probe._unit(ep.yaw)
    side = probe._left(forward)
    across = probe._left(ep.facing)
    axes = np.stack((np.broadcast_to(forward, across.shape), np.broadcast_to(side, across.shape),
                     ep.facing, across), axis=1)
    dot = lambda vector: np.abs((axes * vector).sum(-1))
    relative = ep.centres + ep.time * ep.velocity - ep.position
    radii = (probe.L * dot(forward) + probe.W * dot(side) + ep.size[:, :1] * dot(ep.facing[:, None])
             + ep.size[:, 1:] * dot(across[:, None]))
    return float((dot(relative[:, None]) - radii).max(axis=1).min())


@dataclass
class _OldLabel:
    path: np.ndarray
    kind: str


class LegacyDesigner:
    """Apply the one-state designer to actual observed actors, rejecting invented replacements."""
    def label(self, ep):
        observed = ep.observe()
        inputs = probe._batch_input([observed])
        # The original designer expects a nominal on-route driver future. Supply a
        # constant-speed projection from this reached state, with no future labels.
        s, _ = ep.case.road.project(ep.position)
        times = scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1)
        xy, _ = ep.case.road.at(s + ep.speed * times)
        frame = scene.Frame(*ep.position, ep.yaw)
        future = torch.from_numpy(frame.points(xy).astype(np.float32))[None]
        metrics = {}
        lanes = pass_lanes.find_lanes(inputs, future)
        out, target, passed, waited = pass_targets.design(inputs, future, 1., 0., 0., lanes=lanes,
                                                          stop_short=True, outcomes=metrics)
        if (not torch.equal(out['agents'], inputs['agents']) or
                not torch.equal(out['agent_mask'], inputs['agent_mask'])):
            self.skip_reason = 'designer_changed_observed_actors'
            return None
        for kind, kept in [('pass', passed), ('wait', waited), ('brake', metrics['stop_short'])]:
            if bool(kept[0]):
                return _OldLabel(target[0].float().numpy(), kind)
        if not bool(lanes.eligible[0]):
            self.skip_reason = 'approach_lane_ineligible'
        elif not bool(lanes.usable[0].any()):
            self.skip_reason = 'no_certified_neighbour'
        elif bool(metrics['stop_short_impossible'][0]):
            self.skip_reason = 'home_lane_stop_hit'
        else:
            self.skip_reason = 'pass_wait_and_stop_short_all_rejected'
        return None


def replay(start, teacher, *, steps=STEPS):
    if steps < 1:
        raise ValueError('Replay needs at least one step')
    ep = probe.Episode(start.case)
    labels = Counter()
    held_ticks = 0
    hold_start = None
    first_clear = None
    failure, status = None, 'unresolved'
    for tick in range(steps):
        label = teacher.label(ep)
        if label is None:
            failure, status = getattr(teacher, 'skip_reason', 'no_label'), 'skipped'
            break
        path = np.asarray(label.path)
        if path.shape != (scene.FUTURE_STEPS, 2) or not np.isfinite(path).all():
            failure = 'invalid_path'
            break
        labels[label.kind] += 1
        previous_travel = ep.travel
        previous_speed = ep.speed
        ep.advance(path)
        if ep.contacts or ep.left or ep.bad_side or ep.crossed:
            status = 'unsafe'
            failure = ('actor_contact' if ep.contacts else 'left_lanes' if ep.left else
                       'uncertified_passing_side' if ep.bad_side else 'crossed_control')
            break
        if ep.clear and first_clear is None:
            first_clear = ep.time
        if max(previous_speed, ep.speed) <= .05 and ep.stop_time > 0. and _box_clearance(ep) > 0.:
            held_ticks += 1
            if hold_start is None:
                hold_start = previous_travel
        else:
            held_ticks, hold_start = 0, None
    hold_travel = ep.travel - hold_start if hold_start is not None else None
    if status == 'unresolved' and failure is None:
        if ep.clear:
            status = 'cleared'
        elif held_ticks >= HOLD_TICKS and hold_travel <= .10:
            status = 'stopped'
        else:
            failure = 'window_ended_without_clearance_or_stationary_hold'
    return dict(start=start.key, cohort=start.group, prior=start.prior, required=start.required,
                status=status, reason=failure, ticks=tick+1, seconds=ep.time, speed_mps=ep.speed,
                position_m=ep.position.tolist(), yaw_rad=ep.yaw, touches=len(ep.contacts), left_lanes=bool(ep.left),
                first_contact_seconds=ep.first_contact_time,
                contacts=[dict(slot=int(a), speed_mps=float(v)) for a, v in ep.contacts],
                first_rear_clear_seconds=first_clear, final_box_gap_m=_box_clearance(ep),
                final_hold_ticks=held_ticks, hold_travel_m=hold_travel,
                stopped_before_clear=bool(ep.stopped_before_clear), labels=dict(labels))


def summarize(rows):
    counts = Counter(r['status'] for r in rows)
    return dict(starts=len(rows), **{s: counts[s] for s in ('cleared', 'stopped', 'skipped', 'unresolved', 'unsafe')},
                stopped_then_cleared=sum(r['status'] == 'cleared' and r['stopped_before_clear'] for r in rows),
                post_clearance_skips=sum(r['status'] == 'skipped' and r['first_rear_clear_seconds'] is not None for r in rows),
                touches=sum(r['touches'] for r in rows), lane_exits=sum(r['left_lanes'] for r in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('teacher','legacy'), default='teacher')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if args.policy == 'teacher':
        from .rollout_teacher import RolloutTeacher as Policy
    else:
        Policy = LegacyDesigner
    sources = ['teacher_check.py', 'rollout_probe.py', 'pass_targets.py']
    if args.policy == 'teacher':
        sources += ['rollout_teacher.py', 'pass_continuation.py']
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources}
    rows = []
    with torch.inference_mode():
        for name, members in itertools.groupby(starts(), key=lambda s: s.group):
            cohort = [replay(start, Policy()) for start in members]
            rows.extend(cohort)
            print(name, summarize([r for r in cohort if r['required']]), flush=True)
    required = [r for r in rows if r['required']]
    passed = all(r['status'] in ('cleared', 'stopped') for r in required) and len(required) == 218
    report = dict(synthetic=True, seed=SEED, policy=args.policy,
                  steps=STEPS, step_seconds=scene.FUTURE_DT,
                  source_sha256=source_hashes,
                  sweep_input_sha256={g: data[1] for g, data in SWEEP.items()},
                  stationary_hold_seconds=HOLD_TICKS*scene.FUTURE_DT, required=summarize(required),
                  previously_excluded=summarize([r for r in rows if not r['required']]), passed=passed,
                  cohorts={g: summarize([r for r in required if r['cohort']==g]) for g in (*SWEEP, *probe.PASSING)}, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print('Required starts', report['required'], flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())

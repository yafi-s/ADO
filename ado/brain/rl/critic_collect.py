"""Collect dense kept-candidate examples and covered replay answers for a frozen planner."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from ..model import INPUTS
from ..replay import MapPack, ReplayEnv, Scenario
from ..replay.fitted_response import FITTED_RESPONSE_NAME
from .inputs import load_selection, scenario_paths, seed_range
from .learner import _inputs
from .reward import RewardConfig, fatal_events
from .train import _starting_planner, _writer
from .workers import WorkerReplayEnv


def add_arguments(p):
    for name in ("init", "out", "bank", "map"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--eval-starts", type=Path)
    p.add_argument("--train-seeds", type=seed_range)
    p.add_argument("--eval-seeds", type=seed_range)
    p.add_argument("--focus", "--focus-starts", type=Path)
    p.add_argument("--focus-share", type=float, help="probability of a focus release (default .6 with a list)")
    p.add_argument("--reward", type=Path)
    p.add_argument("--response", default=FITTED_RESPONSE_NAME)
    p.add_argument("--episode-ticks", type=int)
    p.add_argument("--warmup-ticks", type=int, default=20)
    p.add_argument("--answer", "--mode", choices=("short", "bootstrap", "long"), default="short")
    p.add_argument("--k", "--window", type=int, help="reward ticks per answer (short/bootstrap 20, long 100)")
    p.add_argument("--hold", type=int, default=40, help="scored actions per kept stretch")
    p.add_argument("--own", type=int, default=10, help="own actions between short kept stretches")
    p.add_argument("--pre", type=int, help="maximum random own actions before first hold (long 20, else --own)")
    p.add_argument("--min-left", type=int, help="minimum remaining hold for a long mark (default min(10,hold))")
    p.add_argument("--every", type=int, default=3, help="mark spacing with an independent random phase per slot")
    p.add_argument("--over-limit-cost", type=float,
                   help="reward lost per tick per m/s above known limit + 0.5 m/s (long: .03, otherwise 0)")
    p.add_argument("--tau", type=float, help="override the attached critic's score temperature")
    p.add_argument("--lane-version", choices=("v1", "v2"))
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--cars", "--envs", type=int, default=32)
    p.add_argument("--workers", "--env-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=0)


@dataclass(frozen=True)
class Window:
    answer: str
    window: int
    hold: int
    own: int
    pre: int
    every: int
    min_left: int

    @classmethod
    def from_args(cls, a):
        long = a.answer == "long"
        k = (100 if long else 20) if a.k is None else a.k
        pre = (20 if long else a.own) if a.pre is None else a.pre
        minimum = min(10, a.hold) if a.min_left is None else a.min_left
        if min(k, a.hold, a.every) < 1 or min(a.own, pre) < 0:
            raise ValueError("window, hold and every must be positive; own and pre must be nonnegative")
        if not long and a.hold < k:
            raise ValueError("short and bootstrap answers require hold >= window")
        if long and not 1 <= minimum <= a.hold:
            raise ValueError("long answers require 1 <= min-left <= hold")
        if not long and a.min_left is not None:
            raise ValueError("--min-left applies to long answers")
        return cls(a.answer, k, a.hold, a.own, pre, a.every, minimum if long else k)


def _prepare_starts(selection, training, episode_ticks, warmup_ticks):
    """Index releases and endpoint limits once. Worker runs stream one recording at a time."""
    starts, seeds, limits = [], [], []
    for sid, path in enumerate(selection.training_paths):
        scenario = Scenario.load(path) if training is None else training.scenarios[sid]
        ticks = scenario.valid_starts(episode_ticks, warmup_ticks)
        starts.append(np.column_stack((np.full_like(ticks, sid), ticks)))
        seeds.append(int(scenario.meta["seed"]))
        limits.append(scenario.limit_kmh)
        del scenario
    pairs = np.concatenate(starts)
    if not len(pairs):
        raise ValueError("no legal training releases for the requested warmup and episode length")
    return pairs, np.asarray(seeds), limits


def _draw_starts(pool, focus, share, cars, rng):
    focused = rng.random(cars) < share
    pairs = np.empty((cars, 2), dtype=np.intp)
    pairs[~focused] = pool[rng.integers(len(pool), size=(~focused).sum())]
    if focused.any():
        # The parent draws membership to preserve slot provenance and worker-count parity.
        pairs[focused] = focus(None, int(focused.sum()), rng)
    return pairs, focused


@torch.no_grad()
def _policy(brain, obs, device, tau):
    inputs = _inputs(obs, device)
    values = None
    if brain.critic is None:
        paths, scores = brain(*inputs)
        ranking = scores
    else:
        paths, scores, prediction = brain.forward_with_critic(*inputs)
        values = prediction[..., 0]
        ranking = scores + values / tau
    if not (torch.isfinite(ranking).all() & torch.isfinite(paths).all()):
        raise ValueError("nonfinite candidate score or path during collection")
    own = ranking.argmax(1)
    return paths, scores, own, values.gather(1, own[:, None]).flatten() if values is not None else None


def _reward_at_endpoint(reward, result, limits, cost):
    speed = np.hypot(result.ego[:, 3], result.ego[:, 4])
    gain = reward.score(result, speed)
    if cost:
        for sid in np.unique(result.scenario_ids):
            slots = np.flatnonzero(result.scenario_ids == sid)
            limit = limits[sid][result.ticks[slots]].astype(np.float64) / 3.6
            known = np.isfinite(limit) & (limit > 0) & ~result.terms["out_of_recording"][slots]
            excess = np.maximum(0., speed[slots][known] - limit[known] - .5)
            gain[slots[known]] -= cost * excess
    return gain


def _resolve(marks, trace, ended, reason, spec, gamma, stats):
    """Each mark contains one batch at an action time. Clip rewards at the first fatal tick."""
    discounts = gamma ** np.arange(spec.window)
    chunks = {}
    for tick, marked, recorded in marks:
        desired = tick + spec.window
        end = np.minimum(desired, ended[marked])
        fatal = (reason[marked] == "fatal") & (ended[marked] <= desired)
        short = end < desired
        boot = np.zeros(len(marked), dtype=np.float32)
        missing = np.zeros(len(marked), dtype=bool)
        if spec.answer == "bootstrap":
            ongoing = ~(fatal | short)
            if ongoing.any():
                boot[ongoing] = trace["value"][desired, marked[ongoing]]
            missing = ~np.isfinite(boot)
        reject = (short & ~fatal) | missing
        for name, why in (("past_cut", "out_of_recording"), ("past_horizon", "horizon")):
            dropped = reject & (reason[marked] == why)
            stats[name] += int(dropped.sum())
            stats["focus_" + name] += int((dropped & recorded["focus"]).sum())
        selected = ~reject
        slots = marked[selected]
        duration = end[selected] - tick
        offsets = np.arange(min(spec.window, trace["reward"].shape[0] - tick))
        covered = offsets[:, None] < duration
        def window_sum(key, weight=1.):
            return (trace[key][tick:tick + len(offsets), slots] * covered * weight).sum(axis=0)
        ret = window_sum("reward", discounts[:len(offsets), None])
        kind = (trace["kind"][tick:tick + len(offsets), slots] * covered).max(axis=0)
        row = recorded.copy() if selected.all() else {key: value[selected] for key, value in recorded.items()}
        row.update(ret=ret.astype("f4"), boot=boot[selected], target=(ret + gamma ** spec.window * boot[selected]).astype("f4"),
                   duration=duration, contact=window_sum("hit") > 0, contact_kind=kind,
                   progress=window_sum("progress").astype("f4"), red=window_sum("red") > 0,
                   terminal=fatal[selected], tick=np.full(len(slots), tick), slot=slots)
        for key, value in row.items():
            chunks.setdefault(key, []).append(value)
    arrays = {key: np.concatenate(values) for key, values in chunks.items()}
    if arrays:
        stats["kept"] = len(arrays["target"])
        stats["contact"] = int(arrays["contact"].sum())
        stats["red"] = int(arrays["red"].sum())
        stats["target_sum"] = float(arrays["target"].sum(dtype=np.float64))
        stats["progress_sum"] = float(arrays["progress"].sum(dtype=np.float64))
    return arrays


def collect_chunk(env, brain, device, pairs, focused, seeds, limits, reward, spec, rng, *, tau,
                  warmup_ticks, over_limit_cost=0.):
    """Drive one first episode per slot. Replay may autoreset, but a dead slot never marks or contributes."""
    cars, horizon = len(pairs), reward.episode_ticks
    obs = env.reset(pairs)
    alive = np.ones(cars, bool)
    left = rng.integers(spec.pre + 1, size=cars)
    phase = rng.integers(spec.every, size=cars)
    kept = np.full(cars, -1)
    ended = np.full(cars, horizon)
    reason = np.full(cars, "horizon", dtype="U16")
    trace = {key: np.zeros((horizon, cars), dt) for key, dt in
             (("reward", "f8"), ("progress", "f4"), ("kind", "i1"), ("hit", bool), ("red", bool))}
    trace["value"] = np.full((horizon + 1, cars), np.nan, "f4")
    stats = dict.fromkeys(("marked", "kept", "past_cut", "past_horizon", "focus_marked", "focus_past_cut",
                           "focus_past_horizon", "scored_ticks", "replay_slot_ticks", "contact", "red",
                           "target_sum", "progress_sum"), 0)
    stats["focus_starts"] = int(focused.sum())
    marks = []
    for tick in range(-warmup_ticks, horizon):
        paths, plain, own, value = _policy(brain, obs, device, tau)
        modes = own.clone()
        if tick >= 0:
            if spec.answer == "bootstrap":
                trace["value"][tick, alive] = value.cpu().numpy()[alive]
            switch = alive & (left == 0)
            leave = switch & (kept >= 0)
            kept[leave] = -1
            # Long answers have a single stretch. The horizon bounds all remaining own actions.
            left[leave] = horizon if spec.answer == "long" else spec.own
            begin = alive & (left == 0) & (kept == -1)
            kept[begin] = rng.integers(paths.shape[1], size=begin.sum())
            left[begin] = spec.hold
            holding = alive & (kept >= 0)
            forced = np.flatnonzero(holding)
            modes[torch.as_tensor(forced, device=device)] = torch.as_tensor(kept[forced], device=device)
            marked = np.flatnonzero(holding & (left >= spec.min_left) & ((tick + phase) % spec.every == 0))
            if len(marked) or (tick == 0 and not marks):
                # An empty batch preserves output shapes even if every mark is ineligible.
                recorded = {"obs_" + k: obs[k][marked].astype(bool if k.endswith("_mask") else "f2", copy=False)
                            for k in INPUTS}
                ix = torch.as_tensor(marked, device=device)
                plain_logits = plain[ix].detach().cpu().numpy()
                recorded.update(cand=kept[marked], left=left[marked], seed=seeds[pairs[marked, 0]],
                                scenario=pairs[marked, 0], start=pairs[marked, 1], focus=focused[marked],
                                speed=obs["ego"][marked, 0], logit=plain_logits.astype("f2"),
                                own_top=plain_logits.argmax(1), driver_top=own[ix].cpu().numpy())
                marks.append((tick, marked, recorded))
                stats["marked"] += len(marked)
                stats["focus_marked"] += int(focused[marked].sum())
        chosen = paths[torch.arange(cars, device=device), modes].detach().cpu().numpy()
        result = env.step(chosen)
        stats["replay_slot_ticks"] += cars
        if tick >= 0:
            terms = result.terms
            trace["reward"][tick] = _reward_at_endpoint(reward, result, limits, over_limit_cost)
            trace["progress"][tick] = terms["progress_m"]
            trace["hit"][tick] = terms["contacts"] > 0
            trace["red"][tick] = terms["red_lights"] > 0
            trace["kind"][tick] = np.select(
                [terms["vehicle_contacts"] + terms["cyclist_contacts"] > 0,
                 terms["pedestrian_contacts"] > 0, terms["object_contacts"] > 0], [1, 2, 3], default=0)
            left[alive] -= 1
            stats["scored_ticks"] += int(alive.sum())
            fatal = alive & fatal_events(terms)
            stop = alive & (fatal | result.done)
            ended[stop] = tick + 1
            reason[stop] = result.reason[stop]
            reason[fatal] = "fatal"
            if spec.answer == "bootstrap":
                # A full window ending at a covered time limit can use its *pre-reset* state.
                timed_out = stop & ~fatal & (result.reason == "horizon")
                if timed_out.any():
                    last = env.terminal_observation(result)
                    ix = timed_out[result.done]
                    _, _, _, final_values = _policy(brain, {k: v[ix] for k, v in last.items()}, device, tau)
                    trace["value"][tick + 1, timed_out] = final_values.cpu().numpy()
            alive[stop] = False
            if not alive.any():
                break
        obs = env.observe()
    arrays = _resolve(marks, trace, ended, reason, spec, reward.discount, stats)
    return arrays, stats


def _metadata_array(data):
    return np.asarray(json.dumps(data, allow_nan=False, sort_keys=True))


def _save_npz(path, arrays, metadata, compress=True):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".critic-", suffix=".tmp", delete=False) as f:
        staging = Path(f.name)
    try:
        save = np.savez_compressed if compress else np.savez
        with staging.open("wb") as f:
            save(f, **arrays, metadata=_metadata_array(metadata))
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _merge_npz(path, pieces, rows, metadata):
    """Concatenate NPY members inside a standard compressed NPZ, copying at most 1 MiB per read."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".critic-", suffix=".tmp", delete=False) as f:
        staging = Path(f.name)
    try:
        with ExitStack() as stack:
            sources = [stack.enter_context(ZipFile(p)) for p in pieces]
            merged = stack.enter_context(ZipFile(staging, "w", compression=ZIP_DEFLATED))
            for name in sources[0].namelist():
                if name == "metadata.npy":
                    continue
                with merged.open(name, "w", force_zip64=True) as dest:
                    for index, source in enumerate(sources):
                        with source.open(name) as src:
                            if np.lib.format.read_magic(src) != (1, 0):
                                raise ValueError("unexpected intermediate NPY member version")
                            shape, fortran, dtype = np.lib.format.read_array_header_1_0(src)
                            if fortran:
                                raise ValueError("expected C-contiguous intermediate arrays")
                            if index == 0:
                                np.lib.format.write_array_header_1_0(dest, dict(
                                    descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False,
                                    shape=(rows, *shape[1:])))
                            shutil.copyfileobj(src, dest, length=1024 * 1024)
            buf = io.BytesIO()
            np.save(buf, _metadata_array(metadata), allow_pickle=False)
            merged.writestr("metadata.npy", buf.getvalue())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _summary(totals, collection_seconds):
    rows = totals["kept"]
    return dict(totals, examples_per_second=rows / collection_seconds,
                slot_ticks_per_second=totals["replay_slot_ticks"] / collection_seconds,
                contact_fraction=totals["contact"] / rows if rows else None,
                red_fraction=totals["red"] / rows if rows else None,
                target_mean=totals["target_sum"] / rows if rows else None,
                progress_mean=totals["progress_sum"] / rows if rows else None)


def run(args):
    started = perf_counter()
    spec = Window.from_args(args)
    if min(args.chunks, args.cars, args.threads) < 1 or args.seed < 0 or args.warmup_ticks < 0:
        raise ValueError("chunks, cars and threads must be positive; seed and warmup must be nonnegative")
    if not 0 <= args.workers <= args.cars:
        raise ValueError("workers must be between zero and cars")
    share = args.focus_share if args.focus_share is not None else (.6 if args.focus else 0.)
    if not 0 <= share <= 1 or (share and args.focus is None):
        raise ValueError("focus-share must be in [0,1] and a positive share requires a focus list")
    cost = args.over_limit_cost
    if cost is None:
        cost = .03 if spec.answer == "long" else 0.
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("over-limit-cost must be finite and nonnegative")
    if args.tau is not None and (not np.isfinite(args.tau) or args.tau <= 0):
        raise ValueError("tau must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    file_output = args.out.suffix.lower() == ".npz"
    directory = args.out.parent if file_output else args.out
    directory.mkdir(exist_ok=True, parents=True)
    if file_output and args.out.exists():
        inputs = [args.init, args.map, args.focus, args.reward, args.eval_starts, *scenario_paths(args.bank, args.map)]
        if args.response not in (FITTED_RESPONSE_NAME, "follower-table"):
            inputs.append(Path(args.response))
        if args.out.resolve() in {path.resolve() for path in inputs if path is not None}:
            raise ValueError("example output would overwrite a collection input")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    reward = RewardConfig.load(args.reward)
    if args.episode_ticks is not None:
        reward = replace(reward, episode_ticks=args.episode_ticks)
    lane = None if args.lane_version is None else args.lane_version == "v2"
    brain, weights, lane = _starting_planner(args.init, lane)
    brain.to(args.device).eval().requires_grad_(False)
    if brain.critic is None and spec.answer == "bootstrap":
        raise ValueError("bootstrap answers require a planner checkpoint with an attached critic")
    tau = None if brain.critic is None else (args.tau or brain.config["critic"]["tau"])
    selection = load_selection(args.bank, args.map, args.eval_starts, args.train_seeds, args.eval_seeds)
    training = None if args.workers else selection.load_training()
    focus = None if args.focus is None else selection.load_focus(
        args.focus, 1., episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks, training=training)
    pool, seeds, limits = _prepare_starts(selection, training, reward.episode_ticks, args.warmup_ticks)
    options = dict(episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks,
                   split="train", pass_v2=lane, response=args.response, seed=args.seed)
    with args.init.open("rb") as f:
        planner_hash = hashlib.file_digest(f, "sha256").hexdigest()
    metadata = dict(schema="ado-kept-examples-1", **asdict(spec), discount=reward.discount, reward=asdict(reward),
                    target_definition="target = ret + discount**window * boot; ret includes the fatal transition; "
                                      "boot is the driver's raw greedy continuation value only for bootstrap",
                    over_limit_cost=cost, limit_tolerance_mps=.5, modes=brain.config["modes"],
                    seed=args.seed, tau=tau, warmup_ticks=args.warmup_ticks, pass_v2=bool(lane),
                    weights=weights, planner=args.init.name, planner_sha256=planner_hash,
                    cars=args.cars, chunks=args.chunks, workers=args.workers, response=str(args.response),
                    focus_share=share, focus_sha256=focus.content_sha256 if focus else None,
                    pool=selection.manifest)
    totals = {}
    collection_seconds, write_seconds = 0., 0.
    with ExitStack() as stack:
        if not file_output:
            stack.enter_context(_writer(directory))
            if any(directory.glob("chunk-*.npz")):
                raise ValueError("choose an empty shard directory to avoid mixing different collections")
        if args.workers:
            env = stack.enter_context(WorkerReplayEnv(selection.training_paths, args.map, args.cars,
                                                     workers=args.workers, **options))
        else:
            env = ReplayEnv(training, MapPack.load(args.map), args.cars, **options)
        piece_dir = directory
        if file_output and args.chunks > 1:
            piece_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".critic-parts-", dir=directory)))
        setup_seconds = perf_counter() - started
        pieces = []
        for chunk in range(args.chunks):
            begin = perf_counter()
            pairs, focused = _draw_starts(pool, focus, share, args.cars, rng)
            arrays, counts = collect_chunk(env, brain, args.device, pairs, focused, seeds, limits, reward,
                                          spec, rng, tau=tau, warmup_ticks=args.warmup_ticks,
                                          over_limit_cost=cost)
            seconds = perf_counter() - begin
            collection_seconds += seconds
            for k, val in counts.items():
                totals[k] = totals.get(k, 0) + val
            target = args.out if file_output and args.chunks == 1 else piece_dir / f"chunk-{chunk:05d}.npz"
            begin = perf_counter()
            _save_npz(target, arrays, dict(metadata, chunk=chunk, stats=_summary(counts, seconds)),
                      compress=not file_output or args.chunks == 1)
            pieces.append(target)
            write_seconds += perf_counter() - begin
            del arrays
            print(json.dumps(dict(chunk=chunk, **_summary(counts, seconds))), flush=True)
        summary = _summary(totals, collection_seconds)
        if file_output and args.chunks > 1:
            begin = perf_counter()
            _merge_npz(args.out, pieces, totals["kept"], dict(metadata, stats=summary))
            write_seconds += perf_counter() - begin
    elapsed = perf_counter() - started
    report = dict(summary, setup_seconds=setup_seconds, write_seconds=write_seconds, elapsed_seconds=elapsed,
                  collection_seconds=collection_seconds, end_to_end_examples_per_second=totals["kept"] / elapsed)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report

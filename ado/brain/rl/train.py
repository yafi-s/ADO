"""Train the planner's path choice with PPO in the batched replay environment."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, fields, replace
from importlib import import_module
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import random
from time import perf_counter

import numpy as np
import torch

from ..replay import MapPack, ReplayEnv
from ..replay.fitted_response import FITTED_RESPONSE_NAME
from ..replay.runner import _load_checkpoint
from ..train import export
from .checkpoint import (capture_rng, latest, replay_state, restore_replay, restore_rng,
                         save_last, save_start, update_best)
from .inputs import SupervisedBatches, archive_id, load_selection, seed_range
from .learner import Learner, PPOConfig
from .reward import RewardConfig
from .rollout import TrackReturns, collect, evaluate


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--bank", type=Path, required=True, help="directory of scenario NPZ files")
    p.add_argument("--map", type=Path, required=True, help="matching town map pack")
    p.add_argument("--init", type=Path, help="imitation or RL planner checkpoint, required on a fresh run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="restore the latest completed iteration in --out")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--amp", action="store_true", help="CUDA FP16 autocast for planner inference")
    p.add_argument("--score-cache", action=argparse.BooleanOptionalAction, default=True,
                   help="reuse collection features for score-only PPO updates")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--env-workers", type=int, default=0, help="host replay processes, or zero for in-process replay")
    p.add_argument("--horizon", type=int, default=64, help="physical vector steps per collection")
    p.add_argument("--warmup-ticks", type=int, default=20, help="unscored replay ticks before each release")
    p.add_argument("--hold-ticks", type=int, default=1, help="scored ticks per sampled collection choice")
    p.add_argument("--iters", type=int, required=True, help="total iterations including those already completed")
    p.add_argument("--threads", type=int, default=2, help="intra-op CPU threads")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--train-seeds", type=seed_range, help="inclusive FIRST:LAST or N, with evaluation seeds held out")
    p.add_argument("--eval-seeds", type=seed_range, help="restrict fixed starts to these training-split seeds")
    p.add_argument("--eval-starts", type=Path, required=True, help="fixed JSON list of {scenario, tick} pairs")
    p.add_argument("--focus-starts", type=Path, help="JSON list of training releases to sample more frequently")
    p.add_argument("--focus-share", type=float, default=0., help="probability of drawing a listed training release")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--select-by", choices=("safety", "return", "progress"), default="safety")
    p.add_argument("--progress-basis", choices=("total", "per-hour"), default="total",
                   help="progress measure for the eligibility floor, ranking and tiebreaks")
    p.add_argument("--min-progress-fraction", type=float, default=.9)
    p.add_argument("--lane-version", choices=("v1", "v2"), help="specify for older checkpoints without lane metadata")
    p.add_argument("--response", default=FITTED_RESPONSE_NAME,
                   help="ado-ego-response-1, follower-table, or a response parameter JSON file")
    p.add_argument("--reward", type=Path, help="JSON overrides of the packaged reward settings")
    p.add_argument("--episode-ticks", type=int, help="override the reward config's episode length")
    p.add_argument("--supervised", type=Path, help="optional folder of logged train-*.npz imitation batches")
    p.add_argument("--no-export", action="store_true",
                   help="skip the ONNX exports at the end, for an environment without onnx and onnxruntime")
    for field in fields(PPOConfig):
        choices = ("score", "decoder", "all") if field.name == "scope" else None
        p.add_argument("--" + field.name.replace("_", "-"), type=type(field.default),
                       default=field.default, choices=choices)
    return p


def selection_key(metrics, baseline, rule, fraction, basis="total"):
    """Return a higher-is-better key, or None for a progress-ineligible checkpoint."""
    field = "progress_m" if basis == "total" else "progress_m_per_hour"
    progress = metrics[field]
    if not metrics["valid_ticks"] or progress < fraction * baseline[field]:
        return None
    events = metrics["contacts_per_hour"] + metrics["red_lights_per_hour"]
    if rule == "safety":
        return -events, progress
    if rule == "return":
        return metrics["mean_episode_return"], -events, progress
    return progress, -events


@contextmanager
def _writer(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".rl-writer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"another process is writing {folder}") from error
        yield


def _json_line(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"


def _append(path, row):
    with path.open("ab") as stream:
        stream.write(_json_line(row).encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def _recover_log(path, iteration, row):
    """A checkpoint is committed first. Repair a missing or partial final log append."""
    last = 0
    if path.exists():
        with path.open("rb+") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    stream.truncate(offset)
                    break
                if json.loads(line)["iteration"] != last + 1:
                    raise ValueError("iteration log is out of sequence")
                last += 1
    if last == iteration:
        return
    if last == iteration - 1 and row is not None:
        _append(path, row)
        return
    raise ValueError("iteration log and saved checkpoint belong to different histories")


def _starting_planner(path, lane):
    # Final imitation checkpoints keep the lane setting in the paired run report.
    report_path = path.with_name("metrics.json")
    if lane is not None or path.name != "checkpoint.pt" or not report_path.is_file():
        return _load_checkpoint(path, lane)
    try:
        return _load_checkpoint(path, None)
    except ValueError:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        hint = report.get("arguments", {}).get("pass_v2")
        if not isinstance(hint, bool):
            raise
        # Compare stored configs before the loader upgrades a legacy scene or supplies defaults.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if report.get("config") != checkpoint["config"]:
            raise ValueError("metrics.json differs from the initial planner config; specify --lane-version")
        return _load_checkpoint(path, hint)


def export_planner(brain, path, observation, lane, threads):
    """Publish a single planner after checking its ONNX paths and logits against PyTorch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    example = {name: torch.from_numpy(array[:2]) for name, array in observation.items()}
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as staged:
        staging = Path(staged.name)
    try:
        with torch.random.fork_rng(devices=[]):
            error = export(brain, staging, example, pass_v2=lane, threads=threads)
        if not math.isfinite(error) or error > 1e-2:
            raise ValueError(f"{path.name} ONNX differs from the checkpoint by {error:.6g}")
        staging.replace(path)
        return error
    finally:
        staging.unlink(missing_ok=True)


def _export_planners(out, observation, lane, threads):
    for name, source in (("best", out / "best.pt"), ("last", latest(out))):
        brain, _, _ = _load_checkpoint(source, lane)
        export_planner(brain, out / f"{name}.onnx", observation, lane, threads)


def run(args):
    if min(args.envs, args.horizon, args.hold_ticks, args.threads, args.eval_every, args.eval_batch) < 1:
        raise ValueError("batch sizes, threads, hold-ticks and intervals must be positive")
    if args.iters < 0 or args.warmup_ticks < 0:
        raise ValueError("iters and warmup-ticks must be nonnegative")
    if not 0 <= args.env_workers <= args.envs:
        raise ValueError("env-workers must be between zero and the number of training slots")
    if not 0 <= args.focus_share <= 1 or (args.focus_share and args.focus_starts is None):
        raise ValueError("focus-share must be in [0, 1] and a positive share requires --focus-starts")
    if args.amp and args.device != "cuda":
        raise ValueError("--amp requires a CUDA device")
    if args.seed < 0 or not 0 <= args.min_progress_fraction <= 1:
        raise ValueError("seed must be nonnegative and min-progress-fraction in [0, 1]")
    if not args.resume and args.init is None:
        raise ValueError("a fresh run needs --init")
    for dependency in () if args.no_export else ("onnx", "onnxruntime"):
        try:
            import_module(dependency)
        except ImportError as error:
            raise ValueError(f"{dependency} must be installed to export the completed run "
                             "(or pass --no-export and export the checkpoints elsewhere)") from error
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    cfg = PPOConfig(**{f.name: getattr(args, f.name) for f in fields(PPOConfig)})
    if bool(cfg.supervised_coef) != (args.supervised is not None):
        raise ValueError("--supervised and a positive --supervised-coef must be given together")
    reward = RewardConfig.load(args.reward)
    if args.episode_ticks is not None:
        reward = replace(reward, episode_ticks=args.episode_ticks)
    out = args.out
    with _writer(out), ExitStack() as resources:
        reserved = ("start.pt", "best.pt", "last.pt", "last-1.pt", "last-2.pt", "metrics.jsonl",
                    "baseline.json", "best.onnx", "last.onnx")
        if not args.resume and any((out / name).exists() for name in reserved):
            raise ValueError("run outputs already exist here; use --resume or a fresh --out directory")
        initial = out / "start.pt" if args.resume else args.init
        lane = None if args.lane_version is None else args.lane_version == "v2"
        brain, weights, lane = _starting_planner(initial, lane)
        learner = Learner(brain, cfg, args.device, score_cache=args.score_cache, amp=args.amp)
        pools = load_selection(args.bank, args.map, args.eval_starts, args.train_seeds, args.eval_seeds)
        training = pools.load_training() if not args.env_workers else None
        focus = None
        if args.focus_starts is not None:
            focus = pools.load_focus(args.focus_starts, args.focus_share, episode_ticks=reward.episode_ticks,
                                     warmup_ticks=args.warmup_ticks, training=training)
        sampler = focus if focus is not None else "uniform"
        eval_width = min(args.eval_batch, len(pools.pairs))
        compact_eval = bool(args.env_workers or args.amp)
        common = dict(episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks, split="train",
                      pass_v2=lane, response=args.response)
        if args.env_workers:
            from .workers import WorkerReplayEnv

            env = resources.enter_context(WorkerReplayEnv(pools.training_paths, args.map, args.envs,
                                          workers=args.env_workers, sampler=sampler, seed=args.seed, **common))
            test = env.add_env(pools.evaluation_paths, args.map, eval_width, eager_observe=False, **common)
        else:
            town = MapPack.load(args.map)
            env = ReplayEnv(training, town, args.envs, sampler=sampler, seed=args.seed, **common)
            test = ReplayEnv(pools.load_evaluation(), town, eval_width, **common)
        tracker = TrackReturns(args.envs)
        supervised = SupervisedBatches(args.supervised, cfg.minibatch) if args.supervised else None
        response = args.response
        if response not in (FITTED_RESPONSE_NAME, "follower-table"):
            response = json.loads(Path(response).read_text(encoding="utf-8-sig"))
        settings = dict(format_version=2, ppo=asdict(cfg), reward=asdict(reward), inputs=pools.manifest,
                        map=archive_id(args.map), response=response, warmup_ticks=args.warmup_ticks,
                        hold_ticks=args.hold_ticks,
                        supervised={p.name: archive_id(p) for p in sorted(args.supervised.glob("train-*.npz"))}
                        if args.supervised else None, device=args.device, threads=args.threads, seed=args.seed,
                        envs=args.envs, horizon=args.horizon, lane_v2=lane, eval_batch=args.eval_batch,
                        eval_every=args.eval_every, select_by=args.select_by, progress_basis=args.progress_basis,
                        min_progress_fraction=args.min_progress_fraction)
        if args.env_workers:
            settings["env_workers"] = args.env_workers
        if args.amp:
            settings["amp"] = True
        if cfg.scope == "score":
            settings["score_cache"] = learner.score_cache
        if focus is not None:
            settings["focus"] = dict(sha256=focus.content_sha256, share=focus.probability, entries=focus.entry_count)

        def snapshot(iteration, row):
            return dict(state=learner.brain.state_dict(), config=learner.brain.config,
                        metrics={"evaluated_weights": "raw", "arguments": {"pass_v2": lane}}, pass_v2=lane,
                        epoch=iteration, iteration=iteration, value=learner.value.state_dict(),
                        optimizer=learner.optimizer.state_dict(), rng=capture_rng(learner.device),
                        replay=replay_state(env), tracker=tracker.state_dict(), settings=settings,
                        baseline=baseline, best_evaluation=best, best_iteration=best_iteration, row=row)

        if args.resume:
            last_path = latest(out)
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
            prior_settings = saved["settings"].copy()
            if cfg.scope == "score" and "score_cache" not in prior_settings:
                # Earlier score runs saved the raw observation of an unfinished
                # choice. Collection can encode it once with the frozen planner.
                prior_settings["score_cache"] = learner.score_cache
            if prior_settings != settings:
                raise ValueError("resume inputs or training settings differ from the checkpoint")
            if saved["config"].get("critic") != learner.brain.config.get("critic"):
                raise ValueError("resume candidate critic configuration differs from the starting planner")
            completed = saved["iteration"]
            if args.iters < completed:
                raise ValueError(f"the run already completed {completed} iterations")
            learner.brain.load_state_dict(saved["state"])
            learner.validate_score_cache()
            learner.value.load_state_dict(saved["value"])
            learner.optimizer.load_state_dict(saved["optimizer"])
            restore_replay(env, saved["replay"])
            tracker.load_state_dict(saved["tracker"])
            restore_rng(saved["rng"], learner.device)
            baseline, best, best_iteration = saved["baseline"], saved["best_evaluation"], saved["best_iteration"]
            if best_iteration == completed:
                update_best(out, last_path)
            elif not (out / "best.pt").exists():
                raise ValueError(f"missing best.pt for selected iteration {best_iteration}")
            _recover_log(out / "metrics.jsonl", completed, saved["row"])
            del saved
        else:
            baseline = evaluate(test, learner, pools.pairs, reward, compact=compact_eval)
            if not baseline["valid_ticks"]:
                raise ValueError("fixed evaluation starts contain zero scored driving ticks")
            baseline["initial_weights"] = weights
            best, best_iteration, completed = baseline, 0, 0
            update_best(out, save_start(out, snapshot(0, None)))
        baseline_file = out / ".baseline.json.tmp"
        baseline_file.write_text(_json_line(baseline), encoding="utf-8")
        baseline_file.replace(out / "baseline.json")
        # Attribute constructor starts to iteration one. A resumed run has
        # already logged all draws through its most recent saved iteration.
        previous_focus = 0
        if focus is not None and completed:
            previous_focus = env.focus_starts if args.env_workers else focus.focus_starts
        for iteration in range(completed + 1, args.iters + 1):
            start = perf_counter()
            samples, row = collect(env, learner, args.horizon, reward, tracker=tracker, hold_ticks=args.hold_ticks)
            if focus is not None:
                drawn = env.focus_starts if args.env_workers else focus.focus_starts
                row["focus_starts"] = drawn - previous_focus
                previous_focus = drawn
            learning = perf_counter()
            if row["decision_count"]:
                stats = learner.update(samples, supervised)
            else:
                stats = dict.fromkeys(("policy_loss", "value_loss", "supervised_loss", "clip_fraction",
                                       "path_distance_m", "anchor_kl", "choice_entropy", "choice_disagreement",
                                       "explained_variance"))
            if learner.device.type == "cuda":
                torch.cuda.synchronize(learner.device)
            elapsed = perf_counter() - start
            row.update(stats, iteration=iteration, collection_seconds=learning - start,
                       learn_seconds=elapsed - (learning - start), train_seconds=elapsed,
                       env_ticks_per_second=row["valid_ticks"] / elapsed,
                       physical_env_ticks_per_second=row["physical_ticks"] / elapsed)
            del samples
            if iteration % args.eval_every == 0:
                evaluating = perf_counter()
                metrics = evaluate(test, learner, pools.pairs, reward, compact=compact_eval)
                row.update(evaluation=metrics, evaluation_seconds=perf_counter() - evaluating)
                criterion = (args.select_by, args.min_progress_fraction, args.progress_basis)
                key = selection_key(metrics, baseline, *criterion)
                incumbent = selection_key(best, baseline, *criterion)
                if key is not None and (incumbent is None or key > incumbent):
                    best, best_iteration = metrics, iteration
            row["best_iteration"] = best_iteration
            path = save_last(out, snapshot(iteration, row))
            if best_iteration == iteration:
                update_best(out, path)
            _append(out / "metrics.jsonl", row)
            print(f"iteration {iteration}  {row['env_ticks_per_second']:.1f} scored ticks/s  "
                  f"{row['physical_env_ticks_per_second']:.1f} total ticks/s  "
                  f"contacts {row['contacts']}  red lights {row['red_lights']}  best {best_iteration}", flush=True)
        if not args.no_export:
            _export_planners(out, env.observe(), lane, args.threads)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()

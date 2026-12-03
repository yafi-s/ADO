"""Collect replay returns, fit a candidate-path critic, or drive a checkpoint at fixed starts."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json
import math
from pathlib import Path

from ..replay.bench import nonnegative, positive, save_evidence
from ..replay.fitted_response import FITTED_RESPONSE_NAME


def _drive_arguments(parser):
    parser.add_argument("--init", "--checkpoint", required=True, type=Path, help="ordinary planner checkpoint")
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--eval-starts", required=True, type=Path, help="fixed list of release ticks")
    parser.add_argument("--taus", "--tau", nargs="+", type=float, help="critic temperatures (default: 0.5 1 2)")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--batch-size", type=positive, default=64)
    parser.add_argument("--env-workers", type=nonnegative, default=0)
    parser.add_argument("--episode-ticks", type=positive)
    parser.add_argument("--warmup-ticks", type=nonnegative, default=20)
    parser.add_argument("--reward", type=Path, help="reward and episode configuration")
    parser.add_argument("--response", default=FITTED_RESPONSE_NAME)
    parser.add_argument("--lane-version", choices=("v1", "v2"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--json", type=Path, help="save per-temperature metrics and per-start obstacle outcomes")
    parser.add_argument("--onnx", type=Path, help="export the single selected temperature as a deployable planner")


def drive(args):
    import torch

    from ..replay import MapPack, ReplayEnv, Scenario, ScenarioBank
    from ..replay.runner import BatchedPolicy
    from .inputs import fixed_evaluation_files, scenario_paths
    from .obstacles import obstacle_summary
    from .reward import RewardConfig
    from .rollout import evaluate
    from .train import _starting_planner, export_planner

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    paths, names, pairs = fixed_evaluation_files(args.bank, args.map, args.eval_starts)
    if args.json is not None or args.onnx is not None:
        inputs = [args.init, args.map, args.eval_starts, args.reward, *scenario_paths(args.bank, args.map)]
        if args.response not in (FITTED_RESPONSE_NAME, "follower-table"):
            inputs.append(Path(args.response))
        if args.init.name == "checkpoint.pt":
            inputs.append(args.init.with_name("metrics.json"))
        outputs = [args.json, args.json.with_suffix(args.json.suffix + ".tmp")] if args.json is not None else []
        if args.onnx is not None:
            outputs.append(args.onnx)
        destinations = {f.resolve() for f in outputs}
        if len(destinations) != len(outputs) or destinations.intersection(f.resolve() for f in inputs if f):
            raise ValueError("output files must be separate from each other and the inputs")
    lane = None if args.lane_version is None else args.lane_version == "v2"
    brain, weights, lane = _starting_planner(args.init, lane)
    if brain.critic is None and args.taus:
        raise ValueError("a tau sweep requires a checkpoint fitted with a candidate critic")
    if args.onnx and args.taus and len(args.taus) != 1:
        raise ValueError("a single ONNX planner needs one temperature; pass one --tau or use the stored temperature")
    if args.onnx:
        for package in ("onnx", "onnxruntime"):
            try:
                import_module(package)
            except ImportError as error:
                raise ValueError(f"{package} must be installed for ONNX export") from error
    default_taus = [] if brain.critic is None else ([brain.config["critic"]["tau"]] if args.onnx else [.5, 1., 2.])
    taus = args.taus or default_taus
    if any(not math.isfinite(tau) or tau <= 0 for tau in taus):
        raise ValueError("each critic temperature must be finite and positive")
    reward = RewardConfig.load(args.reward)
    if args.episode_ticks is not None:
        reward = replace(reward, episode_ticks=args.episode_ticks)
    width = min(args.batch_size, len(pairs))
    options = dict(episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks,
                   pass_v2=lane, split=args.split, response=args.response)
    rows = []
    export_report = {}
    with ExitStack() as resources:
        if args.env_workers:
            from .workers import WorkerReplayEnv
            env = resources.enter_context(WorkerReplayEnv(paths, args.map, width, workers=min(args.env_workers, width),
                                                          eager_observe=False, **options))
        else:
            env = ReplayEnv(ScenarioBank(Scenario.load(p) for p in paths), MapPack.load(args.map), width, **options)
        for tau in (None, *taus):
            if tau is None and brain.critic is not None:
                model = deepcopy(brain)
                model.critic = None
                del model.config["critic"]
            else:
                model = brain
                if tau is not None:
                    model.set_critic_tau(tau)
            policy = BatchedPolicy(model, device=args.device, threads=args.threads, pass_v2=lane)
            metrics = evaluate(env, policy, pairs, reward, compact=bool(args.env_workers))
            metrics.setdefault("obstacles", obstacle_summary([]))
            rows.append(dict(tau=tau, **metrics))
            if args.json:
                counts = {k: v for k, v in metrics["obstacles"].items() if k != "starts"}
                print(json.dumps(dict(tau=tau, contacts=metrics["contacts"], contacts_per_hour=metrics["contacts_per_hour"],
                                      red_lights=metrics["red_lights"], progress_m=metrics["progress_m"],
                                      progress_m_per_hour=metrics["progress_m_per_hour"], obstacles=counts),
                                 allow_nan=False), flush=True)
            del policy, model
        if args.onnx is not None:
            error = export_planner(brain, args.onnx, env.reset(pairs[:width]), lane, args.threads)
            export_report = dict(onnx=str(args.onnx), onnx_max_abs_error=error)
    report = dict(checkpoint=str(args.init), evaluated_weights=weights, pass_v2=lane,
                  episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks, split=args.split,
                  starts=[dict(scenario=names[sid], tick=int(tick)) for sid, tick in pairs], runs=rows, **export_report)
    save_evidence(args.json, report)
    if args.json is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    return report


def main(argv=None):
    from . import critic_collect, critic_fit

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text, arguments, run in (
        ("collect", "collect kept-candidate replay examples", critic_collect.add_arguments, critic_collect.run),
        ("fit", "fit and save a planner with a candidate critic", critic_fit.add_arguments, critic_fit.run),
        ("drive", "evaluate plain scores and critic temperatures on identical starts", _drive_arguments, drive),
    ):
        sub = commands.add_parser(name, help=help_text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        arguments(sub)
        sub.set_defaults(run=run)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

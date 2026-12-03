"""Compare CUDA AMP and FP32 greedy choices on identical closed-loop replay inputs."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ..replay.bench import nonnegative, positive, save_evidence
from ..replay.data import seed_split
from ..replay.fitted_response import FITTED_RESPONSE_NAME
from .inputs import _read_starts, _within, scenario_paths, seed_range
from .learner import Learner, PPOConfig
from .reward import RewardConfig
from .rollout import evaluate
from .train import _starting_planner


class _PairedPolicy:
    def __init__(self, learner, warmup):
        self.learner = learner
        self.warmup = warmup
        self.batches = self.choices = self.matches = 0
        self.seconds = {False: 0., True: 0.}

    def _greedy(self, obs, amp):
        self.learner.amp = amp
        return self.learner.greedy(obs, return_modes=True)

    def greedy(self, obs):
        if not self.batches:
            for _ in range(self.warmup):
                self._greedy(obs, False)
                self._greedy(obs, True)
        results = {}
        # Alternate which precision runs first on a batch; each call copies the
        # chosen paths and indices back to the host before its timer stops.
        for amp in (False, True) if self.batches % 2 == 0 else (True, False):
            start = perf_counter()
            results[amp] = self._greedy(obs, amp)
            self.seconds[amp] += perf_counter() - start
        fp32_paths, fp32_modes = results[False]
        amp_paths, amp_modes = results[True]
        if (fp32_modes < 0).any() or (amp_modes < 0).any():
            raise ValueError("greedy planner returned nonfinite scores")
        if not np.isfinite(fp32_paths).all() or not np.isfinite(amp_paths).all():
            raise ValueError("greedy planner selected a nonfinite path")
        self.batches += 1
        self.choices += len(fp32_modes)
        self.matches += int(np.count_nonzero(fp32_modes == amp_modes))
        # Keep subsequent observations on a single FP32-driven trajectory.
        return fp32_paths

    def summary(self):
        fp32, amp = self.seconds[False], self.seconds[True]
        return dict(policy_batches=self.batches, matched_observations=self.choices,
                    agreeing_choices=self.matches, disagreeing_choices=self.choices - self.matches,
                    choice_agreement=self.matches / self.choices, fp32_policy_seconds=fp32,
                    amp_policy_seconds=amp, fp32_observations_per_second=self.choices / fp32,
                    amp_observations_per_second=self.choices / amp, amp_speedup=fp32 / amp)


def _select_bank(args):
    paths = scenario_paths(args.bank, args.map)
    names = tuple(p.relative_to(args.bank).as_posix() for p in paths)
    pairs = None
    if args.eval_starts is not None:
        _, fixed = _read_starts(args.eval_starts, names, "eval-starts")
        selected = sorted({sid for sid, _ in fixed})
        remap = {sid: row for row, sid in enumerate(selected)}
        pairs = np.array([(remap[sid], tick) for sid, tick in fixed], dtype=np.intp)
    else:
        selected = []
        for sid, path in enumerate(paths):
            # Filter archives using the small meta entry before loading scene arrays.
            with np.load(path, allow_pickle=False) as archive:
                if "meta" not in archive:
                    raise ValueError(f"{path} has no scenario metadata")
                seed = json.loads(archive["meta"].item())["seed"]
            if seed_split(seed) == args.split and _within(seed, args.eval_seeds):
                selected.append(sid)
    if not selected:
        raise ValueError(f"no scenario archives in the selected {args.split!r} split and seed range")
    bank = ScenarioBank(Scenario.load(paths[sid]) for sid in selected)
    if any(scenario.split != args.split or not _within(scenario.seed, args.eval_seeds)
           for scenario in bank.scenarios):
        raise ValueError("evaluation start list includes a scenario outside the selected split or seed range")
    return bank, tuple(names[sid] for sid in selected), pairs


def run(args):
    if args.split != "train" and args.eval_seeds is not None:
        raise ValueError("--eval-seeds selects held-out seeds in the replay training split")
    try:
        device = torch.device(args.device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid CUDA device {args.device!r}") from error
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA is required to compare the trainer's FP16 autocast with FP32")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    lane = None if args.lane_version is None else args.lane_version == "v2"
    brain, weights, lane = _starting_planner(args.checkpoint, lane)
    learner = Learner(brain, PPOConfig(), device)
    bank, names, pairs = _select_bank(args)
    count = len(pairs) if pairs is not None else (args.sample_starts or 32)
    env = ReplayEnv(bank, MapPack.load(args.map), min(args.batch_size, count), split=args.split,
                    episode_ticks=args.episode_ticks, warmup_ticks=args.warmup_ticks, pass_v2=lane,
                    response=args.response)
    if pairs is None:
        pairs = env.starts.sample(count, np.random.default_rng(args.seed))
    reward = replace(RewardConfig.load(), episode_ticks=args.episode_ticks)
    policy = _PairedPolicy(learner, args.timing_warmup)
    torch.cuda.synchronize(device)
    metrics = evaluate(env, policy, pairs, reward, compact=True)
    if policy.choices != metrics["physical_ticks"]:
        raise RuntimeError("paired inference must cover every requested physical action")
    return dict(policy.summary(), checkpoint=str(args.checkpoint), weights=weights, pass_v2=lane,
                bank=str(args.bank), map=str(args.map), split=args.split, seed=args.seed, device=str(device),
                gpu=torch.cuda.get_device_name(device), batch_size=env.batch_size, response=args.response,
                episode_ticks=args.episode_ticks, warmup_ticks=args.warmup_ticks, timing_warmup=args.timing_warmup,
                starts=[dict(scenario=names[sid], tick=int(tick)) for sid, tick in pairs], evaluation=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="imitation or RL planner checkpoint")
    parser.add_argument("--bank", type=Path, required=True, help="directory of scenario NPZ archives")
    parser.add_argument("--map", type=Path, required=True, help="matching town map pack")
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--eval-starts", type=Path, help="fixed JSON list of {scenario, tick} pairs")
    starts.add_argument("--sample-starts", type=positive, help="uniform legal starts with replacement; defaults to 32")
    parser.add_argument("--seed", type=nonnegative, default=17, help="RNG seed when sampling start positions")
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--eval-seeds", type=seed_range, help="limit starts to training-split seeds FIRST:LAST or N")
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--episode-ticks", type=positive, default=RewardConfig.load().episode_ticks)
    parser.add_argument("--warmup-ticks", type=nonnegative, default=20, help="unscored replay ticks before each release")
    parser.add_argument("--timing-warmup", type=nonnegative, default=2, help="untimed pairs on the first observation batch")
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--device", default="cuda", help="CUDA device such as cuda or cuda:0")
    parser.add_argument("--lane-version", choices=("v1", "v2"), help="for checkpoints without lane metadata")
    parser.add_argument("--response", default=FITTED_RESPONSE_NAME,
                        help="response name or parameter JSON path")
    parser.add_argument("--json", type=Path, help="save the comparison and start list as JSON")
    args = parser.parse_args(argv)
    try:
        if args.json is not None:
            inputs = [args.checkpoint, args.map, args.eval_starts, *scenario_paths(args.bank, args.map)]
            if args.checkpoint.name == "checkpoint.pt" and args.lane_version is None:
                inputs.append(args.checkpoint.with_name("metrics.json"))
            if args.response not in (FITTED_RESPONSE_NAME, "follower-table"):
                inputs.append(Path(args.response))
            outputs = {args.json.resolve(), args.json.with_suffix(args.json.suffix + ".tmp").resolve()}
            if outputs.intersection(path.resolve() for path in inputs if path is not None):
                raise ValueError("--json must be separate from the checkpoint, replay archives and other inputs")
        report = run(args)
        save_evidence(args.json, report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

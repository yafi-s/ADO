"""Benchmark full synthetic replay PPO iterations on CPU.

    python -m ado.brain.rl.bench --batch-sizes 64 256 --horizon 4 --warmup 1 --repeats 3
    python -m ado.brain.rl.bench --cli --json .local/brain-rl-cli-bench.json
    python -m ado.brain.rl.bench --throughput --help
    python -m ado.brain.rl.bench --amp-agreement --help

Each timed iteration collects a rollout and runs PPO when choices are ready,
including frozen anchor targets and post-update diagnostics. Fixture I/O, setup,
untimed training iterations, evaluation and checkpointing are outside the timer.
CLI mode instead times one complete training process per batch size, from
process launch through both ONNX exports, with fixed-start evaluation every
second iteration. Only synthetic fixture generation precedes the CLI timer.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from ..replay.bench import cpu_name, nonnegative, positive, save_evidence
from ..replay.fitted_response import FITTED_RESPONSE_NAME


TRAFFIC_SEEDS = (13, 14)
OPEN_SEEDS = (15, 16)
CLI_EVAL_SEEDS = (17, 18)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=positive, nargs="+", default=[64, 256])
    parser.add_argument("--horizon", type=positive, default=4, help="vector steps per PPO iteration")
    parser.add_argument("--warmup", type=positive, default=1, help="untimed full iterations in steady mode")
    parser.add_argument("--warmup-ticks", type=nonnegative, default=0,
                        help="unscored replay ticks at each reset (default 0 for short training timings)")
    parser.add_argument("--hold-ticks", type=positive, default=1, help="scored ticks per sampled collection choice")
    parser.add_argument("--repeats", type=positive, default=3, help="timed training iterations per batch size")
    parser.add_argument("--threads", type=positive, default=2, help="math threads for the single CPU worker")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cli", action="store_true", help="time the full training CLI, including eval and disk I/O")
    parser.add_argument("--json", type=Path, help="save per-iteration timings and diagnostics")
    return parser.parse_args(argv)


def _without_traffic(capture):
    return replace(capture, actors=capture.actors[:, :0], actor_kind=capture.actor_kind[:, :0],
                   actor_id=capture.actor_id[:, :0], lights=capture.lights[:, :0],
                   light_state=capture.light_state[:, :0], light_id=capture.light_id[:, :0],
                   light_seen=capture.light_seen[:, :0],
                   route_signals=capture.route_signals[:0])


def _iteration(env, learner, horizon, reward, tracker, hold_ticks):
    from .rollout import collect

    start = perf_counter()
    samples, rollout = collect(env, learner, horizon, reward, tracker=tracker, hold_ticks=hold_ticks)
    collected = perf_counter()
    choices = rollout["decision_count"]
    if choices != len(samples["actions"]):
        raise RuntimeError("rollout decision count differs from PPO row count")
    diagnostics = learner.update(samples) if choices else None
    wall = perf_counter() - start
    phases = {key: rollout[f"{key}_seconds"] for key in ("observe", "model", "step")}
    phases["learn"] = wall - (collected - start)
    phases["overhead"] = wall - sum(phases.values())
    if phases["overhead"] < 0:
        raise RuntimeError("phase timings overlap")
    return dict(wall_s=wall, physical_ticks=rollout["physical_ticks"], valid_ticks=rollout["valid_ticks"],
                decision_count=choices,
                phase_s=phases, episodes=rollout["episodes"], diagnostics=diagnostics)


def _run_case(bank, map_pack, reward, ppo, batch_size, args):
    import torch

    from ..model import Brain
    from ..replay import ReplayEnv
    from .learner import Learner
    from .rollout import TrackReturns

    torch.manual_seed(args.seed)
    learner = Learner(Brain(), ppo, device="cpu")
    env = ReplayEnv(bank, map_pack, batch_size, episode_ticks=reward.episode_ticks, seed=args.seed,
                    split="train", pass_v2=True, sampler="uniform", warmup_ticks=args.warmup_ticks)
    tracker = TrackReturns(batch_size)
    traffic_count = int((env.scenario_ids < len(TRAFFIC_SEEDS)).sum())
    print(f"B={batch_size} starting {args.warmup} untimed and {args.repeats} timed iterations.", flush=True)
    for _ in range(args.warmup):
        _iteration(env, learner, args.horizon, reward, tracker, args.hold_ticks)
    rows = [_iteration(env, learner, args.horizon, reward, tracker, args.hold_ticks) for _ in range(args.repeats)]
    wall = sum(row["wall_s"] for row in rows)
    valid = sum(row["valid_ticks"] for row in rows)
    physical = sum(row["physical_ticks"] for row in rows)
    choices = sum(row["decision_count"] for row in rows)
    phases = {key: sum(row["phase_s"][key] for row in rows) for key in rows[0]["phase_s"]}
    model = dict(config=learner.brain.config, parameters=sum(p.numel() for p in learner.brain.parameters()),
                 dtype=str(next(learner.brain.parameters()).dtype), initialization="seeded random")
    return dict(batch_size=batch_size, model=model, initial_traffic_slots=traffic_count,
                initial_open_slots=batch_size - traffic_count, wall_s=wall, valid_ticks=valid,
                physical_ticks=physical, valid_ticks_per_s=valid / wall, physical_ticks_per_s=physical / wall,
                decision_count=choices, decisions_per_s=choices / wall,
                ppo_updates=sum(row["decision_count"] > 0 for row in rows),
                median_iteration_valid_ticks_per_s=median(row["valid_ticks"] / row["wall_s"] for row in rows),
                phase_s=phases, phase_pct={key: 100 * elapsed / wall for key, elapsed in phases.items()},
                iterations=rows)


def _cli_inputs(folder, capture_ticks, episode_ticks, warmup_ticks, seed):
    import numpy as np
    import torch

    from ..model import Brain
    from ..replay import Scenario
    from ..replay.synthetic import write_synthetic

    bank = folder / "bank"
    paths, map_path = write_synthetic(bank, seeds=(*TRAFFIC_SEEDS, *OPEN_SEEDS, *CLI_EVAL_SEEDS),
                                      ticks=capture_ticks)
    fixed = []
    requested_starts = dict(zip(CLI_EVAL_SEEDS, (20, 26)))
    for path in paths:
        capture = Scenario.load(path)
        if capture.seed in requested_starts:
            preferred = requested_starts[capture.seed] + warmup_ticks
            legal = capture.valid_starts(episode_ticks, warmup_ticks)
            if not len(legal):
                raise ValueError(f"synthetic evaluation capture {capture.seed} has no legal starts")
            tick = int(legal[np.argmin(np.abs(legal - preferred))])
            fixed.append(dict(scenario=path.name, tick=tick))
        if capture.seed in OPEN_SEEDS:
            empty = _without_traffic(capture)
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
            for name in ("actors", "actor_kind", "actor_id", "lights", "light_state", "light_id", "light_seen",
                         "route_signals"):
                arrays[name] = getattr(empty, name)
            np.savez_compressed(path, **arrays)
    starts = folder / "starts.json"
    starts.write_text(json.dumps(fixed), encoding="utf-8")
    torch.manual_seed(seed)
    brain = Brain()
    initial = folder / "initial.pt"
    torch.save(dict(config=brain.config, state=brain.state_dict(), pass_v2=True), initial)
    return ["--bank", str(bank), "--map", str(map_path), "--eval-starts", str(starts), "--init", str(initial)], fixed


def _cli_case(folder, inputs, batch_size, args):
    out = folder / f"batch-{batch_size}"
    launcher = ("import runpy, torch; torch.set_num_interop_threads(1); "
                "runpy.run_module('ado.brain.rl.train', run_name='__main__', alter_sys=True)")
    command = [sys.executable, "-c", launcher, *inputs, "--out", str(out), "--envs", str(batch_size),
               "--horizon", str(args.horizon), "--iters", str(args.repeats), "--threads", str(args.threads),
               "--warmup-ticks", str(args.warmup_ticks), "--hold-ticks", str(args.hold_ticks),
               "--seed", str(args.seed), "--eval-every", "2", "--eval-batch", "2"]
    env = dict(os.environ, TMP=str(folder), TEMP=str(folder), TMPDIR=str(folder))
    priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    print(f"B={batch_size} starting full CLI ({args.repeats} training iterations).", flush=True)
    start = perf_counter()
    subprocess.run(command, env=env, creationflags=priority, check=True)
    wall = perf_counter() - start
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["iteration"] for row in rows] != list(range(1, args.repeats + 1)):
        raise RuntimeError("CLI benchmark is missing training iteration logs")
    artifacts = ("start.pt", "best.pt", "best.onnx", "last.onnx", *["last.pt", "last-1.pt", "last-2.pt"][:args.repeats])
    artifact_bytes = {name: (out / name).stat().st_size for name in artifacts}
    baseline = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    valid = sum(row["valid_ticks"] for row in rows)
    physical = sum(row["physical_ticks"] for row in rows)
    choices = sum(row["decision_count"] for row in rows)
    train_s = sum(row["train_seconds"] for row in rows)
    phases = {name: sum(row.get(f"{name}_seconds", 0.) for row in rows)
              for name in ("observe", "model", "step", "learn", "evaluation")}
    phases["train_overhead"] = train_s - sum(phases[name] for name in ("observe", "model", "step", "learn"))
    phases["setup_baseline_export_io"] = wall - train_s - phases["evaluation"]
    return dict(batch_size=batch_size, wall_s=wall, train_s=train_s, valid_ticks=valid, physical_ticks=physical,
                valid_ticks_per_s=valid / wall, physical_ticks_per_s=physical / wall,
                decision_count=choices, decisions_per_s=choices / wall,
                ppo_updates=sum(row["decision_count"] > 0 for row in rows),
                training_only_valid_ticks_per_s=valid / train_s, phase_s=phases,
                phase_pct={name: 100 * value / wall for name, value in phases.items()},
                baseline_valid_ticks=baseline["valid_ticks"],
                periodic_eval_valid_ticks=[row["evaluation"]["valid_ticks"] for row in rows if "evaluation" in row],
                artifacts_bytes=artifact_bytes, iterations=rows)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--throughput" in argv:
        from .throughput import main as throughput
        argv.remove("--throughput")
        return throughput(argv)
    if "--amp-agreement" in argv:
        from .agreement import main as agreement
        argv.remove("--amp-agreement")
        return agreement(argv)
    args = options(argv)
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = str(args.threads)

    import numpy as np
    import torch

    from ..replay import MapPack, Scenario, ScenarioBank
    from ..replay.data import DT
    from ..replay.synthetic import write_synthetic
    from .learner import PPOConfig
    from .reward import RewardConfig

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    reward = RewardConfig.load()
    ppo = PPOConfig()
    capture_ticks = reward.episode_ticks + args.warmup_ticks + 74
    scratch = Path(__file__).resolve().parents[3] / ".local"
    scratch.mkdir(exist_ok=True)
    payload = dict(started_utc=datetime.now(timezone.utc).isoformat(), processor=cpu_name(),
                   logical_cpus=os.cpu_count(), system=platform.system(), python=platform.python_version(),
                   torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                   interop_threads=torch.get_num_interop_threads(), seed=args.seed, ppo=asdict(ppo),
                   data="generated synthetic replay", sampler="uniform", split="train", pass_v2=True,
                   response=FITTED_RESPONSE_NAME,
                   traffic_seeds=TRAFFIC_SEEDS, open_seeds=OPEN_SEEDS, capture_ticks=capture_ticks, step_s=DT,
                   episode_ticks=reward.episode_ticks, horizon=args.horizon, warmup=0 if args.cli else args.warmup,
                   replay_warmup_ticks=args.warmup_ticks, hold_ticks=args.hold_ticks,
                   repeats=args.repeats, mode="cli" if args.cli else "steady", runs=[])
    with TemporaryDirectory(dir=scratch, prefix="ppo-bench-") as folder:
        if args.cli:
            inputs, fixed = _cli_inputs(Path(folder), capture_ticks, reward.episode_ticks, args.warmup_ticks, args.seed)
            payload.update(excluded="synthetic fixture and initial checkpoint creation", eval_every=2,
                           eval_starts=fixed, eval_seeds=CLI_EVAL_SEEDS,
                           child_priority="below normal" if os.name == "nt" else "inherited")
        else:
            paths, map_path = write_synthetic(folder, seeds=(*TRAFFIC_SEEDS, *OPEN_SEEDS), ticks=capture_ticks)
            captures = [Scenario.load(path) for path in paths]
            bank = ScenarioBank(row if row.seed in TRAFFIC_SEEDS else _without_traffic(row) for row in captures)
            map_pack = MapPack.load(map_path)
            payload["excluded"] = "fixture I/O, setup, untimed iterations, evaluation and checkpointing"
        print(f"CPU synthetic PPO on {payload['processor']}, {args.threads} math threads, "
              f"H={args.horizon}, {ppo.scope} scope, {ppo.epochs} epochs, minibatch {ppo.minibatch}, "
              f"replay warmup {args.warmup_ticks} ticks, hold {args.hold_ticks} ticks.", flush=True)
        for size in args.batch_sizes:
            if args.cli:
                run = _cli_case(Path(folder), inputs, size, args)
            else:
                run = _run_case(bank, map_pack, reward, ppo, size, args)
            payload["runs"].append(run)
            save_evidence(args.json, payload)
            phases = ", ".join(f"{key} {seconds:.3f}s ({run['phase_pct'][key]:.1f}%)"
                               for key, seconds in run["phase_s"].items())
            print(f"B={size} {run['wall_s']:.3f}s total, "
                  f"{run['valid_ticks']}/{run['physical_ticks']} scored/physical ticks, "
                  f"{run['valid_ticks_per_s']:.1f}/{run['physical_ticks_per_s']:.1f} scored/physical ticks/s, "
                  f"{run['decision_count']} PPO choices, {run['ppo_updates']} updates\n"
                  f"  {phases}", flush=True)
    return payload


if __name__ == "__main__":
    main()

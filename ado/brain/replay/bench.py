"""Measure closed-loop throughput on generated replay drives.

    python -m ado.brain.replay.bench
    python -m ado.brain.replay.bench --batch-sizes 64 --ticks 4 --repeats 1
    python -m ado.brain.replay.bench --mode model --device cuda:0 --amp

Each vector step advances every slot by 0.1 simulated seconds. The planner
runs on every tick. Scored throughput excludes episode warm-up transitions
from its numerator. Both rates use the entire timed wall-clock interval.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter


TARGET_ENV_TICKS_PER_SECOND = 2500


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", platform.machine())


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=positive, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--mode", choices=["both", "env", "model"], default="both")
    parser.add_argument("--threads", type=positive, default=2, help="CPU math threads; one benchmark at a time")
    parser.add_argument("--ticks", type=positive, default=25, help="timed vector steps per repeat")
    parser.add_argument("--warmup", type=positive, default=2, help="untimed vector steps before measurement")
    parser.add_argument("--repeats", type=positive, default=4)
    parser.add_argument("--episode-ticks", type=positive, default=80, help="scored transitions per episode horizon")
    parser.add_argument("--warmup-ticks", type=nonnegative, default=20,
                        help="logged transitions before each episode's release (0 disables)")
    parser.add_argument("--device", default="cpu", help="torch planner device, e.g. cpu or cuda:0")
    parser.add_argument("--amp", action="store_true", help="use FP16 autocast on a CUDA planner")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, help="write machine-readable evidence after each configuration")
    args = parser.parse_args(argv)
    if args.amp and (args.mode == "env" or args.device.partition(":")[0] != "cuda"):
        parser.error("--amp requires a CUDA device and model mode")
    return args


def token_counts(obs):
    counts = {}
    for name in ("agent", "lane", "control"):
        per_slot = obs[name + "_mask"].sum(axis=1)
        counts[name] = dict(min=int(per_slot.min()), mean=float(per_slot.mean()), max=int(per_slot.max()))
    return counts


def summarize(samples):
    ticks = sum(sample["env_ticks"] for sample in samples)
    scored = sum(sample["scored_ticks"] for sample in samples)
    steps = sum(sample["vector_steps"] for sample in samples)
    duration = sum(sample["wall_s"] for sample in samples)
    phases = {key: sum(sample["phase_s"][key] for sample in samples) for key in samples[0]["phase_s"]}
    milliseconds = {key: 1000 * value / steps for key, value in phases.items()}
    rate = ticks / duration
    return dict(env_ticks=ticks, wall_s=duration, env_ticks_per_s=rate,
                scored_ticks=scored, warmup_ticks=ticks - scored, scored_ticks_per_s=scored / duration,
                scored_fraction=scored / ticks, vector_steps=steps,
                median_repeat_env_ticks_per_s=median(s["env_ticks"] / s["wall_s"] for s in samples),
                reset_slots=sum(sample["reset_slots"] for sample in samples),
                phase_s=phases, phase_pct={key: 100 * value / duration for key, value in phases.items()},
                mean_vector_step_ms=1000 * duration / steps, phase_ms_per_vector_step=milliseconds,
                nonmodel_ms_per_vector_step=1000 * (duration - phases["policy"]) / steps,
                policy_transfer_model_argmax_ms_per_vector_step=milliseconds["policy"],
                target_achieved=rate >= TARGET_ENV_TICKS_PER_SECOND,
                scored_target_achieved=scored / duration >= TARGET_ENV_TICKS_PER_SECOND, samples=samples)


def save_evidence(path, payload):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_case(bank, map_pack, policy, batch_size, args):
    import numpy as np

    from .. import scene
    from .env import ReplayEnv

    env = ReplayEnv(bank, map_pack, batch_size, episode_ticks=args.episode_ticks, seed=args.seed,
                    split="train", pass_v2=True, sampler="uniform", profile=True, warmup_ticks=args.warmup_ticks)
    fixed = np.zeros((batch_size, scene.FUTURE_STEPS, 2), dtype=np.float32)
    fixed[:, :, 0] = np.arange(1, scene.FUTURE_STEPS + 1) * scene.FUTURE_DT * 4.0
    initial_counts = token_counts(env.observe())
    starts = np.column_stack((env.scenario_ids, env.start_ticks))
    distinct_starts = len(np.unique(starts, axis=0))

    synchronize = None
    if policy is not None and args.device.partition(":")[0] == "cuda":
        from torch.cuda import synchronize

    def sample(steps):
        timing_start = env.timings.copy()
        policy_s = 0.0
        reset_slots = 0
        warmup_ticks = 0
        if synchronize is not None:
            synchronize(args.device)
        start = perf_counter()
        for _ in range(steps):
            obs = env.observe()
            if policy is None:
                paths = fixed
            else:
                before_policy = perf_counter()
                paths = policy.act(obs)
                if synchronize is not None:
                    synchronize(args.device)
                policy_s += perf_counter() - before_policy
            result = env.step(paths)
            reset_slots += int(np.count_nonzero(result.done))
            warmup_ticks += int(np.count_nonzero(result.warmup))
        wall = perf_counter() - start
        phases = {key: env.timings[key] - timing_start.get(key, 0.0)
                  for key in ("observation", "world", "scoring")}
        phases["policy"] = policy_s
        phases["other"] = wall - sum(phases.values())
        if phases["other"] < -1e-7:
            raise RuntimeError("profiled intervals overlap or extend outside the timed steps")
        ticks = batch_size * steps
        return dict(env_ticks=ticks, scored_ticks=ticks - warmup_ticks, warmup_ticks=warmup_ticks,
                    vector_steps=steps, wall_s=wall, reset_slots=reset_slots, phase_s=phases)

    sample(args.warmup)
    result = summarize([sample(args.ticks) for _ in range(args.repeats)])
    legal = [dict(seed=bank.scenarios[i].seed, count=len(rows), first=int(rows[0]), last=int(rows[-1]))
             for i, rows in env.starts.starts.items() if len(rows)]
    result.update(mode="model" if policy is not None else "env", batch_size=batch_size, legal_release_ranges=legal,
                  response=type(env.response).__name__, initial_active_tokens=initial_counts,
                  distinct_initial_scenario_ticks=distinct_starts,
                  initial_scenarios=len(np.unique(starts[:, 0])))
    if policy is None:
        result["target_achieved"] = result["scored_target_achieved"] = None
    return result


def main(argv=None):
    args = options(argv)
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = str(args.threads)

    import numpy as np
    from .data import DT, MapPack, Scenario, ScenarioBank
    from .synthetic import write_synthetic

    modes = ["env", "model"] if args.mode == "both" else [args.mode]
    policy = None
    model_setup = None
    if "model" in modes:
        import torch
        from ..model import Brain
        from .runner import BatchedPolicy

        torch.set_num_threads(args.threads)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.manual_seed(args.seed)
        model = Brain().eval()
        policy = BatchedPolicy(model, device=args.device, amp=args.amp, pass_v2=True)
        model_setup = dict(config=model.config, parameters=sum(p.numel() for p in model.parameters()),
                           dtype=str(next(model.parameters()).dtype), torch=str(torch.__version__),
                           device=str(next(model.parameters()).device), autocast="float16" if args.amp else None,
                           threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                           initialization="random", choice="highest logit", forward_interval_s=DT,
                           forward_batch="all slots")

    work_dir = Path(".local/replay-round2")
    work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as folder:
        # Leave room for idle exclusions, logged history, scored horizon and varied releases.
        fixture_ticks = max(200, args.warmup_ticks + args.episode_ticks + 100)
        scenarios = []
        for i, (actors, lights) in enumerate((("world", "world"), ("world", "readable"),
                                               ("perceived", "world"), ("perceived", "readable"))):
            seeds = (13 + 2 * i, 14 + 2 * i)
            paths, map_path = write_synthetic(Path(folder) / str(i), seeds=seeds, ticks=fixture_ticks,
                                              scope=actors, light_scope=lights)
            scenarios.extend(Scenario.load(path) for path in paths)
        bank = ScenarioBank(scenarios)
        map_pack = MapPack.load(map_path)  # All synthetic captures share the same town.
        fixture_info = [dict(seed=s.seed, ticks=len(s), actor_scope=s.scope_actors, light_scope=s.scope_lights,
                             actor_slots=s.actors.shape[1], light_slots=s.lights.shape[1],
                             seen_truth_mismatches=int(np.count_nonzero(s.light_seen != s.light_state)))
                        for s in scenarios]
        payload = dict(started_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                       numpy=np.__version__, system=platform.system(), processor=cpu_name(),
                       logical_cpus=os.cpu_count(), requested_threads=args.threads, seed=args.seed,
                       data="generated synthetic replay", split="train", fixtures=fixture_info, pass_v2=True,
                       map_lane_pieces=len(map_pack.pieces_v2), step_s=DT, episode_ticks=args.episode_ticks,
                       warmup_steps=args.warmup, episode_warmup_ticks=args.warmup_ticks,
                       steps_per_repeat=args.ticks, repeats=args.repeats,
                       throughput="env_ticks includes all ticks; scored_ticks excludes episode warm-up",
                       policy_phase="validation, packing, transfer, forward, argmax, finite checks and host return",
                       target_env_ticks_per_s=TARGET_ENV_TICKS_PER_SECOND, model=model_setup, runs=[],
                       other_phase="step/loop dispatch, reset work outside the three profiled sections and accounting")
        print(f"Synthetic replay, planner device {args.device}, {args.threads} CPU threads, {DT:g} s per tick, "
              f"v2 lanes, eight actor/light-scope fixtures, {args.repeats} repeats of {args.ticks} vector steps, "
              f"{args.warmup_ticks} logged and up to {args.episode_ticks} scored ticks per episode.", flush=True)
        if model_setup:
            config = model_setup["config"]
            print(f"Random float32 Brain, width {config['dim']}, {config['layers']} encoder and "
                  f"{config['decoder_layers']} decoder layers, highest of {config['modes']} modes every tick. "
                  f"End-to-end target {TARGET_ENV_TICKS_PER_SECOND:,} env ticks/s. FP16 autocast {args.amp}.", flush=True)
        for mode in modes:
            for size in args.batch_sizes:
                run = run_case(bank, map_pack, policy if mode == "model" else None, size, args)
                payload["runs"].append(run)
                save_evidence(args.json, payload)
                shares = ", ".join(f"{key} {value:.1f}%" for key, value in run["phase_pct"].items())
                target = "" if mode == "env" else ("  target met" if run["target_achieved"] else "  below target")
                print(f"{mode:5} B={size:<4} {run['env_ticks_per_s']:>9.1f} env ticks/s  "
                      f"{run['scored_ticks_per_s']:.1f} scored ticks/s ({100 * run['scored_fraction']:.1f}% scored, "
                      f"non-model {run['nonmodel_ms_per_vector_step']:.2f} ms/step, "
                      f"policy {run['policy_transfer_model_argmax_ms_per_vector_step']:.2f} ms/step, "
                      f"{run['env_ticks']} ticks in {run['wall_s']:.3f}s, {run['reset_slots']} resets)  {shares}{target}",
                      flush=True)
        return payload


if __name__ == "__main__":
    main()

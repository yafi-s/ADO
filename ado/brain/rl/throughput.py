"""Compare replay workers and score-only PPO on matched, dense synthetic rollouts."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from ..replay.bench import cpu_name, nonnegative, positive, save_evidence


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=positive, default=512)
    parser.add_argument("--workers", type=nonnegative, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--cache", choices=("off", "on"), nargs="+", default=["off", "on"])
    parser.add_argument("--horizon", type=positive, default=4)
    parser.add_argument("--repeats", type=positive, default=2)
    parser.add_argument("--warmup", type=nonnegative, default=1, help="untimed full PPO iterations per row")
    parser.add_argument("--hold-ticks", type=positive, default=1)
    parser.add_argument("--warmup-ticks", type=nonnegative, default=0)
    parser.add_argument("--host-steps", type=positive, default=12, help="fixed-action host steps per repeat")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--host-only", action="store_true", help="time dense replay without PPO")
    mode.add_argument("--paired-host", type=positive, metavar="WORKERS",
                      help="compare this worker count and zero on identical sampled paths, with a full forward each tick")
    parser.add_argument("--threads", type=positive, default=1, help="PyTorch intra-op threads in the learner")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", type=Path, help="write evidence after each measured configuration")
    args = parser.parse_args(argv)
    if (args.paired_host or max(args.workers)) > args.envs:
        parser.error("worker count must fit the number of environments")
    if args.paired_host and args.hold_ticks != 1:
        parser.error("paired host comparison samples one shared path per tick (--hold-ticks 1)")
    return args


def write_dense(folder, ticks):
    """Generate 80 tracked road users and 16 empty archive slots at every frame."""
    import numpy as np

    from ..replay.synthetic import write_synthetic

    paths, map_path = write_synthetic(folder, seeds=(13, 14), ticks=ticks)
    # Two traffic streams on either side of the recorded path. Even the rear
    # ranks stay within the recorder's 100 m reach. No artificial overlap at reset.
    along = np.tile(np.arange(-30., 70., 5.), 4)
    side = np.repeat([-11., -6., 6., 11.], 20)
    codes = np.resize([1, 1, 1, 2, 3], len(along))
    half = np.array([[2.1, .85], [.25, .22], [.95, .35]], dtype=np.float32)[codes - 1]
    for path in paths:
        with np.load(path, allow_pickle=False) as pack:
            data = dict(pack)
        ego = data["ego"]
        angle = np.deg2rad(ego[:, 2:3].astype(np.float64))
        actors = np.zeros((ticks, 96, 9), dtype=np.float32)
        active = actors[:, :80]
        active[:, :, 0] = ego[:, :1] + np.cos(angle) * along - np.sin(angle) * side
        active[:, :, 1] = ego[:, 1:2] + np.sin(angle) * along + np.cos(angle) * side
        active[:, :, 2] = ego[:, 2:3]
        # Store world velocities of the scripted trajectories.
        active[:, :, 3:5] = np.gradient(active[:, :, :2], .1, axis=0)
        active[:, :, 5:7] = half
        kind = np.zeros((ticks, 96), dtype=np.int8)
        kind[:, :80] = codes
        ids = np.full((ticks, 96), -1, dtype=np.int32)
        ids[:, :80] = np.arange(80) + 1000
        data.update(actors=actors, actor_kind=kind, actor_id=ids)
        np.savez_compressed(path, **data)
    return paths, map_path


def _host_case(env, pairs, args):
    """Steady CPU replay only, including shared-memory traffic between processes."""
    import numpy as np
    from .. import scene

    paths = np.zeros((args.envs, scene.FUTURE_STEPS, 2), dtype=np.float32)
    paths[:, :, 0] = np.arange(1, scene.FUTURE_STEPS + 1) * scene.FUTURE_DT * 4.
    env.reset(pairs)
    env.observe()
    env.step(paths)
    samples = []
    for _ in range(args.repeats):
        start = perf_counter()
        for _ in range(args.host_steps):
            env.observe()
            env.step(paths)
        samples.append(perf_counter() - start)
    return dict(steps=args.host_steps, seconds=samples, median_s=median(samples))


def _training_case(env, pairs, cache, args, reward, config):
    import torch
    from ..model import Brain
    from .bench import _iteration
    from .learner import Learner
    from .rollout import TrackReturns

    torch.manual_seed(args.seed)
    learner = Learner(Brain(), config, device=args.device, score_cache=cache)
    env.reset(pairs)
    tracker = TrackReturns(args.envs)
    for _ in range(args.warmup):
        _iteration(env, learner, args.horizon, reward, tracker, args.hold_ticks)
    rows = []
    for _ in range(args.repeats):
        row = _iteration(env, learner, args.horizon, reward, tracker, args.hold_ticks)
        rows.append(row)
        print(f"    timed iteration {len(rows)}/{args.repeats}: {row['wall_s']:.2f}s", flush=True)
    wall = sum(row["wall_s"] for row in rows)
    ticks = sum(row["valid_ticks"] for row in rows)
    phases = {key: sum(row["phase_s"][key] for row in rows) for key in rows[0]["phase_s"]}
    return dict(cache=cache, phase_s=phases, wall_s=wall, valid_ticks=ticks,
                choices=sum(row["decision_count"] for row in rows), scored_ticks_per_s=ticks / wall,
                model_config=learner.brain.config, model_parameters=sum(p.numel() for p in learner.brain.parameters()),
                iterations=rows)


def _paired_host(envs, pairs, args, config):
    """Alternate arm order at each tick. Exclude model and state checks from host times."""
    import numpy as np
    import torch
    from ..model import Brain
    from .learner import Learner
    from .reward import fatal_events

    for env in envs:
        env.reset(pairs)
    torch.manual_seed(args.seed)
    learner = Learner(Brain(), config, device=args.device)
    rows = []
    exact = True
    resets = 0
    paths_digest = hashlib.sha256()

    def check_same(left, right):
        nonlocal exact
        if not np.array_equal(left, right):
            if np.issubdtype(np.asarray(left).dtype, np.floating):
                np.testing.assert_allclose(left, right, rtol=1.e-6, atol=1.e-7)
                exact = False
            else:
                raise RuntimeError("paired replay states diverged")

    # Two priming ticks warm both arm orders and the policy.
    for tick in range(2 + args.host_steps * args.repeats):
        order = (0, 1) if tick % 2 == 0 else (1, 0)
        obs, results = [None, None], [None, None]
        observe, step = [0., 0.], [0., 0.]
        for i in order:
            start = perf_counter()
            obs[i] = envs[i].observe()
            observe[i] = perf_counter() - start
        for key in obs[0]:
            check_same(obs[0][key], obs[1][key])
        start = perf_counter()
        paths = learner.act(obs[0])[0]
        model_s = perf_counter() - start
        for i in order:
            start = perf_counter()
            result = envs[i].step(paths) if i == 0 else envs[i].step_collection(paths)
            results[i] = result
            step[i] = perf_counter() - start
            # Serial collect resets these rows explicitly. The worker applies
            # the identical resets before packing its next observations.
            reset = np.flatnonzero(fatal_events(result.terms) & ~result.warmup & ~result.done)
            if i == 0 and len(reset):
                start = perf_counter()
                envs[i].reset(slots=reset)
                step[i] += perf_counter() - start
            if tick >= 2 and i == 0:
                resets += len(reset)
        for field in ("ticks", "scenario_ids", "ego", "station", "controls", "done", "reason", "warmup"):
            check_same(getattr(results[0], field), getattr(results[1], field))
        for key, term in results[0].terms.items():
            check_same(term, results[1].terms[key])
        if tick >= 2:
            paths_digest.update(paths.tobytes())
            rows.append(dict(first_worker_count=0 if order[0] == 0 else args.paired_host,
                             observe_s=observe, step_s=step, shared_model_s=model_s))
    host_s = [sum(r["observe_s"][i] + r["step_s"][i] for r in rows) for i in range(2)]
    return dict(workers=[0, args.paired_host], host_s=host_s, host_speedup=host_s[0] / host_s[1],
                measured_steps=len(rows), priming_steps=2, scored_fatal_resets=resets,
                worker_step="step_collection",
                shared_model_s=sum(r["shared_model_s"] for r in rows),
                shared_paths_sha256=paths_digest.hexdigest(), exact_observation_and_transition_match=exact,
                steps=rows)


def comparisons(payload):
    """Like-for-like time ratios; standalone subsets may omit the baseline."""
    timings = {}
    for h in payload["host"]:
        timings.setdefault(h["workers"], []).extend(h["seconds"])
    hosts = {w: median(blocks) for w, blocks in timings.items()}
    rows = {(r["workers"], r["cache"]): r for r in payload["runs"]}
    host_ratios = {str(w): hosts[0] / elapsed for w, elapsed in hosts.items()} if 0 in hosts else {}
    learn_ratios = {}
    for (w, cache), current in rows.items():
        baseline = rows.get((w, False))
        if cache and baseline and current["choices"] and current["choices"] == baseline["choices"]:
            learn_ratios[str(w)] = baseline["phase_s"]["learn"] / current["phase_s"]["learn"]
    return dict(host_speedup_vs_zero_workers=host_ratios, learn_speedup_vs_cache_off=learn_ratios)


def print_table(runs):
    if not runs:
        return
    print("\nMean seconds per timed training iteration. Workers pack the next observations during step.\n"
          "workers cache  observe   model    step   learn  scored ticks/s")
    for row in sorted(runs, key=lambda r: (r["workers"], r["cache"])):
        repeats = len(row["iterations"])
        phases = [row["phase_s"][k] / repeats for k in ("observe", "model", "step", "learn")]
        print(f"{row['workers']:7d} {'on' if row['cache'] else 'off':5} "
              + " ".join(f"{s:7.3f}" for s in phases) + f" {row['scored_ticks_per_s']:15.2f}")


def main(argv=None):
    args = options(argv)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    import numpy as np
    import torch
    from ..replay import MapPack, ReplayEnv, Scenario, ScenarioBank, StartPool
    from .learner import PPOConfig
    from .reward import RewardConfig

    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    reward = RewardConfig.load()
    config = PPOConfig(scope="score")
    work = Path(".local/rl-throughput")
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix="dense-") as folder:
        paths, map_path = write_dense(folder, reward.episode_ticks + args.warmup_ticks + 74)
        bank = ScenarioBank(Scenario.load(path) for path in paths)
        town = MapPack.load(map_path)
        pool = StartPool(bank, "train", reward.episode_ticks, args.warmup_ticks)
        # Independent worker RNG streams normally differ with shard count.
        # Explicit global pairs force identical releases, including autoresets.
        pairs = pool.sample(args.envs, np.random.default_rng(args.seed))
        params = dict(episode_ticks=reward.episode_ticks, warmup_ticks=args.warmup_ticks, pass_v2=True,
                      split="train", seed=args.seed)
        payload = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       started_utc=datetime.now(timezone.utc).isoformat(), processor=cpu_name(),
                       platform=platform.platform(), logical_cpus=os.cpu_count(), torch=str(torch.__version__),
                       numpy=np.__version__, python=platform.python_version(), ppo=asdict(config), episode=params,
                       data="synthetic world actors; 80 occupied of 96 archive slots", capture_seeds=[13, 14],
                       starts_sha256=hashlib.sha256(pairs.astype("<i8").tobytes()).hexdigest(),
                       training_timer="collect plus PPO update, excluding fixture, initialization and warm iterations",
                       host_timer="observe plus step, one priming step outside the timer; median of repeat blocks",
                       host=[], runs=[])
        if args.paired_host:
            from .workers import WorkerReplayEnv
            direct = ReplayEnv(bank, town, args.envs, **params)
            with WorkerReplayEnv(paths, map_path, args.envs, workers=args.paired_host, **params) as worker_env:
                paired = _paired_host([direct, worker_env], pairs, args, config)
            payload["paired_host"] = paired
            save_evidence(args.json, payload)
            print(f"Paired observe+step: workers {paired['workers']}, seconds {paired['host_s']}, "
                  f"{paired['host_speedup']:.2f}x across {paired['measured_steps']} shared planner steps, "
                  f"exact match {paired['exact_observation_and_transition_match']}", flush=True)
            return payload
        for workers in args.workers:
            print(f"Preparing {workers} workers, B={args.envs}", flush=True)
            with ExitStack() as stack:
                start = perf_counter()
                if workers:
                    from .workers import WorkerReplayEnv
                    env = stack.enter_context(WorkerReplayEnv(paths, map_path, args.envs, workers=workers, **params))
                else:
                    env = ReplayEnv(bank, town, args.envs, **params)
                first = env.reset(pairs)
                startup = perf_counter() - start
                host = _host_case(env, pairs, args)
                host.update(workers=workers, env_setup_and_reset_s=startup,
                            mean_planner_agents=float(first["agent_mask"].sum(axis=1).mean()))
                payload["host"].append(host)
                payload.update(comparisons(payload))
                save_evidence(args.json, payload)
                print(f"  {args.host_steps} fixed-action observe+step calls: {host['median_s']:.3f}s median; "
                      f"environment setup and reset {startup:.3f}s", flush=True)
                if args.host_only:
                    continue
                for cache in args.cache:
                    print(f"  Measuring cache {cache}, {args.warmup} untimed + {args.repeats} timed iterations",
                          flush=True)
                    row = _training_case(env, pairs, cache == "on", args, reward, config)
                    row["workers"] = workers
                    payload["runs"].append(row)
                    payload.update(comparisons(payload))
                    save_evidence(args.json, payload)
                    print(f"  cache {cache:3s}  {row['scored_ticks_per_s']:.2f} scored ticks/s, "
                          f"{row['choices']} choices in {row['wall_s']:.3f}s", flush=True)
        print_table(payload["runs"])
        print(f"Host speedups vs 0 workers: {payload['host_speedup_vs_zero_workers']}; "
              f"learning speedups vs uncached: {payload['learn_speedup_vs_cache_off']}", flush=True)
        return payload

"""Short CPU learning check on paired synthetic open-road and parked-car starts."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..model import Brain, INPUTS
from ..replay import MapPack, ReplayEnv, Scenario, ScenarioBank
from ..replay.synthetic import write_synthetic
from .learner import Learner, PPOConfig
from .reward import RewardConfig
from .rollout import TrackReturns, collect, evaluate


HORIZON = 14
UPDATES = 16
SEED = 73
REPLAY_WARMUP_TICKS = 0
HOLD_TICKS = 1
RESPONSE = "follower-table"


def _pair(capture):
    """Keep the generated road and recorded ego. Vary only a single parked car."""
    ticks = len(capture.ego)
    actors = np.zeros((ticks, 1, 9), np.float32)
    kinds = np.zeros((ticks, 1), np.int8)
    ids = np.full((ticks, 1), -1, np.int32)
    open_road = replace(capture, actors=actors, actor_kind=kinds, actor_id=ids,
                        route_signals=capture.route_signals[:0], lights=capture.lights[:, :0],
                        light_state=capture.light_state[:, :0], light_id=capture.light_id[:, :0],
                        light_seen=capture.light_seen[:, :0])
    actors = actors.copy()
    origin = capture.ego[20, :2]
    yaw = np.deg2rad(capture.ego[20, 2])
    distance = np.random.default_rng(capture.seed).uniform(7.4, 7.9)
    actors[:, 0, :2] = origin + distance * np.array([np.cos(yaw), np.sin(yaw)])
    actors[:, 0, 2] = capture.ego[20, 2]
    actors[:, 0, 5:7] = (2.20, 0.94)
    parked = replace(open_road, actors=actors, actor_kind=np.ones_like(kinds),
                     actor_id=np.full_like(ids, 305))
    return open_road, parked


def _initial_planner(env, starts):
    """Fit pace candidates and an auxiliary occupancy feature using training roads.

    The auxiliary target is identical for every mode and teaches no ranking.
    Zeroing the final score layer makes the initial greedy choice the first,
    fast candidate on both road types. Only PPO subsequently changes scores.
    """
    obs = env.reset(starts)
    frames = []
    straight = np.zeros((env.batch_size, 8, 2), np.float32)
    straight[:, :, 0] = np.arange(1, 9) * 4.
    for _ in range(HORIZON):
        frames.append(obs)
        env.step(straight)
        obs = env.observe()
    inputs = [torch.from_numpy(np.concatenate([row[k] for row in frames])) for k in INPUTS]
    occupied = inputs[2].any(dim=1).float() * 2 - 1
    brain = Brain(dim=24, heads=2, layers=0, decoder_layers=1, dropout=0.)
    # Three advancing paths and three near-stationary alternatives (m per waypoint).
    pace = torch.tensor([4., 0., 3.8, .02, 3.6, .04])
    target = torch.zeros(6, 8, 2)
    target[:, :, 0] = pace[:, None]
    optimizer = torch.optim.Adam(brain.parameters(), lr=.004)
    for _ in range(220):
        ix = torch.randint(len(occupied), (16,))
        paths, logits = brain(*(x[ix] for x in inputs))
        steps = paths.diff(dim=2, prepend=torch.zeros_like(paths[:, :, :1]))
        loss = F.mse_loss(steps, target.expand_as(steps))
        loss += F.mse_loss(logits, occupied[ix, None].expand_as(logits))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        brain.score[-1].weight.zero_()
        brain.score[-1].bias.zero_()
    return brain


def run():
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    # Keep temporary synthetic archives under this checkout; delete them on exit.
    scratch = Path(__file__).resolve().parents[3] / ".local"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch, prefix="ppo-proof-") as tmp:
        # Both seed sets belong to the training split. Seeds 15/16 are held out
        # from initialization and PPO, leaving the replay evaluation split untouched.
        paths, map_path = write_synthetic(tmp, seeds=(13, 14, 15, 16), ticks=48, response=RESPONSE)
        bank = ScenarioBank(row for p in paths for row in _pair(Scenario.load(p)))
        town = MapPack.load(map_path)
        train_pairs = [(i, t) for i in range(4) for t in range(25, 29)]
        # The original release ticks precede any legal 20-tick prefix in this fixture.
        replay = dict(episode_ticks=HORIZON, warmup_ticks=REPLAY_WARMUP_TICKS, response=RESPONSE, split="train")
        train = ReplayEnv(bank, town, len(train_pairs), **replay)
        brain = _initial_planner(train, train_pairs)
        learner = Learner(brain, PPOConfig(scope="score", lr=.006, value_coef=.001,
                                          epochs=3, minibatch=64, gae_lambda=.95,
                                          path_coef=0., kl_coef=0.))
        reward = replace(RewardConfig.load(), episode_ticks=HORIZON)
        eval_pairs = {kind: [(i, t) for i in indices for t in range(25, 29)]
                      for kind, indices in (("open", (4, 6)), ("parked", (5, 7)))}
        test = ReplayEnv(bank, town, len(eval_pairs["open"]), **replay)

        def measure():
            rows = {}
            for kind, starts in eval_pairs.items():
                stats = evaluate(test, learner, starts, reward)
                rows[kind] = {name: stats[name] for name in ("episodes", "contacts", "vehicle_contacts", "progress_m")}
            return rows

        before = measure()
        train.reset(train_pairs)
        tracker = TrackReturns(train.batch_size)
        train_transitions = train_choices = 0
        for _ in range(UPDATES):
            samples, rollout = collect(train, learner, HORIZON, reward, tracker=tracker, hold_ticks=HOLD_TICKS)
            learner.update(samples)
            train_transitions += rollout["valid_ticks"]
            train_choices += rollout["decision_count"]
        after = measure()
    open_progress = before["open"]["progress_m"]
    ratio = after["open"]["progress_m"] / open_progress if open_progress > 0 else None
    passed = (ratio is not None and before["parked"]["vehicle_contacts"] >= 4
              and after["parked"]["contacts"] <= .25 * before["parked"]["contacts"]
              and after["open"]["contacts"] == 0
              and .90 <= ratio <= 1.10)
    return dict(seed=SEED, split="train", train_seeds=[13, 14], eval_seeds=[15, 16], start_ticks=[25, 26, 27, 28],
                episode_ticks=HORIZON, replay_warmup_ticks=REPLAY_WARMUP_TICKS, hold_ticks=HOLD_TICKS,
                response=RESPONSE, ppo_updates=UPDATES, train_transitions=train_transitions, train_choices=train_choices,
                before=before, after=after, open_progress_ratio=ratio,
                elapsed_seconds=round(perf_counter() - started, 2), passed=bool(passed))


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)

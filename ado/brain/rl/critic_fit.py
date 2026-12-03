"""Fit a candidate critic on replay windows, keeping the planner in evaluation mode."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from .. import scene
from ..model import INPUTS, add_critic
from .inputs import seed_range
from .learner import _inputs
from .train import _starting_planner


def add_arguments(parser):
    parser.add_argument("data", type=Path, nargs="+", help="example NPZ files or directories of chunk-*.npz")
    parser.add_argument("--init", type=Path, required=True, help="starting planner checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="planner checkpoint (.pt) or output directory")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--layers", type=int, help="critic attention blocks (default 2 for a new critic)")
    parser.add_argument("--tau", type=float, help="return temperature (default 1 for a new critic)")
    parser.add_argument("--test-seeds", "--held-out-seeds", type=seed_range, help="withhold inclusive FIRST:LAST or N")
    parser.add_argument("--bootstrap", type=float, default=0.,
                        help="legacy archives only: target = ret + coefficient * boot")
    parser.add_argument("--lane-version", choices=("v1", "v2"), help="lane layout for older checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def _paths(items):
    paths = []
    for item in items:
        if item.is_dir():
            found = sorted(item.glob("chunk-*.npz"))
            if not found:
                raise ValueError(f"{item}: no chunk-*.npz files")
            paths.extend(found)
        else:
            paths.append(item)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("the same example archive was supplied more than once")
    return paths


def _vector(archive, key, n=None, *, integer=False):
    data = archive[key]
    if data.ndim != 1 or (n is not None and len(data) != n):
        raise ValueError(f"{key} must have one value per example")
    if integer:
        if data.size and data.dtype.kind not in "iu":
            raise ValueError(f"{key} must contain integers")
        return data.astype(np.int64, copy=False)
    if data.dtype.kind not in "biuf":
        raise ValueError(f"{key} must contain numbers")
    data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{key} contains a nonfinite value")
    return data


def _archive(archive, modes, bootstrap, lane):
    keys = set(archive.files)
    if "metadata" in keys:
        meta = json.loads(archive["metadata"].item())
        if not isinstance(meta, dict):
            raise ValueError("example metadata must be a JSON object")
        if "pass_v2" in meta and meta["pass_v2"] != lane:
            raise ValueError("example lane version differs from the planner")
        if meta.get("schema") == "ado-kept-examples-1" and ("target" not in keys or meta.get("modes") != modes):
            raise ValueError("collected examples require their final target and the same number of planner candidates")
    seed = _vector(archive, "seed", integer=True)
    n = len(seed)
    if np.any(seed < 13):
        raise ValueError("critic fit accepts only replay training-split seeds (13 and above)")
    cand = _vector(archive, "cand", n, integer=True)
    if np.any((cand < 0) | (cand >= modes)):
        raise ValueError(f"cand must index one of the planner's {modes} candidates")
    ret = _vector(archive, "ret", n)
    contact = _vector(archive, "contact", n)
    if not np.all((contact == 0) | (contact == 1)):
        raise ValueError("contact must be zero or one")
    progress = _vector(archive, "progress", n)
    target = ret
    if "target" in keys:
        target = _vector(archive, "target", n)
    elif bootstrap:
        target = ret + bootstrap * _vector(archive, "boot", n)
        if not np.isfinite(target).all():
            raise ValueError("bootstrapped target contains a nonfinite value")
    obs = {}
    for key in INPUTS:
        value = archive[f"obs_{key}"]
        if key == "ego" and value.shape == (n, 1):
            value = scene.upgrade_ego(value)
        if value.shape != (n, *scene.ARRAYS[key][0]):
            raise ValueError(f"invalid obs_{key} shape {value.shape}")
        if key.endswith("_mask"):
            if value.dtype != np.bool_ and not np.all((value == 0) | (value == 1)):
                raise ValueError(f"obs_{key} must contain a boolean mask")
        elif value.dtype.kind not in "iuf":
            raise ValueError(f"obs_{key} must contain numbers")
        obs[key] = value
    return obs, dict(seed=seed, cand=cand, target=target, contact=contact, progress=progress, ret=ret)


class Examples:
    """Keep scene arrays in their archive storage dtype and assemble only the current minibatch."""

    def __init__(self, paths, modes, bootstrap, lane):
        self.shards = []
        columns = []
        for path in paths:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    obs, labels = _archive(archive, modes, bootstrap, lane)
            except (KeyError, ValueError) as error:
                raise ValueError(f"{path}: {error}") from error
            if len(labels["seed"]):
                self.shards.append(obs)
                columns.append(labels)
        if not columns:
            raise ValueError("no critic examples in the supplied archives")
        self.ends = np.cumsum([len(column["seed"]) for column in columns])
        self.labels = {key: np.concatenate([column[key] for column in columns]) for key in columns[0]}

    def inputs(self, indices, device):
        # Indices are sorted within each minibatch. Read only the shards touched by this batch.
        shard_ids = np.searchsorted(self.ends, indices, side="right")
        boundaries = np.flatnonzero(np.diff(shard_ids)) + 1
        pieces = []
        for group in np.split(indices, boundaries):
            sid = int(self.ends.searchsorted(group[0], side="right"))
            local = group - (self.ends[sid - 1] if sid else 0)
            pieces.append({key: values[local] for key, values in self.shards[sid].items()})
        obs = pieces[0] if len(pieces) == 1 else {key: np.concatenate([p[key] for p in pieces]) for key in INPUTS}
        return _inputs(obs, device)


def held_out_metrics(predicted_return, contact_logit, target, contact, observed_return):
    """Contact AUC gives half credit for ties. Undefined statistics serialize as null."""
    n = len(target)
    hit = np.asarray(contact, dtype=bool)
    positives = int(hit.sum())
    pred = np.asarray(predicted_return, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    auc = None
    if 0 < positives < n:
        scores = np.asarray(contact_logit)
        order = np.argsort(scores)
        starts = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
        counts = np.diff(np.r_[starts, n])
        positive_ranks = np.add.reduceat(hit[order].astype(np.int64), starts) * (starts + (counts + 1) / 2)
        auc = float((positive_ranks.sum() - positives * (positives + 1) / 2) / (positives * (n - positives)))
    sst = np.square(target - target.mean()).sum() if n else 0.
    return dict(examples=n, contacts=positives, noncontacts=n - positives, contact_auc=auc,
                return_r2=float(1 - np.square(target - pred).sum() / sst) if sst > 0 else None,
                mean_predicted_return=float(pred.mean()) if n else None,
                mean_observed_return=float(np.mean(observed_return, dtype=np.float64)) if n else None,
                mean_target_return=float(target.mean()) if n else None)


def _predictions(brain, examples, indices, device):
    _, _, predictions = brain.forward_with_critic(*examples.inputs(indices, device))
    candidates = torch.as_tensor(examples.labels["cand"][indices], device=device)
    return predictions[torch.arange(len(indices), device=device), candidates]


@torch.no_grad()
def _evaluate(brain, examples, indices, batch, device):
    pred = np.empty((len(indices), 2), dtype=np.float32)
    for start in range(0, len(indices), batch):
        rows = indices[start:start + batch]
        pred[start:start + len(rows)] = _predictions(brain, examples, rows, device)[:, :2].cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError("held-out predictions contain a nonfinite value")
    labels = examples.labels
    return held_out_metrics(pred[:, 0], pred[:, 1], labels["target"][indices],
                            labels["contact"][indices], labels["ret"][indices])


def _save_checkpoint(out, brain, lane, report):
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(config=brain.config, state=brain.state_dict(), pass_v2=lane,
                   metrics=dict(evaluated_weights="raw", arguments=dict(pass_v2=lane), critic_fit=report))
    with NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False) as staged:
        path = Path(staged.name)
    try:
        torch.save(payload, path)
        os.replace(path, out)
    finally:
        path.unlink(missing_ok=True)


def run(args):
    if min(args.epochs, args.batch, args.threads) < 1 or args.seed < 0:
        raise ValueError("epochs, batch and threads must be positive and seed nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.bootstrap):
        raise ValueError("lr must be finite and positive and bootstrap must be finite")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    out = args.out if args.out.suffix == ".pt" else args.out / "critic.pt"
    if out.resolve() == args.init.resolve():
        raise ValueError("output would overwrite the starting planner")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    lane = None if args.lane_version is None else args.lane_version == "v2"
    brain, _, lane = _starting_planner(args.init, lane)
    if brain.critic is None:
        add_critic(brain, layers=2 if args.layers is None else args.layers, tau=1. if args.tau is None else args.tau)
    else:
        if args.layers is not None and args.layers != brain.config["critic"]["layers"]:
            raise ValueError("requested layer count differs from the starting critic")
        if args.tau is not None:
            brain.set_critic_tau(args.tau)
    device = torch.device(args.device)
    brain.to(device).eval().requires_grad_(False)
    brain.critic.requires_grad_(True)
    examples = Examples(_paths(args.data), brain.config["modes"], args.bootstrap, lane)
    labels = examples.labels
    seeds = labels["seed"]
    held = np.zeros(len(seeds), dtype=bool)
    if args.test_seeds:
        lo, hi = args.test_seeds
        held = seeds >= lo
        if hi is not None:
            held &= seeds <= hi
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    if not len(train):
        raise ValueError("no training examples remain after holding out seeds")
    if args.test_seeds and not len(test):
        raise ValueError("the requested held-out seeds have no examples in these archives")
    opt = torch.optim.AdamW(brain.critic.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    # OneCycleLR has a zero-length interpolation interval when pct_start * steps equals one.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps,
                                                pct_start=.2 if steps == 10 else .1) if steps > 1 else None
    positive_weight = torch.tensor(5., device=device)
    report = dict(training_examples=len(train), held_out_examples=len(test),
                  training_seeds=np.unique(seeds[train]).tolist(), held_out_seeds=np.unique(seeds[test]).tolist(),
                  passes=[])
    for epoch in range(args.epochs):
        brain.critic.train()
        shuffled = np.random.default_rng(args.seed + epoch).permutation(train)
        loss_sum = 0.
        for start in range(0, len(shuffled), args.batch):
            rows = np.sort(shuffled[start:start + args.batch])
            pred = _predictions(brain, examples, rows, device)
            ret, contact, progress = (torch.as_tensor(labels[name][rows], device=device)
                                      for name in ("target", "contact", "progress"))
            loss = (F.smooth_l1_loss(pred[:, 0], ret)
                    + F.binary_cross_entropy_with_logits(pred[:, 1], contact, pos_weight=positive_weight)
                    + F.smooth_l1_loss(pred[:, 2], progress / 10))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite critic training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += loss.item() * len(rows)
        brain.critic.eval()
        row = dict(epoch=epoch + 1, loss=loss_sum / len(train),
                   held_out=_evaluate(brain, examples, test, args.batch, device))
        report["passes"].append(row)
        _save_checkpoint(out, brain, lane, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    return report

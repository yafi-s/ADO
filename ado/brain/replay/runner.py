"""Choose one planner path per replay slot and summarize closed-loop episodes."""

import argparse
from collections.abc import Mapping
import json
from numbers import Integral
from os import PathLike
from pathlib import Path

import numpy as np

from .. import scene
from ..runtime import INPUTS, Planner


def _lane_mode(*values):
    modes = [value for value in values if value is not None]
    if any(not isinstance(value, (bool, np.bool_)) for value in modes):
        raise ValueError("pass_v2 must be a boolean")
    if len(set(modes)) > 1:
        raise ValueError("pass_v2 conflicts with the policy's lane metadata")
    return bool(modes[0]) if modes else None


def _validate_scene(version):
    if version not in (None, scene.LEGACY_VERSION, scene.VERSION):
        raise ValueError(f"Unsupported planner scene version {version!r}")


def _load_checkpoint(path, pass_v2):
    import torch

    from ..model import Brain

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("config"), Mapping):
        raise ValueError("Expected a planner checkpoint with a configuration and weights")
    config = dict(checkpoint["config"])
    _validate_scene(config.pop("scene", None))
    metrics = checkpoint.get("metrics", {})
    weights = metrics.get("evaluated_weights")
    if weights is None:
        weights = "ema" if "ema_state" in checkpoint else "stored_state"
    if weights not in ("ema", "raw", "stored_state"):
        raise ValueError(f"Unknown evaluated weights in checkpoint: {weights!r}")
    key = "ema_state" if weights == "ema" else "state"
    if key not in checkpoint:
        raise ValueError(f"Checkpoint selects {weights!r} weights but is missing {key!r}")
    mode = _lane_mode(pass_v2, config.pop("pass_v2", None), checkpoint.get("pass_v2"),
                      metrics.get("arguments", {}).get("pass_v2"))
    if mode is None:
        raise ValueError("Checkpoint has no lane version. Specify pass_v2 or use the planner's ONNX export.")
    model = Brain(**config)
    model.load_state_dict(checkpoint[key])
    return model, weights, mode


def _inputs(observation, ego_width):
    if "ego" not in observation:
        raise ValueError("missing planner input 'ego'")
    ego = np.asarray(observation["ego"])
    if ego.ndim != 2 or ego.shape[1] not in (1, scene.ARRAYS["ego"][0][0]) or not len(ego):
        raise ValueError("ego must have shape (batch, 1) or (batch, 3) for a nonempty batch")
    feed = {}
    for name in INPUTS:
        if name not in observation:
            raise ValueError(f"missing planner input {name!r}")
        value = np.asarray(observation[name])
        shape, _ = scene.ARRAYS[name]
        if name == "ego":
            value = ego[:, :1] if ego_width == 1 else scene.upgrade_ego(ego)
            shape = (ego_width,)
        if value.shape != (len(ego), *shape):
            raise ValueError(f"planner input {name!r} must have shape {(len(ego), *shape)}")
        if name.endswith("mask"):
            if value.dtype != np.bool_ and not np.all((value == 0) | (value == 1)):
                raise ValueError(f"planner input {name!r} must be a boolean mask")
            feed[name] = np.ascontiguousarray(value, dtype=np.bool_)
        else:
            value = np.ascontiguousarray(value, dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"planner input {name!r} contains a nonfinite value")
            feed[name] = value
    return feed


class BatchedPolicy:
    """Adapt a Planner, ONNX file, PyTorch Brain or planner checkpoint to act.

    Each call runs one forward pass for the whole batch. pass_v2 identifies the
    required lane format when known. A Brain object with no lane annotation
    accepts the environment's lane format. For an older PyTorch checkpoint,
    specify pass_v2 explicitly. A supplied threads argument sets PyTorch's
    process-wide CPU thread count or that of a newly opened ONNX session.
    """

    def __init__(self, model, device="cpu", *, threads=None, pass_v2=None):
        if threads is not None and (isinstance(threads, (bool, np.bool_)) or
                                    not isinstance(threads, Integral) or threads < 1):
            raise ValueError("threads must be a positive integer")
        self.pass_v2 = _lane_mode(pass_v2)
        self.weights = "in_memory"
        self.ego_width = scene.ARRAYS["ego"][0][0]
        path = Path(model) if isinstance(model, (str, PathLike)) else None
        if isinstance(model, Planner) or (path is not None and path.suffix.lower() == ".onnx"):
            if str(device) != "cpu":
                raise ValueError("The ONNX planner uses the CPU provider")
            planner = model if isinstance(model, Planner) else Planner(path, threads=int(threads or 1))
            metadata = planner.session.get_modelmeta().custom_metadata_map
            if metadata.get("pass_v2") not in (None, "0", "1"):
                raise ValueError("ONNX pass_v2 metadata must be '0' or '1'")
            self.pass_v2 = _lane_mode(self.pass_v2, planner.pass_v2)
            self.weights = "onnx"
            self.ego_width = planner.ego_width
            self._forward = lambda feed: planner.session.run(["paths", "logits"], feed)
        else:
            self._init_torch(model, path, device, threads)

    def _init_torch(self, model, path, device, threads):
        import torch

        from ..model import Brain

        if path is not None:
            model, self.weights, self.pass_v2 = _load_checkpoint(path, self.pass_v2)
        if not isinstance(model, Brain):
            raise TypeError("Expected a Planner, Brain or saved planner path")
        _validate_scene(model.config.get("scene"))
        self.pass_v2 = _lane_mode(self.pass_v2, model.config.get("pass_v2"), getattr(model, "pass_v2", None))
        device = torch.device(device)
        if threads is not None and device.type == "cpu":
            torch.set_num_threads(int(threads))
        model = model.to(device).float().eval()

        @torch.inference_mode()
        def forward(feed):
            tensors = {name: torch.from_numpy(value).to(device) for name, value in feed.items()}
            paths, logits = model(**tensors)
            return paths.cpu().numpy(), logits.cpu().numpy()

        self._forward = forward

    def select(self, observation):
        """Return chosen (batch, steps, 2) paths and their mode indices."""
        feed = _inputs(observation, self.ego_width)
        paths, logits = self._forward(feed)
        batch = len(feed["ego"])
        if (paths.ndim != 4 or paths.shape[0] != batch or not paths.shape[1]
                or paths.shape[2:] != (scene.FUTURE_STEPS, 2) or logits.shape != paths.shape[:2]):
            raise ValueError("Expected planner paths (batch, modes, steps, 2) and logits (batch, modes)")
        if not (np.isfinite(paths).all() and np.isfinite(logits).all()):
            raise ValueError("Planner generated a nonfinite path or logit")
        modes = logits.argmax(axis=1)
        return paths[np.arange(batch), modes], modes

    def act(self, observation):
        """Return one ego-frame path per slot, choosing the first highest logit."""
        return self.select(observation)[0]


def run_episodes(env, policy, episodes):
    """Return the first requested episode completions from fresh replay slots.

    Completions on the same vector step are ordered by slot. The ticks field
    counts calls to step for that episode. Start and end ticks are recording
    indices, with the latter taken from the terminal step before autoreset.
    Raw terms include that step. The summary counts excess completions and
    transitions from episodes still active when the run stops.
    """
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(episodes, Integral) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if np.any(env.elapsed_ticks):
        raise ValueError("run_episodes requires fresh replay slots with zero elapsed ticks")
    mode = getattr(policy, "pass_v2", None)
    if mode is not None:
        _lane_mode(mode, env.pass_v2)

    starts = env.ticks.copy()
    ticks = np.zeros_like(starts)
    totals = {}
    finished = []
    omitted = 0
    omitted_ticks = 0
    vector_steps = 0
    while len(finished) < episodes:
        result = env.step(policy.act(env.observe()))
        vector_steps += 1
        ticks += 1
        for name, values in result.terms.items():
            if name not in totals:
                dtype = np.float64 if values.dtype.kind == "f" else np.int64
                totals[name] = np.zeros(len(starts), dtype=dtype)
            totals[name] += values
        for slot in np.flatnonzero(result.done):
            if len(finished) == episodes:
                omitted += 1
                omitted_ticks += int(ticks[slot])
                continue
            finished.append(dict(slot=int(slot), scenario_id=int(result.scenario_ids[slot]),
                                 start_tick=int(starts[slot]), end_tick=int(result.ticks[slot]),
                                 ticks=int(ticks[slot]), reason=str(result.reason[slot]),
                                 terms={name: values[slot].item() for name, values in totals.items()}))
        starts[result.done] = env.ticks[result.done]
        ticks[result.done] = 0
        for values in totals.values():
            values[result.done] = 0

    return dict(episodes=finished, finished_episodes=len(finished) + omitted,
                omitted_finished_episodes=omitted, omitted_finished_transitions=omitted_ticks,
                unfinished_slots=int(np.count_nonzero(ticks)),
                unfinished_transitions=int(ticks.sum()), vector_steps=vector_steps,
                env_ticks=vector_steps * len(starts))


def main(argv=None):
    from .data import MapPack, Scenario, ScenarioBank
    from .env import ReplayEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="+", type=Path, metavar="SCENARIO_NPZ")
    parser.add_argument("--map", type=Path, required=True, help="map NPZ matching all scenarios")
    parser.add_argument("--policy", type=Path, required=True, help="ONNX planner or PyTorch checkpoint")
    parser.add_argument("--response", type=Path, help="fitted response parameters in version 1 JSON")
    parser.add_argument("--contact-margin", type=float, default=0.0, metavar="METRES",
                        help="contact box margin in metres (default: 0)")
    parser.add_argument("--lane-version", choices=("v1", "v2"), help="required for checkpoints without lane metadata")
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--seed", type=int, default=0, help="episode sampling seed")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--episode-ticks", type=int, default=80)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    mode = None if args.lane_version is None else args.lane_version == "v2"
    try:
        policy = BatchedPolicy(args.policy, threads=args.threads, pass_v2=mode)
        bank = ScenarioBank(Scenario.load(path) for path in args.scenarios)
        env = ReplayEnv(bank, MapPack.load(args.map), args.batch_size, episode_ticks=args.episode_ticks,
                        seed=args.seed, split=args.split, pass_v2=policy.pass_v2,
                        response=args.response, margin=args.contact_margin, sampler="uniform")
        summary = run_episodes(env, policy, args.episodes)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for episode in summary["episodes"]:
        scenario = bank.scenarios[episode["scenario_id"]]
        episode.update(scenario_seed=scenario.seed, scenario_source=scenario.meta["source"],
                       scenario_path=str(scenario.path))
    summary.update(split=args.split, seed=args.seed, batch_size=args.batch_size, episode_ticks=args.episode_ticks,
                   policy=str(args.policy), weights=policy.weights, pass_v2=policy.pass_v2,
                   scenarios=[str(path) for path in args.scenarios], map=str(args.map),
                   response=str(args.response) if args.response is not None else None,
                   contact_margin_m=args.contact_margin)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

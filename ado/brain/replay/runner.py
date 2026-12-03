"""Choose one planner path per replay slot and summarize closed-loop episodes."""

import argparse
from collections.abc import Mapping
from contextlib import nullcontext
import json
from numbers import Integral
from os import PathLike
from pathlib import Path

import numpy as np

from .. import scene
from ..runtime import INPUTS, Planner
from .reports import run_starts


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


def _packed_inputs(feed, device):
    """Copy one host buffer to the planner device, then give the model typed views."""
    import torch

    # Floats precede byte-wide masks so float views are aligned for every batch size.
    names = sorted(feed, key=lambda name: feed[name].dtype == np.bool_)
    packed = np.concatenate([feed[name].reshape(-1).view(np.uint8) for name in names])
    storage = torch.from_numpy(packed).to(device)
    tensors = {}
    offset = 0
    for name in names:
        value = feed[name]
        end = offset + value.nbytes
        dtype = torch.bool if value.dtype == np.bool_ else torch.float32
        tensors[name] = storage[offset:end].view(dtype).reshape(value.shape)
        offset = end
    return tensors


def _check_output_shape(paths, logits, batch):
    if (paths.ndim != 4 or paths.shape[0] != batch or not paths.shape[1]
            or paths.shape[2:] != (scene.FUTURE_STEPS, 2) or logits.shape != paths.shape[:2]):
        raise ValueError("Expected planner paths (batch, modes, steps, 2) and logits (batch, modes)")


class BatchedPolicy:
    """Adapt a Planner, ONNX file, PyTorch Brain or planner checkpoint to act.

    Each call runs one forward pass for the whole batch. pass_v2 identifies the
    required lane format when known. A Brain object with no lane annotation
    accepts the environment's lane format. For an older PyTorch checkpoint,
    specify pass_v2 explicitly. A supplied threads argument sets PyTorch's
    process-wide CPU thread count or that of a newly opened ONNX session. A
    torch device may be supplied for a Brain. amp enables CUDA FP16 autocast.
    """

    def __init__(self, model, device="cpu", *, threads=None, pass_v2=None, amp=False):
        if threads is not None and (isinstance(threads, (bool, np.bool_)) or
                                    not isinstance(threads, Integral) or threads < 1):
            raise ValueError("threads must be a positive integer")
        self.pass_v2 = _lane_mode(pass_v2)
        self.weights = "in_memory"
        if not isinstance(amp, (bool, np.bool_)):
            raise ValueError("amp must be a boolean")
        self.amp = bool(amp)
        self.ego_width = scene.ARRAYS["ego"][0][0]
        path = Path(model) if isinstance(model, (str, PathLike)) else None
        if isinstance(model, Planner) or (path is not None and path.suffix.lower() == ".onnx"):
            if str(device) != "cpu":
                raise ValueError("The ONNX planner uses the CPU provider")
            if self.amp:
                raise ValueError("amp requires a CUDA torch device")
            planner = model if isinstance(model, Planner) else Planner(path, threads=int(threads or 1))
            metadata = planner.session.get_modelmeta().custom_metadata_map
            if metadata.get("pass_v2") not in (None, "0", "1"):
                raise ValueError("ONNX pass_v2 metadata must be '0' or '1'")
            self.pass_v2 = _lane_mode(self.pass_v2, planner.pass_v2)
            self.weights = "onnx"
            self.ego_width = planner.ego_width

            def select_onnx(feed):
                paths, logits = planner.session.run(["paths", "logits"], feed)
                batch = len(feed["ego"])
                _check_output_shape(paths, logits, batch)
                if not (np.isfinite(paths).all() and np.isfinite(logits).all()):
                    raise ValueError("Planner generated a nonfinite path or logit")
                modes = logits.argmax(axis=1)
                return paths[np.arange(batch), modes], modes

            self._select = select_onnx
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
        try:
            device = torch.device(device)
        except (TypeError, RuntimeError) as error:
            raise ValueError(f"Invalid torch device {device!r}") from error
        if self.amp and device.type != "cuda":
            raise ValueError("amp requires a CUDA torch device")
        if threads is not None and device.type == "cpu":
            torch.set_num_threads(int(threads))
        model = model.to(device).float().eval()

        @torch.inference_mode()
        def select_torch(feed):
            tensors = _packed_inputs(feed, device)
            precision = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
            with precision:
                paths, logits = model(**tensors)
            batch = len(feed["ego"])
            _check_output_shape(paths, logits, batch)
            modes = logits.argmax(dim=1)
            chosen = paths[torch.arange(batch, device=device), modes].float().contiguous()
            # Carry validation in the return buffer so invalid, unchosen modes
            # are detected without a separate device-to-host synchronization.
            finite = torch.isfinite(paths).all() & torch.isfinite(logits).all()
            modes = torch.where(finite, modes, -1)
            packed = torch.cat((modes.view(torch.uint8), chosen.flatten().view(torch.uint8)))
            result = packed.cpu().numpy()
            offset = modes.numel() * modes.element_size()
            indices = result[:offset].view(np.int64)
            if indices[0] < 0:
                raise ValueError("Planner generated a nonfinite path or logit")
            return result[offset:].view(np.float32).reshape(chosen.shape), indices

        self._select = select_torch

    def select(self, observation):
        """Return chosen (batch, steps, 2) paths and their mode indices."""
        return self._select(_inputs(observation, self.ego_width))

    def act(self, observation):
        """Return one ego-frame path per slot, choosing the first highest logit."""
        return self.select(observation)[0]

    greedy = act


def run_episodes(env, policy, episodes):
    """Return the first requested episode completions from fresh replay slots.

    Completions on the same vector step are ordered by slot. The ticks field
    counts scored actions for that episode. Start and end ticks are recording
    indices, with the latter taken from the terminal step before autoreset.
    Raw terms include that step. The summary counts excess completions and
    transitions from episodes still active when the run stops.
    """
    if isinstance(episodes, (bool, np.bool_)) or not isinstance(episodes, Integral) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if np.any(env.elapsed_ticks) or np.any(getattr(env, "warmup_remaining", 0) != getattr(env, "warmup_ticks", 0)):
        raise ValueError("run_episodes requires fresh replay slots with zero elapsed ticks")
    mode = getattr(policy, "pass_v2", None)
    if mode is not None:
        _lane_mode(mode, env.pass_v2)

    starts = getattr(env, "start_ticks", env.ticks).copy()
    ticks = np.zeros_like(starts)
    transitions = np.zeros_like(starts)
    totals = {}
    finished = []
    omitted = 0
    omitted_ticks = 0
    vector_steps = 0
    while len(finished) < episodes:
        result = env.step(policy.act(env.observe()))
        vector_steps += 1
        ticks += np.logical_not(getattr(result, "warmup", False))
        transitions += 1
        for name, values in result.terms.items():
            if name not in totals:
                dtype = np.float64 if values.dtype.kind == "f" else np.int64
                totals[name] = np.zeros(len(starts), dtype=dtype)
            totals[name] += values
        for slot in np.flatnonzero(result.done):
            if len(finished) == episodes:
                omitted += 1
                omitted_ticks += int(transitions[slot])
                continue
            finished.append(dict(slot=int(slot), scenario_id=int(result.scenario_ids[slot]),
                                 start_tick=int(starts[slot]), end_tick=int(result.ticks[slot]),
                                 ticks=int(ticks[slot]), reason=str(result.reason[slot]),
                                 terms={name: values[slot].item() for name, values in totals.items()}))
        starts[result.done] = getattr(env, "start_ticks", env.ticks)[result.done]
        transitions[result.done] = 0
        ticks[result.done] = 0
        for values in totals.values():
            values[result.done] = 0

    return dict(episodes=finished, finished_episodes=len(finished) + omitted,
                omitted_finished_episodes=omitted, omitted_finished_transitions=omitted_ticks,
                unfinished_slots=int(np.count_nonzero(transitions)),
                unfinished_transitions=int(transitions.sum()), vector_steps=vector_steps,
                env_ticks=vector_steps * len(starts))


def main(argv=None):
    from .data import MapPack, Scenario, ScenarioBank
    from .env import ReplayEnv
    from .fitted_response import FITTED_RESPONSE_NAME

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="+", type=Path, metavar="SCENARIO_NPZ")
    parser.add_argument("--map", type=Path, required=True, help="map NPZ matching all scenarios")
    parser.add_argument("--policy", type=Path, required=True, help="ONNX planner or PyTorch checkpoint")
    parser.add_argument("--response", default=FITTED_RESPONSE_NAME,
                        help="response name or JSON path (default: packaged fitted model)")
    parser.add_argument("--contact-margin", type=float, default=0.0, metavar="METRES")
    parser.add_argument("--lane-version", choices=("v1", "v2"), help="required for checkpoints without lane metadata")
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--seed", type=int, default=0, help="episode sampling seed")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--episodes", type=int, help="number of sampled episodes (default: 1)")
    selection.add_argument("--starts", type=Path, help="JSON list of {scenario: exact filename, tick: release index}")
    parser.add_argument("--output", type=Path, help="write one detailed JSONL record per episode")
    parser.add_argument("--trace", type=Path, help="write every action and endpoint of one episode as JSONL")
    parser.add_argument("--trace-index", type=int, default=0, help="zero-based requested episode to trace (default: 0)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--episode-ticks", type=int, default=80, help="number of scored actions")
    parser.add_argument("--warmup-ticks", type=int, default=20, help="unscored policy actions before release")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    parser.add_argument("--amp", action="store_true", help="use CUDA fp16 autocast for a Torch policy")
    args = parser.parse_args(argv)
    mode = None if args.lane_version is None else args.lane_version == "v2"
    details = any((args.starts, args.output, args.trace))
    try:
        if args.trace_index and not args.trace:
            raise ValueError("--trace-index requires --trace")
        inputs = [*args.scenarios, args.map, args.policy, args.starts]
        if args.response not in (FITTED_RESPONSE_NAME, "follower-table"):
            inputs.append(Path(args.response))
        inputs = {path.resolve() for path in inputs if path is not None}
        outputs = [path.resolve() for path in (args.output, args.trace) if path is not None]
        if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
            raise ValueError("trace and report must have distinct output paths separate from all inputs")
        starts = None
        if args.starts:
            starts = json.loads(args.starts.read_text(encoding="utf-8-sig"))
            if not isinstance(starts, list) or not starts:
                raise ValueError("starts must be a nonempty JSON list")
        episodes = len(starts) if starts is not None else (1 if args.episodes is None else args.episodes)
        if episodes < 1:
            raise ValueError("episodes must be a positive integer")
        policy = BatchedPolicy(args.policy, args.device, amp=args.amp, threads=args.threads, pass_v2=mode)
        bank = ScenarioBank(Scenario.load(path) for path in args.scenarios)
        size = min(args.batch_size, episodes) if details else args.batch_size
        env = ReplayEnv(bank, MapPack.load(args.map), size, episode_ticks=args.episode_ticks,
                        warmup_ticks=args.warmup_ticks, seed=args.seed, split=args.split, pass_v2=policy.pass_v2,
                        response=args.response, margin=args.contact_margin, sampler=None if details else "uniform",
                        details=details)
        if details:
            if starts is None:
                pairs = env.starts.sample(episodes, env.rng)
                starts = [dict(scenario=bank.scenarios[sid].path.name, tick=int(tick)) for sid, tick in pairs]
            rows, trace = run_starts(env, policy, starts, trace_index=args.trace_index if args.trace else None)
            if args.trace:
                _write_jsonl(trace, args.trace)
        else:
            summary = run_episodes(env, policy, episodes)
            rows = summary["episodes"]
        for row in rows:
            scenario = bank.scenarios[row["scenario_id"]]
            row.update(scenario_seed=scenario.seed, scenario_source=scenario.meta["source"],
                       scenario_path=str(scenario.path))
        settings = dict(split=args.split, seed=args.seed, batch_size=size, episode_ticks=args.episode_ticks,
                        warmup_ticks=args.warmup_ticks, policy=str(args.policy), weights=policy.weights,
                        pass_v2=policy.pass_v2, device=args.device, amp=args.amp, map=str(args.map),
                        response=args.response, contact_margin_m=args.contact_margin)
        if details:
            for row in rows:
                row.update(settings)
            _write_jsonl(rows, args.output)
        else:
            summary.update(settings, scenarios=[str(path) for path in args.scenarios])
            print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


def _write_jsonl(rows, path):
    if path is None:
        for row in rows:
            print(json.dumps(row, allow_nan=False))
    else:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

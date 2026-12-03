"""Held-out standstill and closed-loop planner probes. Run with python -m ado.brain.planner_probes."""
import argparse
import json
import math
import operator
import sys
from pathlib import Path

import numpy as np
import torch

from . import scene, train
from .model import Brain
from .pass_kinematics import REST_MPS


CUES = ("red_yellow", "standing_vehicle", "walker", "nothing")
HOLD_M = 0.5
TAPERS = ("cone_straight", "cone_bend", "taper_from_rest")


class NonfinitePrediction(ValueError):
    """A candidate path or mode score contained NaN or infinity."""


def _outputs(paths, scores):
    paths, scores = torch.as_tensor(paths).float().cpu(), torch.as_tensor(scores).float().cpu()
    if (paths.ndim != 4 or paths.shape[2:] != (scene.FUTURE_STEPS, 2)
            or scores.shape != paths.shape[:2] or paths.shape[1] == 0):
        raise ValueError("Expected candidate paths [batch, modes, steps, 2] and scores [batch, modes]")
    if not (paths.isfinite().all() and scores.isfinite().all()):
        raise NonfinitePrediction("Planner returned a nonfinite candidate path or mode score")
    return paths, scores


def torch_predictor(model):
    """Adapt the evaluated planner to the same batched interface as an exported network."""
    device = next(model.parameters()).device

    @torch.inference_mode()
    def predict(inputs):
        if model.training:
            raise ValueError("Planner probes require model.eval()")
        feed = {k: v.to(device=device, dtype=torch.bool if k.endswith("mask") else torch.float32)
                for k, v in inputs.items()}
        return _outputs(*model(**feed))

    return predict


def load_predictor(path):
    """Return the predictor and the weights selected by the checkpoint's evaluation record."""
    if Path(path).suffix.lower() == ".onnx":
        from .runtime import Planner
        planner = Planner(path, threads=1)

        def predict(inputs):
            feed = {k: v.detach().cpu().numpy().astype(np.bool_ if k.endswith("mask") else np.float32, copy=False)
                    for k, v in inputs.items()}
            feed["ego"] = feed["ego"][:, :planner.ego_width]
            return _outputs(*planner.session.run(["paths", "logits"], feed))

        return predict, "onnx"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("metrics", {}).get("evaluated_weights")
    if weights is None:
        weights = "ema" if "ema_state" in checkpoint else "stored_state"
    if weights not in ("ema", "raw", "stored_state"):
        raise ValueError(f"Unknown evaluated weights in checkpoint: {weights!r}")
    config = dict(checkpoint["config"])
    version = config.pop("scene", None)
    if version not in (None, scene.LEGACY_VERSION, scene.VERSION):
        raise ValueError(f"Unsupported checkpoint scene version: {version!r}")
    model = Brain(**config)
    model.load_state_dict(checkpoint["ema_state" if weights == "ema" else "state"])
    return torch_predictor(model.eval()), weights


def _cues(inputs):
    agents, controls = inputs["agents"], inputs["controls"]
    signal = (inputs["control_mask"] & (controls[..., 6] > 0)
              & ((controls[..., 2] > 0) | (controls[..., 3] > 0)) & (controls[..., 0] > 0)
              & (controls[..., :2].norm(dim=-1) < 60.)).any(1)
    distance = train._on_route(agents[..., :2], inputs["route"])
    ahead = inputs["agent_mask"] & (agents[..., 0] > 0) & (agents[..., :2].norm(dim=-1) < 50.)
    standing = (ahead & (distance < 2.) & (agents[..., 8] > 0) & (agents[..., 4:6].norm(dim=-1) < REST_MPS)).any(1)
    walker = (ahead & (distance < 3.) & (agents[..., 9] > 0)).any(1)
    return torch.where(signal, 0, torch.where(standing, 1, torch.where(walker, 2, 3))).cpu()


def _hold_summary(samples):
    count = len(samples)
    result = {"samples": count}
    for col, name in enumerate(("chosen_true_stand", "any_mode_true_stand", "chosen_backward")):
        hits = int(samples[:, col].sum())
        result[name + "_count"] = hits
        result[name + "_rate"] = hits / count if count else None
    result["median_command_mps"] = float(np.median(samples[:, 3])) if count else None
    return result


@torch.inference_mode()
def hold_probe(predictor, data, *, batch_size=256):
    """Score every qualifying logged row once, in bounded batches, with no artificial placements."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    count = len(data["ego"])
    measurements = []
    for start in range(0, count, batch_size):
        batch = slice(start, start + batch_size)
        future = data["future"][batch].float()
        logged_travel = future.diff(dim=1).norm(dim=-1).sum(1)
        mask = (data["ego"][batch, 0] < REST_MPS) & (logged_travel < HOLD_M)
        if not mask.any():
            continue
        rows = mask.nonzero(as_tuple=True)[0] + start
        inputs = train.inputs_at(data, rows)
        paths, scores = _outputs(*predictor({key: value.cpu() for key, value in inputs.items()}))
        if len(paths) != len(rows):
            raise ValueError("Planner output batch size differs from the number of hold rows")
        steps = paths.diff(dim=2, prepend=torch.zeros_like(paths[:, :, :1]))
        lengths = steps.norm(dim=-1)
        true_stand = lengths.sum(2) < HOLD_M
        selected = scores.argmax(1)
        indices = torch.arange(len(paths))
        measurements.append(torch.stack([
            true_stand[indices, selected], true_stand.any(1), (steps[indices, selected, :, 0] < 0).any(1),
            lengths[indices, selected, 1] / scene.FUTURE_DT, _cues(inputs)
        ], dim=1).numpy())
    samples = np.concatenate(measurements) if measurements else np.empty((0, 5))
    return dict(scanned_rows=count, overall=_hold_summary(samples),
                by_cue={name: _hold_summary(samples[samples[:, 4] == i]) for i, name in enumerate(CUES)},
                denominator="All held-out rows with ego speed <0.5 m/s and logged inter-waypoint travel <0.5 m. "
                            "Each row contributes once to overall and to one cue group.",
                metrics="Chosen uses the highest mode score. A true stand has <0.5 m summed travel from the origin. "
                        "Backward counts chosen plans with any negative ego-x step including the origin. "
                        "Command is the chosen 0.5-1 s chord length divided by 0.5 s.",
                cue_precedence="First matching visible cue: on-route red/yellow ahead within 60 m; vehicle ahead "
                               "within 50 m, <2 m from route at speed <0.5 m/s; pedestrian ahead within 50 m "
                               "and <3 m from route; otherwise nothing. Distances to ego are radial.")


def score_probes(predictor, data, *, do_hold=True, do_rollout=True, **rollout_options):
    """Preserve independent probe results when a model returns nonfinite values."""
    from .rollout_probe import rollout_probe
    results = {}
    for name, enabled, probe, options in (
            ("hold_probe", do_hold, hold_probe, {}),
            ("rollout_probe", do_rollout, rollout_probe, rollout_options)):
        if enabled:
            try:
                results[name] = probe(predictor, data, **options)
            except NonfinitePrediction as exc:
                results[name] = {"error": str(exc)}
    return results


def evaluate_gates(hold, rollout, *, min_true_stand=.88, max_median_command=.1, max_red_crossings=0,
                   max_walker_touches=0, max_lead_touches=0, max_taper_touches=0, max_red_creep=.5,
                   min_hold_samples=1):
    """Gate only measured cohorts. Missing counts, metrics and nonfinite values fail closed."""
    from .rollout_probe import COHORTS
    overall = (hold or {}).get("overall", {})
    cohorts = (rollout or {}).get("cohorts", {})
    gates = {}

    def gate(name, actual, threshold, comparison, samples, complete):
        measured = complete and isinstance(actual, (int, float)) and math.isfinite(actual)
        compare = {">=": operator.ge, "<=": operator.le, "<": operator.lt}[comparison]
        passed = measured and compare(actual, threshold)
        gates[name] = dict(actual=actual, threshold=threshold, comparison=comparison,
                           samples=samples, passed=bool(passed))

    n = overall.get("samples", 0)
    enough = n >= max(1, min_hold_samples)
    gate("chosen_true_stand_rate", overall.get("chosen_true_stand_rate"), min_true_stand, ">=", n, enough)
    gate("median_command_mps", overall.get("median_command_mps"), max_median_command, "<=", n, enough)

    def rollout_gate(name, names, field, threshold, comparison="<="):
        groups = [cohorts.get(label, {}) for label in names]
        samples = sum(group.get("samples", 0) for group in groups)
        values = [group.get(field) for group in groups]
        complete = all(group.get("samples", 0) > 0 for group in groups) and all(
            isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values)
        actual = sum(values) if complete else None
        gate(name, actual, threshold, comparison, samples, complete)
        gates[name]["cohorts"] = list(names)

    rollout_gate("red_crossings", ("red_line",), "crept_over_line", max_red_crossings)
    rollout_gate("red_max_total_creep_m", ("red_line",), "max_total_creep_m", max_red_creep, "<")
    rollout_gate("walker_touches", COHORTS, "walker_touch_events", max_walker_touches)
    rollout_gate("lead_touches", COHORTS, "lead_touch_events", max_lead_touches)
    rollout_gate("taper_touches", TAPERS, "target_touch_events", max_taper_touches)
    return {"passed": all(g["passed"] for g in gates.values()), "gates": gates}


def add_gate_arguments(parser):
    parser.add_argument("--gate-min-stand", type=float, default=.88)
    parser.add_argument("--gate-max-command", type=float, default=.1, help="median hold command in m/s")
    parser.add_argument("--gate-max-red-crossings", type=int, default=0)
    parser.add_argument("--gate-max-red-creep", type=float, default=.5, help="exclusive limit in metres")
    parser.add_argument("--gate-max-walker-touches", type=int, default=0)
    parser.add_argument("--gate-max-lead-touches", type=int, default=0)
    parser.add_argument("--gate-max-taper-touches", type=int, default=0)


def gate_thresholds(args):
    return dict(min_true_stand=args.gate_min_stand, max_median_command=args.gate_max_command,
                max_red_crossings=args.gate_max_red_crossings, max_red_creep=args.gate_max_red_creep,
                max_walker_touches=args.gate_max_walker_touches, max_lead_touches=args.gate_max_lead_touches,
                max_taper_touches=args.gate_max_taper_touches)


def main(argv=None):
    from .rollout_probe import DEFAULT_HELDOUT_LIMIT, DEFAULT_STEPS, format_cohort_table
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="folder with val-*.npz shards; optional for synthetic rollout")
    parser.add_argument("--probe", choices=("hold", "rollout", "both"), default="both")
    parser.add_argument("--limit", type=int, help="same scoring-split row limit used by the trainer")
    parser.add_argument("--out", type=Path, help="also write the JSON report here")
    parser.add_argument("--rollout-limit", type=int, default=DEFAULT_HELDOUT_LIMIT)
    parser.add_argument("--rollout-per-cohort", type=int, help="override all start counts (default 16, red 20)")
    parser.add_argument("--rollout-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--legacy-rollout", action="store_true", help="use the original first-waypoint dynamics")
    parser.add_argument("--legacy-rollout-sampling", action="store_true",
                        help="use the original additive held-out and synthetic counts (default 4 per source)")
    add_gate_arguments(parser.add_argument_group("eligibility thresholds for --probe both"))
    args = parser.parse_args(argv)
    if args.probe != "rollout" and args.data is None:
        parser.error("--data is required for the held-out hold probe")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    thresholds = gate_thresholds(args)
    if not 0 <= args.gate_min_stand <= 1 or any(v < 0 or not math.isfinite(v) for v in thresholds.values()):
        parser.error("gate thresholds must be finite and nonnegative, with --gate-min-stand between 0 and 1")
    torch.set_num_threads(1)
    data = None
    if args.data is not None:
        files = sorted(args.data.glob("val-*.npz"))
        selected = files[1::2] if len(files) > 1 else files
        data = {k: torch.from_numpy(v) for k, v in train.load(args.data, "val", args.limit, selected).items()}
    predict, weights = load_predictor(args.model)
    report = dict(evaluated_weights=weights)
    if args.data is not None:
        report["validation_split"] = dict(shards=[p.name for p in selected], rows=len(data["ego"]))
    scores = score_probes(predict, data, do_hold=args.probe != "rollout", do_rollout=args.probe != "hold",
                          limit=args.rollout_limit, per_cohort=args.rollout_per_cohort, steps=args.rollout_steps,
                          legacy_dynamics=args.legacy_rollout, legacy_sampling=args.legacy_rollout_sampling)
    report.update({name.removesuffix("_probe"): result for name, result in scores.items()})
    if args.probe == "both":
        report["eligibility"] = evaluate_gates(report["hold"], report["rollout"], **thresholds)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf8")
    if "rollout" in report:
        print(format_cohort_table(report["rollout"]), file=sys.stderr)
    print(output)
    return report


if __name__ == "__main__":
    main()

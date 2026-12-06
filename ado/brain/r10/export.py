"""Export R10-v2 brain to ONNX opset 17, matching ado/brain/runtime.py's 8-input / 2-output contract.

  <venv-brain python> export.py --ckpt RUN/final.pt --out RUN/brain_r10v2.onnx --mode search --brake
  [--variants full|compact] [--weights '{"red_light": 8.0}'] [--pass-v2 1] [--packed DIR]

Modes:
  prior   Scene trunk + proposal decoder only (NO Judge call, zero leakage).
  judge   6 proposals scored by World-Model Judge + composite_score.
  search  Expands proposals to ~27 (or 12 compact) kinematic variants, batch-judges all, returns top 6.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
from .model import AGENTS, CONTROLS, INPUTS, LANES, LANE_POINTS, ROUTE_POINTS, SCENE_VERSION, R10v2Brain, R10v2Config, ScoreWeights, parts
from .search import InCarJudge, InCarPrior, InCarSearch


def load_in_car(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    fmt = ck.get("format")
    if fmt == "r10v2-weights-v1":
        cfg, state = ck["config"], ck["model"]
        used = "final.pt (" + ("EMA" if ck.get("used_ema") else "live") + ")"
    elif fmt == "r10v2-train-ckpt-v1":
        cfg = ck["config"]["model"]
        state = ck["ema"] if ck.get("ema_started") else ck["model"]
        used = "ckpt (" + ("EMA" if ck.get("ema_started") else "live") + ")"
    else:
        raise SystemExit(f"{ckpt_path}: not an r10v2 checkpoint (found format={fmt!r})")
    brain = R10v2Brain(R10v2Config.from_dict(cfg))
    brain.load_state_dict(state, strict=True)
    return brain.float().eval(), cfg, used


def _synthetic_rows(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    agents = torch.randn(n, AGENTS, 11, generator=g) * 10.0
    h = torch.rand(n, AGENTS, generator=g) * 6.283185
    agents[..., 2], agents[..., 3] = torch.cos(h), torch.sin(h)
    agents[..., 6:8] = agents[..., 6:8].abs().clamp(0.5, 5.0)
    return dict(
        ego=torch.stack([torch.rand(n, generator=g) * 10.0 + 1.0, torch.full((n,), 13.9), torch.ones(n)], 1),
        agents=agents,
        agent_mask=torch.rand(n, AGENTS, generator=g) > 0.3,
        lanes=torch.randn(n, LANES, LANE_POINTS, 2, generator=g) * 20.0,
        lane_mask=torch.rand(n, LANES, generator=g) > 0.3,
        controls=torch.randn(n, CONTROLS, 7, generator=g),
        control_mask=torch.rand(n, CONTROLS, generator=g) > 0.5,
        route=torch.cumsum(torch.full((n, ROUTE_POINTS, 2), 0.0) + torch.tensor([3.0, 0.1]), 1),
    )


def rows(packed, n):
    if packed and (Path(packed) / "manifest.json").exists():
        from .data import decode_waymo, eval_rows
        for kind in ("waymo", "carla"):
            raw = eval_rows(packed, kind, n, torch.device("cpu"))
            if len(raw) >= n:
                b = decode_waymo(torch.from_numpy(raw[:n]))
                return {k: b[k] for k in INPUTS}
    return _synthetic_rows(n)


def parse_weights(spec):
    if not spec:
        return ScoreWeights()
    p = Path(spec)
    d = json.loads(p.read_text()) if p.is_file() else json.loads(spec)
    return ScoreWeights.from_dict(d)


def export_onnx(brain, cfg, out_path, *, mode="judge", variants="full", brake=False,
                weights: ScoreWeights | None = None, pass_v2="1", continuity=0.0, packed=None, threads=3, used="memory"):
    import onnx
    import onnxruntime

    torch.set_num_threads(threads)
    sw = ScoreWeights() if weights is None else weights
    if mode == "prior":
        wrapper = InCarPrior(brain).eval()
    elif mode == "judge":
        wrapper = InCarJudge(brain, sw).eval()
    elif mode == "search":
        wrapper = InCarSearch(brain, sw, variants=variants, brake=brake).eval()
    else:
        raise ValueError(f"unknown mode {mode!r}")

    ex = rows(packed, 8)
    args = tuple(ex[k][:2] for k in INPUTS)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        args,
        str(out),
        input_names=list(INPUTS),
        output_names=["paths", "logits"],
        opset_version=17,
        dynamic_axes={n: {0: "batch"} for n in (*INPUTS, "paths", "logits")},
        dynamo=False,
    )
    proto = onnx.load(str(out))
    meta = dict(
        scene=SCENE_VERSION,
        config=json.dumps(cfg),
        weights=json.dumps(sw.to_dict()),
        mode=mode,
        search="off" if mode != "search" else variants + ("+brake" if brake else ""),
        pass_v2=str(pass_v2),
        continuity=str(float(continuity)),
        brain="r10v2",
    )
    for k, v in meta.items():
        e = proto.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(proto, str(out))
    onnx.checker.check_model(str(out))

    so = onnxruntime.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = onnxruntime.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    parity = {}
    for n in (1, 7):
        feed = {k: ex[k][:n].numpy().astype(np.bool_ if k.endswith("mask") else np.float32) for k in INPUTS}
        po, lo = sess.run(["paths", "logits"], feed)
        with torch.no_grad():
            pt, lt = wrapper(*(ex[k][:n] for k in INPUTS))
        p_err = float(np.abs(po - pt.numpy()).max())
        l_err = float(np.abs(lo - lt.numpy()).max())
        parity[f"batch_{n}"] = dict(
            paths_max_abs=p_err,
            logits_max_abs=l_err,
            same_choice=bool((lo.argmax(1) == lt.numpy().argmax(1)).all()),
        )

    p_parts = parts(brain)
    p_total = sum(p_parts.values())
    p_prior = (
        p_parts["token and geometry inputs"]
        + p_parts["scene trunk"]
        + p_parts["proposal decoder and path head"]
    )
    res = dict(
        onnx=str(out),
        bytes=out.stat().st_size,
        weights=used,
        mode=mode,
        opset=17,
        parameters_in_car=p_prior if mode == "prior" else p_total,
        inputs={i.name: (i.type, i.shape) for i in sess.get_inputs()},
        outputs=[o.name for o in sess.get_outputs()],
        metadata=sorted(meta),
        parity=parity,
        parity_ok=all(v["paths_max_abs"] < 1e-3 and v["logits_max_abs"] < 1e-3 for v in parity.values()),
    )
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["prior", "judge", "search"], default="judge")
    p.add_argument("--brake", action="store_true", help="with --mode search: include hard-brake candidate")
    p.add_argument("--variants", choices=["compact", "full", "v3"], default="full")
    p.add_argument("--continuity", type=float, default=0.0, help="kinematic tick-to-tick plan continuity weight")
    p.add_argument("--weights", default=None, help="JSON string or path to ScoreWeights JSON")
    p.add_argument("--pass-v2", choices=["0", "1"], default="1")
    p.add_argument("--packed", default=None)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args(argv)

    brain, cfg, used = load_in_car(a.ckpt)
    sw = parse_weights(a.weights)
    res = export_onnx(
        brain,
        cfg,
        a.out,
        mode=a.mode,
        variants=a.variants,
        brake=a.brake,
        weights=sw,
        pass_v2=a.pass_v2,
        continuity=a.continuity,
        packed=a.packed,
        threads=a.threads,
        used=used,
    )
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["parity_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

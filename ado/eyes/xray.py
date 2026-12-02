"""How much does the planner lean on what no sensor on the car can see?

    python -m ado.eyes.xray --brain brain.onnx --drives <labelled drive folder> ... --out xray.json

The planner was trained on the simulator's full list: every road user within
100 m, hidden or not, and the state of every traffic light, facing the car or
not. Perfect eyes could not give it that. This runs the planner on recorded
ticks twice, once with the full list and once with a list cut down to what the
sensors could in principle deliver, and reports how far apart the two chosen
paths end. No detector is involved: it measures the planner, not the eyes.

Cut-down lists:
  touched      road users with no lidar return on any sweep the detector is shown are left out
  taught       only road users touched well enough to be taught to the detector are kept
  faced        only lights with a head facing a camera on that tick (a cut-out on the tape) are kept
  touched+faced
  parked       the full list plus the map's own parked vehicles, which the eyes will also report

And the full list with one kind of detector error put in, sized like the errors the first detector makes:
  turned       every standing vehicle is listed back to front
  jitter       every box is moved by about 0.15 m and turned by about 3 degrees
  velocity     every moving road user's velocity is off by about 0.4 m/s; standing ones are given 0.2 m/s

    python -m ado.eyes.xray relist --cut touched --drives <labelled drive folder> ... --out <folder>

writes each drive again with its ground truth cut down that way, in the form `ado.brain.city pack` reads, so
the planner can be trained on lists without the road users no lidar return ever touched. That needs the tape's
labels, so it works on drives recorded with ado.eyes.record only.

Needs the carla module (for the map) and onnxruntime; no simulator, no PyTorch.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ado.brain import sim

from . import data, label, score, tape

CUTS = ("touched", "taught", "faced", "touched+faced", "parked", "turned", "jitter", "velocity")


def cut(raw, which, near, trail, faced, parked, random=None):
    care, drop = data.taught(near, trail)
    out = dict(raw)
    if which in ("turned", "jitter", "velocity"):
        actors = [list(actor) for actor in raw["actors"]]
        for actor in actors:                    # kind x y yaw vx vy half-length half-width offset-x offset-y
            speed = math.hypot(actor[4], actor[5])
            if which == "turned" and actor[0] == "vehicle" and speed < 0.3:
                actor[3] += 180.0
            if which == "jitter":
                actor[1] += random.normal(0.0, 0.15)
                actor[2] += random.normal(0.0, 0.15)
                actor[3] += random.normal(0.0, 3.0)
            if which == "velocity" and actor[0] != "object":
                size = 0.4 if speed >= 0.3 else 0.2
                actor[4] += random.normal(0.0, size)
                actor[5] += random.normal(0.0, size)
        out["actors"] = actors
    if which in ("touched", "touched+faced"):
        out["actors"] = [a for a, hidden in zip(raw["actors"], drop) if not hidden]
    if which == "taught":
        out["actors"] = [a for a, kept in zip(raw["actors"], care) if kept]
    if which in ("faced", "touched+faced"):
        out["lights"] = [row for row in raw["lights"] if (round(row[1], 3), round(row[2], 3)) in faced]
    if which == "parked":
        out["actors"] = list(raw["actors"]) + parked
    return out


def relist(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cut", choices=("touched", "taught"), default="touched")
    args = parser.parse_args(argv)
    for folder in args.drives:
        recorded = tape.Tape(folder)
        header, rows = recorded.scenes()
        labels = label.load(folder)
        listed, kept, total = [], 0, 0
        for tick, raw in enumerate(rows):
            at = label.at(labels, tick)
            listed.append(cut(raw, args.cut, labels["near"][at], labels["trail"][at], set(), []))
            kept, total = kept + len(listed[-1]["actors"]), total + len(raw["actors"])
        score.relist(folder, args.out, dict(header, road_users=f"ground truth, only those {args.cut} by the lidar"), listed)
        print(f"ADO_EYES_RELIST {folder.name}: kept {kept} of {total} road-user sightings", flush=True)
    return 0


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["relist"]:
        return relist(argv[1:])
    import carla

    from ado.brain.runtime import Planner
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brain", type=Path, required=True)
    parser.add_argument("--drives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=5)
    args = parser.parse_args(argv)
    planner = Planner(args.brain)
    xodr = next(Path(__file__).resolve().parents[2].glob(".local/carla-1.0/**/Town03_Opt.xodr"))
    road_map = carla.Map("Town03_Opt", xodr.read_text(encoding="utf8"))
    pieces = sim.map_lane_pieces(road_map, pass_v2=planner.pass_v2)
    random = np.random.default_rng(0)
    gaps = {name: [] for name in CUTS}
    worst = {name: [] for name in CUTS}
    for folder in args.drives:
        recorded = tape.Tape(folder)
        header, rows = recorded.scenes()
        labels = label.load(folder)
        offset, path = header["offset"], sim.mirror(header["route"])
        stops = {row["id"]: [(round(s[0], 3), round(s[1], 3)) for s in row["stops"]] for row in recorded.header["lights"]}
        parked = [["vehicle", x, y, yaw, 0.0, 0.0, ex, ey, 0.0, 0.0]
                  for _, _, x, y, _, ex, ey, _, yaw in recorded.header["static"]]
        for tick in range(0, len(rows), args.every):
            raw = rows[tick]
            full = sim.pack(raw, offset, pieces, path)
            if full is None:
                continue
            at = label.at(labels, tick)
            faced = {stop for facts, _ in recorded.lamps(tick) if facts["facing"] >= 0.5 for stop in stops[facts["light"]]}
            near_parked = [p for p in parked if math.hypot(p[1] - raw["ego"][0], p[2] - raw["ego"][1]) <= 100.0]
            for name in CUTS:
                less = sim.pack(cut(raw, name, labels["near"][at], labels["trail"][at], faced, near_parked, random),
                                offset, pieces, path)
                gap = score.plan_gap(planner, full, less)
                gaps[name].append(gap)
                worst[name].append((abs(gap[1]), folder.name, tick))
        print(f"{folder.name}: done", flush=True)
    report = dict(brain=str(args.brain), drives=[p.name for p in args.drives], every=args.every)
    for name in CUTS:
        both = np.array(gaps[name])
        report[name] = dict(ticks=len(both), end_gap_m_mean=round(float(both[:, 0].mean()), 3),
                            end_gap_m_p95=round(float(np.percentile(both[:, 0], 95)), 3),
                            share_end_gap_over_2m=round(float((both[:, 0] > 2.0).mean()), 4),
                            share_travel_differs_3m=round(float((np.abs(both[:, 1]) > 3.0).mean()), 4),
                            goes_further_without_m_mean=round(float(both[:, 1].mean()), 3),
                            worst=[dict(drive=d, tick=t, travel_difference_m=round(v, 2))
                                   for v, d, t in sorted(worst[name], reverse=True)[:8]])
    args.out.write_text(json.dumps(report, indent=1), encoding="utf8")
    print("ADO_EYES_XRAY " + json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

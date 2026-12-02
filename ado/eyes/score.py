"""Score the eyes on recorded drives they were not trained on.

    python -m ado.eyes.score --model eyes.onnx --lamps lamps.onnx --drives <folder> ... --out report.json

The whole perception step (ado.eyes.runtime.Eyes: detector, tracker, lamp
reader) is run over each tape tick by tick, exactly as on the car, and what it
reports is compared with the simulator's ground truth of the same tick:

  * by kind and by distance (0-20, 20-40, 40-70, 70-100 m): how many of the road users
    the lidar touched were found ("recall, seen"), how many of all road users
    the planner's ground truth lists, hidden ones included ("recall, all"), and
    how many reported boxes were real ("precision");
  * for found road users: position, heading and velocity error. Heading is
    given twice: as reported, and ignoring a half-turn, because lidar cannot
    tell a parked car's nose from its tail;
  * how often a road user's track changed identity;
  * for the traffic light ahead on the route: how often its state was right,
    wrong, or not reported.

With --relist it also writes each drive again as the eyes saw it, in the form
the planner's packer reads. With --brain it also runs the planner on both descriptions of every tenth tick
and reports how far apart the chosen paths end. That is the question that
matters for driving: does the planner decide the same from the eyes as from
the ground truth.

Only road users inside the detector's grid are counted (ado.eyes.bev: 48 m
behind to 80 m ahead, 52 m to either side). A reported box and a labelled one
are "the same" when they are of the same kind and their centres are within
GATES of each other. Boxes on road users the
lidar barely touched, and on the map's own parked cars, count neither for nor
against precision.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ado.brain import scene, sim

from . import bev, data, frames, label, runtime, tape

GATES = (2.0, 1.0, 1.0, 1.0)             # metres, per kind in frames.KINDS
REACHES = label.REACHES
LIGHT_AHEAD = 60.0


def pair(truth, reported, gates=GATES):
    """Nearest pairs first, same kind, within the kind's gate. Returns [(truth index, reported index)]."""
    if not len(truth) or not len(reported):
        return []
    gaps = np.hypot(truth[:, None, 0] - reported[None, :, 0], truth[:, None, 1] - reported[None, :, 1])
    allowed = (truth[:, None, 7] == reported[None, :, 7]) & (gaps <= np.asarray(gates)[truth[:, 7].astype(int)][:, None])
    pairs, used_t, used_r = [], set(), set()
    for flat in np.argsort(gaps, axis=None):
        t, r = divmod(int(flat), gaps.shape[1])
        if not allowed[t, r]:
            if gaps[t, r] > max(gates):
                break
            continue
        if t not in used_t and r not in used_r:
            pairs.append((t, r))
            used_t.add(t)
            used_r.add(r)
    return pairs


def in_grid(box):
    return bev.X_RANGE[0] <= box[0] < bev.X_RANGE[1] and bev.Y_RANGE[0] <= box[1] < bev.Y_RANGE[1]


def band(distance):
    for index, (low, high) in enumerate(REACHES):
        if low <= distance < high:
            return index
    return None


class Tally:
    """Adds up one drive after another."""

    def __init__(self):
        shape = (len(frames.KINDS), len(REACHES))
        self.seen, self.seen_found = np.zeros(shape, int), np.zeros(shape, int)
        self.all, self.all_found = np.zeros(shape, int), np.zeros(shape, int)
        self.reported, self.real = np.zeros(shape, int), np.zeros(shape, int)
        self.errors = [[[] for _ in REACHES] for _ in frames.KINDS]      # (position, heading, velocity, truth speed)
        self.switches, self.followed = 0, 0
        self.light = dict(ticks=0, right=0, wrong=0, missing=0)
        self.plan = []                                                    # (end gap m, travel difference m)
        self.plan_seen = []
        self.plan_objects = []
        self._last = {}

    def tick(self, truth, care, drop, ids, reported, track_ids=None):
        """truth: every labelled box of the tick (N, 8). care/drop: data.taught of them. reported: (M, 9)."""
        judged = ~drop                                         # touched at all
        pairs = pair(truth, reported)
        found = {t: r for t, r in pairs}
        for index, box in enumerate(truth):
            where = band(float(np.hypot(box[0], box[1])))
            if where is None or ids[index] < 0 or not in_grid(box):
                continue
            kind = int(box[7])
            self.all[kind, where] += 1
            self.all_found[kind, where] += index in found
            if care[index]:
                self.seen[kind, where] += 1
                self.seen_found[kind, where] += index in found
            if index in found:
                got = reported[found[index]]
                turn = abs(scene.wrap(got[2] - box[2]))
                self.errors[kind][where].append((float(np.hypot(got[0] - box[0], got[1] - box[1])), math.degrees(turn),
                                                 float(np.hypot(got[3] - box[3], got[4] - box[4])),
                                                 float(np.hypot(box[3], box[4]))))
                if track_ids is not None and care[index]:
                    key = int(ids[index])
                    if key in self._last and self._last[key] != int(track_ids[found[index]]):
                        self.switches += 1
                    self.followed += key not in self._last
                    self._last[key] = int(track_ids[found[index]])
        claimed = {r: t for t, r in pairs}
        for index, box in enumerate(reported):
            where = band(float(np.hypot(box[0], box[1])))
            if where is None:
                continue
            kind = int(box[7])
            if index in claimed:
                t = claimed[index]
                if ids[t] < 0 or not care[t]:
                    continue                                   # a parked map car or a barely touched road user
                self.reported[kind, where] += 1
                self.real[kind, where] += 1
                continue
            # Not paired: forgiven only if it sits on something that is really there but was not to be judged.
            near = np.hypot(truth[:, 0] - box[0], truth[:, 1] - box[1]) if len(truth) else np.zeros(0)
            if len(near) and near.min() <= 2.0 and (ids[near.argmin()] < 0 or not care[near.argmin()]):
                continue
            self.reported[kind, where] += 1

    def new_drive(self):
        self._last = {}

    def report(self):
        def share(a, b):
            return None if not b else round(float(a) / float(b), 4)
        out = {}
        for k, kind in enumerate(frames.KINDS):
            for r, (low, high) in enumerate(REACHES):
                if not self.all[k, r] and not self.reported[k, r]:
                    continue
                errors = np.array(self.errors[k][r]).reshape(-1, 4)
                moving = errors[errors[:, 3] > 1.0]
                row = dict(road_users_seen=int(self.seen[k, r]), recall_seen=share(self.seen_found[k, r], self.seen[k, r]),
                           road_users_all=int(self.all[k, r]), recall_all=share(self.all_found[k, r], self.all[k, r]),
                           reported=int(self.reported[k, r]), precision=share(self.real[k, r], self.reported[k, r]))
                if len(errors):
                    half = np.minimum(errors[:, 1], 180.0 - errors[:, 1])
                    row.update(position_m=round(float(errors[:, 0].mean()), 3),
                               heading_deg_median=round(float(np.median(errors[:, 1])), 2),
                               heading_deg_median_ignoring_half_turn=round(float(np.median(half)), 2),
                               reversed_share=round(float((errors[:, 1] > 90.0).mean()), 4),
                               velocity_mps=round(float(errors[:, 2].mean()), 3),
                               velocity_mps_moving=round(float(moving[:, 2].mean()), 3) if len(moving) else None)
                out[f"{kind} {low:.0f}-{high:.0f} m"] = row
        out["identity"] = dict(road_users_followed=self.followed, identity_changes=self.switches)
        light = self.light
        out["light ahead"] = dict(light, accuracy=share(light["right"], light["ticks"]))
        for name, rows in (("planner, eyes against ground truth", self.plan),
                           ("planner, eyes' road users with true lights against ground truth", self.plan_objects),
                           ("planner, seen-only ground truth against ground truth", self.plan_seen)):
            if rows:
                gaps = np.array(rows)
                out[name] = dict(ticks=len(gaps), end_gap_m_mean=round(float(gaps[:, 0].mean()), 3),
                                 end_gap_m_p95=round(float(np.percentile(gaps[:, 0], 95)), 3),
                                 travel_difference_m_mean=round(float(np.abs(gaps[:, 1]).mean()), 3),
                                 share_travel_differs_3m=round(float((np.abs(gaps[:, 1]) > 3.0).mean()), 4))
        return out


def light_ahead(lights_raw, frame, route):
    """The state at the nearest stop point on the route within LIGHT_AHEAD, and that point, or (None, None)."""
    controls = [(name, float(x), -float(y)) for name, x, y in lights_raw]
    packed, mask = scene.pack_controls(controls, frame, route)
    best = None
    for row in packed[mask]:
        if row[6] > 0.5 and row[0] > 0.0 and np.hypot(row[0], row[1]) <= LIGHT_AHEAD:
            if best is None or np.hypot(row[0], row[1]) < np.hypot(best[0], best[1]):
                best = row
    if best is None:
        return None, None
    return scene.SIGNALS[int(best[2:6].argmax())], best[:2]


def plan_gap(planner, first, second):
    """How far apart the planner's chosen paths end for two descriptions of one tick, and the difference in travel."""
    paths_a, sure_a = planner.plan(first)
    paths_b, sure_b = planner.plan(second)
    a, b = paths_a[int(sure_a.argmax())], paths_b[int(sure_b.argmax())]
    return float(np.hypot(*(a[-1] - b[-1]))), float(np.hypot(*b[-1]) - np.hypot(*a[-1]))


class Replay:
    """Stands in for the detector network with the boxes it gave on an earlier pass over the same drive.

    The network takes most of the time of a pass. With its boxes kept, the tracker and the light memory can be
    changed and scored again in a fraction of it.
    """

    def __init__(self, detector, kept):
        self.lidar, self.radar, self.meta, self.least = detector.lidar, detector.radar, detector.meta, detector.least
        with np.load(kept) as data:
            self.boxes, self.end = data["boxes"], np.cumsum(data["count"])
        self.tick = 0

    def detect(self, now, past, radar=None):
        start = int(self.end[self.tick - 1]) if self.tick else 0
        boxes = self.boxes[start:int(self.end[self.tick])].astype(np.float64)
        self.tick += 1
        return boxes[boxes[:, 8] >= self.least]          # kept at the first pass's --least: it can only be raised


def relist(folder, target, header, listed):
    """Write a recorded drive again as the eyes saw it: the same ticks, car and route, the eyes' road users and lights.

    The result has the files `python -m ado.brain.city pack` reads, so the planner can be trained on what the
    eyes really report while its answers still come from where the driver went.
    """
    import gzip
    import shutil
    target = Path(target) / Path(folder).name
    target.mkdir(parents=True, exist_ok=True)
    with gzip.open(target / "scenes.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in (header, *listed):
            stream.write(json.dumps(row))
            stream.write(chr(10))
    for name in ("trace.jsonl.gz", "summary.json", "grade.json"):
        if (Path(folder) / name).is_file():
            shutil.copyfile(Path(folder) / name, target / name)


def score_drive(folder, eyes_factory, tally, planner=None, pieces=None, first=0, last=None, plan_every=10, note=print,
                keep=None, relist_to=None):
    import cv2
    drive = data.Drive(folder)
    recorded = tape.Tape(folder)
    eyes = eyes_factory(recorded.header, folder)
    kept, listed = [], []
    tally.new_drive()
    offset = drive.scene_header["offset"]
    path = sim.mirror(drive.scene_header["route"])
    for tick in range(first, drive.ticks if last is None else min(last, drive.ticks)):
        raw, pose = drive.rows[tick], drive.truth[tick]["ego"]
        seen = eyes.see(raw["ego"], pose, drive.sweep(tick), drive.radar(tick), None)
        kept.append(eyes.detections)
        found = [(facts, cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
                 for facts, png in recorded.lamps(tick)]
        seen["lights"] = eyes.watch.absorb(found, pose, sim.SceneReader.REACH)
        listed.append(seen)
        at = label.at(drive.labels, tick)
        truth = drive.labels["box"][at].astype(np.float64)
        care, drop = data.taught(drive.labels["near"][at], drive.labels["trail"][at])
        boxes, _, parked_ids = drive.boxes(tick)
        parked = boxes[parked_ids < 0]
        everything = np.vstack([truth, parked]) if len(parked) else truth
        ids = np.concatenate([drive.labels["id"][at], np.full(len(parked), -1)])
        care_all = np.concatenate([care, np.zeros(len(parked), bool)])
        drop_all = np.concatenate([drop, np.zeros(len(parked), bool)])
        tally.tick(everything, care_all, drop_all, ids, eyes.rows, eyes.ids if eyes.tracker is not None else None)
        frame = sim.ego_frame(raw["ego"][0], raw["ego"][1], raw["ego"][2], *offset[:2])
        route = scene.route_from_path(path, frame)
        if route is not None:
            wanted, _ = light_ahead(raw["lights"], frame, route)
            if wanted is not None:
                got, _ = light_ahead(seen["lights"], frame, route)
                tally.light["ticks"] += 1
                tally.light["right" if got == wanted else "missing" if got is None else "wrong"] += 1
        if planner is not None and tick % plan_every == 0:
            full = sim.pack(raw, offset, pieces, path)
            mine = sim.pack(seen, offset, pieces, path)
            if full is not None and mine is not None:
                tally.plan.append(plan_gap(planner, full, mine))
                tally.plan_objects.append(plan_gap(planner, full, sim.pack(dict(seen, lights=raw["lights"]), offset,
                                                                          pieces, path)))
                touched = dict(raw, actors=[actor for actor, hidden in zip(raw["actors"], drop) if not hidden])
                tally.plan_seen.append(plan_gap(planner, full, sim.pack(touched, offset, pieces, path)))
        if tick % 500 == 0:
            note(f"{Path(folder).name}: tick {tick} of {drive.ticks}")
    if relist_to is not None:
        relist(folder, relist_to, dict(drive.scene_header, road_users_and_lights="as reported by ado.eyes"), listed)
    if keep is not None:
        with Path(keep).open("wb") as stream:
            np.savez_compressed(stream, boxes=np.concatenate(kept).astype(np.float32),
                                count=np.array([len(k) for k in kept], np.int32))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lamps", type=Path)
    parser.add_argument("--drives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--brain", type=Path, help="planner to compare decisions with (needs the carla module for the map)")
    parser.add_argument("--no-tracker", action="store_true", help="score the detector's boxes as they come")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--last", type=int, help="stop each drive at this tick")
    parser.add_argument("--least", type=float, default=0.3, help="confidence a detection needs")
    parser.add_argument("--relist", type=Path, metavar="FOLDER",
                        help="also write each drive there as the eyes saw it, for `ado.brain.city pack`")
    parser.add_argument("--keep", action="store_true",
                        help="save the network's boxes beside --out, and use saved ones when they are there")
    args = parser.parse_args(argv)
    detector = runtime.Detector(args.model, args.threads, args.least)
    lamp_reader = runtime.LampReader(args.lamps) if args.lamps else None
    planner = pieces = None
    if args.brain:
        import carla
        from ado.brain.runtime import Planner
        planner = Planner(args.brain)
        xodr = next(Path(__file__).resolve().parents[2].glob(".local/carla-1.0/**/Town03_Opt.xodr"))
        road_map = carla.Map("Town03_Opt", xodr.read_text(encoding="utf8"))
        pieces = sim.map_lane_pieces(road_map, pass_v2=planner.pass_v2)
    tally = Tally()
    def kept_file(folder):
        return args.model.parent / f"boxes-{Path(folder).name}.npz"

    def make(header, folder):
        source = detector
        if args.keep and kept_file(folder).is_file():
            source = Replay(detector, kept_file(folder))
        return runtime.Eyes(source, lamp_reader, header, not args.no_tracker)

    for folder in args.drives:
        fresh = args.keep and not kept_file(folder).is_file() and args.last is None
        score_drive(folder, make, tally, planner, pieces, last=args.last, keep=kept_file(folder) if fresh else None,
                    relist_to=args.relist)
    report = dict(model=str(args.model), lamps=str(args.lamps) if args.lamps else None,
                  drives=[p.name for p in args.drives], tracker=not args.no_tracker, least=args.least,
                  gates_m=dict(zip(frames.KINDS, GATES)), **tally.report())
    args.out.write_text(json.dumps(report, indent=1), encoding="utf8")
    print("ADO_EYES_SCORE " + json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

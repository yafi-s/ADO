"""Turn a recorded drive's ground truth into the detector's labels, and count what the lidar really touched.

    python -m ado.eyes.label <drive folder> [<drive folder> ...]

The planner's ground truth lists every road user within 100 m, whether or not
anything on the car can see it. A detector can only be taught, and fairly
scored, on what its sensors touch. So for every road user on every tick this
counts the lidar returns inside its box and writes `labels.npz` next to the tape:

  count   (T,)     road users on each tick; the arrays below hold them tick after tick
  box     (S, 8)   frames.boxes rows: x y heading vx vy length width kind, planner's ego frame
  id      (S,)     simulator actor id, constant for one road user through a drive
  floor   (S, 2)   bottom and top of the box, metres above the ego's origin
  near    (S,)     returns of the detector's lidar inside the box on this tick
  trail   (S,)     the same summed over this tick and the earlier ticks the detector is shown

NumPy only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import bev, frames, tape

GROW = 0.15                 # metres added around a box when counting returns
REACHES = ((0.0, 20.0), (20.0, 40.0), (40.0, 70.0), (70.0, 100.0))


def inside(points, boxes, floor, grow=GROW):
    """How many of `points` (N, 3+, ego frame) fall in each box. boxes: (M, 8). floor: (M, 2)."""
    counts = np.zeros(len(boxes), np.int32)
    for index, (box, (low, high)) in enumerate(zip(boxes, floor)):
        dx, dy = points[:, 0] - box[0], points[:, 1] - box[1]
        c, s = np.cos(box[2]), np.sin(box[2])
        along, across = dx * c + dy * s, -dx * s + dy * c
        counts[index] = int(np.count_nonzero(
            (np.abs(along) <= box[5] / 2 + grow) & (np.abs(across) <= box[6] / 2 + grow)
            & (points[:, 2] >= low - grow) & (points[:, 2] <= high + grow)))
    return counts


def floors(truth_row):
    """Bottom and top of each road user's box above the ego's origin, from the tape's extra facts."""
    ego_z = truth_row["ego"][2]
    out = np.zeros((len(truth_row["actors"]), 2), np.float32)
    for index, (_, _, z, half_height, box_z) in enumerate(truth_row["actors"]):
        centre = z + box_z - ego_z
        out[index] = centre - half_height, centre + half_height
    return out


def ego_points(recorded, tick, lidar):
    """One lidar's returns on this tick in the planner's ego frame, without the car's own body."""
    header = recorded.header
    points = frames.to_ego(recorded.lidar(tick, lidar), header["lidars"][lidar], header["ego"]["offset"])
    return bev.off_ego(points, header["ego"]["extent"][0], header["ego"]["extent"][1])


def label(folder, lidar=bev.LIDAR):
    recorded = tape.Tape(folder)
    scene_header, rows = recorded.scenes()
    truth = recorded.truth()
    if len(rows) != len(truth):
        raise ValueError(f"{folder}: {len(rows)} scenes for {len(truth)} taped ticks")
    count, box, ident, floor, near = [], [], [], [], []
    for tick, (raw, extra) in enumerate(zip(rows, truth)):
        boxes = frames.boxes(raw, scene_header["offset"])
        levels = floors(extra)
        count.append(len(boxes))
        box.append(boxes)
        ident.append([actor[0] for actor in extra["actors"]])
        floor.append(levels)
        near.append(inside(ego_points(recorded, tick, lidar), boxes, levels))
    trail = []
    for tick in range(len(rows)):
        total = near[tick].astype(np.int64).copy()
        for back in bev.PAST:
            if tick - back >= 0 and len(near[tick - back]):
                earlier = dict(zip(ident[tick - back], near[tick - back]))
                total += np.array([earlier.get(key, 0) for key in ident[tick]], np.int64)
        trail.append(total)
    out = dict(count=np.array(count, np.int32),
               box=np.concatenate(box).astype(np.float32) if box else np.zeros((0, frames.BOX), np.float32),
               id=np.concatenate([np.asarray(i, np.int64) for i in ident]).astype(np.int32),
               floor=np.concatenate(floor), near=np.concatenate(near).astype(np.int32),
               trail=np.concatenate(trail).astype(np.int32))
    with (Path(folder) / "labels.npz").open("wb") as stream:
        np.savez_compressed(stream, **out)
    out["end"] = np.cumsum(out["count"])
    return out


def load(folder):
    with np.load(Path(folder) / "labels.npz") as data:
        out = {name: data[name] for name in data.files}
    out["end"] = np.cumsum(out["count"])
    return out


def at(labels, tick):
    """(slice of this tick's road users) into the flat arrays."""
    end = int(labels["end"][tick])
    return slice(end - int(labels["count"][tick]), end)


def touched(labels):
    """By kind and distance: how many road-user sightings there are and what share the lidar touches."""
    box, near, trail = labels["box"], labels["near"], labels["trail"]
    distance = np.hypot(box[:, 0], box[:, 1])
    report = {}
    for index, kind in enumerate(frames.KINDS):
        for low, high in REACHES:
            pick = (box[:, 7] == index) & (distance >= low) & (distance < high)
            if not pick.any():
                continue
            report[f"{kind} {low:.0f}-{high:.0f} m"] = dict(
                sightings=int(pick.sum()), median_returns=float(np.median(near[pick])),
                none=round(float((near[pick] == 0).mean()), 3), one_or_two=round(float(((near[pick] > 0) & (near[pick] < 3)).mean()), 3),
                three_or_more=round(float((near[pick] >= 3).mean()), 3),
                trail_five_or_more=round(float((trail[pick] >= 5).mean()), 3))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--again", action="store_true", help="label a drive even if labels.npz is already there")
    args = parser.parse_args(argv)
    for folder in args.folders:
        if (folder / "labels.npz").is_file() and not args.again:
            labels = load(folder)
        else:
            labels = label(folder)
        print(f"ADO_EYES_LABELS {folder.name} " + json.dumps(touched(labels)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

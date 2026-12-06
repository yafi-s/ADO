"""The detector's view of the world: a bird's-eye grid in, a grid of box answers out.

Input. Lidar points of the current tick and of four earlier ticks, all brought
into the planner's ego frame as it is now, are counted into cells of CELL
metres. The current sweep is split into height slices; each earlier sweep adds
two coarser slices, so a moving thing leaves a trail the network can read its
speed from. Radar returns add where they hit and how fast that point moves
along the beam over the ground.

Output. One cell in STRIDE x STRIDE input cells. Per cell: how likely each kind
of thing has its box centre there, and for a centre the exact position inside
the cell, size, heading and velocity. `targets` writes the answer the network
is trained on and `decode` reads boxes back out of it; the two are inverses.

Arrays are (channels, rows, columns) with rows along +x (forward) and columns
along +y (left). NumPy only: the same code runs in training and on the car.
"""
import math

import numpy as np

from . import frames

LIDAR = "top"                                                   # the tape's lidar the detector reads
X_RANGE, Y_RANGE = (-48.0, 80.0), (-52.0, 52.0)
CELL, STRIDE = 0.25, 2
ROWS, COLUMNS = round((X_RANGE[1] - X_RANGE[0]) / CELL), round((Y_RANGE[1] - Y_RANGE[0]) / CELL)
NOW_SLICES = (-0.4, 0.15, 0.5, 0.9, 1.3, 1.8, 2.5, 4.0)        # edges of the current sweep's height slices
PAST_SLICES = (0.15, 1.0, 2.5)
PAST = (1, 2, 4, 8)                                             # ticks back (0.1 s each)
RADAR_CHANNELS = 2
CHANNELS = len(NOW_SLICES) - 1 + len(PAST) * (len(PAST_SLICES) - 1) + RADAR_CHANNELS
FULL = 8.0                                                      # points in a cell that count as "full"
KINDS = len(frames.KINDS)
ANSWERS = 8                                                     # dx dy log-length log-width sin cos vx vy
SPEED_UNIT = 10.0                                               # m/s per unit of the velocity answers
DEFAULT_RANGES = (X_RANGE, Y_RANGE)                             # the first detectors' grid: 48 m behind, 80 m ahead


def use(x_range=None, y_range=None):
    """Set the stretch of road the grid covers, for this process. The network is the same for any stretch (it
    is all convolutions); a detector file says which one it was trained on, and that is the one to use with it.
    The planner was trained on road users up to 100 m away all round; the first detectors saw 48 m behind and
    80 m ahead, and a planner fed by them pulled out in front of a car coming up from 69 m behind."""
    global X_RANGE, Y_RANGE, ROWS, COLUMNS
    x_range, y_range = x_range or DEFAULT_RANGES[0], y_range or DEFAULT_RANGES[1]
    rows, columns = (x_range[1] - x_range[0]) / CELL, (y_range[1] - y_range[0]) / CELL
    if rows <= 0 or columns <= 0 or rows % (8 * STRIDE) or columns % (8 * STRIDE):
        raise ValueError(f"grid {x_range} x {y_range} m must be a whole number of {8 * STRIDE * CELL} m steps each way")
    X_RANGE, Y_RANGE = (float(x_range[0]), float(x_range[1])), (float(y_range[0]), float(y_range[1]))
    ROWS, COLUMNS = round(rows), round(columns)


def _count(points, edges, out):
    """Add one sweep's points to `out` (slices, ROWS, COLUMNS) as a share of FULL."""
    slices = len(edges) - 1
    row = np.floor((points[:, 0] - X_RANGE[0]) / CELL).astype(np.int64)
    column = np.floor((points[:, 1] - Y_RANGE[0]) / CELL).astype(np.int64)
    level = np.searchsorted(np.asarray(edges, np.float32), points[:, 2], side="right") - 1
    keep = (row >= 0) & (row < ROWS) & (column >= 0) & (column < COLUMNS) & (level >= 0) & (level < slices)
    flat = (level[keep] * ROWS + row[keep]) * COLUMNS + column[keep]
    # Only the cells that got a point are touched: a sweep fills a few per cent of the grid, and counting into
    # every cell of it cost more than everything else done to build one example.
    cells, counts = np.unique(flat, return_counts=True)
    out.reshape(-1)[cells] += np.minimum(counts, FULL).astype(np.float32) / np.float32(FULL)


def off_ego(points, half_length, half_width, margin=0.35):
    """Drop returns from the car's own body and sensor mast."""
    return points[(np.abs(points[:, 0]) > half_length + margin) | (np.abs(points[:, 1]) > half_width + margin)]


def raster(now, past=(), radar=None):
    """now: (N, 3+) ego-frame points of this tick. past: one array per entry of PAST (None where the drive
    had not begun). radar: (M, 3) x, y and speed along the beam over the ground, or None. -> (CHANNELS, ROWS, COLUMNS)."""
    out = np.zeros((CHANNELS, ROWS, COLUMNS), np.float32)
    first = len(NOW_SLICES) - 1
    _count(now, NOW_SLICES, out[:first])
    width = len(PAST_SLICES) - 1
    for index, points in enumerate(past):
        if points is not None and len(points):
            _count(points, PAST_SLICES, out[first + index * width:first + (index + 1) * width])
    if radar is not None and len(radar):
        row = np.floor((radar[:, 0] - X_RANGE[0]) / CELL).astype(np.int64)
        column = np.floor((radar[:, 1] - Y_RANGE[0]) / CELL).astype(np.int64)
        keep = (row >= 0) & (row < ROWS) & (column >= 0) & (column < COLUMNS)
        out[-2, row[keep], column[keep]] = 1.0
        out[-1, row[keep], column[keep]] = np.clip(radar[keep, 2] / SPEED_UNIT, -2.0, 2.0)
    return out


def cell_of(x, y):
    """Output cell (row, column) and the position inside it (0..1 each) of an ego-frame point."""
    size = CELL * STRIDE
    u, v = (np.asarray(x) - X_RANGE[0]) / size, (np.asarray(y) - Y_RANGE[0]) / size
    row, column = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    return row, column, u - row, v - column


def targets(boxes, care=None):
    """Box rows (frames.boxes) -> what the network should answer.

    care: per box, 1 to teach it, 0 to leave its neighbourhood unjudged (a thing the sensors barely touch:
    answering either way is not held against the network). Returns (heat (KINDS, R, C), answers
    (ANSWERS, R, C), centre mask (R, C), judged mask (KINDS, R, C)).
    """
    rows, columns = ROWS // STRIDE, COLUMNS // STRIDE
    heat = np.zeros((KINDS, rows, columns), np.float32)
    answers = np.zeros((ANSWERS, rows, columns), np.float32)
    centres = np.zeros((rows, columns), np.float32)
    judged = np.ones((KINDS, rows, columns), np.float32)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, frames.BOX)
    care = np.ones(len(boxes), bool) if care is None else np.asarray(care, bool)
    size = CELL * STRIDE
    for box, taught in sorted(zip(boxes, care), key=lambda pair: pair[1]):      # taught boxes are written last
        row, column, du, dv = cell_of(box[0], box[1])
        if not (0 <= row < rows and 0 <= column < columns):
            continue
        kind = int(box[7])
        bw, bh = max(abs(float(box[5])), 0.05), max(abs(float(box[6])), 0.05)
        spread = float(np.clip(0.3 * math.sqrt(bw * bh) / size, 0.8, 3.0))
        reach = int(math.ceil(3 * spread))
        r0, r1, c0, c1 = max(0, row - reach), min(rows, row + reach + 1), max(0, column - reach), min(columns, column + reach + 1)
        if not taught:
            judged[kind, r0:r1, c0:c1] = 0.0
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        bump = np.exp(-((rr - row) ** 2 + (cc - column) ** 2) / (2 * spread * spread)).astype(np.float32)
        heat[kind, r0:r1, c0:c1] = np.maximum(heat[kind, r0:r1, c0:c1], bump)
        judged[kind, r0:r1, c0:c1] = 1.0
        heat[kind, row, column] = 1.0
        answers[:, row, column] = (du, dv, math.log(bw), math.log(bh),
                                   math.sin(box[2]), math.cos(box[2]), box[3] / SPEED_UNIT, box[4] / SPEED_UNIT)
        centres[row, column] = 1.0
    return heat, answers, centres, judged


def decode(heat, answers, least=0.3, most=64, nms_radius=0.85):
    """The network's answer -> (N, 9) box rows with a confidence in the last column, most confident first.

    heat: (KINDS, R, C) probabilities. A cell is a detection when no neighbour of the same kind beats it,
    followed by class-aware NMS so one cone/pole cannot emit both an object and a pedestrian box and one
    large vehicle cannot emit split boxes, while a real pedestrian beside a cone or car is kept.
    """
    kinds, rows, columns = heat.shape
    padded = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=-1.0)
    around = np.max([padded[:, 1 + dr:1 + dr + rows, 1 + dc:1 + dc + columns]
                     for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)], axis=0)
    kind, row, column = np.nonzero((heat >= least) & (heat >= around))
    score = heat[kind, row, column]
    order = np.argsort(-score, kind="stable")[:max(most * 4, most)]
    kind, row, column, score = kind[order], row[order], column[order], score[order]
    got = answers[:, row, column]
    size = CELL * STRIDE
    out = np.zeros((len(order), frames.BOX + 1), np.float64)
    out[:, 0] = X_RANGE[0] + (row + got[0]) * size
    out[:, 1] = Y_RANGE[0] + (column + got[1]) * size
    out[:, 2] = np.arctan2(got[4], got[5])
    out[:, 3:5] = got[6:8].T * SPEED_UNIT
    out[:, 5:7] = np.exp(np.clip(got[2:4].T, -4.0, 4.0))
    out[:, 7] = kind
    out[:, 8] = score
    if nms_radius > 0.0 and len(out) > 1:
        kept = []
        r_cross2 = float(nms_radius) ** 2
        r_small2 = min(float(nms_radius), 0.65) ** 2
        r_tie2 = min(float(nms_radius), 0.35) ** 2
        r_veh2 = max(float(nms_radius), 1.2) ** 2
        for idx in range(len(out)):
            x, y, k, sc = out[idx, 0], out[idx, 1], int(out[idx, 7]), out[idx, 8]
            drop = False
            for j in kept:
                kj = int(out[j, 7])
                d2 = (x - out[j, 0]) ** 2 + (y - out[j, 1]) ** 2
                if k == kj:
                    if (k == 0 and d2 < r_veh2) or d2 < r_tie2:
                        drop = True
                        break
                elif d2 < r_small2 or (d2 < r_cross2 and (k == 0 or kj == 0 or sc < 0.65 * out[j, 8])):
                    drop = True
                    break
            if drop:
                continue
            kept.append(idx)
            if len(kept) >= most:
                break
        out = out[kept]
    elif len(out) > most:
        out = out[:most]
    return out

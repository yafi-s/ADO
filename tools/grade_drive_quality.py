"""Strict frame-by-frame driving-quality grader for ADO roam & showcase drives.

A drive passes ONLY when safety, active obstacle passing, lane-keeping precision,
steering/pedal smoothness, and green-light flow ALL clear the bar. Passing a high
harness score with towed obstacles, steering sawing, or traffic-jam freezes fails.

Usage:
    python tools/grade_drive_quality.py <drive-or-media-dir> [--town-json PATH] [--json]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Non-negotiable driving quality gates (human frame-by-frame inspection bar)
GATES = {
    "collisions": ("==", 0),
    "red_lights": ("==", 0),
    "offroad_s": ("<=", 0.2),
    "towed_obstacles": ("==", 0),
    "steer_reversals_per_min": ("<=", 10.0),
    "hard_steer_reversals_per_min": ("<=", 2.5),
    "std_dsteer": ("<=", 0.015),
    "throttle_brake_flips_per_min": ("<=", 22.0),
    "open_road_lat_median_m": ("<=", 0.25),
    "open_road_lat_p95_m": ("<=", 0.55),
    "open_road_lat_gt_0_6m_pct": ("<=", 4.0),
    "standing_for_nothing_s": ("<=", 10.0),
    "max_free_stand_streak_s": ("<=", 4.5),
}


def _load_town_segments(town_json: Path):
    """Load road centreline segments from web/media/towns/<Map>.json (CARLA world x, y)."""
    data = json.loads(town_json.read_text(encoding="utf-8"))
    segs_a, segs_b, segs_dir = [], [], []
    for road in data.get("roads", []):
        pts = road if isinstance(road, list) else road.get("points") or road.get("xy") or []
        if len(pts) < 2:
            continue
        arr = np.asarray([[p[0], p[1]] for p in pts], dtype=np.float64)
        ab = arr[1:] - arr[:-1]
        lens = np.hypot(ab[:, 0], ab[:, 1])
        ok = lens > 1e-3
        if not ok.any():
            continue
        segs_a.append(arr[:-1][ok])
        segs_b.append(arr[1:][ok])
        segs_dir.append(ab[ok] / lens[ok, None])
    if not segs_a:
        return None
    return np.vstack(segs_a), np.vstack(segs_b), np.vstack(segs_dir)


def _nearest_same_dir_lane_offset(xs, ys, yaws_deg, segs):
    """Exact perpendicular distance (m) from each pose to nearest same-direction driving lane centre."""
    a, b, d = segs
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-9)
    mid = 0.5 * (a + b)
    n = len(xs)
    out = np.full(n, np.nan, dtype=np.float64)
    rad = np.radians(yaws_deg)
    hx, hy = np.cos(rad), np.sin(rad)
    # Chunked exact projection (fast even for 10k ticks x 5k segments)
    for i in range(0, n, 256):
        j = min(n, i + 256)
        px = xs[i:j, None]
        py = ys[i:j, None]
        dx = px - mid[None, :, 0]
        dy = py - mid[None, :, 1]
        # Coarse filter within 12 m of segment midpoint
        near = (dx * dx + dy * dy) < 144.0
        # Heading alignment: parallel lanes (town.json stores some OpenDRIVE polylines antiparallel)
        align = np.abs(hx[i:j, None] * d[None, :, 0] + hy[i:j, None] * d[None, :, 1])
        valid = near & (align > 0.70)
        for k in range(j - i):
            idx = np.flatnonzero(valid[k])
            if not len(idx):
                continue
            rx = xs[i + k] - a[idx, 0]
            ry = ys[i + k] - a[idx, 1]
            t = np.clip((rx * ab[idx, 0] + ry * ab[idx, 1]) / ab2[idx], 0.0, 1.0)
            qx = a[idx, 0] + t * ab[idx, 0]
            qy = a[idx, 1] + t * ab[idx, 1]
            out[i + k] = float(np.hypot(xs[i + k] - qx, ys[i + k] - qy).min())
    return out


def _load_roam_dir(folder: Path):
    """Load trace + summary from either a roam output folder, a raw capture folder, or a built media folder."""
    manifest_p = folder / "manifest.json"
    replay_p = folder / "replay.json.gz"
    summary_p = folder / "summary.json"
    roam_trace_p = folder / "roam-trace.jsonl.gz"
    trace_p = folder / "trace.jsonl.gz"

    summary = {}
    map_name = None
    rows = []

    if replay_p.is_file() and manifest_p.is_file():
        summary = json.loads(manifest_p.read_text(encoding="utf-8"))
        map_name = summary.get("map")
        with gzip.open(replay_p, "rt", encoding="utf-8") as f:
            frames = json.load(f)
        for fr in frames:
            ego = (fr.get("observer_map") or {}).get("ego") or [0.0, 0.0, 0.0]
            plan = fr.get("plan_xy") or []
            plan_end = plan[-1] if len(plan) >= 2 else ego[:2]
            ex, ey, yaw = float(ego[0]), float(ego[1]), float(ego[2])
            # Express plan end in ego frame (+x ahead, +y left in right-handed)
            rad = math.radians(yaw)
            c, s = math.cos(rad), math.sin(rad)
            dx, dy = float(plan_end[0]) - ex, float(plan_end[1]) - ey
            px = c * dx + s * dy
            py_right = -s * dx + c * dy
            rows.append(dict(
                t=float(fr.get("sim_time", 0.0)),
                x=ex, y=ey, yaw=yaw,
                v=float(fr.get("speed_mps", 0.0)),
                steer=float(fr.get("steer", 0.0)),
                throttle=float(fr.get("throttle", 0.0)),
                brake=float(fr.get("brake", 0.0)),
                plan_m=float(math.hypot(px, py_right)),
                plan_end_y=-py_right,
                hazard=bool(fr.get("phase")),
                free=None,
                blocked=None,
                signal=None,
            ))
    else:
        if summary_p.is_file():
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
        elif (folder.parent / "roam.json").is_file():
            roam_json = json.loads((folder.parent / "roam.json").read_text(encoding="utf-8"))
            seed_str = folder.name
            for d in roam_json.get("drives", []):
                if str(d.get("seed")) == seed_str:
                    summary = d
                    break
            map_name = roam_json.get("town") or roam_json.get("map")
        map_name = map_name or summary.get("map") or summary.get("town") or "Town10HD_Opt"
        src = roam_trace_p if roam_trace_p.is_file() else trace_p
        if not src.is_file():
            raise FileNotFoundError(f"No replay.json.gz or trace.jsonl.gz found in {folder}")
        with gzip.open(src, "rt", encoding="utf-8") as f:
            raw_rows = [json.loads(line) for line in f]
        haz_windows = []
        for h in summary.get("hazards") or []:
            e, p = h.get("entered_s"), h.get("passed_s")
            if isinstance(e, (int, float)):
                haz_windows.append((float(e) - 1.0, float(p) + 4.0 if isinstance(p, (int, float)) else float(e) + 25.0))
        for r in raw_rows:
            if "x" in r and "v" in r:
                t_val = float(r.get("t", 0.0))
                in_haz = bool(r.get("hazard")) or any(lo <= t_val <= hi for lo, hi in haz_windows)
                rows.append(dict(
                    t=t_val,
                    x=float(r["x"]), y=float(r["y"]), yaw=float(r["yaw"]),
                    v=float(r["v"]),
                    steer=float(r["steer"]), throttle=float(r["throttle"]), brake=float(r["brake"]),
                    plan_m=float(r.get("plan_m", 0.0)),
                    plan_end_y=float("nan"),
                    hazard=in_haz,
                    free=r.get("free"),
                    blocked=r.get("blocked"),
                    signal=r.get("signal"),
                ))
    return summary, map_name, rows


def grade_drive(folder: Path, town_json: Path | None = None) -> dict:
    summary, map_name, rows = _load_roam_dir(folder)
    if not rows:
        raise ValueError(f"No trace rows in {folder}")
    if town_json is None:
        cand = folder / "town.json"
        if cand.is_file():
            town_json = cand
        else:
            cand = ROOT / "web/media/towns" / f"{map_name}.json"
            if cand.is_file():
                town_json = cand

    xs = np.array([r["x"] for r in rows], float)
    ys = np.array([r["y"] for r in rows], float)
    yaws = np.array([r["yaw"] for r in rows], float)
    vs = np.array([r["v"] for r in rows], float)
    steers = np.array([r["steer"] for r in rows], float)
    thrs = np.array([r["throttle"] for r in rows], float)
    brks = np.array([r["brake"] for r in rows], float)
    plans = np.array([r["plan_m"] for r in rows], float)
    plan_y = np.array([r["plan_end_y"] for r in rows], float)
    haz_mask = np.array([r["hazard"] for r in rows], bool)

    dt = float(np.median(np.diff([r["t"] for r in rows]))) if len(rows) > 2 else 0.1
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.1

    mov = vs > 1.5
    mov_min = max(float(mov.sum()) * dt / 60.0, 1e-6)
    ds = np.diff(steers)
    s_rev = int(((ds[1:] * ds[:-1] < 0) & (np.abs(ds[1:]) > 0.02) & mov[2:]).sum())
    s_hard = int(((ds[1:] * ds[:-1] < 0) & (np.abs(ds[1:]) > 0.04) & mov[2:]).sum())
    tb_flip = int((((thrs[1:] > 0.05) != (thrs[:-1] > 0.05)) & mov[1:]).sum())
    plan_jump_5m = int(((np.abs(np.diff(plans)) > 5.0) & mov[1:]).sum())

    if np.isfinite(plan_y).any():
        dy = np.abs(np.diff(plan_y))
        both_mov = mov[1:] & mov[:-1] & np.isfinite(dy)
        plan_lat_gt_05_pct = float(100.0 * (dy[both_mov] > 0.5).mean()) if both_mov.any() else 0.0
        plan_lat_gt_10_count = int((dy[both_mov] > 1.0).sum()) if both_mov.any() else 0
    else:
        plan_lat_gt_05_pct = float("nan")
        plan_lat_gt_10_count = -1

    # Lane-center offset on clear non-junction open road (moving > 2 m/s, |steer|<0.18, not in staged hazard)
    lat_med = lat_p95 = lat_gt06_pct = float("nan")
    if town_json is not None and town_json.is_file():
        segs = _load_town_segments(town_json)
        if segs is not None:
            lat = _nearest_same_dir_lane_offset(xs, ys, yaws, segs)
            # town.json excludes junction interiors (where nearest non-junction lane is > 2.2 m away)
            open_mov = (vs > 2.0) & (np.abs(steers) < 0.18) & (~haz_mask) & np.isfinite(lat) & (lat < 2.2)
            if open_mov.any():
                vals = lat[open_mov]
                lat_med = float(np.median(vals))
                lat_p95 = float(np.percentile(vals, 95))
                lat_gt06_pct = float(100.0 * (vals > 0.6).mean())

    # Standing-for-nothing & max continuous free-stand streak
    # Use harness summary when available, plus trace-level free/signal/blocked when logged
    free_stand_flags = np.array([
        (r["v"] < 0.3) and (r["free"] is True) and (r["blocked"] is False) and (r["signal"] in (None, "green", "none", ""))
        for r in rows
    ], bool)
    if any(r["free"] is not None for r in rows):
        stand_nothing_s = float(free_stand_flags.sum()) * dt
        # Longest continuous streak
        max_streak = cur = 0
        for flag in free_stand_flags:
            cur = cur + 1 if flag else 0
            if cur > max_streak:
                max_streak = cur
        max_free_streak_s = float(max_streak) * dt
    else:
        stand_nothing_s = float(summary.get("standing_for_nothing_s") or 0.0)
        max_free_streak_s = float(summary.get("standing_for_nothing_s") or 0.0)

    # Extract summary safety & obstacle pass metrics
    score_block = summary.get("score") if isinstance(summary.get("score"), dict) else {}
    collisions = int(summary.get("collisions", score_block.get("collisions", 0)) or 0)
    red_lights = int(summary.get("red_light_violations", score_block.get("red_lights", 0)) or 0)
    offroad_s = float(summary.get("off_road_s", summary.get("offroad_s", 0.0)) or 0.0)
    hazards = summary.get("hazards") or summary.get("staged") or []
    towed = sum(1 for h in hazards if h.get("towed"))
    placed_passing = sum(1 for h in hazards if h.get("kind") in ("cones", "stalled", "double-parked", "slow-lead") and h.get("reached"))
    passed_passing = sum(1 for h in hazards if h.get("kind") in ("cones", "stalled", "double-parked", "slow-lead") and h.get("passed"))

    metrics = dict(
        folder=str(folder),
        map=map_name,
        outcome=summary.get("outcome", "unknown"),
        duration_s=round(len(rows) * dt, 1),
        moving_min=round(mov_min, 2),
        collisions=collisions,
        red_lights=red_lights,
        offroad_s=round(offroad_s, 2),
        towed_obstacles=int(towed),
        passing_hazards_passed=int(passed_passing),
        passing_hazards_reached=int(placed_passing),
        steer_reversals_per_min=round(s_rev / mov_min, 2),
        hard_steer_reversals_per_min=round(s_hard / mov_min, 2),
        std_dsteer=round(float(np.std(ds[mov[1:]])) if mov[1:].any() else 0.0, 5),
        throttle_brake_flips_per_min=round(tb_flip / mov_min, 2),
        plan_5m_jumps_per_min=round(plan_jump_5m / mov_min, 2),
        plan_lat_jumps_gt_05m_pct=round(plan_lat_gt_05_pct, 2) if np.isfinite(plan_lat_gt_05_pct) else None,
        plan_lat_jumps_gt_10m_count=plan_lat_gt_10_count if plan_lat_gt_10_count >= 0 else None,
        open_road_lat_median_m=round(lat_med, 3) if np.isfinite(lat_med) else None,
        open_road_lat_p95_m=round(lat_p95, 3) if np.isfinite(lat_p95) else None,
        open_road_lat_gt_0_6m_pct=round(lat_gt06_pct, 2) if np.isfinite(lat_gt06_pct) else None,
        standing_for_nothing_s=round(stand_nothing_s, 1),
        max_free_stand_streak_s=round(max_free_streak_s, 1),
    )

    failures = []
    if metrics["outcome"] not in ("complete", "unknown"):
        failures.append(f"outcome={metrics['outcome']} (expected complete)")
    for key, (op, limit) in GATES.items():
        val = metrics.get(key)
        if val is None:
            continue
        ok = (val == limit) if op == "==" else (val <= limit)
        if not ok:
            failures.append(f"{key}={val} (gate {op} {limit})")
    metrics["passed"] = len(failures) == 0
    metrics["failures"] = failures
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--town-json", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    results = [grade_drive(f, args.town_json) for f in args.folders]
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"[{status}] {Path(r['folder']).name} ({r['map']}, {r['duration_s']}s, {r['moving_min']}m mov)")
            print(f"  safety   : col={r['collisions']} red={r['red_lights']} offroad={r['offroad_s']}s | towed={r['towed_obstacles']} ({r['passing_hazards_passed']}/{r['passing_hazards_reached']} passed)")
            print(f"  smooth   : steer_rev={r['steer_reversals_per_min']}/m hard={r['hard_steer_reversals_per_min']}/m std(ds)={r['std_dsteer']:.4f} | thr_flip={r['throttle_brake_flips_per_min']}/m | plan>5m={r['plan_5m_jumps_per_min']}/m")
            print(f"  lane     : med={r['open_road_lat_median_m']}m p95={r['open_road_lat_p95_m']}m >0.6m={r['open_road_lat_gt_0_6m_pct']}% | free_stand={r['standing_for_nothing_s']}s (max streak {r['max_free_stand_streak_s']}s)")
            if r["failures"]:
                print(f"  FAILURES : {'; '.join(r['failures'])}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

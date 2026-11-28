"""Compare drivers on the city course from drives already on disk.

    python -m ado.brain.scorecard --group v0.7 <drive folders...> --group planner <drive folders...>

Each drive folder holds the summary.json, trace.jsonl.gz and grade.json that
`python -m ado.brain.city` writes. Comfort and clearance figures are taken over
drives that completed the course, so a driver is not flattered by stopping early.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .sim import Follower

CLEARANCES = {                           # encounter -> the field holding how close the car came, in metres
    "pedestrian": "minimum_gap_m", "occluded": "minimum_gap_m", "pedestrian-delayed": "minimum_gap_m",
    "signal": "minimum_gap_m", "lead": "minimum_gap_m", "braking": "minimum_gap_m", "cyclist": "minimum_gap_m",
    "left": "minimum_gap_m", "roadworks": "minimum_cone_clearance_m", "barrier": "minimum_barrier_clearance_m",
    "in-lane-obstruction": "minimum_body_clearance_m", "bus": "minimum_bus_clearance_m",
    "slow-traffic": "minimum_body_clearance_m"}


def drive(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    grade = json.loads((folder / "grade.json").read_text(encoding="utf8"))
    with gzip.open(folder / "trace.jsonl.gz", "rt", encoding="utf8") as stream:
        trace = [json.loads(line) for line in stream]
    speed = np.array([row["speed_mps"] for row in trace])
    accel = np.gradient(speed, 0.1)
    accel = np.convolve(accel, np.ones(5) / 5, mode="same")              # half a second, as a rider feels it
    jerk = np.gradient(accel, 0.1)
    steer = np.array([row["steer"] for row in trace])
    sideways = speed ** 2 * np.abs(steer) * np.interp(speed, Follower.TURN_SPEEDS, Follower.TURN_PER_STEER)
    hard = accel < -3.0
    gap = np.array([row["reference_gap_m"] for row in trace])
    lateral = np.abs(np.array([row["lat_error_m"] for row in trace]))
    limit = np.array([row.get("posted_limit_kmh") or row.get("planner", {}).get("posted_limit_kmh") or np.nan
                      for row in trace], dtype=float) / 3.6
    following = (gap < 40.0) & (speed > 3.0)                 # moving with something ahead in its path
    open_road = np.array([row.get("phase") == "clear road" for row in trace]) & (gap >= 59.0) & ~np.isnan(limit)
    moving = speed > 0.5
    # A lane change: from leaving the lane's middle (0.5 m off) to settled in the next lane (3 m off), or back.
    changes, start = [], None
    for index in range(1, len(lateral)):
        if start is None and lateral[index - 1] < 0.5 <= lateral[index]:
            start = index
        elif start is not None and lateral[index] >= 3.0:
            changes.append(0.1 * (index - start)); start = None
        elif start is not None and lateral[index] < 0.5:
            start = None
    out = dict(folder=folder.name, passed=grade["passed"], complete=summary["outcome"] == "complete",
               duration_s=summary["duration_s"], handled=grade["encounters_handled"], unhandled=grade["unhandled"],
               collisions=grade["collisions"], red=grade["red_light_violations"], yields=grade["yield_violations"],
               peak_braking=float(-accel.min()), braking_p99=float(-np.percentile(accel, 1)),
               peak_pull=float(accel.max()), jerk_p99=float(np.percentile(np.abs(jerk), 99)),
               sideways_p99=float(np.percentile(sideways, 99)), sideways_peak=float(sideways.max()),
               hard_brakes=int((hard[1:] & ~hard[:-1]).sum()), standing_s=float((speed < 0.2).sum() * 0.1),
               top_kmh=float(3.6 * speed.max()), over_limit_kmh=grade.get("most_over_limit_kmh"),
               braking_over_2=float(100.0 * (accel[moving] < -2.0).mean()),
               pull_over_2=float(100.0 * (accel[moving] > 2.0).mean()),
               time_gap=float(np.percentile(gap[following] / speed[following], 5)) if following.sum() > 20 else None,
               open_pace=float(100.0 * np.median(speed[open_road] / limit[open_road])) if open_road.sum() > 20 else None,
               lane_change_s=float(np.median(changes)) if changes else None, lane_changes=len(changes),
               sideways_in_change=float(sideways[lateral > 0.5].max()) if (lateral > 0.5).any() else None)
    for event in summary["events"]:
        value = event.get(CLEARANCES.get(event["kind"], ""))
        if event["handled"] and value is not None:
            out["gap " + event["kind"]] = float(value)
    return out


def table(groups):
    names = list(groups)
    rows = []

    def add(label, pick, form="{:.2f}", complete=True):
        cells = []
        for name in names:
            values = [pick(d) for d in groups[name] if (d["complete"] or not complete) and pick(d) is not None]
            cells.append("n/a" if not values else form.format(float(np.median(values)))
                         + (f" ({form.format(float(min(values)))} to {form.format(float(max(values)))})" if len(values) > 1 else ""))
        rows.append((label, cells))

    rows.append(("drives", [str(len(groups[n])) for n in names]))
    rows.append(("passed every check", [f"{sum(d['passed'] for d in groups[n])} of {len(groups[n])}" for n in names]))
    rows.append(("completed the route", [f"{sum(d['complete'] for d in groups[n])} of {len(groups[n])}" for n in names]))
    rows.append(("collisions / red lights / yield violations",
                 [" / ".join(str(sum(d[k] for d in groups[n])) for k in ("collisions", "red", "yields")) for n in names]))
    add("time, s", lambda d: d["duration_s"], "{:.0f}")
    add("standing still, s", lambda d: d["standing_s"], "{:.0f}")
    add("hardest braking, m/s2", lambda d: d["peak_braking"])
    add("braking, worst 1% of the drive, m/s2", lambda d: d["braking_p99"])
    add("brake applications over 3 m/s2", lambda d: d["hard_brakes"], "{:.0f}")
    add("hardest pull-away, m/s2", lambda d: d["peak_pull"])
    add("jerk, worst 1%, m/s3", lambda d: d["jerk_p99"])
    add("share of moving time braking over 2 m/s2, %", lambda d: d["braking_over_2"], "{:.1f}")
    add("share of moving time pulling over 2 m/s2, %", lambda d: d["pull_over_2"], "{:.1f}")
    add("following: closest time gap (5th percentile), s", lambda d: d["time_gap"])
    add("open road: pace as % of the limit", lambda d: d["open_pace"], "{:.0f}")
    add("lane changes made", lambda d: d["lane_changes"], "{:.0f}")
    add("lane change: time to move over, s", lambda d: d["lane_change_s"], "{:.1f}")
    add("lane change: peak sideways force, m/s2", lambda d: d["sideways_in_change"])
    add("sideways force, worst 1%, m/s2", lambda d: d["sideways_p99"])
    add("sideways force, peak, m/s2", lambda d: d["sideways_peak"])
    add("top speed, km/h", lambda d: d["top_kmh"], "{:.1f}")
    add("most over the limit, km/h", lambda d: d["over_limit_kmh"], "{:.1f}")
    for kind in CLEARANCES:
        add(f"closest to: {kind}, m", lambda d, key="gap " + kind: d.get(key))
    width = max(len(label) for label, _ in rows)
    lines = ["| " + "measure".ljust(width) + " | " + " | ".join(names) + " |",
             "|" + "-" * (width + 2) + "|" + "|".join("---" for _ in names) + "|"]
    lines += ["| " + label.ljust(width) + " | " + " | ".join(cells) + " |" for label, cells in rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "FOLDER"))
    parser.add_argument("--json", type=Path, help="also write every drive's figures here")
    args = parser.parse_args(argv)
    groups = {}
    for name, *folders in args.group:
        groups[name] = [drive(f) for f in folders if (Path(f) / "grade.json").is_file()]
    if args.json:
        args.json.write_text(json.dumps(groups, indent=2), encoding="utf8")
    print(table(groups))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

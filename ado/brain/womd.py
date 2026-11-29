"""Turn Waymo Open Motion Dataset scenarios into planner training samples.

Runs inside an authorized private Colab runtime. Raw records and the samples
written here are Waymo data: keep them in private storage, never in the
repository. Use is governed by the Waymo Dataset License Agreement for
Non-Commercial Use.

The wire projection below uses field numbers from Waymo's Apache-2.0
scenario.proto and map.proto at commit
99a4cb3ff07e2fe06c2ce73da001f850f628e45a. Fields that are not listed
(lidar, camera tokens) are skipped by the parser.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

from . import scene

BUCKET = "waymo_open_dataset_motion_v_1_3_1"
SHARDS = {"training": 1000, "validation": 150}
OFFSETS = (10, 20, 30, 40, 50)          # current-time indices sampled from each 9.1 s scenario
STEP = 5                                 # 10 Hz records -> 0.5 s targets
KIND = {1: "vehicle", 2: "pedestrian", 3: "cyclist"}
SIGNAL = {1: "red", 4: "red", 7: "red", 2: "yellow", 5: "yellow", 8: "yellow", 3: "green", 6: "green"}
DRIVABLE = (1, 2)                        # freeway and surface-street lane centres
LIMIT_RANGE_M = 2.5
LIMIT_HEADING_RAD = math.pi / 4
MPH_TO_MPS = 0.44704
MIB = 1024 ** 2


def _schema():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    fd = descriptor_pb2.FileDescriptorProto(name="ado_womd_projection.proto", syntax="proto2")

    def add(name, fields):
        message = fd.message_type.add(name=name)
        for number, key, kind, repeated in fields:
            field = message.field.add(name=key, number=number, label=3 if repeated else 1)
            if isinstance(kind, str):
                field.type, field.type_name = 11, "." + kind
            else:
                field.type = kind
    double, float_, int64, int32, bool_, string = 1, 2, 3, 5, 8, 9
    add("Point", [(1, "x", double, False), (2, "y", double, False)])
    add("Lane", [(1, "speed_limit_mph", double, False), (2, "type", int32, False), (8, "polyline", "Point", True),
                 (9, "entry_lanes", int64, True), (10, "exit_lanes", int64, True)])
    add("StopSign", [(1, "lane", int64, True), (2, "position", "Point", False)])
    add("MapFeature", [(1, "id", int64, False), (3, "lane", "Lane", False), (7, "stop_sign", "StopSign", False)])
    add("LaneState", [(1, "lane", int64, False), (2, "state", int32, False), (3, "stop_point", "Point", False)])
    add("DynamicMapState", [(1, "lane_states", "LaneState", True)])
    add("State", [(2, "center_x", double, False), (3, "center_y", double, False),
                  (5, "length", float_, False), (6, "width", float_, False), (8, "heading", float_, False),
                  (9, "velocity_x", float_, False), (10, "velocity_y", float_, False), (11, "valid", bool_, False)])
    add("Track", [(2, "object_type", int32, False), (3, "states", "State", True)])
    add("Scenario", [(1, "timestamps_seconds", double, True), (2, "tracks", "Track", True),
                     (5, "scenario_id", string, False), (6, "sdc_track_index", int32, False),
                     (7, "dynamic_map_states", "DynamicMapState", True),
                     (8, "map_features", "MapFeature", True), (10, "current_time_index", int32, False)])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Scenario"))


_SCENARIO = None


def parse(payload):
    global _SCENARIO
    if _SCENARIO is None:
        _SCENARIO = _schema()
    return _SCENARIO.FromString(payload)


def _lanes(scenario):
    lanes = {}
    for feature in scenario.map_features:
        if not feature.HasField("lane") or feature.lane.type not in DRIVABLE or len(feature.lane.polyline) < 2:
            continue
        points = scene.resample([(p.x, p.y) for p in feature.lane.polyline], scene.LANE_SPACING)
        if len(points) > 1:
            lanes[feature.id] = (points, tuple(feature.lane.exit_lanes))
    return lanes


def _limit_points(scenario):
    """Original lane points with their forward headings and posted limits in mph."""
    rows = []
    for feature in scenario.map_features:
        if not feature.HasField("lane") or len(feature.lane.polyline) < 2:
            continue
        lane = feature.lane
        points = np.array([(p.x, p.y) for p in lane.polyline])
        steps = np.diff(points, axis=0)
        distinct = (steps != 0).any(axis=1)
        if not distinct.any():
            continue
        points = points[np.r_[True, distinct]]
        dx, dy = steps[distinct].T
        headings = np.arctan2(dy, dx)
        rows.append(np.column_stack([points, np.append(headings, headings[-1]),
                                     np.full(len(points), lane.speed_limit_mph)]))
    return np.concatenate(rows) if rows else np.empty((0, 4))


def _posted_limit(limit_points, frame):
    delta = limit_points[:, :2] - frame.origin
    distance2 = np.square(delta).sum(axis=1)
    aligned = np.abs(scene.wrap(limit_points[:, 2] - frame.heading)) <= LIMIT_HEADING_RAD
    candidates = np.flatnonzero(aligned & (distance2 <= LIMIT_RANGE_M ** 2))
    if not len(candidates):
        return None
    nearest = candidates[distance2[candidates].argmin()]
    mph = limit_points[nearest, 3]
    return float(mph) * MPH_TO_MPS if math.isfinite(mph) and mph > 0 else None


def _usable(state):
    return state.valid and all(math.isfinite(v) for v in (
        state.center_x, state.center_y, state.heading, state.velocity_x, state.velocity_y))


def scenario_samples(scenario, offsets=OFFSETS):
    """Yield (sample, future, t) for each usable current-time index, and count the reasons for skips."""
    skipped = Counter()
    if not 0 <= scenario.sdc_track_index < len(scenario.tracks):
        skipped["no_ego"] = len(offsets)
        return [], skipped
    ego = scenario.tracks[scenario.sdc_track_index].states
    stamps = scenario.timestamps_seconds
    horizon = STEP * scene.FUTURE_STEPS
    lanes = pieces = limit_points = None
    stop_signs = [("stop_sign", f.stop_sign.position.x, f.stop_sign.position.y)
                  for f in scenario.map_features if f.HasField("stop_sign")]
    out = []
    for t in offsets:
        if t + horizon >= min(len(ego), len(stamps)):
            skipped["short"] += 1
            continue
        steps = [t + STEP * k for k in range(scene.FUTURE_STEPS + 1)]
        if not all(_usable(ego[i]) for i in steps):
            skipped["ego_invalid"] += 1
            continue
        if any(abs((stamps[i] - stamps[t]) - (i - t) / 10) > 0.03 for i in steps):
            skipped["timing"] += 1
            continue
        if lanes is None:
            lanes = _lanes(scenario)
            pieces = scene.lane_pieces(lanes)
            limit_points = _limit_points(scenario)
        now = ego[t]
        frame = scene.Frame(now.center_x, now.center_y, now.heading)
        guide = np.array([(s.center_x, s.center_y) for s in ego[t:] if s.valid], dtype=np.float64)
        path = scene.walk_route(lanes, frame, guide)
        if path is None:
            skipped["off_lane"] += 1
            continue
        route = scene.route_from_path(path, frame)
        agents = []
        for index, track in enumerate(scenario.tracks):
            if index == scenario.sdc_track_index or track.object_type not in KIND or len(track.states) <= t:
                continue
            s = track.states[t]
            if _usable(s):
                agents.append((KIND[track.object_type], s.center_x, s.center_y, s.heading,
                               s.velocity_x, s.velocity_y, s.length, s.width))
        controls = list(stop_signs)
        if t < len(scenario.dynamic_map_states):
            for light in scenario.dynamic_map_states[t].lane_states:
                if light.state in SIGNAL and light.HasField("stop_point"):
                    controls.append((SIGNAL[light.state], light.stop_point.x, light.stop_point.y))
        speed = math.hypot(now.velocity_x, now.velocity_y)
        sample = scene.make_sample(speed, frame, agents, pieces, controls, route,
                                   limit_mps=_posted_limit(limit_points, frame))
        future = frame.points([(ego[i].center_x, ego[i].center_y) for i in steps[1:]])
        out.append((sample, future.astype(np.float32), t))
    return out, skipped


def records(path):
    """Payloads of a TFRecord file. Length framing is checked; CRCs are checked when google-crc32c is present."""
    try:
        import google_crc32c
    except ImportError:
        google_crc32c = None

    def masked(data):
        crc = google_crc32c.value(data)
        return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF
    size = path.stat().st_size
    with path.open("rb") as stream:
        position = 0
        while position < size:
            header = stream.read(12)
            if len(header) != 12:
                raise ValueError("truncated TFRecord header")
            length, length_crc = struct.unpack("<QI", header)
            if not 0 < length <= 512 * MIB or position + length + 16 > size:
                raise ValueError("bad TFRecord length")
            payload, footer = stream.read(length), stream.read(4)
            if len(payload) != length or len(footer) != 4:
                raise ValueError("truncated TFRecord payload")
            if google_crc32c and (masked(header[:8]) != length_crc or masked(payload) != struct.unpack("<I", footer)[0]):
                raise ValueError("TFRecord checksum mismatch")
            position += length + 16
            yield payload


def object_name(split, index):
    return f"uncompressed/scenario/{split}/{split}.tfrecord-{index:05d}-of-{SHARDS[split]:05d}"


def choose_shards(split, count):
    """Evenly spaced shard indices, so a small slice still covers the whole split."""
    total = SHARDS[split]
    if not 0 <= count <= total:
        raise ValueError(f"{split} has {total} shards")
    return sorted({int(i * total / count) for i in range(count)}) if count else []


def _token(grant_path):
    grant = json.loads(Path(grant_path).read_text(encoding="utf8"))
    if grant.get("bucket", BUCKET) != BUCKET or time.time() > float(grant.get("expires_at", 0)) - 30:
        raise RuntimeError("The Waymo read grant is missing, expired or for another bucket.")
    return grant["access_token"]


def _request(name, token, media):
    url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{quote(name, safe='')}"
    url += "?alt=media" if media else "?fields=size,generation,md5Hash"
    return Request(url, headers={"Authorization": "Bearer " + token})


def object_size(name, grant_path):
    try:
        with urlopen(_request(name, _token(grant_path), False), timeout=30) as response:
            return int(json.load(response)["size"])
    except HTTPError as error:
        raise RuntimeError(f"Could not read {name} (HTTP {error.code}). Check dataset access.") from None


def download(name, size, grant_path, destination):
    if destination.is_file() and destination.stat().st_size == size:
        return
    # Shard names differ only after the first dot, so append: with_suffix() would give every shard the same file.
    partial = destination.with_name(destination.name + ".part")
    try:
        with urlopen(_request(name, _token(grant_path), True), timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 8 * MIB)
    except HTTPError as error:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {name} failed (HTTP {error.code}).") from None
    if partial.stat().st_size != size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {name} was incomplete.")
    partial.replace(destination)


def extract_shard(job):
    """Parse one staged shard into an .npz of samples. Runs in a worker process."""
    raw, target, offsets = Path(job["raw"]), Path(job["target"]), tuple(job["offsets"])
    receipt_path = target.with_suffix(".json")
    if target.is_file() and receipt_path.is_file():
        return json.loads(receipt_path.read_text())
    samples, futures, ids, times = [], [], [], []
    skipped, scenarios = Counter(), 0
    for payload in records(raw):
        scenario = parse(payload)
        scenarios += 1
        rows, reasons = scenario_samples(scenario, offsets)
        skipped.update(reasons)
        for sample, future, t in rows:
            samples.append(sample)
            futures.append(future)
            ids.append(scenario.scenario_id)
            times.append(t)
    if not samples:
        raise ValueError(f"no usable samples in {raw.name}")
    arrays = scene.stack(samples, futures)
    partial = target.with_suffix(".tmp")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, scenario_id=np.array(ids), t=np.array(times, np.int16), **arrays)
    partial.replace(target)
    ego = arrays["ego"]
    limits, counts = np.unique(ego[ego[:, 2] > 0, 1], return_counts=True)
    receipt = dict(file=target.name, object=job["name"], bytes=job["size"], scenarios=scenarios,
                   samples=len(samples), skipped=dict(skipped),
                   limit_mps_counts=[[float(mps), int(count)] for mps, count in zip(limits, counts)])
    receipt_path.write_text(json.dumps(receipt) + "\n", encoding="utf8")
    raw.unlink(missing_ok=True)
    return receipt


def _limit_summary(receipts):
    limit_counts = Counter()
    for receipt in receipts:
        limit_counts.update(dict(receipt.get("limit_mps_counts", ())))
    known = sum(limit_counts.values())
    total = sum(r["samples"] for r in receipts)
    median = None
    if known:
        limits, counts = zip(*sorted(limit_counts.items()))
        middle = np.searchsorted(np.cumsum(counts), [(known + 1) // 2, known // 2 + 1])
        median = float(np.asarray(limits)[middle].mean() * 3.6)
    return dict(limit_known_share=known / total if total else 0.0, limit_median_kmh=median)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grant", type=Path, required=True, help="short-lived read grant written by the runner")
    parser.add_argument("--train-shards", type=int, default=8)
    parser.add_argument("--val-shards", type=int, default=2)
    parser.add_argument("--samples-per-scenario", type=int, default=len(OFFSETS), choices=range(1, len(OFFSETS) + 1))
    parser.add_argument("--max-gb", type=float, default=60.0, help="refuse to stage more raw data than this")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    parser.add_argument("--part", default="0/1", help="I/N: handle only every Nth file, starting at file I")
    args = parser.parse_args(argv)
    part, parts = (int(v) for v in args.part.split("/"))
    if not 0 <= part < parts:
        parser.error("--part must be I/N with 0 <= I < N")
    root = args.out.resolve()
    if Path("/content") not in root.parents:
        parser.error("write Waymo-derived samples only under private Colab /content storage")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    offsets = OFFSETS[:args.samples_per_scenario]

    jobs = []
    for split, count, prefix in (("training", args.train_shards, "train"), ("validation", args.val_shards, "val")):
        for index in choose_shards(split, count):
            name = object_name(split, index)
            target = root / f"{prefix}-{index:05d}.npz"
            jobs.append(dict(name=name, raw=str(raw / Path(name).name), target=str(target), offsets=offsets,
                             done=target.is_file() and target.with_suffix(".json").is_file()))
    pending = [j for i, j in enumerate(jobs) if i % parts == part and not j["done"]]
    started = time.time()
    # The grant is only read here, while files download. Parsing afterwards needs no access.
    with ThreadPoolExecutor(max_workers=8) as threads:
        for job, size in zip(pending, threads.map(lambda j: object_size(j["name"], args.grant), pending)):
            job["size"] = size
        total = sum(j["size"] for j in pending)
        free = shutil.disk_usage(root).free
        print(f"Staging {len(pending)} shards, {total / 1024 ** 3:.2f} GiB (free disk {free / 1024 ** 3:.1f} GiB).",
              flush=True)
        if total > args.max_gb * 1024 ** 3 or total > free - 10 * 1024 ** 3:
            raise SystemExit("That slice does not fit the staging budget. Use more parts or fewer shards.")
        list(threads.map(lambda j: download(j["name"], j["size"], args.grant, Path(j["raw"])), pending))
    print(f"Downloaded in {time.time() - started:.0f} s. Extracting with {args.workers} workers.", flush=True)

    started = time.time()
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for receipt in pool.map(extract_shard, pending):
                print(f"{receipt['file']}: {receipt['samples']} samples from {receipt['scenarios']} scenarios",
                      flush=True)
    shutil.rmtree(raw, ignore_errors=True)
    # Every finished shard counts, whichever batch produced it.
    receipts = [json.loads(Path(j["target"]).with_suffix(".json").read_text()) for j in jobs
                if Path(j["target"]).is_file() and Path(j["target"]).with_suffix(".json").is_file()]
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(scene.__file__))}
    limit_summary = _limit_summary(receipts)
    summary = dict(version=scene.VERSION, bucket=BUCKET, offsets=offsets, source_sha256=source,
                   samples={k: sum(r["samples"] for r in receipts if r["file"].startswith(k)) for k in ("train", "val")},
                   skipped=dict(sum((Counter(r["skipped"]) for r in receipts), Counter())),
                   shards=sorted(receipts, key=lambda r: r["file"]), **limit_summary)
    (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    headline = {**summary["samples"], **limit_summary}
    print(f"ADO_EXTRACT_OK {json.dumps(headline)} in {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

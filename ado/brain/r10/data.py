"""Packed, memory-mapped training data for R10-v2 with 3 explicit sources (waymo, carla, sim).

  python data.py pack --waymo W.npz ... --carla C.npz ... --sim S.npz ... --out DIR
                      [--seed N] [--heldout-files PATTERN ...] [--heldout-sim-seeds 73:76]
  python data.py bench --packed DIR [--batch 256] [--steps 50] [--device cuda]
  python data.py describe
"""
from __future__ import annotations

import os

for _n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_n, "1")

import argparse
import fnmatch
import json
import queue
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from .model import AGENTS, CONTROLS, HIST, LANES, LANE_POINTS, ROUTE_POINTS, STEPS
from .practice import _route_coords

FORMAT = "r10v2-packed-v1"
PATHS_MAX = 28
LONG = 16
MOVE_M = 2.0

# ---- record layouts ---------------------------------------------------------------------------------------------------
MODEL_FIELDS = [
    ("ego", "<f4", (3,)),
    ("agents", "<f2", (AGENTS, 11)),
    ("lanes", "<f2", (LANES, LANE_POINTS, 2)),
    ("controls", "<f2", (CONTROLS, 7)),
    ("route", "<f2", (ROUTE_POINTS, 2)),
    ("agent_mask", "u1", (AGENTS // 8,)),
    ("lane_mask", "u1", (LANES // 8,)),
    ("control_mask", "u1", (1,)),
]
WAYMO_FIELDS = MODEL_FIELDS + [
    ("future", "<f4", (STEPS, 2)),
    ("future_long", "<f2", (LONG, 2)),
    ("agent_future", "<f2", (AGENTS, STEPS, 2)),
    ("agent_hist", "<f2", (AGENTS, HIST, 2)),
    ("ego_hist", "<f2", (HIST, 2)),
    ("agent_ids", "<i4", (AGENTS,)),
    ("tags", "<u2", ()),
    ("flags", "u1", ()),                 # bit 0 is_sdc, bits 1-2 keep, bit 3 is_oracle
    ("driver_size", "<f2", (2,)),
    ("scenario_hash", "<i8", ()),
    ("track_id", "<i4", ()),
    ("t", "<i2", ()),
    ("source", "<u2", ()),
]
OUTCOMES = (
    "progress",
    "side",
    "offroad",
    "q_ticks",
    "over_mps",
    "standing",
    "oncoming",
    "track_err",
    "rear_end",
    "free_stand",
    "min_clear",
)
SIM_FIELDS = MODEL_FIELDS + [
    ("agent_future", "<f2", (AGENTS, STEPS, 2)),
    ("paths", "<f4", (PATHS_MAX, STEPS, 2)),
    ("ret20", "<f4", (PATHS_MAX,)),
    ("ret40", "<f4", (PATHS_MAX,)),
] + [(f"{k}{w}", "<f2", (PATHS_MAX,)) for k in OUTCOMES for w in (20, 40)] + [
    ("kind20", "u1", (PATHS_MAX,)),
    ("kind40", "u1", (PATHS_MAX,)),
    ("red20", "u1", (PATHS_MAX,)),
    ("red40", "u1", (PATHS_MAX,)),
    ("valid20", "u1", (PATHS_MAX,)),
    ("valid40", "u1", (PATHS_MAX,)),
    ("variant", "u1", (PATHS_MAX,)),
    ("cand", "u1", (PATHS_MAX,)),
    ("logit", "<f4", (6,)),
    ("n_paths", "u1", ()),
    ("seed", "<i4", ()),
    ("group", "<i8", ()),
    ("source", "<u2", ()),
]


def _dtype(fields):
    dt = np.dtype([(n, t, s) for n, t, s in fields], align=False)
    pad = -dt.itemsize % 64
    if pad:
        dt = np.dtype([(n, t, s) for n, t, s in fields] + [("pad", "u1", (pad,))], align=False)
    return dt


LAYOUTS = {"waymo": _dtype(WAYMO_FIELDS), "carla": _dtype(WAYMO_FIELDS), "sim": _dtype(SIM_FIELDS)}
FIELDS = {"waymo": WAYMO_FIELDS, "carla": WAYMO_FIELDS, "sim": SIM_FIELDS}


def layout_table(kind):
    dt = LAYOUTS[kind]
    rows = []
    for name in dt.names:
        sub, off = dt.fields[name][:2]
        base = sub.base if sub.shape else sub
        rows.append(dict(field=name, offset=off, bytes=sub.itemsize, dtype=base.str, shape=list(sub.shape)))
    return rows


# ---- tags and the parked-car rule -------------------------------------------------------------------------------------
TAG_NAMES = (
    "standing", "launching", "stopping", "hard_brake", "lane_change", "turn_left", "turn_right", "at_signal",
    "vehicle_alongside", "pedestrian_near", "dense", "cruising", "cruising_behaviour", "stop_sign_near",
    "object_of_interest", "track_to_predict",
)


def remap_tags(tags, names):
    names = [str(n) for n in names]
    out = np.zeros_like(tags, dtype=np.uint16)
    for i, n in enumerate(names):
        if n not in TAG_NAMES:
            raise ValueError(f"unknown tag {n!r}")
        out |= ((tags.astype(np.uint16) >> np.uint16(i)) & np.uint16(1)) << np.uint16(TAG_NAMES.index(n))
    return out


def bit(name):
    return np.uint16(1 << TAG_NAMES.index(name))


def parked(tags, is_sdc, future, future_long):
    pts = np.concatenate([future.astype(np.float32), future_long.astype(np.float32)], 1)
    dist = np.where(np.isfinite(pts).all(-1), np.hypot(pts[..., 0], pts[..., 1]), 0.0)
    moves = dist.max(1) >= MOVE_M
    return ((tags & bit("standing")) > 0) & ((tags & bit("at_signal")) == 0) & ~moves & ~is_sdc


# ---- packing ----------------------------------------------------------------------------------------------------------

def _perm_seed(seed, name):
    return [int(seed), zlib.crc32(name.encode())]


def _bits(mask):
    return np.packbits(np.asarray(mask, bool), axis=1, bitorder="little")


def _fill_model(rec, z):
    rec["ego"] = z["ego"].astype(np.float32)
    for k in ("agents", "lanes", "controls", "route"):
        rec[k] = z[k].astype(np.float16)
    for k in ("agent_mask", "lane_mask", "control_mask"):
        rec[k] = _bits(z[k])


def _nan_hist(h):
    """(n, ..., steps, 3) [x, y, valid] or (..., steps, 2) -> (..., steps, 2) float16 with NaN where invalid."""
    if h.shape[-1] == 2:
        return h.astype(np.float16)
    xy = h[..., :2].astype(np.float32)
    return np.where(h[..., 2:3] > 0, xy, np.nan).astype(np.float16)


def _write_shards(records, out_dir, stem, shard_rows):
    out = []
    for i, start in enumerate(range(0, max(len(records), 1), shard_rows)):
        part = records[start:start + shard_rows]
        path = out_dir / f"{stem}-{i:05d}.bin"
        tmp = path.with_suffix(".bin.tmp")
        part.tofile(tmp)
        os.replace(tmp, path)
        out.append(dict(file=str(path.relative_to(out_dir.parent)).replace("\\", "/"), records=len(part),
                        bytes=path.stat().st_size))
    return out


def _build_imitation_records(sub, tags_kept, index, n_rows):
    rec = np.zeros(n_rows, LAYOUTS["waymo"])
    _fill_model(rec, sub)
    rec["future"] = sub["future"].astype(np.float32)
    rec["future_long"] = (
        sub["future_long"].astype(np.float16)
        if "future_long" in sub
        else np.full((n_rows, LONG, 2), np.nan, np.float16)
    )
    rec["agent_future"] = (
        sub["agent_future"].astype(np.float16)
        if "agent_future" in sub
        else np.full((n_rows, AGENTS, STEPS, 2), np.nan, np.float16)
    )
    rec["agent_hist"] = (
        _nan_hist(sub["agent_hist"])
        if "agent_hist" in sub
        else np.full((n_rows, AGENTS, HIST, 2), np.nan, np.float16)
    )
    if "ego_hist" in sub:
        eh = sub["ego_hist"]
        rec["ego_hist"] = _nan_hist(eh[:, None])[:, 0] if eh.ndim == 3 else _nan_hist(eh)
    else:
        rec["ego_hist"] = np.full((n_rows, HIST, 2), np.nan, np.float16)
    rec["agent_ids"] = sub["agent_ids"] if "agent_ids" in sub else np.full((n_rows, AGENTS), -1, np.int32)
    rec["tags"] = tags_kept
    is_sdc = sub["is_sdc"].astype(np.uint8) if "is_sdc" in sub else np.ones(n_rows, np.uint8)
    keep_code = sub["keep"].astype(np.uint8) if "keep" in sub else np.ones(n_rows, np.uint8)
    is_oracle = sub["is_oracle"].astype(np.uint8) if "is_oracle" in sub else np.zeros(n_rows, np.uint8)
    rec["flags"] = is_sdc | (keep_code << 1) | (is_oracle << 3)
    rec["driver_size"] = sub["driver_size"].astype(np.float16) if "driver_size" in sub else np.zeros((n_rows, 2), np.float16)
    rec["scenario_hash"] = sub["scenario_hash"] if "scenario_hash" in sub else np.zeros(n_rows, np.int64)
    rec["track_id"] = sub["track_id"] if "track_id" in sub else np.zeros(n_rows, np.int32)
    rec["t"] = sub["t"] if "t" in sub else np.zeros(n_rows, np.int16)
    rec["source"] = index
    return rec


def pack_imitation(path, index, kind, split, seed, out_dir, shard_rows, heldout_hashes, held_seeds=None):
    """Pack a Waymo or CARLA imitation .npz (or pre-packed compatible .bin) file into train/ or heldout/ shards."""
    if path.suffix == ".bin":
        rec = np.fromfile(path, dtype=LAYOUTS[kind]).copy()
        n = len(rec)
        if kind == "waymo" and split == "train" and heldout_hashes:
            leak = np.isin(rec["scenario_hash"], np.fromiter(heldout_hashes, np.int64))
            if leak.any():
                raise SystemExit(f"{path.name}: {int(leak.sum())} rows from held-out scenarios; refusing to pack")
        rec["source"] = index
        ps = _perm_seed(seed, f"{kind}/{path.name}/{split}")
        rec = rec[np.random.default_rng(ps).permutation(len(rec))]
        shards = _write_shards(rec, out_dir / split, f"{kind}-{path.stem}", shard_rows)
        info = dict(
            source=path.name,
            kind=kind,
            split=split,
            rows_in=n,
            parked_dropped=0,
            rows_out=len(rec),
            sdc_rows=int((rec["flags"] & 1).sum()),
            oracle_rows=int(((rec["flags"] & 8) > 0).sum()),
            perm_seed=ps,
            shards=shards,
        )
        hashes = set(np.unique(rec["scenario_hash"]).tolist()) if n else set()
        return [info], hashes

    z = np.load(path)
    n = len(z["ego"])
    tags = remap_tags(z["tags"], z["tag_names"]) if "tag_names" in z.files else z["tags"].astype(np.uint16)
    is_sdc = z["is_sdc"] if "is_sdc" in z.files else np.ones(n, bool)
    fut_long = z["future_long"] if "future_long" in z.files else np.full((n, LONG, 2), np.nan, np.float32)
    drop = parked(tags, is_sdc, z["future"], fut_long)
    if kind == "waymo" and split == "train" and heldout_hashes and "scenario_hash" in z.files:
        leak = np.isin(z["scenario_hash"], np.fromiter(heldout_hashes, np.int64))
        if leak.any():
            raise SystemExit(f"{path.name}: {int(leak.sum())} rows from held-out scenarios; refusing to pack")

    keep = np.flatnonzero(~drop)
    sub = {k: z[k][keep] for k in z.files if z[k].ndim and len(z[k]) == n}
    rec = _build_imitation_records(sub, tags[keep], index, len(keep))

    # For CARLA files with a `seed` array and non-empty `held_seeds`, split held-out seeds cleanly into heldout/
    splits_out = []
    if kind == "carla" and split != "heldout" and held_seeds and "seed" in sub:
        sel = np.isin(sub["seed"], list(held_seeds))
        parts = [("train", rec[~sel]), ("heldout", rec[sel])]
    else:
        parts = [(split, rec)]

    for sp, part in parts:
        if not len(part):
            continue
        ps = _perm_seed(seed, f"{kind}/{path.name}/{sp}")
        part = part[np.random.default_rng(ps).permutation(len(part))]
        shards = _write_shards(part, out_dir / sp, f"{kind}-{path.stem}", shard_rows)
        splits_out.append(dict(
            source=path.name,
            kind=kind,
            split=sp,
            rows_in=n,
            parked_dropped=int(drop.sum()) if sp == parts[0][0] else 0,
            rows_out=len(part),
            sdc_rows=int((part["flags"] & 1).sum()),
            oracle_rows=int(((part["flags"] & 8) > 0).sum()),
            perm_seed=ps,
            shards=shards,
        ))
    hashes = set(np.unique(z["scenario_hash"]).tolist()) if "scenario_hash" in z.files else set()
    return splits_out, hashes


def pack_sim(path, index, seed, out_dir, shard_rows, heldout_seeds):
    z = np.load(path)
    group = z["group"]
    order = np.argsort(group, kind="stable")
    g_sorted = group[order]
    starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    counts = np.diff(np.r_[starts, len(group)])
    if counts.max() > PATHS_MAX:
        raise SystemExit(f"{path.name}: a group has {counts.max()} paths, more than {PATHS_MAX}")
    G = len(starts)
    first = order[starts]
    rec = np.zeros(G, LAYOUTS["sim"])
    _fill_model(rec, {k[4:]: z[k][first] for k in z.files if k.startswith("obs_")})
    if "obs_agent_future" in z.files:
        rec["agent_future"] = z["obs_agent_future"][first].astype(np.float16)
    elif "agent_future" in z.files:
        rec["agent_future"] = z["agent_future"][first].astype(np.float16)
    else:
        rec["agent_future"] = np.full((G, AGENTS, STEPS, 2), np.nan, np.float16)

    slot = np.arange(len(group)) - np.repeat(starts, counts)
    gi = np.repeat(np.arange(G), counts)
    src = order

    def put(name, values, dtype):
        a = rec[name]
        a[gi, slot] = values[src].astype(dtype)

    put("paths", z["path"], np.float32)
    zfiles = set(z.files)
    # Default min_clear to 10.0 everywhere, then fill present slots
    for w in (20, 40):
        rec[f"min_clear{w}"].fill(10.0)
        put(f"ret{w}", z[f"ret{w}"], np.float32)
        mapping = (
            ("progress", "progress", 0.0),
            ("side", "side_ticks" if f"side_ticks{w}" in zfiles else "side", 0.0),
            ("offroad", "offroad", 0.0),
            ("q_ticks", "q_ticks", 0.0),
            ("over_mps", "over_mps", 0.0),
            ("standing", "standing", 0.0),
            ("oncoming", "oncoming", 0.0),
            ("track_err", "track_err", 0.0),
            ("rear_end", "rear_end", 0.0),
            ("free_stand", "free_stand", 0.0),
            ("min_clear", "min_clear", 10.0),
        )
        for dst, src_name, default_val in mapping:
            key = f"{src_name}{w}"
            if key in zfiles:
                put(f"{dst}{w}", np.nan_to_num(z[key], nan=-1.0), np.float16)
            elif default_val != 0.0:
                a = rec[f"{dst}{w}"]
                a[gi, slot] = np.float16(default_val)
        put(f"kind{w}", z[f"kind{w}"], np.uint8)
        put(f"red{w}", z[f"red{w}"], np.uint8)
        put(f"valid{w}", z[f"valid{w}"], np.uint8)
    put("variant", z["variant"], np.uint8)
    put("cand", z["cand"], np.uint8)
    rec["logit"] = z["logit"][first]
    rec["n_paths"] = counts
    rec["seed"] = z["seed"][first]
    rec["group"] = group[first]
    rec["source"] = index
    seeds = z["seed"]
    if not all((seeds[order][starts[i]:starts[i] + counts[i]] == seeds[first[i]]).all() for i in range(0, G, max(1, G // 200))):
        raise SystemExit(f"{path.name}: a group mixes seeds")

    out = []
    for split in ("train", "heldout"):
        sel = np.isin(rec["seed"], list(heldout_seeds))
        part = rec[sel] if split == "heldout" else rec[~sel]
        ps = _perm_seed(seed, f"sim/{path.name}/{split}")
        part = part[np.random.default_rng(ps).permutation(len(part))]
        shards = _write_shards(part, out_dir / split, f"sim-{path.stem}", shard_rows) if len(part) else []
        out.append(dict(
            source=path.name,
            kind="sim",
            split=split,
            groups=len(part),
            paths=int(part["n_paths"].sum()),
            seeds=sorted(set(part["seed"].tolist())),
            perm_seed=ps,
            shards=shards,
        ))
    return out


def seed_range(text):
    out = set()
    for piece in str(text).split(","):
        if piece:
            a, _, b = piece.partition(":")
            out.update(range(int(a), int(b or a) + 1))
    return out


def cmd_pack(a):
    out = Path(a.out)
    for s in ("train", "heldout"):
        (out / s).mkdir(parents=True, exist_ok=True)
    wpaths = [Path(p) for p in a.waymo]
    cpaths = [Path(p) for p in a.carla]
    spaths = [Path(p) for p in a.sim]
    sources = wpaths + cpaths + spaths
    names = [p.name for p in sources]
    held_seeds = seed_range(a.heldout_sim_seeds)
    manifest = dict(
        format=FORMAT,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        seed=a.seed,
        perm_rule="numpy default_rng([seed, crc32(kind/name/split)])",
        heldout=dict(
            waymo_file_patterns=a.heldout_files,
            sim_seeds=sorted(held_seeds),
            rule="held-out data is written only under heldout/; the training loader refuses it",
        ),
        parked_rule=f"drop standing & ~at_signal & max displacement over stored 8 s < {MOVE_M} m & ~is_sdc",
        tag_names=list(TAG_NAMES),
        sources=names,
        layouts={k: dict(record_bytes=LAYOUTS[k].itemsize, fields=layout_table(k)) for k in ("waymo", "sim")},
        packed=[],
    )

    held_w = [p for p in wpaths if any(fnmatch.fnmatch(p.name, pat) for pat in a.heldout_files)]
    hashes = set()
    for p in held_w + [p for p in wpaths if p not in held_w]:
        split = "heldout" if p in held_w else "train"
        t0 = time.time()
        infos, h = pack_imitation(
            p, names.index(p.name), "waymo", split, a.seed, out, a.shard_rows,
            hashes if split == "train" else None,
        )
        if split == "heldout":
            hashes |= h
        for info in infos:
            info["seconds"] = round(time.time() - t0, 1)
            manifest["packed"].append(info)
            print(json.dumps({k: v for k, v in info.items() if k != "shards"}), flush=True)

    held_c = [p for p in cpaths if any(fnmatch.fnmatch(p.name, pat) for pat in a.heldout_files)]
    for p in held_c + [p for p in cpaths if p not in held_c]:
        split = "heldout" if p in held_c else "train"
        t0 = time.time()
        infos, _ = pack_imitation(
            p, names.index(p.name), "carla", split, a.seed, out, a.shard_rows, None, held_seeds=held_seeds
        )
        for info in infos:
            info["seconds"] = round(time.time() - t0, 1)
            manifest["packed"].append(info)
            print(json.dumps({k: v for k, v in info.items() if k != "shards"}), flush=True)

    for p in spaths:
        t0 = time.time()
        for info in pack_sim(p, names.index(p.name), a.seed, out, a.shard_rows, held_seeds):
            info["seconds"] = round(time.time() - t0, 1)
            manifest["packed"].append(info)
            print(json.dumps({k: v for k, v in info.items() if k != "shards"}), flush=True)

    manifest["heldout"]["waymo_scenario_hashes"] = len(hashes)
    (out / "heldout_scenario_hashes.json").write_text(json.dumps(sorted(int(h) for h in hashes)))
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out / "manifest.json")
    for k in ("waymo", "sim"):
        print(f"{k} record: {LAYOUTS[k].itemsize} bytes")
    for info in manifest["packed"]:
        for s in info["shards"]:
            print(f"  {s['file']}: {s['records']} records, {s['bytes'] / 2**20:.1f} MiB")


# ---- decoding on the device -------------------------------------------------------------------------------------------
TORCH = {
    "<f4": torch.float32, "<f2": torch.float16, "u1": torch.uint8, "|u1": torch.uint8,
    "<i4": torch.int32, "<i8": torch.int64, "<i2": torch.int16, "<u2": torch.int16,
}


def _field(raw, kind, name):
    sub, off = LAYOUTS[kind].fields[name][:2]
    base = sub.base if sub.shape else sub
    chunk = raw[:, off:off + sub.itemsize].clone()
    t = chunk.view(TORCH[base.str])
    return t.view(raw.shape[0], *sub.shape) if sub.shape else t.view(raw.shape[0])


def _mask(raw, kind, name, n):
    b = _field(raw, kind, name)
    bits = (b[..., None] >> torch.arange(8, device=raw.device, dtype=torch.uint8)) & 1
    return bits.reshape(raw.shape[0], -1)[:, :n].bool()


def decode_model(raw, kind):
    out = {k: _field(raw, kind, k).float() for k in ("ego", "agents", "lanes", "controls", "route")}
    out["agent_mask"] = _mask(raw, kind, "agent_mask", AGENTS)
    out["lane_mask"] = _mask(raw, kind, "lane_mask", LANES)
    out["control_mask"] = _mask(raw, kind, "control_mask", CONTROLS)
    return out


def decode_waymo(raw):
    """Decode both waymo and carla imitation records onto the target device."""
    out = decode_model(raw, "waymo")
    out["future"] = _field(raw, "waymo", "future").float()
    out["agent_future"] = _field(raw, "waymo", "agent_future").float()
    out["ego_hist"] = _field(raw, "waymo", "ego_hist").float()
    out["agent_hist"] = _field(raw, "waymo", "agent_hist").float()
    out["tags"] = _field(raw, "waymo", "tags").to(torch.int32) & 0xFFFF
    flags = _field(raw, "waymo", "flags")
    out["is_sdc"] = (flags & 1).bool()
    out["is_oracle"] = (flags & 8).bool()
    return out


def decode_sim(raw):
    out = decode_model(raw, "sim")
    out["agent_future"] = _field(raw, "sim", "agent_future").float()
    n = _field(raw, "sim", "n_paths").long()
    out["path_mask"] = torch.arange(PATHS_MAX, device=raw.device)[None] < n[:, None]
    out["paths"] = _field(raw, "sim", "paths").float()
    out["ret20"] = _field(raw, "sim", "ret20").float()
    out["ret40"] = _field(raw, "sim", "ret40").float()
    out["kind20"] = _field(raw, "sim", "kind20")
    out["kind40"] = _field(raw, "sim", "kind40")
    out["red20"] = _field(raw, "sim", "red20").bool()
    out["red40"] = _field(raw, "sim", "red40").bool()
    out["valid20"] = _field(raw, "sim", "valid20").bool()
    out["valid40"] = _field(raw, "sim", "valid40").bool()
    out["offroad20"] = _field(raw, "sim", "offroad20").float()
    out["offroad40"] = _field(raw, "sim", "offroad40").float()
    out["side20"] = _field(raw, "sim", "side20").float()
    out["q_ticks20"] = _field(raw, "sim", "q_ticks20").float()
    out["rear_end20"] = _field(raw, "sim", "rear_end20").float()
    out["progress20"] = _field(raw, "sim", "progress20").float()
    out["progress40"] = _field(raw, "sim", "progress40").float()
    out["over_mps20"] = _field(raw, "sim", "over_mps20").float()
    out["free_stand20"] = _field(raw, "sim", "free_stand20").float()
    out["min_clear20"] = _field(raw, "sim", "min_clear20").float()
    out["variant"] = _field(raw, "sim", "variant").long()
    out["cand"] = _field(raw, "sim", "cand").long()
    out["logit"] = _field(raw, "sim", "logit").float()
    return out


# ---- sampling ---------------------------------------------------------------------------------------------------------
DEFAULT_TAG_WEIGHTS = {
    "cruising": 0.4, "turn_left": 2.0, "turn_right": 2.0, "lane_change": 3.0, "launching": 2.5, "stopping": 2.0,
    "hard_brake": 2.0, "vehicle_alongside": 1.5, "at_signal": 1.5, "pedestrian_near": 1.5, "stop_sign_near": 1.5,
}


def waymo_weights(raw, tag_weights, others_weight):
    sub, off = LAYOUTS["waymo"].fields["tags"][:2]
    tags = raw[:, off:off + 2].copy().view("<u2")[:, 0]
    fo = LAYOUTS["waymo"].fields["flags"][1]
    sdc = (raw[:, fo] & 1) > 0
    up = np.ones(len(raw))
    down = np.ones(len(raw))
    for name, w in tag_weights.items():
        has = (tags & bit(name)) > 0
        if w >= 1.0:
            up = np.maximum(up, np.where(has, w, 1.0))
        else:
            down = down * np.where(has, w, 1.0)
    w = np.where(up > 1.0, up, down)
    return np.where(sdc, w, w * others_weight)


class Source:
    def __init__(self, sid, paths, kind, block, seed, weight=None, wmax=1.0, limit=None):
        self.sid, self.kind, self.block, self.seed = sid, kind, block, seed
        R = LAYOUTS[kind].itemsize
        self.maps = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, R) for p in paths]
        if limit is not None:
            kept, left = [], limit
            for m in self.maps:
                if left > 0:
                    kept.append(m[:left])
                    left -= len(kept[-1])
            self.maps = kept
        self.rows = sum(len(m) for m in self.maps)
        if not self.rows:
            raise ValueError(f"source {kind} has no records")
        self.blocks = np.array([(s, a) for s, m in enumerate(self.maps) for a in range(0, len(m), block)], np.int64)
        self.weight, self.wmax = weight, wmax
        self.epoch = self.pos = self.offset = 0
        self._perm_epoch, self._perm = None, None

    def state(self):
        return dict(epoch=self.epoch, pos=self.pos, offset=self.offset)

    def load(self, st):
        self.epoch, self.pos, self.offset = int(st["epoch"]), int(st["pos"]), int(st["offset"])

    def close(self):
        for m in self.maps:
            if hasattr(m, "_mmap") and m._mmap is not None:
                m._mmap.close()
        self.maps = []

    def _order(self):
        if self._perm_epoch != self.epoch:
            self._perm = np.random.default_rng([self.seed, self.sid, self.epoch, 7]).permutation(len(self.blocks))
            self._perm_epoch = self.epoch
        return self._perm

    def take(self, n):
        out, need = [], n
        while need > 0:
            s, a = self.blocks[self._order()[self.pos]]
            rec = self.maps[s][a:a + self.block]
            idx = np.arange(len(rec))
            if self.weight is not None:
                u = np.random.default_rng([self.seed, self.sid, self.epoch, int(self.pos)]).random(len(rec))
                idx = idx[u < self.weight(np.asarray(rec)) / self.wmax]
            idx = idx[idx >= self.offset]
            got = idx[:need]
            if len(got):
                out.append(np.array(rec[got]))
            need -= len(got)
            if len(got) < len(idx):
                self.offset = int(got[-1]) + 1
            else:
                self.pos += 1
                self.offset = 0
                if self.pos == len(self.blocks):
                    self.pos = 0
                    self.epoch += 1
        return np.concatenate(out) if out else np.zeros((0, LAYOUTS[self.kind].itemsize), np.uint8)


def _shards(packed, split, kind):
    man = json.loads((Path(packed) / "manifest.json").read_text())
    if man.get("format") != FORMAT:
        raise SystemExit(f"{packed}: not an {FORMAT} folder (got {man.get('format')!r})")
    files = [
        Path(packed) / s["file"]
        for info in man["packed"]
        if info["kind"] == kind and info["split"] == split
        for s in info["shards"]
        if s["records"]
    ]
    return man, files


class Loader:
    """Mixed batches across 3 explicit sources: waymo, carla, and sim."""

    def __init__(self, packed, batch, *, waymo_share=0.40, carla_share=0.40, sim_share=0.20, seed=0,
                 tag_weights=None, others_weight=1.0, block_waymo=128, block_carla=128, block_sim=32,
                 split="train", subset=None):
        if split != "train":
            raise SystemExit("the training loader reads only the train split; held-out data is read by eval_rows()")
        _, wfiles = _shards(packed, "train", "waymo")
        _, cfiles = _shards(packed, "train", "carla")
        _, sfiles = _shards(packed, "train", "sim")
        for f in wfiles + cfiles + sfiles:
            if "heldout" in f.parts:
                raise SystemExit(f"refusing held-out shard {f} for training")

        shares = dict(
            waymo=float(waymo_share) if wfiles else 0.0,
            carla=float(carla_share) if cfiles else 0.0,
            sim=float(sim_share) if sfiles else 0.0,
        )
        tot = sum(shares.values())
        if tot <= 0.0:
            raise ValueError(f"{packed}: no training shards available for active shares")
        # Allocate exact integer counts summing to `batch`
        n_sim = int(round(batch * (shares["sim"] / tot))) if shares["sim"] > 0 else 0
        rem = batch - n_sim
        rem_im = shares["waymo"] + shares["carla"]
        if rem_im > 0:
            n_carla = int(round(rem * (shares["carla"] / rem_im))) if shares["carla"] > 0 else 0
            n_waymo = rem - n_carla if shares["waymo"] > 0 else 0
            if shares["waymo"] == 0 and shares["carla"] > 0:
                n_carla = rem
        else:
            n_carla = n_waymo = 0
            n_sim = batch

        self.batch = batch
        self.waymo_share, self.carla_share, self.sim_share = waymo_share, carla_share, sim_share
        self.n_waymo, self.n_carla, self.n_sim = n_waymo, n_carla, n_sim
        tw = DEFAULT_TAG_WEIGHTS if tag_weights is None else tag_weights
        wmax = max([1.0] + [w for w in tw.values()]) * max(1.0, others_weight)

        self.waymo = Source(
            0, wfiles, "waymo", block_waymo, seed,
            weight=lambda r: waymo_weights(r, tw, others_weight), wmax=wmax, limit=subset,
        ) if n_waymo else None
        self.carla = Source(
            1, cfiles, "carla", block_carla, seed,
            weight=lambda r: waymo_weights(r, tw, others_weight), wmax=wmax, limit=subset,
        ) if n_carla else None
        self.sim = Source(
            2, sfiles, "sim", block_sim, seed,
            limit=None if subset is None else max(1, subset // 4),
        ) if n_sim else None

    def state(self):
        return dict(
            waymo=self.waymo.state() if self.waymo else None,
            carla=self.carla.state() if self.carla else None,
            sim=self.sim.state() if self.sim else None,
        )

    def load(self, st):
        if self.waymo and st.get("waymo"):
            self.waymo.load(st["waymo"])
        if self.carla and st.get("carla"):
            self.carla.load(st["carla"])
        if self.sim and st.get("sim"):
            self.sim.load(st["sim"])

    def close(self):
        for src in (self.waymo, self.carla, self.sim):
            if src is not None:
                src.close()

    def next_raw(self):
        w = self.waymo.take(self.n_waymo) if self.waymo else None
        c = self.carla.take(self.n_carla) if self.carla else None
        s = self.sim.take(self.n_sim) if self.sim else None
        return dict(waymo=w, carla=c, sim=s), self.state()


def to_device(raw, device):
    out = {}
    for k, v in raw.items():
        if v is None or not len(v):
            out[k] = None
            continue
        t = torch.from_numpy(v)
        if device.type == "cuda":
            t = t.pin_memory().to(device, non_blocking=True)
        out[k] = decode_sim(t) if k == "sim" else decode_waymo(t)
    return out


class Prefetch:
    """Background thread: read, pin, copy, decode. Each item is (batch, loader state after that batch)."""

    def __init__(self, loader, device, depth=3):
        self.loader, self.device = loader, device
        self.q = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.err = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                raw, st = self.loader.next_raw()
                item = (to_device(raw, self.device), st)
                while not self.stop.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self.err = e

    def next(self):
        while True:
            if self.err is not None:
                raise self.err
            try:
                return self.q.get(timeout=0.5)
            except queue.Empty:
                continue

    def close(self):
        self.stop.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=5.0)


def eval_rows(packed, kind, n, device):
    _, files = _shards(packed, "heldout", kind)
    R = LAYOUTS[kind].itemsize
    got, left = [], n
    for f in files:
        m = np.memmap(f, dtype=np.uint8, mode="r").reshape(-1, R)
        got.append(np.array(m[:left]))
        left -= len(got[-1])
        if left <= 0:
            break
    return np.concatenate(got) if got else np.zeros((0, R), np.uint8)


# ---- augmentation (device, Waymo & CARLA imitation rows) --------------------------------------------------------------
class AugmentConfig:
    def __init__(
        self,
        share=0.5,
        shift=0.75,
        turn=0.12,
        speed_share=0.3,
        speed_frac=0.3,
        blend_s=3.0,
        min_shift_speed=0.5,
        min_speed_speed=2.0,
        shift_blend=True,
        eyes_noise_share=0.0,
    ):
        self.share, self.shift, self.turn, self.shift_blend = share, shift, turn, shift_blend
        self.speed_share, self.speed_frac, self.blend_s = speed_share, speed_frac, blend_s
        self.min_shift_speed, self.min_speed_speed = min_shift_speed, min_speed_speed
        self.eyes_noise_share = eyes_noise_share

    def to_dict(self):
        return dict(self.__dict__)


def blend_distance(dv, t, T=3.0):
    tau = t.clamp(max=T)
    return dv[:, None] * (tau - tau ** 3 / T ** 2 + tau ** 4 / (2 * T ** 3))


DT_STEPS = 0.5 * torch.arange(1, STEPS + 1, dtype=torch.float32)
_c = (torch.arange(1, STEPS + 1, dtype=torch.float32) / 6.0).clamp(0, 1)
RETURN = 1.0 - _c ** 2 * (3.0 - 2.0 * _c)
_ON_DEVICE = {}
TAG_STOPPING = int(bit("stopping"))
TAG_AT_SIGNAL = int(bit("at_signal"))


def _const(t, device):
    key = (id(t), str(device))
    got = _ON_DEVICE.get(key)
    if got is None:
        got = _ON_DEVICE[key] = t.to(device)
    return got


def speed_target(future, dv, T=3.0):
    B = future.shape[0]
    pts = torch.cat([torch.zeros_like(future[:, :1]), future], 1)
    seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)
    t = _const(DT_STEPS, future.device)[None].expand(B, -1)
    s = (cum[:, 1:] + blend_distance(dv, t, T)).clamp_min(0.0)
    s = torch.cummax(s, dim=1).values
    standing_end = seg[:, -1] < 0.2
    s = torch.where(standing_end[:, None], torch.minimum(s, cum[:, -1:]), s)
    idx = (torch.searchsorted(cum.contiguous(), s.contiguous(), right=True) - 1).clamp(0, STEPS - 1)
    start = torch.gather(cum, 1, idx)
    length = torch.gather(seg, 1, idx)
    a = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 2))
    b = torch.gather(pts, 1, (idx + 1)[..., None].expand(-1, -1, 2))
    frac = torch.where(length > 1e-4, (s - start) / length.clamp_min(1e-4), torch.zeros_like(s))
    return a + frac[..., None] * (b - a)


def augment(w, gen, ac: AugmentConfig):
    """Shift / turn / speed perturbation + optional detector noise.
    CRITICAL: positive speed perturbation (dv > 0) is masked OFF on rows that are stopping, at_signal,
    is_oracle, or have any valid agent on-route within 30 m ahead."""
    B = w["ego"].shape[0]
    dev = w["ego"].device
    r = torch.rand(6, B, generator=gen, device=dev)
    speed = w["ego"][:, 0]
    out = dict(w)

    # Mask positive speed perturbation OFF where unsafe or oracle
    tags = w["tags"].to(torch.int32) if "tags" in w else torch.zeros(B, dtype=torch.int32, device=dev)
    stopping = (tags & TAG_STOPPING) != 0
    at_signal = (tags & TAG_AT_SIGNAL) != 0
    is_oracle = w["is_oracle"].bool() if "is_oracle" in w else torch.zeros(B, dtype=torch.bool, device=dev)
    route_poly = torch.cat([torch.zeros_like(w["route"][:, :1]), w["route"].float()], 1)
    ag_at, ag_lat = _route_coords(w["agents"][..., :2].float(), route_poly)
    agent_ahead = (w["agent_mask"].bool() & (ag_at >= 0.0) & (ag_at <= 30.0) & (ag_lat.abs() <= 2.2)).any(1)
    no_pos_dv = stopping | at_signal | is_oracle | agent_ahead

    act_v = (r[0] < ac.speed_share) & (speed >= ac.min_speed_speed)
    raw_dv = (r[1] * 2 - 1) * ac.speed_frac * speed
    act_v = act_v & ~(no_pos_dv & (raw_dv > 0.0))
    dv = torch.where(act_v, raw_dv, torch.zeros_like(raw_dv))

    future = torch.where(act_v[:, None, None], speed_target(w["future"], dv, ac.blend_s), w["future"])
    ego = w["ego"].clone()
    ego[:, 0] = speed + dv
    out["ego"] = ego

    # Shift / turn
    act = ((r[2] < ac.share) & (speed >= ac.min_shift_speed)).float()
    offset = (r[3] * 2 - 1) * ac.shift * act
    angle = (r[4] * 2 - 1) * ac.turn * act
    cos, sin = torch.cos(angle), torch.sin(angle)

    def move(values, translate):
        shape = (B,) + (1,) * (values.dim() - 2)
        x, y = values[..., 0], values[..., 1] - (offset.view(shape) if translate else 0)
        c, s = cos.view(shape), sin.view(shape)
        return torch.stack([c * x + s * y, -s * x + c * y], dim=-1)

    agents = w["agents"].clone()
    agent_mask = w["agent_mask"].clone()
    agents[..., 0:2] = move(agents[..., 0:2], True)
    agents[..., 2:4] = move(agents[..., 2:4], False)
    agents[..., 4:6] = move(agents[..., 4:6], False)
    agents = agents * agent_mask[..., None]

    # Optional detector box noise (cooldown robustness)
    if ac.eyes_noise_share > 0.0:
        eye_act = r[5] < ac.eyes_noise_share
        xy_n = (torch.rand(B, AGENTS, 2, generator=gen, device=dev) * 2.0 - 1.0) * 0.15
        v_n = (torch.rand(B, AGENTS, 2, generator=gen, device=dev) * 2.0 - 1.0) * 0.25
        drop_u = torch.rand(B, AGENTS, generator=gen, device=dev)
        dist = agents[..., 0:2].norm(dim=-1)
        drop = eye_act[:, None] & agent_mask & (dist > 25.0) & (drop_u < 0.03)
        agent_mask = agent_mask & ~drop
        apply_n = (eye_act[:, None] & agent_mask)[..., None]
        agents[..., 0:2] = agents[..., 0:2] + xy_n * apply_n
        agents[..., 4:6] = agents[..., 4:6] + v_n * apply_n
        agents = agents * agent_mask[..., None]

    out["agents"] = agents
    out["agent_mask"] = agent_mask
    out["lanes"] = move(w["lanes"], True) * w["lane_mask"][..., None, None]
    controls = w["controls"].clone()
    controls[..., 0:2] = move(controls[..., 0:2], True)
    out["controls"] = controls * w["control_mask"][..., None]
    out["route"] = move(w["route"], True)
    out["future"] = move(future, True)
    if ac.shift_blend:
        origin = move(torch.zeros_like(future[:, :1]), True)
        out["future"] = out["future"] - _const(RETURN, dev)[None, :, None] * origin
    if "agent_future" in w:
        out["agent_future"] = move(w["agent_future"], True)
    if "ego_hist" in w:
        out["ego_hist"] = move(w["ego_hist"], True)
    if "agent_hist" in w:
        out["agent_hist"] = move(w["agent_hist"], True)
    out["aug_speed"] = act_v
    out["aug_shift"] = act.bool()
    return out


# ---- bench ------------------------------------------------------------------------------------------------------------
def cmd_bench(a):
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    loader = Loader(
        a.packed, a.batch, waymo_share=a.waymo_share, carla_share=a.carla_share, sim_share=a.sim_share, seed=0
    )
    t0 = time.time()
    n = 0
    for _ in range(a.steps):
        raw, _ = loader.next_raw()
        n += sum(len(v) for v in raw.values() if v is not None)
    host = n / (time.time() - t0)
    pf = Prefetch(loader, device)
    gen = torch.Generator(device=device)
    ac = AugmentConfig()
    pf.next()
    t0 = time.time()
    n = paths = 0
    for step in range(a.steps):
        b, _ = pf.next()
        gen.manual_seed(step)
        for src in ("waymo", "carla"):
            if b.get(src) is not None:
                augment(b[src], gen, ac)
        n += sum(len(v["ego"]) for v in b.values() if v is not None)
        paths += 0 if b["sim"] is None else int(b["sim"]["path_mask"].sum())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    pf.close()
    res = dict(
        batch=a.batch, waymo_share=a.waymo_share, carla_share=a.carla_share, sim_share=a.sim_share,
        device=str(device), host_read_scenes_per_s=round(host), end_to_end_scenes_per_s=round(n / dt),
        sim_paths_per_s=round(paths / dt),
    )
    print(json.dumps(res))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("pack")
    k.add_argument("--waymo", nargs="*", default=[])
    k.add_argument("--carla", nargs="*", default=[])
    k.add_argument("--sim", nargs="*", default=[])
    k.add_argument("--out", required=True)
    k.add_argument("--seed", type=int, default=20261205)
    k.add_argument("--heldout-files", nargs="*", default=["validation-*"])
    k.add_argument("--heldout-sim-seeds", default="73:76")
    k.add_argument("--shard-rows", type=int, default=65536)

    b = sub.add_parser("bench")
    b.add_argument("--packed", required=True)
    b.add_argument("--batch", type=int, default=256)
    b.add_argument("--steps", type=int, default=50)
    b.add_argument("--device", default="cpu")
    b.add_argument("--waymo-share", type=float, default=0.40)
    b.add_argument("--carla-share", type=float, default=0.40)
    b.add_argument("--sim-share", type=float, default=0.20)
    b.add_argument("--threads", type=int, default=3)

    sub.add_parser("describe")
    a = p.parse_args(argv)
    if a.cmd == "pack":
        cmd_pack(a)
    elif a.cmd == "bench":
        cmd_bench(a)
    else:
        for kind in ("waymo", "sim"):
            print(f"{kind}: {LAYOUTS[kind].itemsize} bytes per record")
            for r in layout_table(kind):
                print(f"   {r['offset']:5d}  {r['bytes']:5d}  {r['field']:14s} {r['dtype']:4s} {r['shape']}")


if __name__ == "__main__":
    main()

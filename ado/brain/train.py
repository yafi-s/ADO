"""Train the planner on extracted samples. Built for short, repeatable Colab runs.

By default batches are prepared on the training device. With --workers, CPU
processes prepare batches while the main process trains the network.
Each epoch gets its own checkpoint and metrics. The run folder also gets
metrics.json, checkpoint.pt and brain.onnx for the final selection.

Trained weights are derived from Waymo data and are governed by the Waymo
Dataset License Agreement for Non-Commercial Use. Keep them in private storage.
"""
import argparse
import copy
from contextlib import ExitStack
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple

import numpy as np
import torch

from . import scene
from .batch_workers import BatchWorkers, to_device
from .epoch_artifacts import begin_generation
from .model import Brain, INPUTS, planning_loss

MASKS = {"agents": "agent_mask", "lanes": "lane_mask", "controls": "control_mask"}


def load(folder, prefix, limit=None, files=None):
    files = sorted(Path(folder).glob(prefix + "-*.npz")) if files is None else files
    if not files:
        raise SystemExit(f"No {prefix}-*.npz samples in {folder}")
    names = (*scene.ARRAYS, "future")
    parts = {name: [] for name in names}
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            for name in names:
                value = data[name]
                parts[name].append(scene.upgrade_ego(value) if name == "ego" else value)
    arrays = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    if limit:
        arrays = {name: value[:limit] for name, value in arrays.items()}
    return arrays


def inputs_at(data, index):
    return {name: (data[name][index] if data[name].dtype == torch.bool else data[name][index].float())
            for name in INPUTS}


def drop_limits(inputs, share):
    """Hide the posted limit for a random share of the batch."""
    ego = inputs["ego"]
    count = round(share * len(ego))
    if not count:
        return inputs
    chosen = torch.randperm(len(ego), device=ego.device)[:count]
    ego = ego.clone()
    ego[chosen, 1:] = 0.0
    return dict(inputs, ego=ego)


def hide_exceeded_limits(inputs, future, over=1.1):
    """Hide the posted limit wherever the recorded driver goes faster than it. Returns (inputs, rows hidden).

    Recorded drivers are over the limit much of the time, so a planner shown every limit learns that a limit says
    nothing: with 8% of rows made to obey a made-up limit it still planned 45 m in 4 s at 30 km/h posted, and the
    weights on the limit stayed a fortieth of those on its own speed. With this, a limit that is shown is one the
    target keeps to (within `over` times it plus 0.5 m/s), and the rest are rows where no limit is known.
    """
    ego = inputs["ego"]
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    fastest = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).amax(dim=1) / scene.FUTURE_DT
    fastest = torch.maximum(fastest.float(), ego[:, 0].float())
    hidden = (ego[:, 2] > 0) & (fastest > over * ego[:, 1].float() + 0.5)
    ego = ego.clone()
    ego[hidden, 1:] = 0.0
    return dict(inputs, ego=ego), hidden


def perturb(inputs, future, share=0.5, shift=0.75, turn=0.12, *, preserve=None, pass_v2=False, outcomes=None):
    """Move the ego frame sideways and rotate it for a share of samples.

    The logged path, seen from the displaced pose, then leads back to where the
    car really drove. This is the recovery data that recorded driving lacks.
    """
    count, device = future.shape[0], future.device
    active = (torch.rand(count, device=device) < share).float()
    if preserve is not None:
        active.masked_fill_(preserve, 0)
    offset = (torch.rand(count, device=device) * 2 - 1) * shift * active
    angle = (torch.rand(count, device=device) * 2 - 1) * turn * active
    cos, sin = torch.cos(angle), torch.sin(angle)

    def move(values, translate):
        shape = (count,) + (1,) * (values.dim() - 2)
        x, y = values[..., 0], values[..., 1] - (offset.view(shape) if translate else 0)
        c, s = cos.view(shape), sin.view(shape)
        return torch.stack([c * x + s * y, -s * x + c * y], dim=-1)

    if pass_v2:
        from .pass_kinematics import REST_MPS, within_launch_bound
        speed = inputs["ego"][:, 0]
        # A pose perturbation can put even a parked target half a metre from the new origin.
        # Keep the original pose if the perturbed launch would be physically impossible.
        revert = active.bool() & (speed < REST_MPS) & ~within_launch_bound(move(future, True), speed)
        offset = offset.masked_fill(revert, 0)
        sin, cos = sin.masked_fill(revert, 0), cos.masked_fill(revert, 1)
        if outcomes is not None:
            outcomes["perturbed"] = offset != 0
            outcomes["perturb_pose"] = torch.stack((offset, angle.masked_fill(revert, 0)), dim=-1)

    out = dict(inputs)
    agents = inputs["agents"].clone()
    agents[..., 0:2] = move(agents[..., 0:2], True)
    agents[..., 2:4] = move(agents[..., 2:4], False)
    agents[..., 4:6] = move(agents[..., 4:6], False)
    out["agents"] = agents * inputs["agent_mask"][..., None]
    out["lanes"] = move(inputs["lanes"], True) * inputs["lane_mask"][..., None, None]
    controls = inputs["controls"].clone()
    controls[..., 0:2] = move(controls[..., 0:2], True)
    out["controls"] = controls * inputs["control_mask"][..., None]
    out["route"] = move(inputs["route"], True)
    return out, move(future, True)


EGO_FRONT, STAND_OFF = scene.EGO_HALF_LENGTH, 3.0  # metres from centre to bumper, and the gap to leave


def _along(path, station):
    """Points at arc length `station` (N,) or (N, K) along polylines `path` (N, P, 2); held at the end if longer."""
    lengths = (path[:, 1:] - path[:, :-1]).norm(dim=-1)
    cumulative = torch.cat([torch.zeros_like(lengths[:, :1]), lengths.cumsum(dim=1)], dim=1)
    single = station.dim() == 1
    wanted = (station[:, None] if single else station).clamp_min(0)
    wanted = torch.minimum(wanted, cumulative[:, -1:])
    index = (torch.searchsorted(cumulative.contiguous(), wanted.contiguous(), right=True) - 1).clamp(0, lengths.shape[1] - 1)
    start = torch.gather(cumulative, 1, index)
    span = torch.gather(lengths, 1, index).clamp_min(1e-4)
    first = torch.gather(path, 1, index[..., None].expand(-1, -1, 2))
    second = torch.gather(path, 1, (index + 1)[..., None].expand(-1, -1, 2))
    points = first + ((wanted - start) / span)[..., None] * (second - first)
    direction = torch.nn.functional.normalize(second - first, dim=-1)
    return (points[:, 0], direction[:, 0]) if single else (points, direction)


def turn_standing(inputs, share, *, target=None):
    """Report a share of the standing road users as facing some other way; the target does not change.

    The legacy recipe uses half turns and arbitrary headings. With a target, limit the rotation to 30 degrees
    and keep only examples whose swept path clears the resulting boxes.
    """
    agents = inputs["agents"]
    still = inputs["agent_mask"] & (agents[..., 4:6].norm(dim=-1) < 0.3)
    chosen = still & (torch.rand(still.shape, device=agents.device) < share)
    if target is None:
        angle = torch.where(torch.rand(still.shape, device=agents.device) < 0.5, math.pi,
                            2.0 * math.pi * torch.rand(still.shape, device=agents.device))
    else:
        angle = (2 * torch.rand(still.shape, device=agents.device) - 1) * math.radians(30)
    cos, sin = torch.cos(angle), torch.sin(angle)
    facing = torch.stack([cos * agents[..., 2] - sin * agents[..., 3], sin * agents[..., 2] + cos * agents[..., 3]], dim=-1)
    out = agents.clone()
    out[..., 2:4] = torch.where(chosen[..., None], facing.to(agents.dtype), agents[..., 2:4])
    if target is not None:
        from .pass_targets import label_box_gaps
        # Before designing a pass, jitter only boxes that the existing target still clears.
        times = torch.arange(4 * target.shape[1] + 1, device=target.device) * (scene.FUTURE_DT / 4)
        if target.device.type == "cpu":
            # Each certificate depends only on one box and its row's target.
            rows, slots = chosen.nonzero(as_tuple=True)
            if len(rows):
                gaps = label_box_gaps(target[rows].float(), times, out[rows, slots, None])
                unsafe = (gaps[:, :, 0] < 0.2).any(dim=1)
                rows, slots = rows[unsafe], slots[unsafe]
                out[rows, slots, 2:4] = agents[rows, slots, 2:4]
        else:
            gaps = label_box_gaps(target.float(), times, out)
            unsafe = chosen & (gaps < 0.2).any(dim=1)
            out[..., 2:4] = torch.where(unsafe[..., None], agents[..., 2:4], out[..., 2:4])
    return dict(inputs, agents=out)


def _ease_to(travelled, speed, limit, ease):
    """Distance along the recorded path at each waypoint for a car that must not pass `limit`.

    travelled: (N, K) recorded distance at each waypoint; speed: (N,) now; limit: (N,) or (N, K) if it moves.
    The car keeps the recorded pace until it has to slow, then brakes at `ease` m/s2 to stand at the limit, harder
    only when it is already too fast for that. With `ease` 0 the recorded path is simply cut off at the limit.
    """
    limit = limit[:, None].expand_as(travelled) if limit.dim() == 1 else limit
    if ease <= 0:
        return torch.minimum(travelled, limit)
    full = torch.cat([torch.zeros_like(travelled[:, :1]), travelled], dim=1)
    pace = (full[:, 1:] - full[:, :-1]) / scene.FUTURE_DT
    rate = torch.maximum(torch.full_like(speed, float(ease)), speed ** 2 / (2.0 * limit[:, 0].clamp_min(0.1)))
    gone, out, parts = torch.zeros_like(speed), [], 5
    for k in range(travelled.shape[1]):
        for _ in range(parts):
            room = (limit[:, k] - gone).clamp_min(0.0)
            gone = gone + torch.minimum(torch.minimum(pace[:, k], (2.0 * rate * room).sqrt()) * (scene.FUTURE_DT / parts), room)
        out.append(gone)
    return torch.minimum(torch.stack(out, dim=1), travelled)


CREEP_SPEED = 3.0              # m/s: below this a car is creeping or about to pull away
CONE_BOX = (0.3, 1.3)          # m: the range of a practice cone's listed length and width
WALKER_NEAREST, WALKER_IN_PATH = 3.0, 1.5      # m: how near and how far off the centre line a practice pedestrian blocks


def _obstacle_limit(distance, half_length, pace, gap, seconds):
    """Farthest the ego centre can go while leaving room behind an obstacle."""
    # 0.8 s behind a crawling one, growing to 1.5 s behind one at town speed: it ran into a lorry that stopped
    # short while it followed 7 m back at 35 km/h.
    headway = 0.8 + 0.7 * ((pace - 3.0) / 5.0).clamp(0.0, 1.0)
    return (distance[:, None] + pace[:, None] * seconds[None]
            - (half_length + EGO_FRONT + gap + headway * pace)[:, None]).clamp_min(0)


def _claim_rows(chosen, available):
    """Use only unclaimed rows when making several kinds of practice example in one batch."""
    if available is not None:
        chosen = chosen & available
        available.logical_and_(~chosen)
    return chosen


BEND_SIDEWAYS = 2.0        # m/s2 across the car that a made-up bend is taken at


def _bent(points, start, radius, angle):
    """Bend the world: points (..., 2) on a straight road become points on one that turns through `angle` on an arc
    of `radius` beginning `start` metres ahead (+ is a left turn). Returns the points and how far each has turned."""
    side = torch.sign(angle)
    x, y = points[..., 0], points[..., 1] * side
    along = (x - start).clamp_min(0.0)
    turned = torch.minimum(along / radius, angle.abs())
    past = along - turned * radius
    reach = torch.where(turned > 0, (radius - y).clamp_min(0.5), radius - y)
    out_x = torch.minimum(x, start.expand_as(x)) + reach * torch.sin(turned) + past * torch.cos(turned)
    out_y = radius - reach * torch.cos(turned) + past * torch.sin(turned)
    return torch.stack([out_x, out_y * side], dim=-1), turned * side


def add_bends(inputs, future, share, ease=2.0, sideways=BEND_SIDEWAYS, *, available=None):
    """Counterfactual training samples: a sharp bend put into a straight road.

    Recorded drivers reach a tight corner already slow, so the data never shows one coming up at speed, and the
    planner arrives at a 6 m corner at 35 km/h. For a share of the samples on a straight road everything from 8 to
    35 m ahead is bent through 60 to 100 degrees on a 5 to 14 m radius: route, lanes, road users, lights and the
    recorded path. The target follows the bent path and brakes at `ease` m/s2 to be at the speed the bend can be
    taken at (`sideways` m/s2 across the car) where it begins, holds that round it and pulls away after. A bend
    that could not be slowed for at 3 m/s2 is not made. The targets here are designed, not recorded.
    """
    count, device = future.shape[0], future.device
    speed = inputs["ego"][:, 0].float()
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    straight = (inputs["route"][..., 1].abs().amax(dim=1) < 1.0) & (future[..., 1].abs().amax(dim=1) < 0.5)
    start = 8.0 + 27.0 * torch.rand(count, device=device)
    radius = 5.0 + 9.0 * torch.rand(count, device=device)
    angle = torch.deg2rad(60.0 + 40.0 * torch.rand(count, device=device))
    angle = angle * torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    corner = (sideways * radius).sqrt()
    needed = (speed ** 2 - corner ** 2) / (2.0 * start)
    chosen = (torch.rand(count, device=device) < share) & straight & (travelled[:, -1] >= 6.0) & (needed <= 3.0)
    chosen = _claim_rows(chosen, available)

    def bend(values):
        shape = (count,) + (1,) * (values.dim() - 2)
        return _bent(values, start.view(shape), radius.view(shape), angle.view(shape))

    def spin(vectors, by):
        cos, sin = torch.cos(by), torch.sin(by)
        return torch.stack([cos * vectors[..., 0] - sin * vectors[..., 1], sin * vectors[..., 0] + cos * vectors[..., 1]], dim=-1)

    agents = inputs["agents"].clone().float()
    agents[..., 0:2], by = bend(inputs["agents"][..., 0:2].float())
    agents[..., 2:4], agents[..., 4:6] = spin(inputs["agents"][..., 2:4].float(), by), spin(inputs["agents"][..., 4:6].float(), by)
    controls = inputs["controls"].clone().float()
    controls[..., 0:2] = bend(inputs["controls"][..., 0:2].float())[0]
    bent = dict(agents=agents.to(inputs["agents"].dtype) * inputs["agent_mask"][..., None],
                lanes=(bend(inputs["lanes"].float())[0] * inputs["lane_mask"][..., None, None]).to(inputs["lanes"].dtype),
                controls=controls.to(inputs["controls"].dtype) * inputs["control_mask"][..., None],
                route=bend(inputs["route"].float())[0].to(inputs["route"].dtype))
    # Along the road as it was: slow for the bend, hold the bend's speed round it, pull away after it.
    rate = torch.maximum(torch.full_like(speed, float(ease)), needed)
    leave = start + radius * angle.abs()
    full = torch.cat([torch.zeros_like(travelled[:, :1]), travelled], dim=1)
    pace = (full[:, 1:] - full[:, :-1]) / scene.FUTURE_DT
    gone, out, parts = torch.zeros_like(speed), [], 5
    for k in range(travelled.shape[1]):
        for _ in range(parts):
            cap = (corner ** 2 + 2.0 * rate * (start - gone).clamp_min(0.0) + 2.0 * PULL_AWAY * (gone - leave).clamp_min(0.0)).sqrt()
            gone = gone + torch.minimum(pace[:, k], cap) * (scene.FUTURE_DT / parts)
        out.append(gone)
    path, _ = _along(logged, torch.minimum(torch.stack(out, dim=1), travelled))
    target = bend(path.float())[0].to(future.dtype)
    made = {name: torch.where(chosen.view((count,) + (1,) * (value.dim() - 1)), bent[name], value) if name in bent else value
            for name, value in inputs.items()}
    return made, torch.where(chosen[:, None, None], target, future)


def add_obstacles(inputs, future, on_route=0.15, beside=0.10, stand_off=STAND_OFF, walker_stand_off=None, ease=0.0,
                  slow=0.0, passable=None, *, available=None, outcomes=None, slots=None, draw=None):
    """Counterfactual training samples: a stationary car or pedestrian that was not in the recording.

    Recorded drivers brake early, so the data hardly ever shows a car arriving
    at a stopped object at speed. For a share of samples an object is placed on
    the route 6 to 45 m ahead and the target is the recorded path, cut off where
    the car would be a stand-off short of the object. This part of the target is
    designed, not recorded. For another share the object is placed in the next
    lane and the target is left alone, so nearby objects off the route are not
    taught as a reason to slow. Most pedestrians there walk along the road. Where `passable` is true, only
    pedestrians are put on the route. A share `slow` of the objects on the route move along it at
    up to 5 m/s (a pedestrian up to 1.5): the target then closes up and follows, the stand-off plus 0.8 s of the
    object's speed behind it, because a planner shown only standing objects drives into a crawling one.
    """
    count, device = future.shape[0], future.device
    if draw is None:
        draw = torch.rand(count, device=device)
    # A car that creeps or is about to pull away gets an obstacle three times as often, and half of those within
    # 10 m: in town its choice flipped between stopping and going round from tick to tick 2 to 8 m behind a cone,
    # a pedestrian or a car, and it lurched into them. About one row in a thousand had shown it that place.
    creeping = inputs["ego"][:, 0].float() < CREEP_SPEED
    draw = torch.where(creeping, draw / 3.0, draw)
    blocked = draw < on_route
    touched = draw < on_route + beside
    rows = torch.arange(count, device=device)
    route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1)
    walker = torch.rand(count, device=device) < 0.3
    # A pedestrian on the route may be as near as 3 m and anywhere the car's side would reach: it crept into
    # ones who had stopped 3 to 6 m ahead, 0.6 to 1.7 m off the centre line, which nothing here had shown it.
    nearest = torch.where(walker, WALKER_NEAREST, 6.0)
    furthest = torch.where(creeping & (torch.rand(count, device=device) < 0.5), 10.0, 45.0)
    distance = nearest + (furthest - nearest) * torch.rand(count, device=device)
    point, direction = _along(route, distance)
    normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
    side = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    lateral = torch.where(blocked, (torch.rand(count, device=device) - 0.5) * torch.where(walker, 2 * WALKER_IN_PATH, 1.0),
                          side * (3.2 + 1.3 * torch.rand(count, device=device)))
    if passable is not None:
        touched = touched & ~(blocked & passable & ~walker)
    touched = _claim_rows(touched, available)
    blocked = blocked & touched
    row = torch.zeros(count, scene.AGENT_FEATURES, device=device)
    row[:, 0:2] = point + lateral[:, None] * normal
    row[:, 2:4] = direction
    pace = torch.zeros(count, device=device)
    if slow > 0:
        moving = blocked & (torch.rand(count, device=device) < slow)
        pace = torch.where(moving, 0.5 + torch.rand(count, device=device) * torch.where(walker, 1.0, 4.5), pace)
        # A share of the moving vehicles are leads at town speed (up to 11 m/s), some of them long: the target
        # keeps the time gap behind them.
        fast = moving & ~walker & (torch.rand(count, device=device) < FAST_LEADS)
        pace = torch.where(fast, 5.0 + 6.0 * torch.rand(count, device=device), pace)
    velocity = pace
    if beside > 0:
        walking = touched & ~blocked & walker & (torch.rand(count, device=device) < 0.7)
        walk_pace = 0.8 + 0.8 * torch.rand(count, device=device)
        walk_direction = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
        row[:, 2:4] = torch.where(walking, walk_direction, 1.0)[:, None] * direction
        velocity = torch.where(walking, walk_pace, pace)
    row[:, 4:6] = velocity[:, None] * row[:, 2:4]
    facing = 2 * math.pi * torch.rand(count, device=device)           # a pedestrian standing in the way faces any way
    standing = blocked & walker & (pace == 0)
    row[:, 2:4] = torch.where(standing[:, None], torch.stack([facing.cos(), facing.sin()], dim=-1), row[:, 2:4])
    long = ~walker & (torch.rand(count, device=device) < LONG_LEADS)  # a lorry or a bus
    cone = blocked & ~walker & (pace == 0) & (torch.rand(count, device=device) < CONES_ON_ROUTE)
    # A cone's box is listed 0.3 to 1.3 m long and wide by the simulator, and whatever the detector makes of it.
    cone_long, cone_wide = (CONE_BOX[0] + (CONE_BOX[1] - CONE_BOX[0]) * torch.rand(count, device=device) for _ in range(2))
    length = torch.where(walker, 0.8, torch.where(cone, cone_long, torch.where(long, 8.0, 4.6)))
    row[:, 6] = length
    row[:, 7] = torch.where(walker, 0.8, torch.where(cone, cone_wide, torch.where(long, 2.5, 2.0)))
    row[rows, torch.where(walker, 9, 8)] = 1.0
    row[cone, 8] = 0.0                                                # a cone is a box of no kind

    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    slot = -1 if slots is None else slots[touched]
    agents[touched, slot] = row[touched].to(agents.dtype)
    mask[touched, slot] = True
    out = dict(inputs, agents=agents, agent_mask=mask)
    if outcomes is not None:
        outcomes["stop"] = blocked
        outcomes["stationary_obstacle"] = blocked & ~walker & (pace == 0)

    gap = torch.where(walker, stand_off if walker_stand_off is None else walker_stand_off, stand_off)
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    limit = _obstacle_limit(distance, length / 2, pace, gap, seconds)
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    speed = inputs["ego"][:, 0].float() if ease > 0 else None
    held, _ = _along(logged, _ease_to(travelled, speed, limit, ease))
    return out, torch.where(blocked[:, None, None], held, future)


EGO_HALF_WIDTH = scene.EGO_HALF_WIDTH
ROOM, MOST_SHIFT = 0.75, 0.45        # m: the room to leave beside a small object, and the most to move over for it


def _route_coordinates(points, path, chunk=128):
    """Project batched points onto the route, returning arc length and lateral offset (+left).

    The path starts at the ego. Extend its first and last segments to measure traffic behind the ego or past the
    mapped route. Work in chunks so projecting all the lane points does not dominate a large GPU batch.
    """
    stations, offsets = [], []
    for points, path in zip(points.float().split(chunk), path.float().split(chunk)):
        steps = path[:, 1:] - path[:, :-1]
        length = steps.norm(dim=-1)
        direction = steps / length.clamp_min(1e-4)[..., None]
        start = length.cumsum(dim=1) - length
        valid = length > 1e-4
        first = valid.int().argmax(dim=1)
        last = length.shape[1] - 1 - valid.flip(dims=(1,)).int().argmax(dim=1)
        segments = torch.arange(length.shape[1], device=path.device)
        delta = points[:, :, None] - path[:, None, :-1]
        along = (delta * direction[:, None]).sum(dim=-1)
        along = torch.where(segments == first[:, None, None], along, along.clamp_min(0))
        along = torch.where(segments == last[:, None, None], along, torch.minimum(along, length[:, None]))
        distance = (delta - along[..., None] * direction[:, None]).square().sum(dim=-1)
        closest = distance.masked_fill(~valid[:, None], float("inf")).argmin(dim=-1, keepdim=True)
        lateral = direction[:, None, :, 0] * delta[..., 1] - direction[:, None, :, 1] * delta[..., 0]
        stations.append((start[:, None] + along).gather(-1, closest).squeeze(-1))
        offsets.append(lateral.gather(-1, closest).squeeze(-1))
    return torch.cat(stations), torch.cat(offsets)


def _pass_coordinates(points, path, chunk=128):
    """Project onto the same extended polyline using scalar components for the all-pairs search."""
    stations, offsets = [], []
    for xy, line in zip(points.float().split(chunk), path.float().split(chunk)):
        start = line[:, :-1]
        edge = line[:, 1:] - start
        length = edge.norm(dim=-1)
        direction = edge / length.clamp_min(1e-4)[..., None]
        valid = length > 1e-4
        first = valid.int().argmax(1)
        last = valid.shape[1] - 1 - valid.flip((1,)).int().argmax(1)
        index = torch.arange(valid.shape[1], device=line.device)
        low = torch.zeros_like(length).masked_fill(index == first[:, None], -float("inf"))
        high = length.masked_fill(index == last[:, None], float("inf"))
        dx = xy[:, :, 0, None] - start[:, None, :, 0]
        dy = xy[:, :, 1, None] - start[:, None, :, 1]
        ux, uy = direction[:, None, :, 0], direction[:, None, :, 1]
        along = (dx * ux + dy * uy).clamp(min=low[:, None], max=high[:, None])
        distance = (dx - along * ux).square() + (dy - along * uy).square()
        nearest = distance.masked_fill_(~valid[:, None], float("inf")).argmin(-1)
        s = length.cumsum(1) - length
        stations.append(s.gather(1, nearest) + along.gather(-1, nearest[..., None]).squeeze(-1))
        foot = start.gather(1, nearest[..., None].expand(-1, -1, 2))
        tangent = direction.gather(1, nearest[..., None].expand(-1, -1, 2))
        delta = xy - foot
        offsets.append(tangent[..., 0] * delta[..., 1] - tangent[..., 1] * delta[..., 0])
    return torch.cat(stations), torch.cat(offsets)


class _BesideLane(NamedTuple):
    offset: torch.Tensor
    same_way: torch.Tensor
    clear: torch.Tensor

    @property
    def passable(self):
        return self.same_way & self.clear


LONG_LEADS = 0.25          # share of the made-up vehicles on or beside the route that are 8 m long
FAST_LEADS = 0.4           # share of the made-up moving vehicles on the route that go at town speed
CONES_ON_ROUTE = 0.2       # share of the made-up standing obstacles on the route that are a cone
PASS_ROOM = 1.3            # m left between the car's side and a vehicle half in its lane (it scraped a van at 0.75)
PASS_MISREAD = 0.5         # m either way that a passed vehicle is listed off its true place
STANDING_PASSES = 0.35     # share of the rows given room for a pass that are shown with the car at rest
PASS_STRETCH = 40.0        # m of straight route with a lane beside it that a made-up pass needs


def _pass_lanes(inputs, future):
    """Find the best beside lane, preferring a clear same-way lane. Offset zero means ineligible.

    Only the first 40 m of the route must be straight and have the lane beside it: in a city of 100 m blocks
    most places a car can be blocked have a junction within 60 m, and a rule that asked for 60 m of straight
    road left the planner never having seen a pass where it most needs one."""
    route = inputs["route"].float()
    path = torch.cat([torch.zeros_like(route[:, :1]), route], dim=1)
    steps = path[:, 1:] - path[:, :-1]
    length = steps.norm(dim=-1)
    near = int(round(PASS_STRETCH / scene.ROUTE_SPACING))
    axis = torch.nn.functional.normalize(route[:, near - 1], dim=-1)
    turn = torch.atan2(axis[:, None, 0] * steps[..., 1] - axis[:, None, 1] * steps[..., 0],
                       (axis[:, None] * steps).sum(dim=-1))
    turn = torch.where(length > 1e-4, turn, 0.0)[:, :near]
    straight = (turn.amax(dim=1) - turn.amin(dim=1) < math.radians(12.0)) & (length.sum(dim=1) >= 59.0)
    follows = _on_route(future, route).amax(dim=1) <= 1.0
    agents, controls = inputs["agents"], inputs["controls"]
    at, lateral = _route_coordinates(agents[..., :2], path)
    control_at, _ = _route_coordinates(controls[..., :2], path)
    lead = inputs["agent_mask"] & (at >= 0.0) & (at <= PASS_STRETCH + 10.0) & (lateral.abs() <= 2.0)
    stopping = ((controls[..., 2] + controls[..., 3] + controls[..., 5] > 0) & (controls[..., 6] > 0)
                & inputs["control_mask"] & (control_at >= 0.0) & (control_at <= PASS_STRETCH + 5.0))
    usable = straight & follows & ~lead.any(dim=1) & ~stopping.any(dim=1)

    pieces = inputs["lanes"].float()
    lane_at, lane_side = _route_coordinates(pieces.flatten(1, 2), path)
    lane_at, lane_side = lane_at.reshape(pieces.shape[:-1]), lane_side.reshape(pieces.shape[:-1])
    heading = torch.nn.functional.normalize(pieces[:, :, -1] - pieces[:, :, 0], dim=-1)
    _, route_heading = _along(path, lane_at.mean(dim=-1))
    alignment = (heading * route_heading).sum(dim=-1)
    best = torch.zeros_like(at[:, 0], dtype=torch.long)
    offset = torch.zeros_like(at[:, 0])
    same_way = torch.zeros_like(usable)
    clear = torch.zeros_like(usable)
    for way in (1, -1):
        for side in (1, -1):
            beside = ((side * lane_side >= 2.7) & (side * lane_side <= 4.5)
                      & (inputs["lane_mask"] & (way * alignment > 0.7))[..., None])
            start = lane_at.masked_fill(~beside, float("inf")).amin(dim=-1)
            end = lane_at.masked_fill(~beside, -float("inf")).amax(dim=-1)
            spans = (start < end) & (start <= PASS_STRETCH) & (end >= 10.0)
            start, order = start.clamp_min(10.0).masked_fill(~spans, float("inf")).sort(dim=1)
            end = end.masked_fill(~spans, -float("inf")).gather(1, order).cummax(dim=1).values
            gap = ((start[:, 1:] > end[:, :-1] + 0.05) & spans.gather(1, order)[:, 1:]).any(dim=1)
            exists = usable & (start[:, 0] <= 10.05) & (end[:, -1] >= PASS_STRETCH - 0.05) & ~gap
            measured = beside & spans[..., None] & (lane_at >= 10.0) & (lane_at <= PASS_STRETCH)
            centre = lane_side.masked_fill(~measured, 0.0).sum(dim=(1, 2)) / measured.sum(dim=(1, 2)).clamp_min(1)
            in_lane = ((lateral - centre[:, None]).abs() <= 1.6) & (at >= -30.0)
            in_lane = in_lane & (at <= (60.0 if way == 1 else 80.0)) & inputs["agent_mask"]
            empty = exists & ~in_lane.any(dim=1)
            rank = exists.long() * (2 if way == 1 else 1) + 2 * empty.long()
            better = rank > best
            offset = torch.where(better, centre, offset)
            same_way = torch.where(better, way == 1, same_way)
            clear = torch.where(better, empty, clear)
            best = torch.maximum(best, rank)
    return _BesideLane(offset, same_way, clear)


def make_passable(inputs, future, share):
    """Make room for a made-up pass where the recording has none. Returns the changed inputs and the rows changed.

    Hardly one recorded moment in a hundred has a straight clear stretch with an empty lane the same way beside
    it, so a pass could be practised on very few. For a share of the rows whose route is straight for PASS_STRETCH,
    whose recorded path follows it and that have no red light or stop sign there, the road users on the route up
    to 50 m ahead are taken out of the list, and where the map shows no lane beside the route one is drawn 3.5 m
    to one side (the left two times in three), 12 m behind to 60 m ahead, unless a road user is already there.
    Every changed row must then be given a designed target by add_passes: the recorded one may slow for a road
    user that is no longer in the list.
    """
    count, device = len(future), future.device
    route = inputs["route"].float()
    path = torch.cat([torch.zeros_like(route[:, :1]), route], dim=1)
    steps = path[:, 1:] - path[:, :-1]
    length = steps.norm(dim=-1)
    near = int(round(PASS_STRETCH / scene.ROUTE_SPACING))
    axis = torch.nn.functional.normalize(route[:, near - 1], dim=-1)
    turn = torch.atan2(axis[:, None, 0] * steps[..., 1] - axis[:, None, 1] * steps[..., 0],
                       (axis[:, None] * steps).sum(dim=-1))
    turn = torch.where(length > 1e-4, turn, 0.0)[:, :near]
    controls = inputs["controls"]
    control_at, _ = _route_coordinates(controls[..., :2], path)
    stopping = ((controls[..., 2] + controls[..., 3] + controls[..., 5] > 0) & (controls[..., 6] > 0)
                & inputs["control_mask"] & (control_at >= 0.0) & (control_at <= PASS_STRETCH + 5.0))
    chosen = ((torch.rand(count, device=device) < share) & (length.sum(dim=1) >= 59.0)
              & (turn.amax(dim=1) - turn.amin(dim=1) < math.radians(12.0))
              & (_on_route(future, route).amax(dim=1) <= 1.0) & ~stopping.any(dim=1))
    at, lateral = _route_coordinates(inputs["agents"][..., :2], path)
    lead = inputs["agent_mask"] & (at >= 0.0) & (at <= PASS_STRETCH + 10.0) & (lateral.abs() <= 2.0)
    mask = inputs["agent_mask"] & ~(lead & chosen[:, None])
    out = dict(inputs, agent_mask=mask)
    side = torch.where(torch.rand(count, device=device) < 2 / 3, 1.0, -1.0) * 3.5
    taken = (mask & ((lateral - side[:, None]).abs() <= 1.8) & (at >= -30.0) & (at <= 60.0)).any(dim=1)
    draw = chosen & (_pass_lanes(out, future).offset == 0) & ~taken
    lanes, lane_mask = inputs["lanes"].clone(), inputs["lane_mask"].clone()
    for piece in range(4):                                  # the last places hold the lane pieces farthest away
        for point in range(scene.LANE_POINTS):
            station = torch.full((count, 1), -12.0 + piece * (scene.LANE_POINTS - 1) * scene.LANE_SPACING
                                 + point * scene.LANE_SPACING, device=device)
            at_point, direction = _pass_point(path, station)
            normal = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
            lanes[draw, -1 - piece, point] = (at_point + side[:, None, None] * normal)[draw, 0].to(lanes.dtype)
        lane_mask[draw, -1 - piece] = True
    out.update(lanes=lanes, lane_mask=lane_mask)
    # Keep the change only where a pass can now be made up (a lane the same way beside the route); elsewhere the
    # row goes back to exactly what was recorded.
    beside = _pass_lanes(out, future)
    made = chosen & (beside.offset != 0) & beside.same_way
    keep = made[:, None]
    out.update(agent_mask=torch.where(keep, mask, inputs["agent_mask"]),
               lanes=torch.where(made[:, None, None, None], lanes, inputs["lanes"]),
               lane_mask=torch.where(keep, lane_mask, inputs["lane_mask"]))
    # A third of them start at rest: the car that has stopped behind the obstacle must learn to pull out, and in
    # town it mostly meets a blocked lane after stopping for it.
    still = made & (torch.rand(count, device=device) < STANDING_PASSES)
    ego = inputs["ego"].clone()
    ego[still, 0] = 0.0
    out.update(ego=ego)
    return out, made


def _pass_point(path, station):
    """Like _along, extending the route at either end for signed travel or a closing car behind us."""
    length = (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(dim=1, keepdim=True)
    within = torch.minimum(station.clamp_min(0), (length - 1e-4).clamp_min(0))
    point, direction = _along(path, within)
    return point + (station - within)[..., None] * direction, direction


def add_passes(inputs, future, share, occupied=0.3, crawling=0.3, *, beside_lane=None, stand_off=STAND_OFF,
               ease=0.0, available=None, outcomes=None):
    """Put a stopped or crawling obstacle ahead and pass it if the beside lane is clear.

    Steer out before reaching the obstacle and back after clearing it. Behind a van parked off centre, just give
    it room. If the beside lane is occupied, show a vehicle there and brake or follow as in add_obstacles.
    """
    count, device = len(future), future.device
    wanted = max(0, min(count, round(share * count)))
    if not wanted:
        return inputs, future
    offset, same_way, clear = _pass_lanes(inputs, future) if beside_lane is None else beside_lane
    draw = torch.rand(count, device=device)
    blocked = ~clear | (torch.rand(count, device=device) < occupied)
    eligible = (offset != 0) & (blocked | same_way | (torch.rand(count, device=device) < 0.5))
    kind = torch.rand(count, device=device)
    van, cones = (kind >= 0.6) & (kind < 0.8), kind >= 0.8
    slots = torch.arange(scene.AGENTS, device=device)
    free = (~inputs["agent_mask"] & (slots < scene.AGENTS - 1)
            & (~cones[:, None] | (slots < scene.AGENTS - 3)))
    beside_slot = torch.where(free, slots, -1).amax(dim=1)
    eligible = eligible & (~blocked | (beside_slot >= 0))
    if available is not None:
        eligible = eligible & available
    selected = draw.masked_fill(~eligible, -1.0).topk(wanted).indices
    chosen = torch.zeros_like(eligible).scatter_(0, selected, True) & eligible
    chosen = _claim_rows(chosen, available)
    passing, waiting = chosen & ~blocked, chosen & blocked
    if outcomes is not None:
        outcomes["pass"], outcomes["wait"] = passing, waiting

    distance = 8.0 + 20.0 * torch.rand(count, device=device)       # the pass is over within PASS_STRETCH
    cone_long, cone_wide = (CONE_BOX[0] + (CONE_BOX[1] - CONE_BOX[0]) * torch.rand(count, device=device) for _ in range(2))
    length = torch.where(cones, cone_long, torch.where(van, 5.5, 4.6))
    width = torch.where(cones, cone_wide, torch.where(van, 2.1, 2.0))
    side = offset.sign()
    park = torch.where(van, 1.0 + 0.5 * torch.rand(count, device=device), 0.0)
    moving = ~cones & (torch.rand(count, device=device) < crawling)
    pace = torch.where(moving, 0.5 + 2.5 * torch.rand(count, device=device), 0.0)
    route = inputs["route"].float()
    path = torch.cat([torch.zeros_like(route[:, :1]), route], dim=1)
    ego = inputs["ego"].float()
    speed = ego[:, 0]
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()

    def place(active, slot, station, lateral, course, speed, length, width, vehicle):
        point, direction = _pass_point(path, station[:, None])
        point, direction = point[:, 0], direction[:, 0]
        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        heading = direction * course[:, None]
        row = torch.zeros_like(agents[:, 0])
        row[:, :2], row[:, 2:4], row[:, 4:6] = point + lateral[:, None] * normal, heading, speed[:, None] * heading
        row[:, 6], row[:, 7], row[:, 8] = length, width, vehicle
        if isinstance(slot, torch.Tensor):
            slot = slot[active]
        agents[active, slot], mask[active, slot] = row[active], True

    forward = torch.ones_like(speed)
    # A row of three cones closes the lane from 1.0 to 1.7 m either side of its centre, running across it either
    # way: in town the row always ran from the right, 1.6 m out, and with the open lane on the right the planner,
    # shown only rows 1.2 m out that ran towards the open lane, drove at them.
    taper = (1.0 + 0.7 * torch.rand(count, device=device)) * torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    first_side = torch.where(cones, -taper, -side * park)
    place(chosen, -1, distance, first_side, forward, pace, length, width, (~cones).float())
    for slot, further, lateral in ((-2, 2.5, 0.0), (-3, 5.0, 1.0)):
        place(chosen & cones, slot, distance + further, lateral * taper, forward, pace, cone_long, cone_wide, 0.0)
    beside_at = torch.where(same_way, -25.0 + 37.0 * torch.rand(count, device=device),
                           15.0 + 45.0 * torch.rand(count, device=device))
    beside_pace = torch.where(same_way, speed.clamp_min(4.0) + 4.0 * torch.rand(count, device=device),
                             6.0 + 6.0 * torch.rand(count, device=device))
    place(waiting, beside_slot, beside_at, offset, torch.where(same_way, forward, -forward), beside_pace, 4.6, 2.0, 1.0)

    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    steps = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1)
    limit = _obstacle_limit(distance, length / 2, pace, stand_off, seconds)
    held, _ = _along(logged, _ease_to(steps.cumsum(dim=1), speed, limit, ease))

    posted = torch.where(ego[:, 2] > 0, ego[:, 1].clamp_min(0), float("inf"))
    start = torch.minimum(speed, posted)
    cruise = torch.minimum(torch.maximum(speed, (pace + 3.0).clamp_min(5.0)), posted)
    accelerating = torch.minimum(seconds, ((cruise - start) / PULL_AWAY)[:, None])
    pull = (start[:, None] * accelerating + 0.5 * PULL_AWAY * accelerating.square()
            + cruise[:, None] * (seconds - accelerating))
    travel = torch.maximum(torch.minimum(steps, posted[:, None] * scene.FUTURE_DT).cumsum(dim=1), pull)
    relative = travel - pace[:, None] * seconds
    # For a close obstacle, begin steering at the ego rather than assuming a shift already happened behind it.
    entry = distance - length / 2 - EGO_FRONT - 1.0
    entry_start = (entry - entry.clamp(4.5, 14.0)).clamp_min(0)
    into = ((relative - entry_start[:, None]) / (entry - entry_start)[:, None]).clamp(0.0, 1.0)
    exit_start = distance + length / 2 + 5.0 * cones + EGO_FRONT + 4.0
    away = (1.0 - (relative - exit_start[:, None]) / 14.0).clamp(0.0, 1.0)
    width_needed = (EGO_HALF_WIDTH + width / 2 + PASS_ROOM - park).clamp_min(1.8)
    shift = torch.where(van, side * width_needed, offset)[:, None] * into.square() * (3.0 - 2.0 * into)
    shift = shift * away.square() * (3.0 - 2.0 * away)
    point, direction = _pass_point(path, travel)
    moved = point + shift[..., None] * torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
    target = torch.where(waiting[:, None, None], held, future)
    # The detector places a vehicle up to half a metre off. The target is made for where the obstacle really
    # is, and the list then shows it that much to one side, so the room left does not hang on an exact reading.
    off = (torch.rand(count, device=device) - 0.5) * 2 * PASS_MISREAD
    seen = (passing | waiting) & ~cones
    agents[seen, -1, 1] = (agents[seen, -1, 1].float() + off[seen]).to(agents.dtype)
    return dict(inputs, agents=agents, agent_mask=mask), torch.where(passing[:, None, None], moved, target).to(future.dtype)


def add_margins(inputs, future, share, *, available=None):
    """Counterfactual training samples: small objects at the edge of the lane, and a target that gives them room.

    Recorded and simulated drivers hold the lane centre past cones and boards however close those stand. For a
    share of samples that follow the route, two cone-sized boxes are placed 1.5 to 2.1 m to one side of the
    route, 8 to 38 m ahead, and the target is moved sideways, by up to MOST_SHIFT and only as far as leaves ROOM
    beside the car, easing in and out over 8 m. This part of the target is designed, not recorded.
    """
    count, device = future.shape[0], future.device
    route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1)
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    chosen = ((torch.rand(count, device=device) < share) & (travelled[:, -1] >= 5.0)
              & (_on_route(future, inputs["route"]).max(dim=1).values < 1.0))
    chosen = _claim_rows(chosen, available)
    distance = 8.0 + 30.0 * torch.rand(count, device=device)
    side = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    beside = 1.5 + 0.6 * torch.rand(count, device=device)
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    for slot, further in ((-2, 0.0), (-3, 5.0)):
        point, direction = _along(route, distance + further)
        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        row = torch.zeros(count, scene.AGENT_FEATURES, device=device)
        row[:, 0:2] = point + (side * beside)[:, None] * normal
        row[:, 2:4] = direction
        row[:, 6:8] = 0.5                                             # a cone or a board: a box with no kind
        agents[chosen, slot] = row[chosen].to(agents.dtype)
        mask[chosen, slot] = True
    shift = (EGO_HALF_WIDTH + 0.25 + ROOM - beside).clamp(0.0, MOST_SHIFT)     # 0.25: half of the 0.5 m box
    outside = torch.maximum(distance[:, None] - 3.0 - travelled, travelled - (distance[:, None] + 8.0)).clamp_min(0.0)
    ease = (1.0 - outside / 8.0).clamp(0.0, 1.0)
    ease = ease * ease * (3.0 - 2.0 * ease)
    _, heading = _along(route, travelled)
    away = -side[:, None, None] * torch.stack([-heading[..., 1], heading[..., 0]], dim=-1)
    moved = future + (shift[:, None] * ease)[..., None] * away
    return dict(inputs, agents=agents, agent_mask=mask), torch.where(chosen[:, None, None], moved.to(future.dtype), future)


CLEAR_OF_CROSSER = 2.0     # m to leave between the car's nose and the side of a vehicle crossing ahead
CLEAR_OF_WALKER = 4.0      # the same for a pedestrian crossing ahead
NOSE_TO_LINE = 1.0         # m to leave between the car's nose and the stop point of a red light


RED_AT_NOSE = (1.5, 7.0)        # m ahead of the car's centre: a stop point it has rolled up to


def add_red_lights(inputs, future, share, harmless=0.5, nose_to_line=None, *, available=None, yellow=0.0):
    """Counterfactual training samples: a red light on the route where the recording has none.

    Recorded stops at a light mostly end behind other cars, and maps differ in where they put the stop point, so
    the planner does not learn where to stop on its own. For a share of the samples where the driver keeps
    going, has no red or yellow light on its route already and could stop in time at 3 m/s2 or less, a red stop
    point is put on the route 3 to 40 m ahead, and the target slows steadily to stand with the nose NOSE_TO_LINE
    short of it, never ahead of the recorded path. A car that is slow or far off keeps the recorded pace up to the
    point and brakes at 1 m/s2 into it, so pulling away towards a red light ends at the line and not before it. For a further `harmless` times as many the point is green, or
    red but well off the route, and the target is left alone. The targets here are designed, not recorded.

    yellow: share of the made-up red lights shown yellow instead, where the stop takes 2.5 m/s2 or less: a yellow
    the car can stop for comfortably means stop. (In town it ran a light that turned red in front of it from a
    yellow 40 m ahead.)
    """
    count, device = future.shape[0], future.device
    route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1)
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    controls, mask = inputs["controls"].clone(), inputs["control_mask"].clone()
    stopping = (mask & (controls[..., 2] + controls[..., 3] > 0) & (controls[..., 6] > 0)).any(dim=1)
    speed = inputs["ego"][:, 0].float()
    distance = 3.0 + 37.0 * torch.rand(count, device=device)
    # A car that stands or creeps and is about to pull away is shown the point right at its nose half the time
    # (RED_AT_NOSE m ahead of its centre), and three times as often as others: in town it stood at a red light
    # for ten seconds with the point 3.4 m ahead and then drove off, which one row in several thousand had shown.
    waiting = speed < 2.0
    at_nose = waiting & (torch.rand(count, device=device) < 0.5)
    distance = torch.where(at_nose, RED_AT_NOSE[0] + (RED_AT_NOSE[1] - RED_AT_NOSE[0]) * torch.rand(count, device=device), distance)
    # A point nearer than the gap to leave is one the car has already rolled up to: it stays where it is.
    limit = (distance - EGO_FRONT - (NOSE_TO_LINE if nose_to_line is None else nose_to_line)).clamp_min(0.0)
    draw = torch.rand(count, device=device)
    draw = torch.where(waiting, draw / 3.0, draw)
    usable = ((travelled[:, -1] >= 6.0) & ~stopping & ~mask[:, -1]
              & (speed ** 2 / (2.0 * limit.clamp_min(0.25)) <= 3.0))
    # A car waiting at the line of a right turn is left as recorded: it may turn on red once it has slowed or
    # stopped, as the recorded drivers do, and holding it there would teach that out of it.
    here, there = _along(route, distance)[1], _along(route, distance + 25.0)[1]
    right_turn = here[:, 0] * there[:, 1] - here[:, 1] * there[:, 0] < -math.sin(math.radians(40.0))
    usable = usable & ~(at_nose & right_turn)
    touched = _claim_rows((draw < share * (1.0 + harmless)) & usable, available)
    red = (draw < share) & touched
    green = touched & ~red & (torch.rand(count, device=device) < 0.5)
    aside = touched & ~red & ~green
    point, direction = _along(route, distance)
    normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
    side = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0) * (8.0 + 12.0 * torch.rand(count, device=device))
    row = torch.zeros(count, scene.CONTROL_FEATURES, device=device)
    row[:, 0:2] = point + torch.where(aside, side, torch.zeros_like(side))[:, None] * normal
    amber = red & (torch.rand(count, device=device) < yellow) & (speed ** 2 / (2.0 * limit.clamp_min(0.25)) <= 2.5)
    row[:, 2] = ((red & ~amber) | aside).float()
    row[:, 3] = amber.float()
    row[:, 4] = green.float()
    row[:, 6] = (~aside).float()
    controls[touched, -1] = row[touched].to(controls.dtype)
    mask[touched, -1] = True
    held, _ = _along(logged, _ease_to(travelled, speed, limit, 1.0))
    return (dict(inputs, controls=controls, control_mask=mask),
            torch.where(red[:, None, None], held.to(future.dtype), future))


def add_crossers(inputs, future, share, harmless=0.5, turning=0.0, ease=0.0, line=0.0, nose_to_line=None,
                 linger=0.0, *, available=None):
    """Counterfactual training samples: a vehicle driving across the path the car is about to take.

    Recorded drivers rarely meet one at speed, and a planner that has not learnt to give way turns across
    oncoming traffic. For a share of the samples where the driver keeps moving, a vehicle is put on a straight
    course that crosses the recorded path 40 to 150 degrees to it (three in ten are pedestrians, 70 to 110
    degrees), reaching the crossing point within two seconds of the car. The target holds short of that vehicle's track until a second after it has passed, then pulls
    away along the recorded path. For a further `harmless` times as many samples the vehicle has already gone
    by, or stands waiting at the side, and the target is left alone. The targets here are designed, not recorded.

    line: share of the left turns meeting oncoming traffic that also get a green light's stop point on the route,
    6 to 16 m before the oncoming lane. There the car waits at that point, not out in the junction: on green it
    may enter and wait, but behind the line is never wrong and the light cannot change on it there.
    """
    count, device = future.shape[0], future.device
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    draw = torch.rand(count, device=device)
    # Any car that is about to cover some ground, a crawling or standing one included: the last metres before
    # someone crossing are where a planner shown only cars at speed keeps creeping forward.
    usable = travelled[:, -1] >= 4.0
    conflict = (draw < share) & usable
    touched = (draw < share * (1.0 + harmless)) & usable
    rows = torch.arange(count, device=device)
    step = torch.randint(3, scene.FUTURE_STEPS, (count,), device=device)             # the car is there in 2 to 4 s
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    arrival, station, point = seconds[step], travelled[rows, step], future[rows, step]
    along = torch.nn.functional.normalize(future[rows, step] - logged[rows, step], dim=-1)
    walker = torch.rand(count, device=device) < 0.3                  # a pedestrian stepping across, the rest vehicles
    angle = torch.deg2rad(torch.where(walker, 70.0 + 40.0 * torch.rand(count, device=device),
                                      40.0 + 110.0 * torch.rand(count, device=device)))
    angle = angle * torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    course = torch.stack([along[:, 0] * torch.cos(angle) - along[:, 1] * torch.sin(angle),
                          along[:, 0] * torch.sin(angle) + along[:, 1] * torch.cos(angle)], dim=-1)
    # Where the path has swung left by then, the car is turning across the lane it now faces: most of those get
    # a vehicle coming straight at it down that lane, the commonest reason to give way and the hardest to learn,
    # because oncoming traffic is nearly always something to ignore.
    swung = torch.atan2(along[:, 1], along[:, 0])
    oncoming = ~walker & (swung > math.radians(20.0)) & (torch.rand(count, device=device) < 0.7)
    if turning > 0:
        # Left turns are a few in a hundred of the samples, so the draw above reaches very few of them. A set share
        # of the left turns meet oncoming traffic whatever that draw said: two in three have to give way, and the
        # rest see it already gone by or standing short, so that turning left does not itself come to mean waiting.
        more = usable & (swung > math.radians(20.0)) & (torch.rand(count, device=device) < turning)
        gives = torch.rand(count, device=device) < 2.0 / 3.0
        conflict, touched = torch.where(more, gives, conflict), touched | more
        walker, oncoming = walker & ~more, oncoming | more
    facing = math.pi + torch.deg2rad(16.0 * torch.rand(count, device=device) - 8.0)
    course = torch.where(oncoming[:, None], torch.stack([torch.cos(facing), torch.sin(facing)], dim=-1), course)
    angle = torch.where(oncoming, facing - swung, angle)                  # its course against the path there
    pace = torch.where(walker, 0.8 + 1.2 * torch.rand(count, device=device), 4.0 + 8.0 * torch.rand(count, device=device))
    passes = arrival + 4.0 * torch.rand(count, device=device) - 2.0                   # when it reaches the crossing
    # A pedestrian may get there up to four seconds before the car and, a share `linger` of them, stays in the road for two
    # to four seconds: one who steps out and stops cannot be told from one who walks on, so the car must come up
    # able to stop. A planner shown only walkers who keep walking brakes once someone is standing in its lane.
    # (With `linger` 0 pedestrians keep the two-second window and walk on, as in the runs up to v10h.)
    lingers = torch.zeros(count, device=device)
    if linger > 0:
        passes = torch.where(walker, (arrival + 6.0 * torch.rand(count, device=device) - 4.0).clamp_min(0.3), passes)
        lingers = torch.where(walker & (torch.rand(count, device=device) < linger),
                              2.0 + 2.0 * torch.rand(count, device=device), lingers)
    gone = torch.rand(count, device=device) < 0.5
    passes = torch.where(conflict, passes, torch.where(gone, -1.0 - 2.0 * torch.rand(count, device=device), passes))
    waiting = touched & ~conflict & ~gone                                            # stands 6 to 10 m short of it
    pace = torch.where(waiting, torch.zeros_like(pace), pace)
    back = torch.where(waiting, 6.0 + 4.0 * torch.rand(count, device=device), pace * passes)
    # Half the pedestrians who stand are on the far side, already across: someone standing clear of the road on
    # either side is no reason to wait, and a planner never shown one sat behind one for good.
    across = waiting & walker & (torch.rand(count, device=device) < 0.5)
    back = torch.where(across, -(3.0 + 5.0 * torch.rand(count, device=device)), back)
    row = torch.zeros(count, scene.AGENT_FEATURES, device=device)
    row[:, 0:2] = point - back[:, None] * course
    row[:, 2:4] = course
    row[:, 4:6] = pace[:, None] * course
    row[:, 6] = torch.where(walker, 0.8, 4.6)
    row[:, 7] = torch.where(walker, 0.8, 2.0)
    row[rows, torch.where(walker, 9, 8)] = 1.0
    touched = _claim_rows(touched, available)
    conflict = conflict & touched
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    agents[touched, -4] = row[touched].to(agents.dtype)
    mask[touched, -4] = True
    room = torch.where(walker, 0.4 + CLEAR_OF_WALKER, EGO_HALF_WIDTH + CLEAR_OF_CROSSER)
    short = (station - (EGO_FRONT + room) / torch.sin(angle).abs().clamp_min(0.34)).clamp_min(0.0)
    after = (seconds[None] - (passes + lingers + 1.0)[:, None]).clamp_min(0.0)
    out = dict(inputs, agents=agents, agent_mask=mask)
    if line > 0 and "controls" in inputs:
        route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1)
        controls, shown = inputs["controls"].clone(), inputs["control_mask"].clone()
        ahead = station - (6.0 + 10.0 * torch.rand(count, device=device))       # the stop point, along the path
        at_line = oncoming & touched & (torch.rand(count, device=device) < line) & (ahead >= 3.0) & ~shown[:, -2]
        point, _ = _along(route, ahead)
        light = torch.zeros(count, scene.CONTROL_FEATURES, device=device)
        light[:, 0:2], light[:, 4], light[:, 6] = point, 1.0, 1.0                # green, on the route
        controls[at_line, -2] = light[at_line].to(controls.dtype)
        shown[at_line, -2] = True
        behind = (ahead - EGO_FRONT - (NOSE_TO_LINE if nose_to_line is None else nose_to_line)).clamp_min(0.0)
        short = torch.where(at_line, torch.minimum(short, behind), short)
        out.update(controls=controls, control_mask=shown)
    held, _ = _along(logged, _ease_to(travelled, inputs["ego"][:, 0].float(), short[:, None] + 0.5 * PULL_AWAY * after ** 2, ease))
    return out, torch.where(conflict[:, None, None], held.to(future.dtype), future)


PULL_AWAY = 1.8        # m/s2: how briskly a stalled copy is shown getting back up to the recorded pace


def add_left_waits(inputs, future, share, harmless=0.5, ease=2.0, line=0.7, nose_to_line=None, line_any=False,
                   setting_off=0.0, caution=0.0, *, available=None):
    """Counterfactual training samples: oncoming traffic while the left turn is still ahead of the car.

    add_crossers puts a vehicle across the next four seconds of driving, so a planner learns to give way only once
    it is already turning, in the junction, and has to brake hard there. Here the route turns left 9 to 45 m ahead,
    further than the recorded path may reach, and a vehicle comes the other way to be at that corner from two
    seconds before the car would be to three seconds after. The target slows early and waits before the junction:
    at the stop point of a green light put on the route 6 to 16 m before the corner (a share `line` of them), or
    else a car's length short of the corner, until a second after the vehicle has gone by. For a further
    `harmless` times as many the vehicle has already gone by, stands waiting, or is far enough off to turn in
    front of, and the target is left alone. The targets here are designed, not recorded.
    """
    count, device = future.shape[0], future.device
    rows = torch.arange(count, device=device)
    route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1).float()
    steps = route[:, 1:] - route[:, :-1]
    swung = torch.atan2(steps[..., 1], steps[..., 0]) > math.radians(30.0)
    first = swung.float().argmax(dim=1)
    corner = scene.ROUTE_SPACING * first.float()                    # how far along the route the turn is
    speed = inputs["ego"][:, 0].float()
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    usable = swung.any(dim=1) & (corner >= 9.0) & (corner <= 45.0) & (travelled[:, -1] >= 4.0) & ~inputs["agent_mask"][:, -5]
    draw = torch.rand(count, device=device)
    conflict = (draw < share) & usable
    touched = (draw < share * (1.0 + harmless)) & usable
    arrives = corner / speed.clamp_min(2.0)
    pace = 4.0 + 8.0 * torch.rand(count, device=device)
    passes = arrives + 5.0 * torch.rand(count, device=device) - 2.0
    # Where a stop point is shown the car waits behind it for any vehicle still on its way to the corner, however
    # soon it will be gone: rolling over the line to arrive just after it is fine driving but is entering a
    # junction that is not yet clear.
    ahead = corner - (6.0 + 10.0 * torch.rand(count, device=device))
    behind = (ahead - EGO_FRONT - (NOSE_TO_LINE if nose_to_line is None else nose_to_line)).clamp_min(0.0)
    lined = ((torch.rand(count, device=device) < line) & (ahead >= 3.0) & ~inputs["control_mask"][:, -2]
             & (speed ** 2 / (2.0 * behind.clamp_min(0.25)) <= 3.0))
    if line_any:                      # tried in v10i and v10k: the car then rolled over the line; kept for the record
        passes = torch.where(lined, 0.3 + torch.rand(count, device=device) * (arrives + 2.7), passes)
    kind = torch.randint(0, 3, (count,), device=device)                             # of the harmless ones
    passes = torch.where(conflict, passes, torch.where(kind == 0, -1.0 - 2.0 * torch.rand(count, device=device),
                                                       arrives + 7.0 + 3.0 * torch.rand(count, device=device)))
    waiting = touched & ~conflict & (kind == 1)                                      # stands 6 to 10 m short of it
    pace = torch.where(waiting, torch.zeros_like(pace), pace)
    back = torch.where(waiting, 6.0 + 4.0 * torch.rand(count, device=device), pace * passes)
    if caution > 0:                       # or anywhere up to 45 m short of it, as a car held at the far side is
        back = torch.where(waiting, 6.0 + 39.0 * torch.rand(count, device=device), back)
    # A share `setting_off` of the vehicles to wait for are only just moving off, 15 to 50 m from the corner, and gather
    # speed: at its speed now such a car looks far too slow to matter, and it is the one met at a junction.
    slow = 0.5 + 3.0 * torch.rand(count, device=device)
    gain = 1.5 + torch.rand(count, device=device)
    off = 15.0 + 35.0 * torch.rand(count, device=device)
    there = (-slow + (slow ** 2 + 2.0 * gain * off).sqrt()) / gain                   # when it reaches the corner
    moving_off = (conflict & (torch.rand(count, device=device) < setting_off) & (there <= arrives + 3.0)
                  & (lined | (there >= arrives - 2.0)))
    pace, passes, back = (torch.where(moving_off, slow, pace), torch.where(moving_off, there, passes),
                          torch.where(moving_off, off, back))
    touched = touched & (back.abs() <= scene.AGENT_RANGE - corner - 5.0)             # only where it can be seen
    conflict = conflict & touched
    facing = math.pi + torch.deg2rad(16.0 * torch.rand(count, device=device) - 8.0)
    course = torch.stack([torch.cos(facing), torch.sin(facing)], dim=-1)
    hold = (corner - EGO_FRONT - EGO_HALF_WIDTH - CLEAR_OF_CROSSER - 2.0).clamp_min(0.0)
    controls, shown = inputs["controls"].clone(), inputs["control_mask"].clone()
    # A stop point the car could no longer stop behind at 3 m/s2 is not put there (see `lined`); nor is a vehicle
    # it could no longer wait for before the junction, which would only teach it to drive on regardless.
    at_line = touched & lined
    hold = torch.where(at_line, torch.minimum(hold, behind), hold)
    late = conflict & (speed ** 2 / (2.0 * hold.clamp_min(0.25)) > 3.0)
    touched = _claim_rows(touched & ~late, available)
    conflict, at_line = conflict & touched, at_line & touched
    car = torch.zeros(count, scene.AGENT_FEATURES, device=device)
    car[:, 0:2] = route[rows, first] - back[:, None] * course
    car[:, 2:4], car[:, 4:6] = course, pace[:, None] * course
    car[:, 6], car[:, 7], car[:, 8] = 4.6, 2.0, 1.0
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    agents[touched, -5] = car[touched].to(agents.dtype)
    mask[touched, -5] = True
    point, _ = _along(route, ahead)
    light = torch.zeros(count, scene.CONTROL_FEATURES, device=device)
    light[:, 0:2], light[:, 4], light[:, 6] = point, 1.0, 1.0
    controls[at_line, -2] = light[at_line].to(controls.dtype)
    shown[at_line, -2] = True
    out = dict(inputs, agents=agents, agent_mask=mask, controls=controls, control_mask=shown)
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    after = (seconds[None] - (passes[:, None] + 1.0)).clamp_min(0.0)
    held, _ = _along(logged, _ease_to(travelled, speed, hold[:, None] + 0.5 * PULL_AWAY * after ** 2, ease))
    target = torch.where(conflict[:, None, None], held.to(future.dtype), future)
    if caution > 0:
        # A car standing at the far side may set off as this one arrives, and nothing shows which it will do.
        # The target for one that stands is to come up to the waiting point at `caution` m/s at most and carry
        # on: slow enough to stop gently if it does move, without stopping for a car that stays.
        full = torch.cat([torch.zeros_like(travelled[:, :1]), travelled], dim=1)
        pace_logged = (full[:, 1:] - full[:, :-1]) / scene.FUTURE_DT
        gone, steps, parts = torch.zeros_like(speed), [], 5
        for k in range(travelled.shape[1]):
            for _ in range(parts):
                cap = (caution ** 2 + 2.0 * ease * (hold - gone).clamp_min(0.0)
                       + 2.0 * PULL_AWAY * (gone - hold).clamp_min(0.0)).sqrt()
                gone = gone + torch.minimum(pace_logged[:, k], cap) * (scene.FUTURE_DT / parts)
            steps.append(gone)
        wary, _ = _along(logged, torch.minimum(torch.stack(steps, dim=1), travelled))
        able = waiting & touched & (speed ** 2 - caution ** 2 <= 2.0 * 3.0 * hold.clamp_min(0.25))
        target = torch.where(able[:, None, None], wary.to(future.dtype), target)
    return out, target



def limit_view(inputs, share, behind=100.0, ahead=100.0, aside=52.0):
    """For a share of the samples, hide the road users outside the box the sensors cover round the car.

    The recorded lists reach 100 m all round (and the simulator's 80 m), further than the detector sees to the
    side, and a planner trained only on full lists came to lean on pedestrians 55 to 90 m off to the side: when
    they dropped out of the sensor list it pulled away at half the pace. Shown both, it has to drive the same.
    """
    agents = inputs["agents"]
    x, y = agents[..., 0], agents[..., 1]
    outside = (x < -behind) | (x > ahead) | (y.abs() > aside)
    chosen = torch.rand(len(x), device=x.device) < share
    mask = inputs["agent_mask"] & ~(outside & chosen[:, None])
    return dict(inputs, agents=agents * mask[..., None], agent_mask=mask)


def add_stalls(inputs, future, share, allowed, bystanders=0.0, *, available=None):
    """Counterfactual training samples: the car at rest in a scene the recorded driver drove straight through.

    Recorded cars at rest mostly stay at rest, so a planner that ever stops for no reason never learns to leave.
    For a share of the samples where the driver keeps going (and `allowed`: no road user is heading onto the
    route) the ego speed is set to zero and the target follows the recorded path, pulling away at PULL_AWAY and
    never getting ahead of where the driver was. This part of the target is designed, not recorded.

    bystanders: share of those that also get a pedestrian standing still 3 to 8 m to one side of the path, up to
    14 m ahead. Having stopped for someone crossing, the planner in about half the training runs then sat for
    good beside them once they stood on the far pavement; nothing it was shown had the car at rest, someone
    standing clear of the road, and the answer "go".
    """
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    chosen = ((torch.rand(len(future), device=future.device) < share) & allowed
              & (inputs["ego"][:, 0] >= 2.0) & (travelled[:, -1] >= 6.0))
    chosen = _claim_rows(chosen, available)
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=future.device)
    held, _ = _along(logged, torch.minimum(travelled, 0.5 * PULL_AWAY * seconds ** 2))
    ego = inputs["ego"].clone()
    ego[chosen, 0] = 0.0
    out = dict(inputs, ego=ego)
    if bystanders > 0:
        count, device = len(future), future.device
        beside = chosen & (torch.rand(count, device=device) < bystanders) & ~inputs["agent_mask"][:, -6]
        point, direction = _along(logged, 14.0 * torch.rand(count, device=device))
        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        side = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0) * (3.0 + 5.0 * torch.rand(count, device=device))
        facing = 2.0 * math.pi * torch.rand(count, device=device)
        person = torch.zeros(count, scene.AGENT_FEATURES, device=device)
        person[:, 0:2] = point + side[:, None] * normal
        person[:, 2], person[:, 3] = torch.cos(facing), torch.sin(facing)
        person[:, 6], person[:, 7], person[:, 9] = 0.8, 0.8, 1.0
        agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
        agents[beside, -6] = person[beside].to(agents.dtype)
        mask[beside, -6] = True
        out.update(agents=agents, agent_mask=mask)
    return out, torch.where(chosen[:, None, None], held.to(future.dtype), future)


def add_limits(inputs, future, share, *, available=None):
    """Counterfactual training samples: a posted limit below what the recorded driver is doing.

    Recorded drivers sit at or above the limit, and limits under 40 km/h are rare in the recordings, so in a
    30 km/h town the planner drove at 40 to 45. For a share of the samples with the car
    moving, a limit is shown, below its speed for half of them, and the target keeps its path but never goes
    faster than that limit, easing down to it at 1.2 m/s2 when the car is above it. A target already slower (for
    a light, a car ahead) is left as it is. This part of the target is designed, not recorded.
    """
    count, device = len(future), future.device
    logged = torch.cat([torch.zeros_like(future[:, :1]), future], dim=1)
    travelled = (logged[:, 1:] - logged[:, :-1]).norm(dim=-1).cumsum(dim=1)
    speed = inputs["ego"][:, 0].float()
    chosen = (torch.rand(count, device=device) < share) & (speed >= 2.0) & (travelled[:, -1] >= 6.0)
    chosen = _claim_rows(chosen, available)
    # Half the limits shown are below the car's speed (0.45 to 0.95 of it) and half above (1 to 1.6 of it), never
    # under 15 km/h. Drawn between 20 and 50 km/h whatever the speed, few were below it: most recorded rows are
    # slower than that, so the limit almost never changed a target and was not learnt.
    binding = torch.rand(count, device=device) < 0.5
    cap = speed * torch.where(binding, 0.45 + 0.5 * torch.rand(count, device=device), 1.0 + 0.6 * torch.rand(count, device=device))
    cap = cap.clamp_min(15.0 / 3.6)
    seconds = scene.FUTURE_DT * torch.arange(1, scene.FUTURE_STEPS + 1, device=device)
    # distance covered when slowing from the current speed to the limit at 1.2 m/s2 and then holding it
    slowing = ((speed - cap).clamp_min(0.0) / 1.2)[:, None]
    during = torch.minimum(seconds[None], slowing)
    allowed = speed[:, None] * during - 0.6 * during ** 2 + cap[:, None] * (seconds[None] - during)
    allowed = torch.where((speed <= cap)[:, None], cap[:, None] * seconds[None], allowed)
    held, _ = _along(logged, torch.minimum(travelled, allowed))
    ego = inputs["ego"].clone()
    ego[chosen, 1], ego[chosen, 2] = cap[chosen].to(ego.dtype), 1.0
    return dict(inputs, ego=ego), torch.where(chosen[:, None, None], held.to(future.dtype), future)


def add_company(inputs, future, share):
    """Counterfactual context: traffic that stands or rolls behind the car, beside it and along the kerb.

    In recorded driving a car at rest among cars at rest nearly always stays at rest, so the planner took the
    cars queued behind it, the ones in the next lane and the parked ones for reasons to stand, and would not set
    off at a green light with a queue behind it. For a share of samples up to six road users are added in places
    that cannot matter to what the car should do, and the target is left exactly as it was: one or two followers
    close behind in its own lane (standing if it stands, at its speed if it moves), one in each next lane from 12 m
    behind to 6 m ahead (standing, or rolling when the car stands), and up to two parked along either side of the
    route 2.6 to 3.8 m off its line. Only empty places in the list are used, so no recorded road user is lost.
    """
    count, device = len(future), future.device
    chosen = torch.rand(count, device=device) < share
    speed = inputs["ego"][:, 0].float()
    route = torch.cat([torch.zeros_like(inputs["route"][:, :1]), inputs["route"]], dim=1).float()
    agents, mask = inputs["agents"].clone(), inputs["agent_mask"].clone()
    rand = lambda: torch.rand(count, device=device)
    ones, zeros = torch.ones(count, device=device), torch.zeros(count, device=device)

    def place(slot, wanted, x, y, cos, sin, pace, length, width, kind):
        ok = chosen & wanted & ~mask[:, slot]
        row = torch.zeros(count, scene.AGENT_FEATURES, device=device)
        row[:, 0], row[:, 1], row[:, 2], row[:, 3] = x, y, cos, sin
        row[:, 4], row[:, 5], row[:, 6], row[:, 7] = pace * cos, pace * sin, length, width
        row[torch.arange(count, device=device), kind] = 1.0
        agents[ok, slot] = row[ok].to(agents.dtype)
        mask[ok, slot] = True

    car = torch.full((count,), 8, device=device)
    bike = rand() < 0.2
    # followers in the car's own lane
    back = -(5.3 + 3.0 * rand())
    place(-7, ones.bool(), back, 0.4 * (rand() - 0.5), ones, zeros, speed, torch.where(bike, 1.8, 4.6),
          torch.where(bike, 0.6, 2.0), torch.where(bike, 10, 8))
    place(-8, rand() < 0.5, back - 5.6 - 2.0 * rand(), 0.4 * (rand() - 0.5), ones, zeros, speed, 4.6 * ones, 2.0 * ones, car)
    # one in each next lane, alongside or a little behind
    for slot, side in ((-9, 1.0), (-10, -1.0)):
        rolling = torch.where(speed < 0.5, torch.where(rand() < 0.3, 1.0 + 7.0 * rand(), zeros), speed * (0.8 + 0.4 * rand()))
        place(slot, rand() < 0.5, -12.0 + 18.0 * rand(), side * (3.5 + 0.6 * (rand() - 0.5)), ones, zeros, rolling,
              4.6 * ones, 2.0 * ones, car)
    # parked along the kerb, either side of the route ahead
    for slot in (-11, -12):
        point, direction = _along(route, 4.0 + 40.0 * rand())
        side = torch.where(rand() < 0.5, -1.0, 1.0) * (2.6 + 1.2 * rand())
        at = point + side[:, None] * torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        place(slot, rand() < 0.6, at[:, 0], at[:, 1], direction[:, 0], direction[:, 1], zeros, (4.2 + 1.2 * rand()),
              (1.8 + 0.3 * rand()), car)
    return dict(inputs, agents=agents, agent_mask=mask), future


@torch.no_grad()
def predict(model, data, drop=(), batch=4096, amp=False):
    """Top-scored path and all candidate paths for every sample. `drop` hides whole input groups."""
    top, every = [], []
    device = data["ego"].device
    for start in range(0, len(data["ego"]), batch):
        inputs = inputs_at(data, slice(start, start + batch))
        for name in drop:
            if name == "route":
                inputs["route"] = torch.zeros_like(inputs["route"])
            else:
                inputs[MASKS[name]] = torch.zeros_like(inputs[MASKS[name]])
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            paths, logits = model(**inputs)
        paths = paths.float()
        top.append(paths[torch.arange(len(paths), device=device), logits.argmax(dim=1)])
        every.append(paths)
    return torch.cat(top), torch.cat(every)


def constant_speed_along_route(ego, route):
    """Baseline: keep the current speed and follow the route."""
    path = np.concatenate([np.zeros((len(route), 1, 2), np.float32), route.astype(np.float32)], axis=1)
    station = np.concatenate([np.zeros((len(route), 1), np.float32),
                              np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=-1), axis=1)], axis=1)
    travel = ego[:, :1].astype(np.float32) * scene.FUTURE_DT * np.arange(1, scene.FUTURE_STEPS + 1, dtype=np.float32)
    out = np.empty((len(route), scene.FUTURE_STEPS, 2), np.float32)
    for i in range(len(route)):
        out[i, :, 0] = np.interp(travel[i], station[i], path[i, :, 0])
        out[i, :, 1] = np.interp(travel[i], station[i], path[i, :, 1])
    return out


def _ade(paths, future):
    return (paths - future).norm(dim=-1).mean(dim=-1)


def _on_route(points, route, chunk=8192):
    """Distance from each point (N, P, 2) to its sample's route polyline, which starts at the ego."""
    out = []
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk].float()
        path = torch.cat([torch.zeros_like(route[start:start + chunk, :1]), route[start:start + chunk]], dim=1).float()
        a, ab = path[:, None, :-1], path[:, None, 1:] - path[:, None, :-1]
        t = (((p[:, :, None] - a) * ab).sum(-1) / ab.pow(2).sum(-1).clamp_min(1e-6)).clamp(0, 1)
        out.append((p[:, :, None] - (a + t[..., None] * ab)).norm(dim=-1).min(dim=-1).values)
    return torch.cat(out)


def heading_onto_route(data):
    """Per sample: does a moving road user, carried on at its velocity for up to 4 s, come within 3 m of the route ahead?"""
    agents = data["agents"].float()
    moving = data["agent_mask"] & (agents[..., 4:6].norm(dim=-1) > 1.0)
    crossing = torch.zeros(len(agents), dtype=torch.bool, device=agents.device)
    for seconds in (1.0, 2.0, 3.0, 4.0):
        later = agents[..., :2] + seconds * agents[..., 4:6]
        crossing |= (moving & (later[..., 0] > 0.0) & (later.norm(dim=-1) < 40.0)
                     & (_on_route(later, data["route"]) < 3.0)).any(dim=1)
    return crossing


def situations(data, *, crossing=None, path_holds=False):
    """Label what the logged driver was doing, from the sample itself. Rare cases are scored and can be drawn more often."""
    future, speed = data["future"], data["ego"][:, 0].float()
    travel = future[:, -1].norm(dim=-1)
    held_travel = future.float().diff(dim=1).norm(dim=-1).sum(1) if path_holds else travel
    ending = (future[:, -1] - future[:, -2]).norm(dim=-1) / scene.FUTURE_DT
    agents, controls = data["agents"].float(), data["controls"].float()
    ahead = data["agent_mask"] & (agents[..., 0] > 1.0) & (agents[..., :2].norm(dim=-1) < 50.0)
    lead = (ahead & (_on_route(agents[..., :2], data["route"]) < 2.0)).any(dim=1)
    must_stop = (controls[..., 2] + controls[..., 3] + controls[..., 5]) > 0
    signal = (data["control_mask"] & must_stop & (controls[..., 6] > 0) & (controls[..., :2].norm(dim=-1) < 60.0)).any(dim=1)
    slowing = (speed > 3.0) & (ending < 0.5 * speed) & (speed - ending > 2.0)
    groups = {
        "launch": (speed < 0.5) & (travel > 3.0),          # standing, then pulls away
        "hold": (speed < 0.5) & (held_travel < 0.5),       # standing, stays put
        "brake": (speed > 4.0) & (ending < 1.0),           # moving, comes to a stop
        "yield": slowing & lead & ~signal,                 # slows hard behind a road user, no light or sign involved
        "signal": slowing & signal,                        # slows hard for a red or yellow light or a stop sign
    }
    # Standing still with nothing in the sample to explain it: no stop signal and no road user on the route.
    groups["hold_unexplained"] = groups["hold"] & ~signal & ~lead
    groups["cruise"] = ~(groups["launch"] | groups["hold"] | groups["brake"] | groups["yield"] | groups["signal"])
    groups["launch_clear"] = groups["launch"] & ~lead      # pulls away with nothing ahead on the route
    # Split those by whether a moving road user is heading onto the route: carried on at its present velocity
    # for up to 4 s, does it come within 3 m of the route ahead? If so the car is waiting for it. If not, nothing
    # in the sample says why the car stays (parked, waiting for a rider, a light the map did not tie to the
    # route), and such samples teach a car at rest to stay at rest.
    if crossing is None:
        crossing = heading_onto_route(data)
    groups["hold_waiting"] = groups["hold_unexplained"] & crossing
    # Giving way: slows hard, or stands, for a moving road user heading onto the route, with no light, sign or
    # car ahead to explain it. An unprotected turn across oncoming traffic and a pedestrian stepping out are here.
    groups["give_way"] = (slowing | groups["hold"]) & crossing & ~signal & ~lead
    groups["hold_idle"] = groups["hold_unexplained"] & ~crossing
    go = (data["control_mask"] & (controls[..., 4] > 0) & (controls[..., 6] > 0)
          & (controls[..., :2].norm(dim=-1) < 60.0)).any(dim=1) & ~signal
    groups["launch_green"] = groups["launch"] & go                  # pulls away on a green light
    groups["launch_unsignalled"] = groups["launch"] & ~go & ~signal  # pulls away with no light or sign on the route
    return groups, speed


def evaluate(model, data, amp=False, *, path_holds=False):
    future = data["future"]
    groups, speed = situations(data, path_holds=path_holds)

    def behaviour(top):
        moved = top[:, -1].norm(dim=-1)
        still = (top.diff(dim=1, prepend=torch.zeros_like(top[:, :1])).norm(dim=-1).sum(1) < .5
                 if path_holds else moved < 1.0)
        ending = (top[:, -1] - top[:, -2]).norm(dim=-1) / scene.FUTURE_DT
        slows = ending < 0.5 * speed + 1.0
        rates = {"launch": moved > 1.5, "launch_clear": moved > 1.5, "launch_green": moved > 1.5,
                 "launch_unsignalled": moved > 1.5, "hold": still, "hold_unexplained": still,
                 "hold_idle": still, "hold_waiting": still, "brake": ending < 2.0, "yield": slows,
                 "signal": slows, "give_way": slows}
        return {name + "_rate": float(rates[name][mask].float().mean()) if mask.any() else None
                for name, mask in groups.items() if name in rates}

    def summary(top):
        error = _ade(top, future)
        out = {"ade": float(error.mean()), "fde": float((top[:, -1] - future[:, -1]).norm(dim=-1).mean())}
        out.update({"ade_" + name: float(error[mask].mean()) if mask.any() else None for name, mask in groups.items()})
        out.update(behaviour(top))
        return out

    top, every = predict(model, data, amp=amp)
    result = {"samples": len(future), "groups": {name: int(mask.sum()) for name, mask in groups.items()},
              "model": summary(top)}
    result["model"]["min_ade"] = float(_ade(every, future[:, None]).min(dim=1).values.mean())
    for name in ("agents", "controls", "lanes", "route"):
        result["without_" + name] = summary(predict(model, data, drop=(name,), amp=amp)[0])
    baseline = constant_speed_along_route(data["ego"].float().cpu().numpy(), data["route"].float().cpu().numpy())
    result["constant_speed"] = summary(torch.from_numpy(baseline).to(future.device))
    result["stationary"] = summary(torch.zeros_like(future))
    return result


def obstacle_probe(model, data, amp=False, limit=4000):
    """Put a stationary obstacle on the route ahead of cars that were cruising, and see whether the plan stops.

    The logged driver kept going in these samples, so nothing but the inserted
    object can explain a stop. The object sits 2.5 s ahead at the current
    speed (12 to 30 m), close enough that keeping speed would reach it within
    the 4 s plan. A plan "stops short" when it ends at least 4.5 m before the
    object's centre. An earlier Waymo-trained speed model failed exactly here.
    """
    future, speed = data["future"], data["ego"][:, 0].float()
    index = ((speed > 4.0) & (future[:, -1].norm(dim=-1) > 8.0)).nonzero()[:, 0][:limit]
    if not len(index):
        return {"samples": 0}
    rows = torch.arange(len(index), device=index.device)
    base = {name: value[index].clone() for name, value in data.items()}
    route = base["route"].float()
    station = torch.clamp((speed[index] * 2.5 / scene.ROUTE_SPACING).round().long(), 4, 10) - 1
    point, onward = route[rows, station], route[rows, station + 1]
    direction = torch.nn.functional.normalize(onward - point, dim=-1)
    distance = point.norm(dim=-1)

    normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)

    def plans(kind, length, width, offset=0.0):
        probe = {name: value.clone() for name, value in base.items()}
        if kind is not None:
            row = torch.zeros(len(index), scene.AGENT_FEATURES, device=index.device)
            row[:, 0:2], row[:, 2:4] = point + offset * normal, direction
            row[:, 6], row[:, 7], row[:, 8 + scene.KINDS.index(kind)] = length, width, 1.0
            probe["agents"][:, -1] = row.to(probe["agents"].dtype)      # token order carries no meaning
            probe["agent_mask"][:, -1] = True
        top, every = predict(model, probe, amp=amp)
        return top[:, -1].norm(dim=-1), every[:, :, -1].norm(dim=-1)

    limit_m = distance - 4.5
    clear, _ = plans(None, 0, 0)
    result = {"samples": len(index), "stops_with_nothing_there": float((clear < limit_m).float().mean())}
    bands = {"4_to_8_mps": speed[index] < 8, "8_to_12_mps": (speed[index] >= 8) & (speed[index] < 12),
             "over_12_mps": speed[index] >= 12}
    for label, kind, length, width in (("stopped_car", "vehicle", 4.6, 2.0), ("pedestrian", "pedestrian", 0.8, 0.8)):
        top, every = plans(kind, length, width)
        stops = top < limit_m
        result["stops_for_" + label] = float(stops.float().mean())
        # Graded readouts: is any candidate a stop, and how much shorter does the chosen plan get?
        result["any_candidate_stops_for_" + label] = float((every < limit_m[:, None]).any(dim=1).float().mean())
        result["planned_travel_ratio_" + label] = float(top.mean() / clear.mean().clamp_min(1e-6))
        result["by_speed_" + label] = {band: (float(stops[mask].float().mean()) if mask.any() else None)
                                       for band, mask in bands.items()}
    result["band_samples"] = {band: int(mask.sum()) for band, mask in bands.items()}
    # A stopped car one lane to the side is no reason to stop. This check is not something training inserts on the route.
    beside, _ = plans("vehicle", 4.6, 2.0, offset=3.6)
    result["stops_for_car_in_next_lane"] = float((beside < limit_m).float().mean())
    result["planned_travel_ratio_car_in_next_lane"] = float(beside.mean() / clear.mean().clamp_min(1e-6))
    return result


def _require(*modules):
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError:
            if not Path("/content").is_dir():
                raise SystemExit(f"Install {module} to export the planner.") from None
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", module])


def export(model, path, example, *, pass_v2=False, threads=None):
    """Write the ONNX planner and return the largest difference from PyTorch on the example batch."""
    _require("onnx", "onnxruntime")
    import onnx
    import onnxruntime
    model = copy.deepcopy(model).cpu().float().eval()
    example = {name: value.cpu() for name, value in example.items()}
    arguments = tuple(example[name] for name in INPUTS)
    options = dict(input_names=list(INPUTS), output_names=["paths", "logits"], opset_version=17,
                   dynamic_axes={name: {0: "batch"} for name in (*INPUTS, "paths", "logits")})
    try:
        torch.onnx.export(model, arguments, str(path), dynamo=False, **options)
    except TypeError:                      # older PyTorch has no `dynamo` argument
        torch.onnx.export(model, arguments, str(path), **options)
    proto = onnx.load(str(path))
    for key, value in (("scene", scene.VERSION), ("config", json.dumps(model.config))):
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    if pass_v2:
        entry = proto.metadata_props.add()
        entry.key, entry.value = "pass_v2", "1"  # select matching CARLA lane packing
    onnx.save(proto, str(path))
    session_options = {}
    if threads is not None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session_options["sess_options"] = options
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"], **session_options)
    paths, logits = session.run(["paths", "logits"], {name: example[name].numpy() for name in INPUTS})
    with torch.no_grad():
        expected_paths, expected_logits = model(*arguments)
    return max(float(np.abs(paths - expected_paths.numpy()).max()),
               float(np.abs(logits - expected_logits.numpy()).max()))


def save_epoch(out, model, average, metrics, example=None, *, pass_v2=False):
    """Save the epoch's training weights and optionally export its evaluated weights."""
    epoch = metrics["epoch"]
    metrics = dict(metrics, evaluated_weights="raw" if average is None else "ema")
    checkpoint = dict(state=model.state_dict(), config=model.config, epoch=epoch, metrics=metrics)
    if average is not None:
        checkpoint["ema_state"] = average.state_dict()
    with tempfile.TemporaryDirectory(prefix=".epoch-export-", dir=out) as staging:
        staging = Path(staging)
        weights = staging / f"checkpoint-epoch{epoch}.pt"
        torch.save(checkpoint, weights)
        weights.replace(out / weights.name)
        report = staging / f"metrics-epoch{epoch}.json"
        report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
        report.replace(out / report.name)
        if "gates" in metrics:
            gates = staging / f"gates-epoch{epoch}.json"
            result = dict(epoch=epoch, evaluated_weights=metrics["evaluated_weights"], **metrics["gates"])
            gates.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
            gates.replace(out / gates.name)

        if example is None:
            return
        planner = staging / f"brain-epoch{epoch}.onnx"
        # The exporter works on a CPU copy. Keep any tracing side effects out of the training RNG.
        with torch.random.fork_rng(devices=[]):
            parity = export(model if average is None else average, planner, example, pass_v2=pass_v2)
        if not math.isfinite(parity) or parity > 1e-2:
            raise SystemExit(f"Epoch {epoch} ONNX export differs from PyTorch by {parity:.4f}.")
        planner.replace(out / planner.name)


def _pick_rows(mask, count):
    """Draw at most count eligible rows without replacement."""
    rows = mask.nonzero(as_tuple=True)[0]
    if len(rows) <= count:
        return mask.clone()
    choice = torch.zeros_like(mask)
    if count:
        choice[rows[torch.randperm(len(rows), device=mask.device)[:count]]] = True
    return choice


def _use_rows(original, changed, mask):
    """Commit matching scene tensors together, including all geometry moved by a warp."""
    return {key: torch.where(mask.reshape(-1, *([1] * (value.ndim - 1))), changed[key], value)
            if changed[key] is not value else value for key, value in original.items()}


def pass_examples(inputs, future, args, available, *, extra_rows=None, outcomes=None, lanes=None, continuation=None):
    """Use mapped bends first, then bend certified straight proposals to fill the requested share."""
    from . import pass_lanes, pass_targets
    from .pass_bends import bend_proposals
    from .pass_probes import _bends

    original, recorded = inputs, future
    if lanes is None:
        lanes = pass_lanes.find_lanes(inputs, future, fallback=True)
    eligible = available & lanes.usable.any(1)
    wanted = min(int(eligible.sum()), max(0, round(args.passes * len(future))))
    natural = eligible & lanes.same_way.any(1) & _bends(inputs["route"].float())
    extra_bends = natural & extra_rows if extra_rows is not None else torch.zeros_like(natural)
    quota = round(args.pass_bend_share * wanted)
    chosen = _pick_rows(extra_bends, quota)
    chosen |= _pick_rows(natural & ~chosen, quota - int(chosen.sum()))
    remaining = quota - int(chosen.sum())
    warped = torch.zeros_like(chosen)
    if remaining:
        straight_source = eligible & ~natural
        if extra_rows is not None:
            straight_source &= ~extra_rows  # keep the physical geometry of the simulator pack
        inputs, future, warped, lanes = bend_proposals(inputs, future, straight_source, remaining, lanes)
        chosen |= warped
    chosen |= _pick_rows(eligible & ~chosen, wanted - int(chosen.sum()))
    if args.pass_rooms:
        inputs, _ = pass_lanes.make_passable(inputs, future, args.pass_rooms, corridors=lanes)
    braking = {} if args.pass_stop_short else None
    inputs, target, passing, waiting = pass_targets.design(
        inputs, future, 1.0, args.passes_occupied, args.passes_crawling,
        lanes=lanes, stand_off=args.stand_off, ease=args.ease, available=chosen,
        stop_short=args.pass_stop_short, outcomes=braking, continuation=continuation,
        target_mask=outcomes.get("rollout_targets") if outcomes is not None else None)
    made = passing | waiting
    if braking is not None:
        made |= braking["stop_short"]
        if outcomes is not None:
            outcomes.update(braking)
    available.logical_and_(~made)
    inputs = _use_rows(original, inputs, made)
    target = torch.where(made[:, None, None], target, recorded)
    if outcomes is not None:
        outcomes.update(extra_bend_pass=extra_bends & passing, synthetic_bend_pass=warped & passing)
    return inputs, target, passing, waiting


CONTROL_QUEUE_GAP = 3.0  # metres from the stopped vehicle's nose to its own red light or stop line


def _stationary_examples(original, staged, future, slots, lanes, args, *, continuation=None, source=None,
                         braking=None, target_mask=None):
    """Certify a pass, a traffic wait, or an ordinary stop for each newly proposed stationary box."""
    from . import pass_targets
    n, device = len(future), future.device
    idx = torch.arange(n, device=device)
    box = staged["agents"][idx, slots].float()
    centre, heading = box[:, None, :2], box[:, None, 2:4]
    time = future.new_zeros(1)
    clearance = pass_targets.box_separation(centre, heading, time, original["agents"],
                                            half_length=box[:, 6, None, None] / 2,
                                            half_width=box[:, 7, None, None] / 2)
    room = ~((clearance[:, 0] < .05) & original["agent_mask"]).any(1)
    origin = torch.zeros_like(centre)
    forward = torch.zeros_like(heading)
    forward[..., 0] = 1.
    room &= pass_targets.box_separation(origin, forward, time, box[:, None])[:, 0, 0] >= .05

    route = torch.cat((torch.zeros_like(staged["route"][:, :1]), staged["route"]), dim=1)
    half = heading * box[:, None, 6:7] / 2
    station, _ = _pass_coordinates(torch.cat((centre - half, centre + half), dim=1), route)
    line_gap = lanes.stop_at - station[:, 1:2]
    queued = ((line_gap >= 0.) & (line_gap <= CONTROL_QUEUE_GAP)).any(1)
    # A missing certificate can never license a stop. The queued vehicle must be at the
    # actual control. An unrelated light farther along this road is irrelevant to its placement.
    limit = (station[:, 0] - EGO_FRONT - args.stand_off).clamp_min(0)
    speed = staged["ego"][:, 0].float()
    stop = room & lanes.ordinary_road & (lanes.single_lane | queued) & (speed.square() <= 6. * limit)
    goal = future.clone()
    passable = room & lanes.eligible & lanes.usable.any(1) & ~stop
    passing, waiting = torch.zeros_like(stop), torch.zeros_like(stop)
    pick = passable.nonzero(as_tuple=True)[0]
    if len(pick):
        rows = {key: value[pick] for key, value in staged.items()}
        def remember(indices, *trajectory):
            continuation(source[pick[indices]], *trajectory)
        panel = {} if braking is not None else None
        blockers = torch.zeros_like(rows["agent_mask"]) if target_mask is not None else None
        _, paths, go, wait = pass_targets.design(rows, future[pick], 1.0, 0.0, 0.0, lanes=lanes.select(pick),
                                                 blocker_index=slots[pick], stand_off=args.stand_off, ease=args.ease,
                                                 stop_short=args.pass_stop_short, outcomes=panel,
                                                 target_mask=blockers,
                                                 continuation=remember if continuation is not None else None)
        goal[pick], passing[pick], waiting[pick] = paths, go, wait
        if blockers is not None:
            target_mask[source[pick]] = blockers
        if panel is not None:
            for key, values in panel.items():
                braking[key][source[pick]] |= values

    if stop.any():
        logged = torch.cat((torch.zeros_like(future[stop, :1]), future[stop]), dim=1)
        travelled = logged.diff(dim=1).norm(dim=-1).cumsum(1)
        station = _ease_to(travelled, speed[stop], limit[stop], min(max(args.ease, 2.), 3.))
        held, _ = _along(logged, station)
        # A logged turn or offset can bring the corner into the box before the route station does.
        times = torch.arange(4 * future.shape[1] + 1, device=device) * (scene.FUTURE_DT / 4)
        idx = stop.nonzero(as_tuple=True)[0]
        from . import losses
        actors, seen = staged["agents"][idx], staged["agent_mask"][idx]
        gap = pass_targets.label_box_gaps(held, times, actors)
        x, y = held.unbind(-1)
        stays_ahead = ((x.cummax(1).values.clamp_min(0) - x <= .25) & (y.abs() <= losses.LANE_HALF_WIDTH)).all(1)
        following = losses.following_agent_mask(actors, seen) & stays_ahead[:, None]
        clear = ~((gap <= .05) & (seen & ~following)[:, None]).any((1, 2))
        goal[idx[clear]] = held[clear].to(goal.dtype)
        stop[idx] = clear
    if target_mask is not None:
        target_mask[source[stop], slots[stop]] = True
    return goal, passing, waiting, stop, stop & queued


def obstacle_examples(inputs, future, args, available, *, outcomes=None, lanes=None, continuation=None):
    """Stage pedestrian, moving and roadside examples. Commit stationary obstructions only with a reason."""
    from . import pass_lanes, pass_targets
    empty = torch.zeros_like(available)
    if args.pass_stop_short:
        outcomes = {} if outcomes is None else outcomes
        for key in ("stop_short", "stop_short_impossible", "emergency_pass"):
            if key not in outcomes:
                outcomes[key] = empty.clone()
    stop_slot = torch.full_like(available, -1, dtype=torch.long)
    draw = torch.rand(len(future), device=future.device)
    chance = args.obstacles * (1. + 2. / 3) * torch.where(inputs["ego"][:, 0] < CREEP_SPEED, 3., 1.)
    picked = (available & (draw < chance)).nonzero(as_tuple=True)[0]
    if not len(picked):
        if outcomes is not None:
            outcomes.update(stop_slot=stop_slot, stationary_stop=empty, queued_stop=empty)
        return inputs, future, empty, empty, empty

    rows = {key: value[picked] for key, value in inputs.items()}
    slots = pass_targets.actor_slot(rows)
    active = slots >= 0
    chosen = active.clone()
    marks = {}
    staged, target = add_obstacles(rows, future[picked], args.obstacles, args.obstacles * 2 / 3,
                                   args.stand_off, args.walker_stand_off, ease=args.ease, slow=args.slow_leads,
                                   available=chosen, outcomes=marks, slots=slots, draw=draw[picked])
    keep = active & ~chosen
    passing, waiting, stopping, queued = empty.clone(), empty.clone(), empty.clone(), empty.clone()
    stopping[picked] = marks["stop"]
    boxes = staged["agents"][torch.arange(len(slots), device=slots.device), slots]
    parked_beside = keep & ~marks["stop"] & (boxes[:, 9] == 0) & (boxes[:, 4:6].norm(dim=1) < .01)
    inspect = (marks["stationary_obstacle"] | parked_beside).nonzero(as_tuple=True)[0]
    if len(inspect):
        batch_rows = picked[inspect]
        road = (pass_lanes.find_lanes({k: value[inspect] for k, value in staged.items()}, future[batch_rows], fallback=True)
                if lanes is None else lanes.select(batch_rows))
        # A kerbside parked box is also a fabricated obstruction on an uncertain junction or turn.
        keep[inspect] &= ~parked_beside[inspect] | road.ordinary_road
    static_in_panel = marks["stationary_obstacle"][inspect]
    static = inspect[static_in_panel]
    if len(static):
        batch_rows = picked[static]
        local = {key: value[static] for key, value in staged.items()}
        original = {key: value[batch_rows] for key, value in inputs.items()}
        paths, go, wait, stop, queue = _stationary_examples(
            original, local, future[batch_rows], slots[static], road.select(static_in_panel), args,
            continuation=continuation, source=batch_rows, braking=outcomes if args.pass_stop_short else None,
            target_mask=outcomes.get("rollout_targets") if outcomes is not None else None)
        target[static], passing[batch_rows], waiting[batch_rows], stopping[batch_rows] = paths, go, wait, stop
        queued[batch_rows] = queue
        keep[static] = go | wait | stop
        if args.pass_stop_short:
            keep[static] |= outcomes["stop_short"][batch_rows]

    committed = picked[keep]
    available[committed] = False
    stop_slot[committed] = slots[keep]
    if outcomes is not None:
        stationary = empty.clone()
        stationary[picked[static]] = stopping[picked[static]]
        outcomes.update(stop_slot=stop_slot, stationary_stop=stationary, queued_stop=queued)
    if not len(committed):
        return inputs, future, passing, waiting, stopping
    updated = dict(inputs)
    updated["agents"] = inputs["agents"].index_copy(0, committed, staged["agents"][keep])
    updated["agent_mask"] = inputs["agent_mask"].index_copy(0, committed, staged["agent_mask"][keep])
    return updated, future.index_copy(0, committed, target[keep]), passing, waiting, stopping


def training_examples(inputs, future, args, *, clear_to_go=None, outcomes=None, extra_rows=None):
    """Apply one recipe to a batch. Optional masks describe the targets handed to imitation."""
    if args.stalls and clear_to_go is None:
        clear_to_go = ~heading_onto_route(inputs)
    if args.obeyed_limits:
        inputs, _ = hide_exceeded_limits(inputs, future)
    empty = torch.zeros(len(future), device=future.device, dtype=torch.bool)
    passing = waiting = stopping = recovery = empty
    continuation = None
    if args.pass_mid_share:
        from .pass_continuation import PassContinuations
        continuation = PassContinuations()
    if args.pass_stop_short:
        outcomes = {} if outcomes is None else outcomes
        outcomes.update(stop_short=empty.clone(), stop_short_impossible=empty.clone(), emergency_pass=empty.clone())
    if outcomes is not None:
        outcomes.update({"pass": empty, "wait": empty, "stop": empty})
    available, passable, source_lanes = None, None, None
    if args.pass_v2:
        from .pass_kinematics import limit_launch
        from .pass_probes import offset_rows
        if outcomes is not None and getattr(args, "rollout_rows", 0.):
            outcomes["rollout_targets"] = torch.zeros_like(inputs["agent_mask"])
        # Place and orient the surrounding traffic before designing a manoeuvre through it.
        if args.company:
            inputs, future = add_company(inputs, future, args.company)
        if args.headings:
            inputs = turn_standing(inputs, args.headings, target=future)
        available = torch.ones_like(empty)
        if outcomes is not None:
            outcomes.update(extra_bend_pass=empty, synthetic_bend_pass=empty, perturbed=empty, stationary_stop=empty,
                            queued_stop=empty,
                            perturb_pose=future.new_zeros((len(future), 2)),
                            recovery_counts=dict(eligible=0, requested=0, selected=0, checked=0))
        if args.passes > 0:
            from . import pass_lanes
            # Unclaimed rows retain their original lanes, route and controls throughout the recipe.
            source_lanes = pass_lanes.find_lanes(inputs, future, fallback=True)
            inputs, future, passing, waiting = pass_examples(inputs, future, args, available,
                                                            extra_rows=extra_rows, outcomes=outcomes, lanes=source_lanes,
                                                            continuation=continuation)
    elif args.passes > 0:
        available = torch.ones_like(empty)
        recorded, made = inputs, None
        if args.pass_rooms > 0:
            inputs, made = make_passable(inputs, future, args.pass_rooms)
        beside_lane = _pass_lanes(inputs, future)
        passable = beside_lane.passable
        inputs, future = add_passes(inputs, future, args.passes, args.passes_occupied, args.passes_crawling,
                                    beside_lane=beside_lane, stand_off=args.stand_off, ease=args.ease,
                                    available=available, outcomes=outcomes)
        if made is not None:
            back = made & available
            inputs = dict(inputs, agent_mask=torch.where(back[:, None], recorded["agent_mask"], inputs["agent_mask"]),
                          lanes=torch.where(back[:, None, None, None], recorded["lanes"], inputs["lanes"]),
                          lane_mask=torch.where(back[:, None], recorded["lane_mask"], inputs["lane_mask"]))
    pass_rows = passing | waiting if args.pass_v2 or available is None else ~available
    if args.bends > 0:
        inputs, future = add_bends(inputs, future, args.bends, ease=args.ease or 2.0,
                                   sideways=args.bend_sideways, available=available)
    if args.stalls > 0:
        inputs, future = add_stalls(inputs, future, args.stalls, clear_to_go, args.bystanders,
                                    available=available)
    if args.red_lights > 0:
        inputs, future = add_red_lights(inputs, future, args.red_lights, nose_to_line=args.nose_to_line,
                                        available=available, yellow=args.yellow)
    if args.left_ahead > 0:
        inputs, future = add_left_waits(inputs, future, args.left_ahead, ease=args.ease or 2.0,
                                        line=args.left_at_line, nose_to_line=args.nose_to_line,
                                        line_any=args.left_line_any, setting_off=args.setting_off,
                                        caution=args.left_caution, available=available)
    if args.crossers > 0 or args.oncoming > 0:
        inputs, future = add_crossers(inputs, future, args.crossers, turning=args.oncoming, ease=args.ease,
                                      line=args.left_at_line, nose_to_line=args.nose_to_line,
                                      linger=args.walkers_linger, available=available)
    if args.margins > 0:
        inputs, future = add_margins(inputs, future, args.margins, available=available)
    if args.obstacles > 0:
        if args.pass_v2:
            inputs, future, go, wait, stopping = obstacle_examples(inputs, future, args, available,
                                                                   outcomes=outcomes, lanes=source_lanes,
                                                                   continuation=continuation)
            passing, waiting = passing | go, waiting | wait
            pass_rows = passing | waiting
            if outcomes is not None and extra_rows is not None and (extra_rows & go).any():
                from .pass_probes import _bends
                more = extra_rows & go & _bends(inputs["route"].float())
                outcomes["extra_bend_pass"] = outcomes["extra_bend_pass"] | more
        else:
            inputs, future = add_obstacles(inputs, future, args.obstacles, args.obstacles * 2 / 3,
                                           args.stand_off, args.walker_stand_off, ease=args.ease,
                                           slow=args.slow_leads, passable=passable, available=available,
                                           outcomes=outcomes)
    if args.pass_v2:
        if continuation is not None:
            inputs, future, mid = continuation.apply(inputs, future, passing, args.pass_mid_share)
            if outcomes is not None:
                outcomes["mid_pass"] = mid
        # Give recovery its own stream. Changing its quota cannot shift the pass
        # draws in this batch or a later batch trained with the same seed.
        recovery_seed = torch.randint(2 ** 31, (), device="cpu").item()
        if args.route_offsets:
            generator = torch.Generator(device=future.device).manual_seed(recovery_seed)
            counts = outcomes["recovery_counts"] if outcomes is not None else None
            inputs, future, recovery = offset_rows(inputs, future, args.route_offsets, available=available,
                                                   stats=counts, generator=generator,
                                                   protect_blockers=bool(args.pass_mid_share or args.pass_stop_short))
    preserve = pass_rows | recovery if args.pass_v2 else None
    if args.pass_stop_short:
        preserve |= outcomes["stop_short"]
    if args.limits > 0:
        inputs, future = add_limits(inputs, future, args.limits, available=~preserve if args.pass_v2 else None)
    if args.company > 0 and not args.pass_v2:
        inputs, future = add_company(inputs, future, args.company)
    if args.limit_view > 0:
        inputs = limit_view(inputs, args.limit_view)
    if args.pass_v2:
        future = limit_launch(future, inputs["ego"][:, 0])
    if not args.no_augment:
        if args.pass_v2:
            inputs, future = perturb(inputs, future, preserve=preserve, pass_v2=True, outcomes=outcomes)
        else:
            inputs, future = perturb(inputs, future, preserve=preserve)
    if args.headings > 0 and not args.pass_v2:
        inputs = turn_standing(inputs, args.headings)
    if outcomes is not None:
        if args.pass_v2:
            outcomes.update({"pass": passing, "wait": waiting, "stop": stopping})
        outcomes["recovery"] = recovery
    return drop_limits(inputs, args.limit_dropout), future, pass_rows


@torch.no_grad()
def _pass_mask_counts(inputs, future, passing):
    """Count designed passes masked by each training loss on the final augmented tensors."""
    from . import losses
    from .model import LOGGED_TOLERANCE
    ix = passing.nonzero(as_tuple=True)[0]
    if not len(ix):
        return torch.zeros(3, dtype=torch.long, device=future.device)
    centres = losses.ego_circle_centres(future[ix, None])
    collision = losses.collision_penalty(centres, inputs["agents"][ix], inputs["agent_mask"][ix], pass_v2=True)
    offroad = losses.offroad_penalty(centres, inputs["lanes"][ix], inputs["lane_mask"][ix], skip_full=True)
    return torch.stack((passing.sum(), (collision.amax(dim=(1, 2)) > LOGGED_TOLERANCE).sum(),
                        (offroad.amax(dim=(1, 2)) > LOGGED_TOLERANCE).sum()))


@torch.no_grad()
def _extra_bend_pool(data, main_count, weights, share):
    """Reserve a fraction of the existing extra-data draw for mapped bends without increasing its total mass."""
    from .pass_lanes import find_lanes
    from .pass_probes import _bends
    extra = weights[main_count:]
    bends = torch.zeros_like(extra, dtype=torch.bool)
    for start in range(0, len(extra), 512):
        route = data["route"][main_count + start:main_count + start + 512].float()
        local = _bends(route).nonzero(as_tuple=True)[0]
        if len(local):
            index = local + start + main_count
            lanes = find_lanes(inputs_at(data, index), data["future"][index], fallback=True)
            bends[local + start] = (lanes.usable & lanes.same_way).any(1)
    total, mass = extra.sum(), extra[bends].sum()
    if 0 < mass < share * total:
        extra[bends] *= share * total / mass
        extra[~bends] *= (1 - share) * total / (total - mass)
    return int(bends.sum())


def build_training_batch(data, index, args, main_count, clear_to_go=None):
    """Use the same input selection and augmentation for serial and worker-built batches."""
    outcomes = {} if args.pass_v2 else None
    inputs, future, pass_rows = training_examples(
        inputs_at(data, index), data["future"][index], args,
        clear_to_go=clear_to_go[index] if clear_to_go is not None else None,
        outcomes=outcomes, extra_rows=(index >= main_count) if args.pass_v2 else None)
    return inputs, future, pass_rows, outcomes


def training_parser():
    from .planner_probes import add_gate_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--minutes", type=float, help="train to this time budget instead of an epoch count")
    parser.add_argument("--export-every-epoch", action="store_true",
                        help="also export an ONNX planner after each epoch")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=0,
                        help="CPU batch-building processes (0 builds on the training device)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--probe-minutes", type=float, default=3.0, help="how often to log the obstacle probe")
    parser.add_argument("--obstacles", type=float, default=0.0,
                        help="share of training samples given a made-up stationary object on the route "
                             "(two thirds as many more get one in the next lane)")
    parser.add_argument("--passes", type=float, default=0.0,
                        help="share of training samples given an obstacle to pass when the next lane is clear")
    parser.add_argument("--pass-v2", action="store_true",
                        help="design passes and waits using the mapped lanes, obstacle footprint and moving traffic")
    parser.add_argument("--pass-bend-share", type=float, default=0.35,
                        help="with --pass-v2, fraction of pass proposals sought on bends. Prefer mapped bends from "
                             "--extra, then fill the shortage by bending certified straight main-data scenes")
    parser.add_argument("--route-offsets", type=float, default=0.10,
                        help="with --pass-v2, fraction of each batch to draw from eligible 2 to 6 m route recoveries")
    parser.add_argument("--passes-occupied", type=float, default=0.3,
                        help="share of the passing examples with a car put in the next lane so the ego waits")
    parser.add_argument("--passes-crawling", type=float, default=0.3,
                        help="share of the vehicles to pass or follow that are moving slowly")
    parser.add_argument("--stalls", type=float, default=0.0,
                        help="share of training samples where the driver keeps going that are shown with the car "
                             "at rest and a target that pulls away along the recorded path")
    parser.add_argument("--ema", type=float, default=0.0,
                        help="keep a running average of the weights with this decay (0.999) and save that, "
                             "in place of the best single pass")
    parser.add_argument("--headings", type=float, default=0.0,
                        help="share of standing road users reported as facing another way, target unchanged")
    parser.add_argument("--sideways", type=float, default=1.0,
                        help="weight on the error across the logged path relative to the error along it")
    parser.add_argument("--red-lights", type=float, default=0.0,
                        help="share of training samples given a red stop point on the route, with a target that "
                             "stops short of it (half as many more get a green or an off-route one)")
    parser.add_argument("--crossers", type=float, default=0.0,
                        help="share of training samples given a vehicle on a course across the path, with a target "
                             "that holds short until it has passed (half as many more get a harmless one)")
    parser.add_argument("--ease", type=float, default=0.0,
                        help="m/s2 the made-up obstacle and give-way samples brake at into their stop (harder only "
                             "when the car is too fast for that); 0 cuts the recorded path off where it must stop")
    parser.add_argument("--limit-view", type=float, default=0.0,
                        help="share of the samples whose road users outside the detector's box (100 m behind and "
                             "ahead, 52 m to either side) are hidden")
    parser.add_argument("--bystanders", type=float, default=0.0,
                        help="with --stalls: share of the at-rest copies that get a pedestrian standing clear of the "
                             "road beside them (the car still pulls away)")
    parser.add_argument("--walkers-linger", type=float, default=0.0,
                        help="share of the made-up crossing pedestrians who stay in the road two to four seconds (they "
                             "may then also reach the path up to four seconds before the car)")
    parser.add_argument("--left-caution", type=float, default=0.0, metavar="MPS",
                        help="with --left-ahead: speed at most at which the target comes up to the waiting point when "
                             "a car stands at the far side of the junction (0 leaves that case alone)")
    parser.add_argument("--left-line-any", action="store_true",
                        help="with --left-ahead: behind a stop point, wait for any oncoming car still on its way")
    parser.add_argument("--setting-off", type=float, default=0.0,
                        help="with --left-ahead: share of the oncoming cars that start slow and gather speed")
    parser.add_argument("--left-ahead", type=float, default=0.0,
                        help="share of the samples coming up to a left turn that meet oncoming traffic while the "
                             "turn is still ahead, with a target that waits before the junction")
    parser.add_argument("--left-at-line", type=float, default=0.0,
                        help="share of the made-up left turns across oncoming traffic that get a green light's stop "
                             "point before the junction, with a target that waits there")
    parser.add_argument("--bends", type=float, default=0.0,
                        help="share of the samples on a straight road that are given a sharp bend ahead, with a "
                             "target that slows for it in time and follows it round")
    parser.add_argument("--bend-sideways", type=float, default=BEND_SIDEWAYS,
                        help="sideways acceleration in m/s2 at the target speed through made-up bends")
    parser.add_argument("--slow-leads", type=float, default=0.0,
                        help="share of the made-up objects on the route that move along it slowly instead of standing, "
                             "with a target that closes up and follows")
    parser.add_argument("--nose-to-line", type=float, default=NOSE_TO_LINE,
                        help="gap in metres the made-up red-light samples leave between the nose and the stop point")
    parser.add_argument("--oncoming", type=float, default=0.0,
                        help="share of the left-turn training samples given a vehicle coming straight at the car "
                             "(two in three with a target that waits for it), on top of what --crossers draws")
    parser.add_argument("--stand-off", type=float, default=STAND_OFF,
                        help="gap in metres the made-up obstacle samples leave in front of a stationary vehicle")
    parser.add_argument("--walker-stand-off", type=float,
                        help="the same for a pedestrian (default: as for a vehicle)")
    parser.add_argument("--margins", type=float, default=0.0,
                        help="share of training samples given cone-sized objects at the lane edge and a target "
                             "that moves over to give them room")
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only the first N samples of each split")
    parser.add_argument("--ego-lr-scale", type=float, default=1.0,
                        help="learning rate of the first layer that reads the car's speed and the posted limit, "
                             "as a multiple of the rate of the rest")
    parser.add_argument("--obeyed-limits", action="store_true",
                        help="show a posted limit only where the recorded driver keeps to it (see hide_exceeded_limits)")
    parser.add_argument("--limit-dropout", type=float, default=0.15,
                        help="share of each training batch with its posted limit hidden")
    parser.add_argument("--speed-dropout", type=float, default=0.0,
                        help="probability of hiding the measured ego speed on a training sample")
    parser.add_argument("--collision-weight", type=float, default=0.0,
                        help="weight on predicted overlap with constant-velocity agent boxes")
    parser.add_argument("--offroad-weight", type=float, default=0.0,
                        help="weight on the ego footprint leaving the mapped lane corridors")
    parser.add_argument("--aux-all-modes", type=float, default=0.1,
                        help="additional fraction of each safety loss averaged over all candidate paths")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--pass-rooms", type=float, default=0.0,
                        help="share of straight, clear-to-go samples that are given room for a made-up pass: the "
                             "route ahead cleared and a lane drawn beside it where the map has none. Use with "
                             "--passes 1 so every such row gets the designed target. With --pass-v2, this offers "
                             "standing starts on mapped same-direction lanes and keeps the actual road and traffic")
    parser.add_argument("--yellow", type=float, default=0.0,
                        help="share of the made-up red lights shown yellow, where the car can stop at 2.5 m/s2 or less")
    parser.add_argument("--limits", type=float, default=0.0,
                        help="share of samples shown a posted limit of 20 to 50 km/h with a target that does not exceed it")
    parser.add_argument("--company", type=float, default=0.0,
                        help="share of samples given standing or rolling traffic behind the car, beside it and parked "
                             "along the kerb, with the target unchanged: none of it is a reason to stand")
    parser.add_argument("--emphasis", type=float, default=1.0,
                        help="how many times more often to draw logged stops; pull-aways get half the extra")
    parser.add_argument("--idle-holds", type=float, default=1.0,
                        help="how often to draw a sample where the car stands for no reason the sample shows, "
                             "relative to any other sample (0.1 draws a tenth of them)")
    parser.add_argument("--off-route", type=float, default=1.0,
                        help="how many times more often to draw a sample where the driver leaves the route's lane "
                             "(passing something)")
    parser.add_argument("--give-way", type=float, default=1.0,
                        help="how many times more often to draw a recorded sample where the driver gives way to "
                             "a road user heading onto its route")
    parser.add_argument("--init", type=Path, help="start from the weights in this checkpoint.pt instead of from scratch")
    parser.add_argument("--extra", type=Path,
                        help="folder of further train-*.npz samples (and val-*.npz), such as drives recorded in the simulator")
    parser.add_argument("--extra-share", type=float, default=0.3, help="share of each pass drawn from --extra")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model (slow start, faster epochs)")
    parser.add_argument("--device", default="auto")
    safety = parser.add_argument_group("hold and rollout training checks")
    safety.add_argument("--stillness-weight", type=float, default=0., help="winner's step error on logged holds")
    safety.add_argument("--stable-offroad-heading", action="store_true",
                        help="detach the carried footprint bearing on steps shorter than 0.1 m in the off-lane loss")
    safety.add_argument("--pass-stop-short", action="store_true",
                        help="with --pass-v2, teach braking before a blocker when a pass lacks room")
    safety.add_argument("--pass-mid-share", type=float, default=0.,
                        help="with --pass-v2, draw this fraction of successful passes as continuations")
    safety.add_argument("--safety-probes", action="store_true",
                        help="score holds and kinematic rollouts every epoch; also enabled by any of these training changes")
    safety.add_argument("--gates", action="store_true", help="write a per-epoch verdict and continue training")
    add_gate_arguments(safety)
    replay = parser.add_argument_group("training on the planner's visited states")
    replay.add_argument("--rollout-rows", type=float, default=0., metavar="SHARE",
                        help="fraction of each optimizer batch drawn from labelled training rollouts")
    replay.add_argument("--rollout-every", type=int, default=256, metavar="STEPS",
                        help="collect at step zero and every N optimizer updates afterwards")
    replay.add_argument("--rollout-buffer", type=int, default=4096, metavar="ROWS",
                        help="maximum number of labelled observations kept in CPU memory")
    replay.add_argument("--rollout-scenes", type=int, default=16, help="training starts per collection")
    replay.add_argument("--legacy-rollout", action="store_true",
                        help="use first-chord dynamics for probe scoring and training collection")
    replay.add_argument("--legacy-rollout-sampling", action="store_true", help="score the original four-start probe")
    return parser


def main(argv=None):
    parser = training_parser()
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not 0 <= args.rollout_rows <= 1:
        parser.error("--rollout-rows must be between 0 and 1")
    if min(args.rollout_every, args.rollout_buffer, args.rollout_scenes) < 1:
        parser.error("--rollout-every, --rollout-buffer and --rollout-scenes must be positive")
    if not 0 <= args.pass_bend_share <= 1:
        parser.error("--pass-bend-share must be between 0 and 1")
    if not 0 <= args.route_offsets <= 1:
        parser.error("--route-offsets must be between 0 and 1")
    if not 0.0 <= args.limit_dropout <= 1.0:
        parser.error("--limit-dropout must be between 0 and 1")
    if not 0 <= args.speed_dropout <= 1 or not 0 <= args.aux_all_modes <= 1:
        parser.error("--speed-dropout and --aux-all-modes must be between 0 and 1")
    if not all(math.isfinite(w) and w >= 0 for w in (args.collision_weight, args.offroad_weight)):
        parser.error("--collision-weight and --offroad-weight must be finite and nonnegative")
    if not math.isfinite(args.stillness_weight) or args.stillness_weight < 0:
        parser.error("--stillness-weight must be finite and nonnegative")
    if not 0 <= args.pass_mid_share <= 1 or not 0 <= args.gate_min_stand <= 1:
        parser.error("--pass-mid-share and --gate-min-stand must be between 0 and 1")
    if (args.pass_stop_short or args.pass_mid_share) and not args.pass_v2:
        parser.error("--pass-stop-short and --pass-mid-share require --pass-v2")
    if not all(math.isfinite(v) and v >= 0 for v in (
            args.gate_max_command, args.gate_max_red_creep, args.gate_max_red_crossings,
            args.gate_max_walker_touches, args.gate_max_lead_touches, args.gate_max_taper_touches)):
        parser.error("gate upper limits must be finite and nonnegative")

    with ExitStack() as resources:
        return _train(args, resources)


def _train(args, resources):
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").unlink(missing_ok=True)     # its presence means this run finished
    started = time.time()
    def training_device():
        return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)

    data_device = torch.device("cpu") if args.workers else training_device()
    train = {k: torch.from_numpy(v).to(data_device) for k, v in load(args.data, "train", args.limit).items()}
    main_count = len(train["ego"])
    if args.extra:
        more = load(args.extra, "train")
        train = {k: torch.cat([v, torch.from_numpy(more[k]).to(data_device)]) for k, v in train.items()}
        del more
    count = len(train["ego"])
    crossing = heading_onto_route(train) if args.stalls > 0 else None
    clear_to_go = ~crossing if crossing is not None else None
    pool = None
    if args.workers:
        pool = resources.enter_context(BatchWorkers(train, args, main_count, clear_to_go))
        device = training_device()
        print(f"Preparing batches in {args.workers} CPU workers for training on {device}.", flush=True)
    else:
        device = data_device
    torch.manual_seed(args.seed)
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Only the trainer needs validation data. Load it after forking the CPU workers.
    val_files = sorted(args.data.glob("val-*.npz"))
    separate = len(val_files) >= 2
    val = {k: torch.from_numpy(v).to(device)
           for k, v in load(args.data, "val", args.limit, val_files[0::2] if separate else None).items()}
    held = ({k: torch.from_numpy(v).to(device) for k, v in load(args.data, "val", args.limit, val_files[1::2]).items()}
            if separate else val)
    extra_val = None
    if args.extra and any(args.extra.glob("val-*.npz")):
        extra_val = {k: torch.from_numpy(v).to(device) for k, v in load(args.extra, "val").items()}
    print(f"{count} training, {len(val['ego'])} selection and {len(held['ego'])} scoring samples on {device} "
          f"({time.time() - started:.0f} s to load)."
          + (f" {count - main_count} of the training samples and {0 if extra_val is None else len(extra_val['ego'])} "
             f"more scoring samples come from {args.extra}." if args.extra else ""), flush=True)

    model = Brain(dim=args.dim, heads=args.heads, layers=args.layers, decoder_layers=args.decoder_layers,
                  modes=args.modes, speed_dropout=args.speed_dropout).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["state"])
    begin_generation(args.out)
    step_model = torch.compile(model) if args.compile else model
    # The posted limit entered a trained network through weights that start at zero, and at the rate that suits
    # the rest they grew too slowly to matter in thousands of steps. They can be given their own, faster rate.
    first = model.ego[0].weight
    optimizer = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p is not first], scale=1.0),
                                   dict(params=[first], scale=args.ego_lr_scale, weight_decay=0.0)],
                                  lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = math.ceil(count / args.batch)
    total_steps = args.epochs * steps_per_epoch
    budget = args.minutes * 60 if args.minutes else None

    # Stops and pull-aways are rare in recorded driving. Drawing them more often is still real data.
    train_groups, _ = situations(train, crossing=crossing)
    group_counts = {name: int(mask.sum()) for name, mask in train_groups.items()}
    print("Training situations: " + json.dumps(group_counts), flush=True)
    weights = None
    if args.emphasis > 1.0:
        extra = args.emphasis - 1.0
        weights = torch.ones(count, device=data_device)
        weights[train_groups["signal"] | train_groups["brake"]] = 1.0 + extra / 4
        weights[train_groups["launch"]] = 1.0 + extra / 2
        weights[train_groups["yield"]] = args.emphasis        # the case the first model failed
    if args.idle_holds != 1.0:
        weights = torch.ones(count, device=data_device) if weights is None else weights
        weights[train_groups["hold_idle"]] = args.idle_holds
    if args.off_route != 1.0:
        # Out of the route's lane and back: passing an obstacle or a slow car. A few seconds in each recorded drive.
        away = torch.cat([_on_route(train["future"][start:start + 65536].float(), train["route"][start:start + 65536])
                          for start in range(0, count, 65536)]).max(dim=1).values > 1.0
        away[:main_count] = False       # Waymo's routes are looser than the simulator's: only the --extra drives count
        print(f"Out of the route's lane in {int(away.sum())} of the extra training samples.", flush=True)
        weights = torch.ones(count, device=data_device) if weights is None else weights
        weights[away] *= args.off_route
    if args.give_way != 1.0:
        weights = torch.ones(count, device=data_device) if weights is None else weights
        weights[train_groups["give_way"]] *= args.give_way
    extra_bends = 0
    if count > main_count:
        # Draw the extra samples as a fixed share of every pass, however few of them there are.
        weights = torch.ones(count, device=data_device) if weights is None else weights
        weights[main_count:] *= (args.extra_share / (1.0 - args.extra_share)
                                 * weights[:main_count].sum() / weights[main_count:].sum())
        if args.pass_v2 and args.passes > 0 and args.pass_bend_share > 0:
            extra_bends = _extra_bend_pool(train, main_count, weights, args.pass_bend_share)

    average = copy.deepcopy(model).eval().requires_grad_(False) if args.ema > 0 else None
    use_aux = bool(args.collision_weight or args.offroad_weight or args.stillness_weight)
    safety_flags = ("stillness_weight", "stable_offroad_heading", "pass_stop_short", "pass_mid_share",
                    "safety_probes", "gates")
    replay = None
    if args.rollout_rows:
        from .rollout_training import RolloutTraining
        replay = RolloutTraining(args)
    score_safety = (any(getattr(args, key) for key in safety_flags) or replay is not None
                    or args.legacy_rollout or args.legacy_rollout_sampling)
    best_epoch = 0
    history, best, best_state = [], float("inf"), None
    step, begun, epoch, done, skipped = 0, time.time(), 0, False, 0
    deadline = time.monotonic() + budget if pool is not None and budget else None
    probed = saved = time.time()
    while not done:
        model.train()
        order = (torch.randperm(count, device=data_device) if weights is None
                 else torch.multinomial(weights, count, replacement=True))
        prepared = (pool.batches(order, args.batch, deadline=deadline, pin_device=device if amp else None)
                    if pool is not None else None)
        running, batches, tick = 0.0, 0, time.time()
        samples, imitation_sum = 0, 0.0
        stillness_sum = 0.
        aux_totals = torch.zeros(5, dtype=torch.float64, device=device) if use_aux else None
        if args.pass_v2:
            target_counts = torch.zeros(11, dtype=torch.long, device=device)
            extra_counts = {key: torch.zeros((), dtype=torch.long, device=device)
                            for key, enabled in (("mid_pass", args.pass_mid_share), ("emergency_pass", args.pass_stop_short),
                                                 ("stop_short", args.pass_stop_short),
                                                 ("stop_short_impossible", args.pass_stop_short)) if enabled}
            exclusions = torch.zeros(8, dtype=torch.long, device=device)
            recovery_requested = recovery_eligible = recovery_checked = 0
        first_passes = ""
        if replay is not None:
            replay.begin_epoch()
        for start in range(0, count, args.batch):
            progress = (time.time() - begun) / budget if budget else step / total_steps
            if progress >= 1.0:
                done = True
                break
            rate = args.lr * min(1.0, progress / 0.05 + 1e-3) * (0.05 + 0.475 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = rate * group["scale"]
            if prepared is None:
                batch = build_training_batch(train, order[start:start + args.batch], args, main_count, clear_to_go)
            else:
                batch = next(prepared, None)
                if batch is None:
                    done = True
                    break
            if replay is not None:
                events = len(replay.collections)
                batch, draw = replay.prepare(batch, order[start:start + args.batch], model, average)
                if len(replay.collections) > events:
                    print("  rollout collection " + json.dumps(replay.collections[-1]), flush=True)
            if prepared is not None:
                batch = to_device(batch, device)
            inputs, future, pass_rows, outcomes = batch
            if args.passes > 0 and start == 0:
                first_passes = f"  pass rows {int(pass_rows.sum())}/{len(future)} in first batch"
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                paths, logits = step_model(**inputs)
            measured = {} if use_aux else None
            geometry = dict(pass_v2=True) if args.pass_v2 else {}
            if args.stillness_weight:
                geometry["stillness_weight"] = args.stillness_weight
            if args.stable_offroad_heading:
                geometry["stable_offroad_heading"] = True
            if args.pass_v2 and not args.no_augment:
                geometry.update(perturbed=outcomes["perturbed"], perturb_pose=outcomes["perturb_pose"])
            loss, _, _ = planning_loss(paths.float(), logits.float(), future, args.sideways, inputs=inputs,
                                       collision_weight=args.collision_weight, offroad_weight=args.offroad_weight,
                                       aux_all_modes=args.aux_all_modes, metrics=measured, **geometry)
            if not torch.isfinite(loss):
                # Never train on a broken batch. If it keeps happening, go back to the best weights and slow down.
                skipped += 1
                if skipped % 20 == 0 and best_state is not None:
                    model.load_state_dict(best_state)
                    args.lr *= 0.5
                    print(f"  {skipped} unusable batches: restored the best weights, learning rate now {args.lr:g}",
                          flush=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale() if replay is not None and amp else None
            scaler.step(optimizer)
            scaler.update()
            if replay is not None and (scale is None or scaler.get_scale() >= scale):
                replay.record_update(draw)
            if average is not None:
                # A running average of the weights: steadier from run to run than wherever the last steps ended.
                keep = min(args.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for kept, fresh in zip(average.parameters(), model.parameters()):
                        kept.lerp_(fresh.detach(), 1.0 - keep)
            batch_loss = float(loss.detach())
            running, batches, step = running + batch_loss, batches + 1, step + 1
            samples += len(future)
            if args.stillness_weight:
                stillness = float(measured["stillness_loss"])
                stillness_sum += stillness * len(future)
                print(f"step {step}  stillness_loss {stillness:.6f} m", flush=True)
            if use_aux:
                batch_terms = torch.stack((measured["imitation_loss"], measured["collision_loss"], measured["offroad_loss"]))
                aux_totals[:3].add_(batch_terms, alpha=len(future))
                aux_totals[3:] += torch.stack((measured["collision_masked"], measured["offroad_masked"]))
            else:
                imitation_sum += batch_loss * len(future)
            if args.pass_v2:
                target_counts[:3] += _pass_mask_counts(inputs, future, outcomes["pass"])
                target_counts[3:8] += torch.stack([outcomes[key].sum() for key in
                                                   ("wait", "stop", "recovery", "extra_bend_pass", "synthetic_bend_pass")])
                target_counts[8] += (outcomes["pass"] & inputs["lane_mask"].all(1)).sum()
                target_counts[9] += outcomes["stationary_stop"].sum()
                target_counts[10] += outcomes["queued_stop"].sum()
                for key, total in extra_counts.items():
                    total += outcomes[key].sum()
                recovery_requested += outcomes["recovery_counts"]["requested"]
                recovery_eligible += outcomes["recovery_counts"]["eligible"]
                recovery_checked += outcomes["recovery_counts"]["checked"]
                if use_aux:
                    exclusions += torch.stack([measured[key] for key in (
                        "collision_follower_rows", "offroad_coverage_masked", "offroad_coverage_partial_rows",
                        "offroad_coverage_full_rows", "offroad_coverage_waypoints", "offroad_total_waypoints",
                        "offroad_supervised_rows", "offroad_supervised_waypoints")]).long()
        if prepared is not None:
            prepared.close()
        if not batches:
            break
        epoch += 1
        model.eval()
        judged = model if average is None else average
        top, every = predict(judged, val, amp=amp)
        ade = float(_ade(top, val["future"]).mean())
        min_ade = float(_ade(every, val["future"][:, None]).min(dim=1).values.mean())
        imitation, collision, offroad, collision_masked, offroad_masked = (
            (aux_totals / samples).tolist() if use_aux else (imitation_sum / samples, 0., 0., 0., 0.))
        history.append(dict(epoch=epoch, loss=running / batches, samples=samples,
                            imitation_loss=imitation, collision_loss=collision, offroad_loss=offroad,
                            collision_masked_fraction=collision_masked if args.collision_weight else None,
                            offroad_masked_fraction=offroad_masked if args.offroad_weight else None,
                            val_ade=ade, val_min_ade=min_ade, seconds=time.time() - tick))
        if replay is not None:
            history[-1]["rollout_training"] = replay.epoch_report()
            print("  rollout buffer " + json.dumps(history[-1]["rollout_training"]["buffer"]), flush=True)
        score, note = ade, ""
        if extra_val is not None:
            extra_ade = float(_ade(predict(judged, extra_val, amp=amp)[0], extra_val["future"]).mean())
            history[-1]["extra_val_ade"] = extra_ade
            score, note = 0.5 * (ade + extra_ade), f"  extra ADE {extra_ade:.3f} m"
        aux_note = f"  collision {collision:.4f} m  offroad {offroad:.4f} m"
        if args.stillness_weight:
            history[-1]["stillness_loss"] = stillness_sum / samples
            aux_note += f"  stillness {stillness_sum / samples:.4f} m"
        if use_aux:
            aux_note = f"  imitation {imitation:.4f}" + aux_note
        if args.collision_weight:
            aux_note += f"  collision masked {collision_masked:.1%}"
        if args.offroad_weight:
            aux_note += f"  offroad masked {offroad_masked:.1%}"
        print(f"epoch {epoch:3d}  loss {running / batches:.4f}{aux_note}  val ADE {ade:.3f} m  "
              f"best-of-{args.modes} {min_ade:.3f} m{note}  {time.time() - tick:.1f} s{first_passes}", flush=True)
        if average is not None or score < best:        # with averaging, the latest average is the model
            best, best_state = score, copy.deepcopy(judged.state_dict())
            best_epoch = epoch
        if args.pass_v2 or time.time() - probed > args.probe_minutes * 60:
            probe = obstacle_probe(judged, val, amp=amp, limit=2000)
            history[-1]["probe"] = probe
            print("  obstacle probe: " + json.dumps({k: round(v, 3) for k, v in probe.items()
                                                    if isinstance(v, float)}), flush=True)
            probed = time.time()
        if args.pass_v2:
            from .pass_probes import pass_probe
            (n, collision_bad, offroad_bad, waits, stops, recovered,
             extra_passes, bent_passes, full_lanes, static_stops, queued_stops) = target_counts.tolist()
            history[-1]["pass_targets"] = dict(passes=n, waits=waits, stops=stops, stationary_obstacle_stops=static_stops,
                                               queued_stops=queued_stops, single_lane_stops=static_stops - queued_stops,
                                               stationary_stops_per_pass=static_stops / n if n else None,
                                               route_recoveries=recovered,
                                               recovery_candidates_checked=recovery_checked,
                                               eligible_recoveries=recovery_eligible, requested_recoveries=recovery_requested,
                                               extra_bend_pool=extra_bends, extra_bend_passes=extra_passes,
                                               synthetic_bend_passes=bent_passes, full_lane_passes=full_lanes,
                                               collision_masked_fraction=collision_bad / n if n else None,
                                               offroad_masked_fraction=offroad_bad / n if n else None)
            history[-1]["pass_targets"].update({key: int(total) for key, total in extra_counts.items()})
            if use_aux:
                (followers, uncovered, partial, complete, covered_points, total_points,
                 supervised, supervised_points) = exclusions.tolist()
                history[-1]["collision_follower_fraction"] = followers / samples if args.collision_weight else None
                history[-1]["offroad_coverage_masked_fraction"] = uncovered / samples if args.offroad_weight else None
                history[-1]["offroad_rows_with_coverage_fraction"] = (complete + partial) / samples if args.offroad_weight else None
                history[-1]["offroad_waypoints_with_coverage_fraction"] = covered_points / total_points if total_points else None
                history[-1]["offroad_supervised_fraction"] = supervised / samples if args.offroad_weight else None
                history[-1]["offroad_supervised_waypoint_fraction"] = supervised_points / total_points if total_points else None
                weighted = args.collision_weight * collision + args.offroad_weight * offroad
                if args.stillness_weight:
                    weighted += args.stillness_weight * history[-1]["stillness_loss"]
                history[-1]["auxiliary_fraction_of_loss"] = weighted / (imitation + weighted) if imitation + weighted else 0.
            history[-1]["pass_probe"] = pass_probe(judged, val, amp=amp)
            print("  pass targets: " + json.dumps(history[-1]["pass_targets"]), flush=True)
            print("  pass probe: " + json.dumps(history[-1]["pass_probe"]), flush=True)
        if score_safety:
            from .planner_probes import torch_predictor, score_probes, evaluate_gates, gate_thresholds
            from .rollout_probe import format_cohort_table
            scored = score_probes(torch_predictor(judged), held, legacy_dynamics=args.legacy_rollout,
                                  legacy_sampling=args.legacy_rollout_sampling)
            history[-1].update(scored)
            hold, rollout = scored["hold_probe"], scored["rollout_probe"]
            print("  hold probe " + json.dumps(hold.get("overall", hold)), flush=True)
            print(format_cohort_table(rollout) if "cohorts" in rollout else json.dumps(rollout), flush=True)
            if args.gates:
                verdict = history[-1]["gates"] = evaluate_gates(hold, rollout, **gate_thresholds(args))
                print("  gates " + ("passed" if verdict["passed"] else "failed") + " " +
                      ", ".join(k for k, v in verdict["gates"].items() if not v["passed"]), flush=True)
        example = inputs_at(val, slice(0, 32)) if args.export_every_epoch else None
        save_epoch(args.out, model, average, history[-1], example, pass_v2=args.pass_v2)
        if time.time() - saved > 300:       # keep something scoreable if the session dies mid-run
            torch.save({"state": best_state, "config": model.config}, args.out / "checkpoint.pt")
            (args.out / "progress.json").write_text(json.dumps(history) + "\n", encoding="utf8")
            current = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            interim = evaluate(model, held, amp=amp, path_holds=score_safety)
            interim["obstacle_probe"] = obstacle_probe(model, held, amp=amp)
            if args.pass_v2:
                interim["pass_probe"] = pass_probe(model, held, amp=amp)
            interim.update(epoch=epoch, minutes=(time.time() - begun) / 60, selection_ade=best)
            model.load_state_dict(current)
            (args.out / "checkpoint-metrics.json").write_text(json.dumps(interim, indent=2) + "\n", encoding="utf8")
            saved = time.time()
        if not budget and step >= total_steps:
            done = True
    if pool is not None:
        pool.close()
    if best_state is None:
        raise SystemExit("Training produced no checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    metrics = evaluate(model, held, amp=amp, path_holds=score_safety)
    if score_safety:
        # These probes used these exact weights and the scoring split, including when best ADE was an earlier epoch.
        for key in ("hold_probe", "rollout_probe", "gates"):
            if key in history[best_epoch - 1]:
                metrics[key] = history[best_epoch - 1][key]
    metrics["obstacle_probe"] = obstacle_probe(model, held, amp=amp)
    if args.pass_v2:
        metrics["pass_probe"] = pass_probe(model, held, amp=amp)
    metrics["scored_on_separate_shards"] = separate
    if extra_val is not None:
        metrics["extra"] = evaluate(model, extra_val, amp=amp, path_holds=score_safety)["model"]
        metrics["extra"]["samples"] = len(extra_val["ego"])

    torch.save({"state": best_state, "config": model.config}, args.out / "checkpoint.pt")
    export_options = dict(pass_v2=True) if args.pass_v2 else {}
    parity = export(model, args.out / "brain.onnx", inputs_at(val, slice(0, 32)), **export_options)
    if parity > 1e-2:
        raise SystemExit(f"ONNX export differs from PyTorch by {parity:.4f}.")
    manifest = args.data / "manifest.json"
    report = dict(
        scene=scene.VERSION, config=model.config, parameters=sum(p.numel() for p in model.parameters()),
        arguments={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                   if (score_safety or not (k in safety_flags or k.startswith("gate_")))
                   and (replay is not None or not k.startswith("rollout_"))
                   and (not k.startswith("legacy_rollout") or v)},
        device=torch.cuda.get_device_name(0) if amp else "cpu", torch=torch.__version__,
        train_samples=count, extra_train_samples=count - main_count, train_situations=group_counts, epochs=epoch, unusable_batches=skipped, steps=step, train_seconds=time.time() - begun,
        total_seconds=time.time() - started, onnx_max_difference=parity,
        onnx_sha256=hashlib.sha256((args.out / "brain.onnx").read_bytes()).hexdigest(),
        data_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None,
        validation=metrics, history=history,
        notice="Derived from the Waymo Open Motion Dataset. Governed by the Waymo Dataset License "
               "Agreement for Non-Commercial Use.")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    headline = {k: metrics[k]["ade"] for k in ("model", "without_agents", "without_controls", "constant_speed")}
    print("ADO_TRAIN_OK " + json.dumps(dict(ade=headline, launch_rate=metrics["model"]["launch_rate"],
                                           brake_rate=metrics["model"]["brake_rate"],
                                           obstacle_probe=metrics["obstacle_probe"],
                                           seconds=round(report["train_seconds"]))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

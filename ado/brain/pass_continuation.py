"""Start imitation examples partway through a certified overtake."""
from typing import NamedTuple

import torch

from . import losses, scene
from .pass_kinematics import within_launch_bound
from .pass_targets import _obeys_limit, label_box_gaps


_SUBSTEPS = 4  # dense samples per training label in pass_targets.design
_DT = scene.FUTURE_DT / _SUBSTEPS


def recovery_clear(inputs):
    """Exclude stopped boxes that occupy the home lane beside or up to 15 m in front of ego."""
    from .train import _pass_coordinates, _pass_point

    boxes = inputs["agents"].float()
    stationary = inputs["agent_mask"] & (boxes[..., 4:6].norm(dim=-1) <= .3)
    if not stationary.any():
        return ~stationary.any(1)
    # Project onto the physical route. The later recovery shifts the start
    # perpendicular to its first tangent, so its home-lane station stays fixed.
    route = inputs["route"].float()
    station, offset = _pass_coordinates(torch.cat((torch.zeros_like(boxes[:, :1, :2]), boxes[..., :2]), 1), route)
    at = station[:, 1:]
    _, tangent = _pass_point(route, at)
    normal = torch.stack((-tangent[..., 1], tangent[..., 0]), -1)
    yaw = boxes[..., 2:4]
    norm = yaw.norm(dim=-1, keepdim=True)
    facing = torch.where(norm > 1e-5, yaw / norm.clamp_min(1e-5), yaw.new_tensor((1., 0.)))
    along = (tangent * facing).sum(-1).abs()
    across = (normal * facing).sum(-1).abs()
    half_length = .5 * (along * boxes[..., 6] + across * boxes[..., 7])
    half_width = .5 * (across * boxes[..., 6] + along * boxes[..., 7])
    relative = at - station[:, :1]
    overlap = offset[:, 1:].abs() <= losses.LANE_HALF_WIDTH + half_width
    near = ((relative + half_length >= -scene.EGO_HALF_LENGTH)
            & (relative - half_length <= 15. + scene.EGO_HALF_LENGTH))
    return ~(stationary & overlap & near).any(1)


class _Trace(NamedTuple):
    rows: torch.Tensor
    poses: torch.Tensor
    heading: torch.Tensor
    travel: torch.Tensor
    end: torch.Tensor  # last point on the designed spline, before extrapolation
    merged: torch.Tensor  # arc length at return to the home lane
    lead: torch.Tensor


def _starting_ticks(route, trace, agents, widest, generator):
    from .train import _pass_coordinates

    horizon = _SUBSTEPS * scene.FUTURE_STEPS
    poses = trace.poses[:, :-horizon]
    station, lateral = _pass_coordinates(poses, route)
    offset = lateral.abs()
    # Keep all 8 labels on the original spline. Its sampler holds the final
    # position past the end, which would otherwise create a sudden stop.
    usable = ((trace.travel[:, horizon:] <= trace.end[:, None])
              & (trace.travel[:, :-horizon] < trace.merged[:, None]) & (offset > .35))
    usable[:, 0] = False
    largest = offset.masked_fill(~usable, -float("inf")).amax(1, keepdim=True)
    # The widest portion often spans several metres. Prefer the tick abreast
    # of the lead (including its displacement since the original launch).
    lead = agents[torch.arange(len(agents), device=agents.device), trace.lead].float()
    ticks = torch.arange(poses.shape[1], device=poses.device)
    lead_pos = lead[:, None, :2] + (_DT * ticks)[None, :, None] * lead[:, None, 4:6]
    lead_at, _ = _pass_coordinates(lead_pos, route)
    peak = (station - lead_at).abs().masked_fill(~usable | (offset < largest - .015), float("inf")).argmin(1)
    random = torch.rand(usable.shape, device=poses.device, generator=generator).masked_fill(~usable, -1).argmax(1)
    return torch.where(widest, peak, random), usable.any(1)


def _rotate(values, heading):
    dims = (len(values),) + (1,) * (values.ndim - 2)
    c, s = heading[:, 0].view(dims), heading[:, 1].view(dims)
    x, y = values.float().unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y), -1)


def _frame(inputs, origin, heading, time, speed, route):
    from .train import _pass_coordinates, _pass_point

    result = dict(inputs)
    ego = inputs["ego"].clone()
    ego[:, 0] = speed
    result["ego"] = ego
    # The normal runtime route starts 3 m past the ego's projection on the
    # navigation route and continues at 3 m intervals. Its encoder extends
    # a short route along the last tangent independently of the future labels.
    here, _ = _pass_coordinates(origin[:, None], route)
    stations = scene.ROUTE_SPACING * torch.arange(1, inputs["route"].shape[1] + 1, device=route.device)
    ahead, _ = _pass_point(route, here + stations[None])
    result["route"] = _rotate(ahead - origin[:, None], heading).to(inputs["route"].dtype)
    agents = inputs["agents"].float().clone()
    position = agents[..., :2] + time[:, None, None] * agents[..., 4:6]
    agents[..., :2] = _rotate(position - origin[:, None], heading)
    agents[..., 2:4] = _rotate(agents[..., 2:4], heading)
    agents[..., 4:6] = _rotate(agents[..., 4:6], heading)
    result["agents"] = torch.where(inputs["agent_mask"][..., None], agents.to(inputs["agents"].dtype), inputs["agents"])
    lanes = _rotate(inputs["lanes"].float() - origin[:, None, None], heading)
    result["lanes"] = torch.where(inputs["lane_mask"][..., None, None], lanes.to(inputs["lanes"].dtype), inputs["lanes"])
    controls = inputs["controls"].clone()
    controls[..., :2] = _rotate(controls[..., :2].float() - origin[:, None], heading)
    # Match scene.pack_controls' distance to the finite route (including its
    # connector), so a signal left far behind loses its on-route flag.
    guide = torch.cat((torch.zeros_like(result["route"][:, :1]), result["route"]), 1).float()
    edge = guide.diff(dim=1)
    delta = controls[..., None, :2].float() - guide[:, None, :-1]
    part = ((delta * edge[:, None]).sum(-1) / edge.square().sum(-1).clamp_min(1e-8)[:, None]).clamp(0, 1)
    controls[..., 6] = (delta - part[..., None] * edge[:, None]).norm(dim=-1).amin(-1) <= scene.ON_ROUTE_M
    result["controls"] = torch.where(inputs["control_mask"][..., None], controls, inputs["controls"])
    return result


def _certify(inputs, target, points, heading, *, holding=False, cruising=False):
    """Check the entire shifted window, including any travel after the original return."""
    from .train import _pass_coordinates

    time = _DT * torch.arange(points.shape[1], device=points.device)
    agents, seen = inputs["agents"].float(), inputs["agent_mask"]
    actual = losses.box_separation(points, heading, time, agents)
    chords = label_box_gaps(target, time, agents)
    clear = (((actual >= .05) & (chords >= .05)) | ~seen[:, None]).all((1, 2))
    centres = losses.ego_circle_centres(target[:, None])
    # A real stopped walker can be closer than the surrogate circle margin.
    # For a stationary ego the dense exact boxes still have to clear for 4 s.
    if not (holding and (target == 0).all()):
        clear &= losses.collision_penalty(centres, agents, seen, pass_v2=True).amax((1, 2)) <= .005
    along = losses.EGO_CELL_LENGTH * heading
    footprint = torch.stack((points - along, points, points + along), dim=-2)
    all_poses = torch.cat((centres, footprint[:, None]), dim=2)
    clear &= losses.footprint_on_lanes(all_poses, inputs["lanes"], inputs["lane_mask"]).all((1, 2))
    controls = inputs["controls"].float()
    if inputs["control_mask"].any() and not holding:
        # Check beside-lane controls on the driven path and signals governing
        # the home route even while the car is offset from its centreline.
        guide = inputs["route"].float()
        station, _ = _pass_coordinates(torch.cat((points, controls[..., :2]), 1), guide)
        path_at, control_at = station.split((points.shape[1], controls.shape[1]), 1)
        horizon = ((control_at >= path_at.amin(1, keepdim=True) - scene.EGO_HALF_LENGTH)
                   & (control_at <= path_at.amax(1, keepdim=True) + scene.EGO_HALF_LENGTH))
        near = torch.cdist(points, controls[..., :2]).amin(1) <= scene.EGO_HALF_LENGTH + 1.
        active = inputs["control_mask"] & (controls[..., 2:6] > 0).any(-1)
        if cruising:
            # Travelling the home lane through its green is permitted once
            # the overtake has finished. Keep all conflicting stop indications.
            green = ((controls[..., 4] > 0) & (controls[..., 6] > 0)
                     & (controls[..., [2, 3, 5]] <= 0).all(-1))
            active &= ~green
        clear &= ~(active & (near | (horizon & (controls[..., 6] > 0)))).any(1)
    ego = inputs["ego"]
    posted = torch.where(ego[:, 2] > 0, ego[:, 1], float("inf"))
    return clear & within_launch_bound(target, ego[:, 0]) & _obeys_limit(target, ego[:, 0], posted)


class PassContinuations:
    """Collect the exact dense poses of successful design proposals in a single batch."""

    def __init__(self):
        self._chunks = []

    def __call__(self, rows, poses, heading, travel, end, merged, lead):
        self._chunks.append(_Trace(rows, poses, heading, travel, end, merged, lead))

    def apply(self, inputs, future, passing, share, *, generator=None):
        applied = torch.zeros_like(passing)
        if not self._chunks or share <= 0:
            return inputs, future, applied
        trace = _Trace(*(torch.cat(values) for values in zip(*self._chunks)))
        choices = passing[trace.rows].nonzero().flatten()
        wanted = min(len(choices), max(0, round(share * len(choices))))
        if not wanted:
            return inputs, future, applied
        choices = choices[torch.randperm(len(choices), device=future.device, generator=generator)]
        result, labels = dict(inputs), future
        count = 0
        for panel in choices.split(min(32, wanted)):
            selected = _Trace(*(x[panel] for x in trace))
            local = {key: value[selected.rows] for key, value in inputs.items()}
            route = torch.cat((torch.zeros_like(local["route"][:, :1]), local["route"]), 1).float()
            row = torch.arange(len(panel), device=future.device)
            tick, possible = _starting_ticks(route, selected, local["agents"], (row + count) % 2 == 0, generator)
            if not possible.any():
                continue
            # The dense spline has a continuously varying velocity. Evaluate
            # speed by a centred difference of its timed arc length (125 ms).
            tick = tick.clamp_min(1)
            speed = (selected.travel[row, tick + 1] - selected.travel[row, tick - 1]) / (2 * _DT)
            origin, direction = selected.poses[row, tick], selected.heading[row, tick]
            window = tick[:, None] + torch.arange(_SUBSTEPS * scene.FUTURE_STEPS + 1, device=tick.device)
            points = _rotate(selected.poses[row[:, None], window] - origin[:, None], direction)
            heading = _rotate(selected.heading[row[:, None], window], direction)
            target = points[:, _SUBSTEPS::_SUBSTEPS].to(future.dtype)
            changed = _frame(local, origin, direction, _DT * tick, speed, route)
            valid = (possible & _certify(changed, target, points, heading)).nonzero().flatten()[:wanted - count]
            if not len(valid):
                continue
            rows = selected.rows[valid]
            for name in ("ego", "route", "controls", "agents", "lanes"):
                if count == 0:
                    result[name] = inputs[name].clone()
                result[name][rows] = changed[name][valid]
            if count == 0:
                labels = future.clone()
            labels[rows] = target[valid]
            applied[rows] = True
            count += len(rows)
            if count == wanted:
                break
        return result, labels, applied

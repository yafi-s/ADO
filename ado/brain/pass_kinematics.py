"""Kinematic checks on the half-second training labels, starting at the true ego origin."""
import torch

from . import scene


REST_MPS = 0.5
LAUNCH_ACCEL = 4.0


def within_launch_bound(path, speed):
    """Check cumulative travel, and the acceleration observable in a launch from rest.

    Chord velocities live at interval midpoints. The first is half a step after the measured
    initial velocity. Subsequent midpoint velocities are one whole step apart.
    """
    dt = scene.FUTURE_DT
    path, speed = path.float(), speed.float().clamp_min(0)
    step = path.diff(dim=1, prepend=torch.zeros_like(path[:, :1]))
    time = dt * torch.arange(1, 1 + path.shape[1], device=path.device)
    reach = speed[:, None] * time + 0.5 * LAUNCH_ACCEL * time.square()
    reachable = (step.norm(dim=-1).cumsum(1) <= reach + 1e-4).all(1)
    velocity = step / dt
    initial = torch.stack((speed, torch.zeros_like(speed)), dim=1)
    first = (velocity[:, 0] - initial).norm(dim=1) <= LAUNCH_ACCEL * dt / 2 + 1e-4
    later = (velocity.diff(dim=1).norm(dim=-1) <= LAUNCH_ACCEL * dt + 1e-4).all(1)
    return reachable & ((speed >= REST_MPS) | (first & later))


def limit_launch(future, speed):
    """Re-time an impossible at-rest target on its original polyline, preserving any initial wait."""
    from .train import _along

    rows = ((speed < REST_MPS) & ~within_launch_bound(future, speed)).nonzero(as_tuple=True)[0]
    if not len(rows):
        return future
    source = future[rows].float()
    path = torch.cat((torch.zeros_like(source[:, :1]), source), dim=1)
    logged = path.diff(dim=1).norm(dim=-1).cumsum(1)
    t = scene.FUTURE_DT * torch.arange(1, 1 + future.shape[1], device=future.device)
    # Keep a stop where the recorded driver stopped. On a clear path accelerate at 2 m/s².
    station = torch.minimum(logged, speed[rows, None] * t + t.square())
    for _ in range(8):
        target, _ = _along(path, station)
        ok = within_launch_bound(target, speed[rows])
        if ok.all():
            break
        # A tight corner or sudden end can still require less speed. Following earlier
        # stations on the same path preserves its shape and bounds lateral acceleration too.
        station = torch.where(ok[:, None], station, station * 0.5)
    return future.index_copy(0, rows, target.to(future.dtype))

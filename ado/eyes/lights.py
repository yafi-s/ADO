"""Where a mapped traffic-light head appears in a camera picture.

The map says where every signal head is, as at Waymo. The eyes do not search
the picture for lights: they look at the patch where the map says a head must
be and read its colour. This module is the geometry of that patch.

CARLA convention throughout (+x forward, +y right, +z up). NumPy only.
"""
import math

import numpy as np

from . import frames

REACH = 80.0                # metres within which a head is looked at
FACING = 0.3                # heads turned further away than this show no lamps and are not looked at
SHARP = "front_optical"     # the front camera's picture before it is reduced, when the rig provides it


def mount_matrix(x, y, z, yaw_deg):
    """Vehicle frame -> the frame of a level camera mounted at (x, y, z) and turned `yaw_deg` clockwise."""
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    out = np.eye(4)
    out[:3, :3] = turn
    out[:3, 3] = -turn @ np.array([x, y, z], dtype=np.float64)
    return out


def project(vertices, to_camera, width, height, hfov_deg=90.0, pad=0.3, least_height=5.0):
    """Pixel rectangle (left, top, right, bottom) around a head whose corners are all in the picture, or None.

    vertices: (8, 3) corners in the frame `to_camera` maps from. pad: share of
    the head's size added on every side. Heads shorter than `least_height` pixels are left out.
    """
    points = np.asarray(vertices, dtype=np.float64)
    forward, right, up = (points @ to_camera[:3, :3].T + to_camera[:3, 3]).T
    if np.any(forward <= 0.5):
        return None
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    u, v = width / 2.0 + focal * right / forward, height / 2.0 - focal * up / forward
    if u.min() < 0 or u.max() > width - 1 or v.min() < 0 or v.max() > height - 1:
        return None
    if v.max() - v.min() < least_height:
        return None
    grow_u, grow_v = pad * (u.max() - u.min()) + 1.0, pad * (v.max() - v.min()) + 1.0
    return (max(0, int(math.floor(u.min() - grow_u))), max(0, int(math.floor(v.min() - grow_v))),
            min(width, int(math.ceil(u.max() + grow_u)) + 1), min(height, int(math.ceil(v.max() + grow_v)) + 1))


def facing(head_centre, camera_position, arrows):
    """How squarely a head's lit side faces the camera, from -1 (its back) to 1.

    arrows: (K, 2) travel directions at the stop lines the light controls. Its
    lamps face the traffic that arrives along those directions.
    """
    sight = np.asarray(head_centre, dtype=np.float64)[:2] - np.asarray(camera_position, dtype=np.float64)[:2]
    length = float(np.hypot(*sight))
    if length < 1e-6 or not len(arrows):
        return 0.0
    return float(np.max(np.asarray(arrows, dtype=np.float64).reshape(-1, 2) @ (sight / length)))


def cutouts(table, pose, pictures, cameras, reach=REACH, least_facing=FACING):
    """Every mapped head that some camera sees whole, cut out of the sharpest picture that shows it.

    table: the tape header's lights (id, stops with travel direction, head corners in the world).
    pose: the vehicle's (x y z pitch yaw roll). pictures: {camera name: RGB array}, with SHARP beside
    "front" when there is one. cameras: {name: mount and size}. Returns a list of (facts, RGB cut-out);
    facts hold the light's id, the head's number, the camera's number in [*cameras, SHARP], the
    rectangle, the distance and how squarely the head faces the car.
    """
    from_world = np.linalg.inv(frames.matrix(*pose))
    here = np.array(pose[:2], dtype=np.float64)
    yaw = math.radians(pose[4])
    names = [*cameras, SHARP]
    found = []
    for row in table:
        arrows = np.array([stop[2:4] for stop in row["stops"]])
        for index, head in enumerate(row["heads"]):
            head = np.asarray(head, dtype=np.float64)
            centre = head.mean(axis=0)
            distance = float(np.hypot(*(centre[:2] - here)))
            if distance > reach or facing(centre, here, arrows) < least_facing:
                continue
            best = None
            for name in names:
                if name not in pictures or (name == "front" and SHARP in pictures):
                    continue
                cam = cameras["front" if name == SHARP else name]
                picture = pictures[name]
                rect = project(head, mount_matrix(cam["x"], cam["y"], cam["z"], cam["yaw"]) @ from_world,
                               picture.shape[1], picture.shape[0], cam["hfov"])
                if rect is not None and (best is None or rect[3] - rect[1] > best[1][3] - best[1][1]):
                    best = (name, rect)
            if best is None:
                continue
            name, (left, top, right, bottom) = best
            cam = cameras["front" if name == SHARP else name]
            eye = here + np.array([cam["x"] * math.cos(yaw) - cam["y"] * math.sin(yaw),
                                   cam["x"] * math.sin(yaw) + cam["y"] * math.cos(yaw)])
            found.append((dict(light=row["id"], head=index, camera=names.index(name), left=left, top=top, right=right,
                               bottom=bottom, distance=distance, facing=facing(centre, eye, arrows)),
                          pictures[name][top:bottom, left:right]))
    return found

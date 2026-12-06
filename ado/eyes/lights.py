"""Where a mapped traffic-light head appears in a camera picture.

The map says where every signal head is, as at Waymo. The eyes do not search
the picture for lights: they look at the patch where the map says a head must
be and read its colour. This module is the geometry of that patch.

CARLA convention throughout (+x forward, +y right, +z up). NumPy only.
"""
import math

import numpy as np

from . import frames

REACH = 100.0               # metres within which a head is looked at (a far-side head is 35 m beyond its stop line)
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


def project(vertices, to_camera, width, height, hfov_deg=90.0, pad=0.3, least_height=4.0, min_top_visible=0.85):
    """Pixel rectangle (left, top, right, bottom) around a head visible in the picture, or None.

    vertices: (8, 3) corners in the frame `to_camera` maps from. pad: share of
    the head's size added on every side. Heads shorter than `least_height` pixels are left out.
    Allows mild top-edge clipping (keeping heads with at least `min_top_visible` of their height
    inside the frame) so overhead signal heads stay readable when stopped close to a stop line.
    """
    points = np.asarray(vertices, dtype=np.float64)
    forward, right, up = (points @ to_camera[:3, :3].T + to_camera[:3, 3]).T
    if np.any(forward <= 0.5):
        return None
    focal = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    u, v = width / 2.0 + focal * right / forward, height / 2.0 - focal * up / forward
    if u.min() < 0 or u.max() > width - 1 or v.max() > height - 1:
        return None
    full_v = float(v.max() - v.min())
    visible_v = float(v.max() - max(0.0, float(v.min())))
    if full_v < least_height or visible_v < least_height or visible_v < min_top_visible * full_v:
        return None
    grow_u, grow_v = pad * (u.max() - u.min()) + 1.0, pad * full_v + 1.0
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
        if not row.get("stops") or not row.get("heads"):
            continue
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
                cam = cameras["front" if name == SHARP and name not in cameras else name]
                picture = pictures[name]
                rect = project(head, mount_matrix(cam["x"], cam["y"], cam["z"], cam["yaw"]) @ from_world,
                               picture.shape[1], picture.shape[0], cam["hfov"])
                if rect is not None and (best is None or rect[3] - rect[1] > best[1][3] - best[1][1]):
                    best = (name, rect)
            if best is None:
                continue
            name, (left, top, right, bottom) = best
            cam = cameras["front" if name == SHARP and name not in cameras else name]
            eye = here + np.array([cam["x"] * math.cos(yaw) - cam["y"] * math.sin(yaw),
                                   cam["x"] * math.sin(yaw) + cam["y"] * math.cos(yaw)])
            found.append((dict(light=row["id"], head=index, camera=names.index(name), left=left, top=top, right=right,
                               bottom=bottom, distance=distance, facing=facing(centre, eye, arrows)),
                          pictures[name][top:bottom, left:right]))
    return found


def in_view(table, x, y, yaw_deg, cameras, least_facing=0.5, reach=REACH, sharp_front=True, least_height=4.0):
    """Which lights have a head some camera can read, from the car's place and heading alone.

    A flat-ground stand-in for `cutouts` that needs no pictures and no height of the car, so it can be
    applied to any recorded drive (ado.brain's scenes hold x, y and yaw only). A head counts when it is
    within `reach`, turned towards the car, inside a camera's angle of view sideways with a small margin,
    far enough ahead of that camera not to be above its picture, and tall enough in pixels.
    Returns {light id: its stop points [(x, y), ...]}.
    """
    yaw = math.radians(yaw_deg)
    here = np.array([x, y], dtype=np.float64)
    seen = {}
    for row in table:
        if not row.get("stops") or not row.get("heads"):
            continue
        arrows = np.array([stop[2:4] for stop in row["stops"]])
        for head in row["heads"]:
            head = np.asarray(head, dtype=np.float64)
            centre, tall = head.mean(axis=0), float(np.ptp(head[:, 2]))
            if np.hypot(*(centre[:2] - here)) > reach or facing(centre, here, arrows) < least_facing:
                continue
            for name, cam in cameras.items():
                turn = yaw + math.radians(cam["yaw"])
                eye = here + np.array([cam["x"] * math.cos(yaw) - cam["y"] * math.sin(yaw),
                                       cam["x"] * math.sin(yaw) + cam["y"] * math.cos(yaw)])
                sight = centre[:2] - eye
                forward = sight[0] * math.cos(turn) + sight[1] * math.sin(turn)
                sideways = -sight[0] * math.sin(turn) + sight[1] * math.cos(turn)
                width = cam["width"] * (2 if name == "front" and sharp_front else 1)
                focal = width / (2.0 * math.tan(math.radians(cam["hfov"]) / 2.0))
                half_height = width * cam["height"] / cam["width"] / 2.0
                if forward <= 0.5 or abs(sideways) / forward > 0.9 * math.tan(math.radians(cam["hfov"]) / 2.0):
                    continue
                if focal * tall / forward < least_height or focal * 5.0 / forward > 0.95 * half_height:
                    continue                          # too small to read, or (hung about 5 m above the camera) over the top edge
                seen[row["id"]] = [tuple(stop[:2]) for stop in row["stops"]]
                break
            if row["id"] in seen:
                break
    return seen

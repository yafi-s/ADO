"""The chase camera's film of a drive, with the path the brain followed drawn on the road.

The pictures are the chase camera's, one per tick, as ado.show.roam kept them. On each, the followed path of that
tick (the planner's own points, 4 s ahead) is laid on the ground as a green band the width of the car, and the
measured speed and the staged hazard under way are written in a corner. Nothing else is added.

The band is placed by plain pinhole geometry from where the camera sits on the car, taking the road as flat at the
height of the car's wheels. On a slope or a crest it therefore sits a little off the road.
"""
import math
import shutil
import subprocess

import numpy as np

BAND_HALF = 1.0             # metres: half the band's width
FPS = 10


def pictures(path):
    """The JPEG pictures of an .mjpeg stream, one after the other, as bytes."""
    with open(path, "rb") as stream:
        data = stream.read()
    at = 0
    while True:
        start = data.find(b"\xff\xd8", at)
        if start < 0:
            return
        end = data.find(b"\xff\xd9", start)
        if end < 0:
            return
        yield data[start:end + 2]
        at = end + 2


def project(points, camera):
    """Points in the car's frame (x ahead, y right, z up from the wheels) -> pixels [u, v] and depth in metres."""
    pitch = math.radians(camera["pitch"])
    forward = np.array([math.cos(pitch), 0.0, math.sin(pitch)])
    up = np.array([-math.sin(pitch), 0.0, math.cos(pitch)])
    rel = np.asarray(points, dtype=np.float64) - np.array([camera["x"], camera.get("y", 0.0), camera["z"]])
    depth = rel @ forward
    focal = camera["width"] / 2 / math.tan(math.radians(camera["fov"]) / 2)
    safe = np.where(depth > 0.1, depth, np.nan)
    u = camera["width"] / 2 + focal * rel[:, 1] / safe
    v = camera["height"] / 2 - focal * (rel @ up) / safe
    return np.column_stack([u, v]), depth


def band(path, offset, camera):
    """The followed path (planner's frame: origin at the middle of the car's box, +x ahead, +y left) -> the pixel
    outline of a band on the road, or None when too little of it is in front of the camera."""
    path = np.asarray(path, dtype=np.float64)
    centre = np.column_stack([path[:, 0] + offset[0], -path[:, 1] + offset[1]])
    centre = np.vstack([[offset[0] + 2.4, offset[1]], centre[centre[:, 0] > offset[0] + 2.6]])   # from the car's nose
    if len(centre) < 2:
        return None
    step = np.gradient(centre, axis=0)
    step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-6)
    normal = np.column_stack([-step[:, 1], step[:, 0]])
    sides = [np.column_stack([centre + sign * BAND_HALF * normal, np.zeros(len(centre))]) for sign in (-1, 1)]
    left, depth_l = project(sides[0], camera)
    right, depth_r = project(sides[1], camera)
    if min(depth_l.min(), depth_r.min()) <= 0.1:
        return None
    return np.vstack([left, right[::-1]]).round().astype(np.int32)


def film(stream, target, ticks, trace, offset, camera, threads=2):
    """stream: chase.mjpeg. ticks: the capture's per-tick rows (with `plan`). trace: the drive's trace rows."""
    import cv2
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is needed to make the chase film.")
    size = f"{camera['width']}x{camera['height']}"
    encoder = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-threads", str(threads), "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", size, "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)
    count = 0
    try:
        for jpeg, tick, row in zip(pictures(stream), ticks, trace):
            picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            plan = tick.get("plan")
            outline = band(plan["paths"][plan["chosen"]], offset, camera) if plan else None
            if outline is not None:
                layer = picture.copy()
                cv2.fillPoly(layer, [outline], (150, 215, 60), lineType=cv2.LINE_AA)
                picture = cv2.addWeighted(layer, 0.45, picture, 0.55, 0)
                cv2.polylines(picture, [outline], True, (170, 235, 90), 2, cv2.LINE_AA)
            lines = [(f"{max(0, round(row['speed_mps'] * 3.6))} km/h", (28, 56), 1.3)]
            if row.get("phase"):
                lines.append((f"Hazard: {row['phase']}", (28, camera["height"] - 28), 0.9))
            for text, where, scale in lines:
                cv2.putText(picture, text, where, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(picture, text, where, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)
            encoder.stdin.write(picture.tobytes())
            count += 1
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code:
        raise RuntimeError(f"FFmpeg could not write {target} (exit {code}).")
    return count

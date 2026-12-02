"""Draw the planner's candidate paths onto a filmed student drive and encode it.

    python -m ado.brain.overlay <drive folder> <brain.onnx> <out.mp4> [first_tick last_tick]

The drive folder is one written by `python -m ado.brain.city student --film --record`.
The chosen path is green and the other candidates grey. Needs ffmpeg on the PATH.
"""
import gzip, json, math, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import carla

from . import sim
from .runtime import Planner

folder, model, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W, H, FOV = 1920, 1080, 78.0
focal = W / (2.0 * math.tan(math.radians(FOV) / 2.0))
xodr = next(Path(__file__).resolve().parents[2].glob(".local/carla-1.0/**/Town03_Opt.xodr"))
header, rows = sim.load_recording(folder / "scenes.jsonl.gz")
with gzip.open(folder / "trace.jsonl.gz", "rt", encoding="utf8") as f:
    trace = [json.loads(line) for line in f]
frames = {row["camera_frame"]: row for row in json.loads((folder / "chase-frames.json").read_text(encoding="utf8"))}
summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
path, offset = sim.mirror(header["route"]), header["offset"]
planner = Planner(model)
road_map = carla.Map("Town03_Opt", xodr.read_text(encoding="utf8"))
pieces = sim.map_lane_pieces(road_map, pass_v2=header.get("pass_v2", planner.pass_v2))
first, last = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, len(trace))


def rotation(pose):
    """CARLA (UE) rotation matrix: columns are the camera's forward, right, up in world axes."""
    cy, sy = math.cos(math.radians(pose["yaw"])), math.sin(math.radians(pose["yaw"]))
    cp, sp = math.cos(math.radians(pose["pitch"])), math.sin(math.radians(pose["pitch"]))
    cr, sr = math.cos(math.radians(pose["roll"])), math.sin(math.radians(pose["roll"]))
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                     [sp, -cp * sr, cp * cr]])


def project(points, pose):
    """World points (N, 3) -> pixel (N, 2) and depth along the view."""
    local = (points - np.array([pose["x"], pose["y"], pose["z"]])) @ rotation(pose)      # forward, right, up
    depth = local[:, 0]
    safe = np.maximum(depth, 1e-3)
    return np.column_stack([W / 2 + focal * local[:, 1] / safe, H / 2 - focal * local[:, 2] / safe]), depth


def draw(image, world_xy, z, pose, colour, width):
    dense = np.column_stack([np.interp(np.linspace(0, len(world_xy) - 1, 60), np.arange(len(world_xy)), world_xy[:, k]) for k in (0, 1)])
    pixels, depth = project(np.column_stack([dense, np.full(len(dense), z)]), pose)
    for a, b, da, db in zip(pixels[:-1], pixels[1:], depth[:-1], depth[1:]):
        if da > 1.0 and db > 1.0:
            cv2.line(image, tuple(int(v) for v in a), tuple(int(v) for v in b), colour, width, cv2.LINE_AA)


encoder = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-framerate", "10", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "25",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
events = sorted(summary["events"], key=lambda e: e["station_m"])
with (folder / "chase.mjpeg").open("rb") as stream:
    for tick in range(first, min(last, len(trace), len(rows))):
        row, shot = trace[tick], frames[trace[tick]["frame"]]
        stream.seek(shot["offset"])
        image = cv2.imdecode(np.frombuffer(stream.read(shot["size"]), np.uint8), cv2.IMREAD_COLOR)
        sample = sim.pack(rows[tick], offset, pieces, path)
        if sample is not None:
            paths, confidence = planner.plan(sample)
            chosen = int(confidence.argmax())
            z = shot["ego_pose"]["z"] + 0.05
            overlay = image.copy()
            for k in np.argsort(confidence):
                points = sim.mirror(sample["frame"].world(np.vstack([[0.0, 0.0], paths[k]])))
                if k != chosen and np.hypot(*(points[-1] - points[0])) > 0.5:
                    draw(overlay, points, z, shot["camera_pose"], (235, 235, 235), 2)
            points = sim.mirror(sample["frame"].world(np.vstack([[0.0, 0.0], paths[chosen]])))
            if np.hypot(*(points[-1] - points[0])) > 0.5:
                draw(overlay, points, z, shot["camera_pose"], (120, 255, 60), 7)
            image = cv2.addWeighted(overlay, 0.75, image, 0.25, 0)
        done = sum(e.get("passed_s") is not None and e["passed_s"] <= row["sim_time"] for e in events)
        cv2.rectangle(image, (0, 0), (W, 64), (20, 20, 20), -1)
        text = (f"ADO learned planner, simulator ground truth, no cameras    {row['sim_time']:5.1f} s    "
                f"{row['progress_m']:5.0f} / {row['route_length_m']:.0f} m    {row['speed_mps'] * 3.6:4.1f} km/h    "
                f"encounters passed {done}/{len(events)}")
        cv2.putText(image, text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(image, str(row.get("phase", "")), (24, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (240, 240, 240), 2, cv2.LINE_AA)
        encoder.stdin.write(image.tobytes())
encoder.stdin.close()
raise SystemExit(encoder.wait())

"""One place where sensor data and ground truth are brought into the planner's ego frame.

The planner's frame (ado.brain.scene) has its origin at the centre of the
ego's bounding box, +x forward and +y LEFT. The simulator and its sensors are
left-handed (+y right, yaw in degrees clockwise). The eyes work in the
planner's frame from the first step, so what they output needs no further
conversion, and `to_actors` writes it back in the plain CARLA rows that
ado.brain.sim.pack reads.

A "box" row here is (x, y, heading, vx, vy, length, width, kind): metres and
radians in the ego frame, velocity over the ground expressed along the ego's
axes, and kind an index into KINDS.

NumPy only.
"""
import math

import numpy as np

from ado.brain import scene, sim

KINDS = ("vehicle", "pedestrian", "cyclist", "object")
BOX = 8


def boxes(raw, offset):
    """Ground truth of one tick (SceneReader.raw()) -> (N, 8) box rows, in the order of raw["actors"]."""
    x, y, yaw = raw["ego"][:3]
    frame = sim.ego_frame(x, y, yaw, *offset[:2])
    out = np.zeros((len(raw["actors"]), BOX), np.float64)
    for index, row in enumerate(raw["actors"]):
        kind, px, py, heading, vx, vy, length, width = sim.agent_row(*row)
        out[index, 0:2] = frame.points([px, py])
        out[index, 2] = scene.wrap(heading - frame.heading)
        out[index, 3:5] = frame.vectors([vx, vy])
        out[index, 5:7] = length, width
        out[index, 7] = KINDS.index(kind)
    return out


def to_actors(rows, ego, offset):
    """Box rows in the ego frame -> road users as SceneReader.raw() lists them (CARLA numbers).

    ego: raw["ego"] of the tick. Positions are written as box centres with no
    further offset, which is what the planner's packer uses in the end.
    """
    x, y, yaw = ego[:3]
    frame = sim.ego_frame(x, y, yaw, *offset[:2])
    actors = []
    for row in np.asarray(rows, dtype=np.float64).reshape(-1, BOX):
        wx, wy = frame.world(row[0:2])
        vx, vy = frame.world(row[3:5]) - frame.origin
        heading = row[2] + frame.heading
        actors.append([KINDS[int(row[7])], round(float(wx), 3), round(float(-wy), 3),
                       round(math.degrees(-heading), 3), round(float(vx), 3), round(float(-vy), 3),
                       round(float(row[5]) / 2.0, 3), round(float(row[6]) / 2.0, 3), 0.0, 0.0])
    return actors


def matrix(x, y, z, pitch, yaw, roll):
    """CARLA's 4x4 matrix of a pose (degrees): the pose's own frame -> the frame it is given in."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
                     [sp, -cp * sr, cp * cr, z],
                     [0.0, 0.0, 0.0, 1.0]])


def to_ego(points, lidar, offset):
    """Lidar points (N, 3+) in the lidar's frame -> the same points in the planner's ego frame.

    lidar: the mount from the tape header (x, y, z on the car, level, facing forward). z comes out as
    height above the ego's origin, which sits at road level.
    """
    out = np.array(points, dtype=np.float32, copy=True)
    out[:, 0] += lidar["x"] - offset[0]
    out[:, 1] = -(out[:, 1] + lidar["y"] - offset[1])
    out[:, 2] += lidar["z"]
    return out


def carried(points, pose_then, pose_now):
    """Points seen from the car at an earlier pose, as they lie relative to the car now (CARLA vehicle frame).

    pose_then, pose_now: (x, y, z, pitch, yaw, roll) of the vehicle in the world, as the tape's truth gives them.
    Things that stood still land where they are now. Things that moved are left behind by how far they moved.
    """
    move = np.linalg.inv(matrix(*pose_now)) @ matrix(*pose_then)
    out = np.array(points, dtype=np.float32, copy=True)
    out[:, :3] = out[:, :3] @ move[:3, :3].T.astype(np.float32) + move[:3, 3].astype(np.float32)
    return out

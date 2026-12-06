"""Follow detections from tick to tick, so each road user keeps one identity, a steady box and a velocity.

The detector answers every tick afresh: boxes flicker, a parked car's heading
can come out reversed, and a walker hidden for half a second vanishes. The
planner was trained on Waymo's tracked object lists, which do none of that.
This tracker is the layer between: it pairs each tick's boxes with the tracks
it holds (nearest first), filters position and velocity, settles which way a
box points, and carries a track through a short gap.

It is hand-written bookkeeping with no knowledge of roads or rules. Tracks
live in a fixed world frame (right-handed, the planner's axes), so the car's
own motion does not smear them. NumPy only.
"""
import math

import numpy as np

from ado.brain import scene

from . import frames

DT = 0.1
VEHICLE = frames.KINDS.index("vehicle")
OBJECT = frames.KINDS.index("object")
PEDESTRIAN = frames.KINDS.index("pedestrian")


class Track:
    def __init__(self, ident, box, score):
        self.id = ident
        self.state = np.array([box[0], box[1], box[3], box[4]], dtype=np.float64)        # x y vx vy
        kind = int(box[7])
        if kind == OBJECT:
            self.state[2:4] = 0.0
        elif kind == PEDESTRIAN and self.speed > 4.5:
            self.state[2:4] *= 4.5 / self.speed
        self.spread = np.diag([0.5, 0.5, 4.0, 4.0])
        self.heading = float(box[2])
        self.size = np.array(box[5:7], dtype=np.float64)
        self.votes = np.zeros(len(frames.KINDS))
        self.votes[kind] = score
        self.score, self.hits, self.missed, self.age = float(score), 1, 0, 0
        self.turned = 0.0           # weight of detections that point the other way, less those that agree
        self.walked = False         # a walker that has been seen walking: its heading is then known from that
        self._reconfirm = False     # woken from dormant re-ID memory; must hit again quickly to keep coasting

    @property
    def kind(self):
        return int(self.votes.argmax())

    @property
    def speed(self):
        return float(np.hypot(self.state[2], self.state[3]))


class Tracker:
    """update() takes one tick's detections in the ego frame and returns the tracked boxes in the ego frame."""
    SETTLED = 3.0               # the most weight a box's direction can gather: about three near, confident looks

    def __init__(self, born=0.4, kept=0.2, patience=8, shown_after=2, reach=95.0, drift=(0.03, 0.25), doubt=(0.12, 4.0),
                 reid=18, weak_confirm=4, report_patience=None):
        """drift: how far a road user's place (m) and velocity (m/s) may stray from steady motion within a tick.
        doubt: how far off one detection's place and velocity may be. The detector places a box within about
        0.1 m but its word on velocity can be well off (it reported a car doing 1.6 m/s as doing 2.8), so velocity
        is left to come almost wholly from how the tracked place moves."""
        self.born, self.kept, self.patience, self.shown_after, self.reach = born, kept, patience, shown_after, reach
        self.reid = max(int(patience), int(reid))
        self.weak_confirm = int(weak_confirm)
        self.report_patience = (min(patience, 6) if patience == 8 else patience) if report_patience is None else int(report_patience)
        self.tracks, self._next = [], 1
        move = np.eye(4)
        move[0, 2] = move[1, 3] = DT
        self._move = move
        self._drift = np.diag([drift[0], drift[0], drift[1], drift[1]]) ** 2
        self._doubt = np.diag([doubt[0], doubt[0], doubt[1], doubt[1]]) ** 2

    def update(self, boxes, frame):
        """boxes: (N, 9) from bev.decode, ego frame. frame: scene.Frame of the ego now. -> (rows (M, 9), ids (M,)).

        The last column of a returned row is the track's confidence. Rows are in the ego frame of `frame`.
        """
        seen = self._to_world(np.asarray(boxes, dtype=np.float64).reshape(-1, frames.BOX + 1), frame)
        for track in self.tracks:
            if track.kind == OBJECT:
                track.state[2:4] = 0.0
            elif track.missed >= self.patience:
                track.state[2:4] *= 0.5
            elif track.missed > 3:
                track.state[2:4] *= 0.85
            if track.missed < self.patience:
                track.state = self._move @ track.state
            track.spread = self._move @ track.spread @ self._move.T + self._drift
            track.age += 1
        pairs = self._pair(seen)
        taken = set()
        for t, d in pairs:
            track = self.tracks[t]
            was_dormant = track.missed > self.patience
            self._absorb(track, seen[d], float(np.hypot(*(seen[d, :2] - frame.origin))))
            track._reconfirm = was_dormant
            taken.add(d)
        paired = {t for t, _ in pairs}
        for index, track in enumerate(self.tracks):
            if index not in paired:
                track.missed += 1
                track.score *= 0.9
        for d, box in enumerate(seen):
            if d not in taken and box[8] >= self.born:
                if self._has_duplicate(box):
                    continue
                self.tracks.append(Track(self._next, box, box[8]))
                self.tracks[-1].turned = -self._say(box, float(np.hypot(*(box[:2] - frame.origin))))
                self._next += 1
        origin = frame.origin
        kept = []
        for t in self.tracks:
            if np.hypot(*(t.state[:2] - origin)) > self.reach:
                continue
            if t._reconfirm and t.missed > 1:
                continue
            limit = self.reid if t.hits >= 5 else (self.patience if t.hits >= self.shown_after else 1)
            if t.missed <= limit:
                kept.append(t)
        self.tracks = kept
        return self._report(frame)

    def _has_duplicate(self, box):
        """True when an active track already covers this physical road user or cone."""
        kind, score = int(box[7]), float(box[8])
        for t in self.tracks:
            if t.missed > 3:
                continue
            dist = math.hypot(box[0] - t.state[0], box[1] - t.state[1])
            if kind == VEHICLE and t.kind == VEHICLE:
                if dist < max(1.5, 0.45 * float(t.size.max())):
                    return True
            elif dist < 0.85 and not (kind == t.kind and kind in (PEDESTRIAN, OBJECT) and score >= 0.70 and dist >= 0.65):
                return True
        return False

    def _to_world(self, boxes, frame):
        out = boxes.copy()
        if len(out):
            out[:, 0:2] = frame.world(boxes[:, 0:2])
            out[:, 3:5] = frame.world(boxes[:, 3:5]) - frame.origin
            out[:, 2] = boxes[:, 2] + frame.heading
        return out

    def _pair(self, seen):
        """Nearest pairs first. A detection may claim a track only within a gate that grows with the track's size and speed."""
        if not self.tracks or not len(seen):
            return []
        candidates = []
        for t, track in enumerate(self.tracks):
            dormant = track.missed > self.patience
            if dormant:
                gate = max(1.2, 0.35 * float(track.size.max()))
            else:
                miss_grow = 0.0 if track.kind == OBJECT else 0.15 * min(track.missed, 6)
                gate = max(1.2, 0.5 * float(track.size.max())) + 0.15 * track.speed + miss_grow
            gaps = np.hypot(*(seen[:, :2] - track.state[:2]).T)
            for d in np.flatnonzero(gaps <= gate):
                det_kind = int(seen[d, 7])
                if (det_kind == VEHICLE) != (track.kind == VEHICLE) and det_kind != 2 and track.kind != 2:
                    continue
                other = 0.0 if det_kind == track.kind else 0.75
                if dormant and (other > 0.0 or seen[d, 8] < self.born):
                    continue
                miss_pen = 0.12 * min(track.missed, 6) + (0.25 if track.hits < self.shown_after else 0.0)
                candidates.append((gaps[d] + other + miss_pen, t, int(d)))
        pairs, used_t, used_d = [], set(), set()
        for _, t, d in sorted(candidates):
            if t not in used_t and d not in used_d:
                pairs.append((t, d))
                used_t.add(t)
                used_d.add(d)
        return pairs

    @staticmethod
    def _say(box, distance):
        """How much one detection's word on which way a box points is worth: a near, confident one counts most."""
        return float(box[8]) * min(1.0, (25.0 / max(distance, 1.0)) ** 2)

    def _absorb(self, track, box, distance):
        vx, vy = (0.0, 0.0) if int(box[7]) == OBJECT else (box[3], box[4])
        measured = np.array([box[0], box[1], vx, vy])
        still_vehicle = (track.kind == VEHICLE and track.hits >= 4 and track.speed < 0.25
                         and math.hypot(box[0] - track.state[0], box[1] - track.state[1]) < 0.14
                         and math.hypot(vx, vy) < 0.6)
        if still_vehicle:
            # Damp single-frame lidar micro-jitter on parked/stopped cars so they sit rock-solid.
            track.state[:2] += 0.20 * (measured[:2] - track.state[:2])
            track.state[2:4] *= 0.5
        else:
            gain = track.spread @ np.linalg.inv(track.spread + self._doubt)
            track.state = track.state + gain @ (measured - track.state)
            track.spread = (np.eye(4) - gain) @ track.spread
        track.votes *= 0.92
        track.votes[int(box[7])] += box[8]
        if track.kind == OBJECT:
            track.state[2:4] = 0.0
        size_alpha = 0.08 if track.hits >= 5 else 0.2
        track.size += size_alpha * (box[5:7] - track.size)
        track.score = max(float(box[8]), 0.7 * track.score + 0.3 * float(box[8]))
        track.hits += 1
        track.missed = 0
        # Which way the box points. From a few far returns the detector cannot tell a standing car's nose from its
        # tail, so a box may arrive turned half a circle. A moving road user points the way it goes. A standing one
        # keeps the way it pointed until detections that say otherwise outweigh those that agreed: a first far
        # guess is then overturned by a few near looks, and one stray box turns nothing.
        heading = float(box[2])
        moving = track.speed > (0.6 if track.kind == PEDESTRIAN else 1.5)       # a walker faces the way it walks
        if track.kind == PEDESTRIAN and (moving or track.walked):
            # A walker's box is a square: the detector's word on which way it faces is a guess. It faces the way
            # it walks, and one that has stopped is taken to face the way it last walked.
            if moving:
                towards = math.atan2(track.state[3], track.state[2])
                track.heading = scene.wrap(track.heading + 0.3 * scene.wrap(towards - track.heading))
                track.walked = True
            return
        if moving:
            towards = math.atan2(track.state[3], track.state[2])
            if abs(scene.wrap(track.heading - towards)) > math.pi / 2:
                track.heading = scene.wrap(track.heading + math.pi)
            track.turned = -self.SETTLED
        else:
            against = abs(scene.wrap(heading - track.heading)) > math.pi / 2
            track.turned = float(np.clip(track.turned + (1.0 if against else -1.0) * self._say(box, distance),
                                         -self.SETTLED, self.SETTLED))
            if track.turned > 0.0:
                track.heading = scene.wrap(track.heading + math.pi)
                track.turned = -self._say(box, distance)
        if abs(scene.wrap(heading - track.heading)) > math.pi / 2:
            heading += math.pi
        delta = scene.wrap(heading - track.heading)
        if not moving and track.hits >= 3:
            if abs(delta) >= 0.025:
                track.heading = scene.wrap(track.heading + 0.15 * delta)
        else:
            track.heading = scene.wrap(track.heading + (0.35 if moving else 0.5) * delta)

    def _report(self, frame):
        shown = [t for t in self.tracks
                 if t.missed <= self.report_patience and t.hits >= self.shown_after and t.score >= self.kept
                 and not (self.weak_confirm > self.shown_after and t.kind in (VEHICLE, PEDESTRIAN, OBJECT)
                          and t.score < 0.50 and t.speed < 0.35 and t.hits < self.weak_confirm)]
        rows = np.zeros((len(shown), frames.BOX + 1))
        for index, track in enumerate(shown):
            velocity = track.state[2:4].copy()
            if track.kind == OBJECT or track.speed < 0.25:
                velocity[:] = 0.0                                   # a cone does not creep
            rows[index, 0:2] = frame.points(track.state[:2])
            rows[index, 2] = scene.wrap(track.heading - frame.heading)
            rows[index, 3:5] = frame.vectors(velocity)
            rows[index, 5:7] = track.size
            rows[index, 7] = track.kind
            rows[index, 8] = track.score
        return rows, np.array([t.id for t in shown], dtype=np.int64)

"""The detector network: a bird's-eye grid in (ado.eyes.bev.raster), box answers out (ado.eyes.bev.decode).

A plain convolutional network. It looks at the grid at three scales (cells of
0.5, 1 and 2 m) so it can see both a cone and a whole bus with its trail, and
answers at the finest. Nothing in it knows the map, the route or the planner.

PyTorch is needed only here and in the trainer. On the car the exported ONNX
file runs through onnxruntime (ado.eyes.runtime).
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import bev


def _conv(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _conv(width, width)
        self.second = nn.Sequential(nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return F.relu(x + self.second(self.first(x)))


class Detector(nn.Module):
    def __init__(self, channels=bev.CHANNELS, width=48, depth=(2, 3, 3)):
        super().__init__()
        self.stem = nn.Sequential(_conv(channels, 24), _conv(24, width, 2))
        self.fine = nn.Sequential(*[Block(width) for _ in range(depth[0])])
        self.middle = nn.Sequential(_conv(width, 2 * width, 2), *[Block(2 * width) for _ in range(depth[1])])
        self.coarse = nn.Sequential(_conv(2 * width, 4 * width, 2), *[Block(4 * width) for _ in range(depth[2])])
        self.up_middle = _conv(4 * width, 2 * width)
        self.up_fine = _conv(2 * width, width)
        self.mix = _conv(width, 64)
        self.heat = nn.Conv2d(64, bev.KINDS, 1)
        self.answers = nn.Conv2d(64, bev.ANSWERS, 1)
        nn.init.constant_(self.heat.bias, -4.6)          # start from "almost nothing is a box centre"

    def forward(self, grid):
        """grid: (B, CHANNELS, ROWS, COLUMNS) -> heat logits (B, KINDS, R, C), answers (B, ANSWERS, R, C)."""
        fine = self.fine(self.stem(grid))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        middle = middle + self.up_middle(F.interpolate(coarse, size=middle.shape[-2:], mode="nearest"))
        fine = fine + self.up_fine(F.interpolate(middle, size=fine.shape[-2:], mode="nearest"))
        mixed = self.mix(fine)
        return self.heat(mixed), self.answers(mixed)


class Exported(nn.Module):
    """What the ONNX file computes: probabilities instead of logits, so the car-side code needs no maths library."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, grid):
        heat, answers = self.detector(grid)
        return torch.sigmoid(heat), answers


def loss(heat_logits, answers, target_heat, target_answers, centres, judged, velocity_weight=2.0):
    """Centre-heatmap loss (penalty-reduced focal loss with cross-class exclusion & false-positive suppression)
    plus L1 on the answers at true centres.

    judged: 0 where a barely seen thing sits, so neither answer is punished there; cells where another
    class has a confirmed GT centre remain judged for cross-class exclusion. Returns (total, parts).
    """
    probability = torch.sigmoid(heat_logits).clamp(1e-4, 1 - 1e-4)
    positive = (target_heat >= 0.999).float()
    # Class-balanced positive/negative weights: boost object/cyclist recall and suppress phantom
    # pedestrian/object/cyclist false positives on streetlamps, trees, and cones.
    pos_w = heat_logits.new_tensor([1.0, 1.0, 1.45, 1.75]).view(1, -1, 1, 1)
    neg_w = heat_logits.new_tensor([1.0, 1.55, 1.25, 1.30]).view(1, -1, 1, 1)
    # Cross-class exclusion: where any other class has an exact GT centre, strongly push this class down
    # and keep those cells judged even if a nearby barely-seen box's neighbourhood masked `judged`.
    other_pos = (positive.sum(dim=1, keepdim=True) - positive).clamp(0.0, 1.0)
    cross_boost = 1.0 + 3.0 * other_pos
    effective_judged = torch.maximum(judged, other_pos)
    found = -torch.log(probability) * (1 - probability) ** 2 * positive * pos_w
    quiet = -torch.log(1 - probability) * probability ** 2 * (1 - target_heat) ** 4 * (1 - positive) * neg_w * cross_boost
    count = positive.sum().clamp(min=1.0)
    heat = ((found + quiet) * effective_judged).sum() / count
    weights = answers.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, velocity_weight, velocity_weight]).view(1, -1, 1, 1)
    mask = centres.unsqueeze(1)
    boxes = (F.l1_loss(answers, target_answers, reduction="none") * weights * mask).sum() / mask.sum().clamp(min=1.0)
    return heat + boxes, dict(heat=float(heat.detach()), boxes=float(boxes.detach()))


class LampReader(nn.Module):
    """Reads the colour of one traffic-light head from a small cut-out. Answers: ado.eyes.runtime.LAMPS."""

    def __init__(self, classes=4):
        super().__init__()
        self.body = nn.Sequential(_conv(3, 16), nn.MaxPool2d(2), _conv(16, 32), nn.MaxPool2d(2), _conv(32, 48),
                                  nn.AdaptiveAvgPool2d((3, 1)), nn.Flatten(), nn.Linear(48 * 3, classes))

    def forward(self, picture):
        """picture: (B, 3, 48, 24) RGB scaled to 0..1."""
        return self.body(picture)

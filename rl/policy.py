"""The network that drives, and the fixed rule it is compared with."""
import numpy as np
from torch import nn

from .env import LEFT, RIGHT, SENSOR_MAX, STRAIGHT


class Scale(nn.Module):
    """Metres to the range 0 to 1."""
    def forward(self, x):
        return x / SENSOR_MAX


def make_net(hidden=16):
    return nn.Sequential(
        Scale(),
        nn.Linear(3, hidden), nn.Tanh(),
        nn.Linear(hidden, 3), nn.Softmax(dim=-1),
    )


def open_side_rule(distances, threshold):
    """No learning: turn toward the side with more room."""
    diff = distances[:, 0] - distances[:, 2]
    return np.where(diff > threshold, LEFT, np.where(diff < -threshold, RIGHT, STRAIGHT))

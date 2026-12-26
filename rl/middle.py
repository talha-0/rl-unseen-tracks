"""A driver with no learning that only tries to stay in the middle of the road.

It sees the same three distances as the networks. When the left and right
readings match, the car is in the middle and pointing along the road. It also
remembers its last reading, so it can ease off while the error is shrinking
(the P and D of a PID controller)."""
import numpy as np

from .env import LEFT, RIGHT, STRAIGHT


class StayInMiddle:
    def __init__(self, threshold, damping):
        self.threshold, self.damping, self.last = threshold, damping, None

    def __call__(self, distances):
        error = distances[:, 0] - distances[:, 2]            # positive: more room on the left
        change = 0 if self.last is None else error - self.last
        self.last = error
        want = error + self.damping * change
        return np.where(want > self.threshold, LEFT, np.where(want < -self.threshold, RIGHT, STRAIGHT))

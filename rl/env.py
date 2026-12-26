"""Many cars driving at once. Each car only ever sees three distances."""
import numpy as np
from numba import njit

SPEED = 10.0        # m/s, never changes
DT = 0.1            # s, so one decision every metre
TURN = 0.15         # radians per decision when turning
CAR_RADIUS = 0.8    # m, crash when the car's centre is closer than this to a wall
SENSOR_ANGLES = np.array([np.pi / 4, 0.0, -np.pi / 4])   # left, ahead, right
SENSOR_MAX = 40.0   # m
CHECKPOINT, CRASH = 1.0, -5.0
LEFT, STRAIGHT, RIGHT = 0, 1, 2
STEER = np.array([TURN, 0.0, -TURN])


@njit(cache=True)
def ray_distances(pos, angle, a, b):
    """Distance from each car along each ray to the nearest wall.

    pos (n, 2), angle (n, rays), wall pieces from a to b (n, pieces, 2)."""
    n, rays = angle.shape
    out = np.full((n, rays), SENSOR_MAX)
    for i in range(n):
        x, y = pos[i]
        for r in range(rays):
            dx, dy = np.cos(angle[i, r]), np.sin(angle[i, r])
            best = SENSOR_MAX
            for k in range(a.shape[1]):
                ax, ay = a[i, k, 0] - x, a[i, k, 1] - y
                ex, ey = b[i, k, 0] - a[i, k, 0], b[i, k, 1] - a[i, k, 1]
                den = dx * ey - dy * ex
                if den == 0:
                    continue
                t = (ax * ey - ay * ex) / den        # metres along the ray
                if t < 0 or t >= best:
                    continue
                u = (ax * dy - ay * dx) / den        # position along the wall piece
                if 0 <= u <= 1:
                    best = t
            out[i, r] = best
    return out


@njit(cache=True)
def nearest_point(pos, center, track_of):
    """Index of the closest centre line point for each car."""
    out = np.empty(len(pos), np.int64)
    for i in range(len(pos)):
        c = center[track_of[i]]
        best = np.inf
        for k in range(len(c)):
            d = (pos[i, 0] - c[k, 0]) ** 2 + (pos[i, 1] - c[k, 1]) ** 2
            if d < best:
                best, out[i] = d, k
    return out


class Cars:
    def __init__(self, tracks, n_cars, seed, jitter=True):
        self.tracks = tracks
        self.n = n_cars
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter
        self.track_of = np.arange(n_cars) % len(tracks)
        self.center = np.stack([t.center for t in tracks])
        self.tangent = np.stack([t.tangent for t in tracks])
        self.normal = np.stack([t.normal for t in tracks])
        self.half = np.array([t.width / 2 for t in tracks])[self.track_of]
        self.length = np.array([t.length for t in tracks])[self.track_of]
        self.gap = self.length / np.array([t.n_checkpoints for t in tracks])[self.track_of]
        a = np.stack([np.concatenate([t.left, t.right]) for t in tracks])
        b = np.stack([np.concatenate([np.roll(t.left, -1, 0), np.roll(t.right, -1, 0)]) for t in tracks])
        self.wall_a, self.wall_b = a[self.track_of], b[self.track_of]
        self.pos = np.zeros((n_cars, 2))
        self.heading = np.zeros(n_cars)
        self.progress = np.zeros(n_cars)      # metres driven along the centre line
        self.passed = np.zeros(n_cars, int)   # checkpoints passed since the start
        self.reset(np.ones(n_cars, bool))

    def reset(self, who):
        """Back to the start line, with a small random offset if jitter is on."""
        k = self.track_of[who]
        m = len(k)
        side = self.rng.uniform(-1, 1, m) if self.jitter else np.zeros(m)
        twist = self.rng.uniform(-0.1, 0.1, m) if self.jitter else np.zeros(m)
        self.pos[who] = self.center[k, 0] + self.normal[k, 0] * side[:, None]
        self.heading[who] = np.arctan2(self.tangent[k, 0, 1], self.tangent[k, 0, 0]) + twist
        self.progress[who] = 0
        self.passed[who] = 0

    def nearest(self):
        return nearest_point(self.pos, self.center, self.track_of)

    def sense(self):
        return ray_distances(self.pos, self.heading[:, None] + SENSOR_ANGLES, self.wall_a, self.wall_b)

    def step(self, actions):
        """Returns (reward, crashed). A crashed car is already back at its start."""
        self.heading += STEER[actions]
        self.pos += SPEED * DT * np.stack([np.cos(self.heading), np.sin(self.heading)], axis=1)
        idx = self.nearest()
        off = self.pos - self.center[self.track_of, idx]
        side = (off * self.normal[self.track_of, idx]).sum(axis=1)
        along = idx * self.length / self.center.shape[1] + (off * self.tangent[self.track_of, idx]).sum(axis=1)
        # smallest signed change, so crossing the start line does not jump a lap
        move = (along - self.progress + self.length / 2) % self.length - self.length / 2
        self.progress += move
        crashed = np.abs(side) > self.half - CAR_RADIUS
        now = np.floor(self.progress / self.gap + 1e-9).astype(int)
        new = np.maximum(now - self.passed, 0)
        self.passed += new
        reward = CHECKPOINT * new + CRASH * crashed
        self.last_progress = self.progress.copy()
        if crashed.any():
            self.reset(crashed)
        return reward, crashed

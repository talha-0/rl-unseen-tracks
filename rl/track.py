"""Random closed tracks. A track is fixed by its id, so every run can be repeated."""
import numpy as np

POINTS = 256          # centre line points per track
MIN_RADIUS = 10.0     # metres, tightest bend of the centre line
WIDTH = 8.0           # metres
CHECKPOINT_GAP = 8.0  # metres, target distance between checkpoints


class Track:
    def __init__(self, center, width, track_id=None):
        self.id = track_id
        self.width = width
        self.center = center
        step = np.linalg.norm(np.roll(center, -1, 0) - center, axis=1)
        self.length = float(step.sum())
        self.spacing = self.length / len(center)
        ahead = np.roll(center, -1, 0) - np.roll(center, 1, 0)
        self.tangent = ahead / np.linalg.norm(ahead, axis=1, keepdims=True)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)  # points left
        self.left = center + self.normal * width / 2
        self.right = center - self.normal * width / 2
        self.n_checkpoints = int(round(self.length / CHECKPOINT_GAP))


def curvature(p):
    """Signed curvature of a closed line of points. Positive turns left."""
    a, b = np.roll(p, 1, 0), np.roll(p, -1, 0)
    u, v, w = p - a, b - p, b - a
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return 2 * cross / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1))


def _even(p, n):
    """n points at equal distances along the closed line p."""
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    at = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(at, s, q[:, 0]), np.interp(at, s, q[:, 1])], axis=1)


def _drivable(c):
    if 1 / np.abs(curvature(c)).max() < MIN_RADIUS:
        return False
    n = len(c)
    length = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1).sum()
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    gap = np.minimum(gap, n - gap) * length / n
    dist = np.linalg.norm(c[:, None] - c[None], axis=2)
    return dist[gap > 16].min() > WIDTH + 2


def make_track(track_id, width=WIDTH, mirror=False):
    """A wobbly loop around the origin. Shapes with bends that are too tight,
    or lanes that come too close, are thrown away and drawn again."""
    rng = np.random.default_rng(track_id)
    th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    while True:
        r = np.ones_like(th)
        for k in (2, 3, 4, 5):
            r = r + rng.uniform(0, 0.32) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        if r.min() < 0.3:
            continue
        r = r * rng.uniform(32, 44)
        c = _even(np.stack([r * np.cos(th), r * np.sin(th)], axis=1), POINTS)
        if _drivable(c):
            break
    if mirror:
        c = c * np.array([1.0, -1.0])
    return Track(c, width, track_id)


def circle_track(radius, width=WIDTH):
    """A plain circle, used by the tests."""
    th = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
    return Track(np.stack([radius * np.cos(th), radius * np.sin(th)], axis=1), width)

import numpy as np
import pytest

from rl.track import MIN_RADIUS, circle_track, curvature, make_track

IDS = list(range(40))


def test_same_id_gives_same_track():
    assert np.array_equal(make_track(7).center, make_track(7).center)
    assert not np.array_equal(make_track(7).center, make_track(8).center)


@pytest.mark.parametrize("tid", IDS)
def test_track_is_drivable(tid):
    t = make_track(tid)
    assert 1 / np.abs(curvature(t.center)).max() >= MIN_RADIUS - 1e-9
    # lanes that are far apart along the track must not overlap
    n = len(t.center)
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    gap = np.minimum(gap, n - gap) * t.spacing
    dist = np.linalg.norm(t.center[:, None] - t.center[None], axis=2)
    assert dist[gap > 16].min() > t.width + 1
    # evenly spaced points
    step = np.linalg.norm(np.roll(t.center, -1, 0) - t.center, axis=1)
    assert step.max() / step.min() < 1.01


def test_direction_and_mirror():
    t, m = make_track(3), make_track(3, mirror=True)
    assert curvature(t.center).sum() > 0       # counterclockwise, turns left overall
    assert curvature(m.center).sum() < 0
    assert m.length == pytest.approx(t.length)


def test_left_wall_is_on_the_left():
    c = circle_track(30)                       # driven counterclockwise
    assert np.allclose(np.linalg.norm(c.left, axis=1), 26)
    assert np.allclose(np.linalg.norm(c.right, axis=1), 34)


def test_width_changes_only_the_walls():
    a, b = make_track(5), make_track(5, width=6.0)
    assert np.array_equal(a.center, b.center)
    assert np.allclose(np.linalg.norm(b.left - b.right, axis=1), 6)

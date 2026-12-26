import numpy as np
import pytest

from rl.env import CRASH, LEFT, RIGHT, STRAIGHT, Cars
from rl.track import circle_track, make_track


def follow_center(env):
    """Steer toward a point a few metres ahead on the centre line."""
    idx = env.nearest()
    target = env.center[env.track_of, (idx + 5) % env.center.shape[1]]
    want = np.arctan2(*(target - env.pos).T[::-1])
    diff = (want - env.heading + np.pi) % (2 * np.pi) - np.pi
    return np.where(diff > 0.075, LEFT, np.where(diff < -0.075, RIGHT, STRAIGHT))


def test_sensors_on_a_circle():
    env = Cars([circle_track(30)], 1, seed=0, jitter=False)
    left, ahead, right = env.sense()[0]
    # car at (30, 0) facing +y between circles of radius 26 and 34
    assert ahead == pytest.approx(np.sqrt(34**2 - 30**2), abs=0.05)
    s = np.sqrt(0.5)
    assert left == pytest.approx(30 * s - np.sqrt(26**2 - (30 * s) ** 2), abs=0.05)
    assert right == pytest.approx(-30 * s + np.sqrt(34**2 - (30 * s) ** 2), abs=0.05)


def test_going_straight_crashes_once_then_restarts():
    env = Cars([circle_track(30)], 1, seed=0, jitter=False)
    total, crashes = 0, 0
    for _ in range(40):
        reward, crashed = env.step(np.array([STRAIGHT]))
        total += reward[0]
        crashes += crashed[0]
        if crashed[0]:
            break
    assert crashes == 1
    assert reward[0] <= CRASH + 1
    assert np.allclose(env.pos[0], [30, 0])
    assert env.passed[0] == 0


def test_a_lap_scores_every_checkpoint_and_wraps():
    t = make_track(11)
    env = Cars([t], 1, seed=0, jitter=False)
    total, steps = 0, 0
    while env.progress[0] < 1.5 * t.length:
        reward, crashed = env.step(follow_center(env))
        assert not crashed[0]
        assert reward[0] in (0, 1)
        total += reward[0]
        steps += 1
        assert steps < 1000
    assert total == int(1.5 * t.n_checkpoints)


def test_cars_restart_on_their_own_track():
    env = Cars([make_track(i) for i in range(3)], 9, seed=0)
    assert list(env.track_of) == [0, 1, 2] * 3
    for _ in range(60):
        env.step(np.full(9, STRAIGHT))
    d = np.linalg.norm(env.center[env.track_of] - env.pos[:, None], axis=2).min(axis=1)
    assert (d < 4).all()


@pytest.mark.parametrize("mirror", [False, True])
def test_every_track_can_be_driven(mirror):
    tracks = [make_track(i, width=6.0, mirror=mirror) for i in range(30)]
    env = Cars(tracks, 30, seed=0, jitter=False)
    for _ in range(400):
        _, crashed = env.step(follow_center(env))
        assert not crashed.any()
    assert (env.progress > 300).all()

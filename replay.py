"""Rebuild saved networks and replay drives for the figures and the video."""
import numpy as np
import torch

from rl.env import Cars
from rl.evaluate import greedy, sampled
from rl.learn import Config
from rl.policy import make_net
from rl.track import make_track

SNAP_EVERY = 5


def load_net(n_tracks, seed, update=None):
    """The network after `update` updates (the final one if left out)."""
    snaps = np.load("results/nets.npz")["%d_%d" % (n_tracks, seed)]
    flat = snaps[-1 if update is None else update // SNAP_EVERY]
    net, at = make_net(Config().hidden), 0
    for p in net.parameters():
        n = p.numel()
        p.data = torch.from_numpy(flat[at:at + n].reshape(p.shape).copy())
        at += n
    return net


def drive(net, track, cars=1, steps=400, seed=0, mode="likely", jitter=False):
    """Positions, headings, sensor readings and crash steps. Crashed cars stop."""
    env = Cars([track], cars, seed, jitter=jitter)
    act = greedy(net) if mode == "likely" else sampled(net, seed)
    pos, head, dist = np.empty((steps + 1, cars, 2)), np.empty((steps + 1, cars)), np.empty((steps + 1, cars, 3))
    done = np.full(cars, steps + 1)
    lap = np.full(cars, steps + 1)
    passed = np.zeros((steps + 1, cars), int)
    for t in range(steps + 1):
        d = env.sense()
        alive = done > t
        pos[t], head[t], dist[t] = env.pos, env.heading, d
        passed[t] = env.passed
        if t:
            for a in (pos, head, dist, passed):
                a[t][~alive] = a[t - 1][~alive]
        if t == steps:
            break
        a = act(d)
        _, crashed = env.step(a)
        done = np.where(alive & crashed, t + 1, done)
        lap = np.where((lap > steps) & (done > t + 1) & (env.last_progress >= env.length), t + 1, lap)
    return {"pos": pos, "heading": head, "dist": dist, "crash": done, "lap": lap, "passed": passed}


def what_if(net, track, pos, heading, progress, first, tries=1000, steps=100, seed=0):
    """From one exact moment: force the first action, then let the network drive.
    Returns the discounted points of every try, the crash share, and a few paths."""
    env = Cars([track], tries, seed, jitter=False)
    env.pos[:], env.heading[:], env.progress[:] = pos, heading, progress
    env.passed[:] = int(np.floor(progress / env.gap[0] + 1e-9))
    act = sampled(net, seed)
    points, alive = np.zeros(tries), np.ones(tries, bool)
    paths = [env.pos.copy()]
    for t in range(steps):
        a = np.full(tries, first) if t == 0 else act(env.sense())
        r, crashed = env.step(a)
        points += np.where(alive, r, 0) * Config().gamma ** t
        p = np.where(alive[:, None], env.pos, paths[-1])
        p = np.where((alive & crashed)[:, None], paths[-1], p)     # stay where the wall was hit
        paths.append(p)
        alive &= ~crashed
    return points, 1 - alive.mean(), np.stack(paths)
